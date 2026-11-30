//! Live performance HUD drawn into the top-left corner of every frame shown.
//!
//! Draws a crisp, low-overhead bitmap box directly onto the swap chain's back
//! buffer right after the title's frame and before `Present` (so the title's
//! own frame and readbacks are untouched).
//!
//! Modes (`VICTORY_OVERLAY`):
//! - `0` (or `VICTORY_FPS_COUNTER=0`): disabled.
//! - `simple`: classic single-line `12.4 FPS` counter.
//! - default / `full`: compact 4-line HUD showing FPS, frame time, actual
//!   resolution, draws/frame, GPU busy %, adapter, VRAM + shared PCIe spill,
//!   CPU %, RAM private + commit free, and critical-path timings (PREP/HEAP/SYNC/BACK).
//!
//! Uses a small 4-slot ring of reusable upload buffers updated at most once per
//! second (when metrics refresh), so per-frame cost is a single `CopyTextureRegion`
//! with zero allocations and zero resource growth.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The frame rate in tenths of a frame a second, as last measured (once a
/// second, by the presenter's meter); `u32::MAX` before the first.
static TENTHS: AtomicU32 = AtomicU32::new(u32::MAX);

/// Incremented each time `STATS` updates (1 Hz) so `draw` only re-rasterizes
/// when text actually changes.
static STATS_GEN: AtomicU64 = AtomicU64::new(0);

/// Latest 1 Hz telemetry snapshot for the rich overlay.
#[derive(Clone, Default)]
pub(crate) struct OverlayStats {
    pub(crate) fps: f64,
    pub(crate) ms: f64,
    pub(crate) draws: u32,
    pub(crate) gpu_busy_pct: u8,
    pub(crate) cpu_pct: u8,
    pub(crate) vram_used_mb: u32,
    pub(crate) vram_budget_mb: u32,
    pub(crate) game_vram_mb: u32,
    pub(crate) shared_used_mb: u32,
    pub(crate) ram_private_mb: u32,
    pub(crate) ram_ws_mb: u32,
    pub(crate) sys_ram_used_mb: u32,
    pub(crate) sys_ram_total_mb: u32,
    pub(crate) commit_free_mb: u32,
    pub(crate) prep_ms: f32,
    pub(crate) heap_ms: f32,
    pub(crate) sync_ms: f32,
    pub(crate) back_ms: f32,
    pub(crate) cache_hit_pct: u8,
}

static STATS: Mutex<Option<OverlayStats>> = Mutex::new(None);
static ADAPTER: Mutex<String> = Mutex::new(String::new());
/// Internal 3D render resolution reported by FidelityFX FSR (`0` = unknown/native).
static RENDER_W: AtomicU32 = AtomicU32::new(0);
static RENDER_H: AtomicU32 = AtomicU32::new(0);

/// Records the live internal 3D render resolution reported by the upscaler.
pub(crate) fn set_render_size(width: u32, height: u32) {
    let pw = RENDER_W.swap(width, Ordering::Relaxed);
    let ph = RENDER_H.swap(height, Ordering::Relaxed);
    if pw != width || ph != height {
        STATS_GEN.fetch_add(1, Ordering::Relaxed);
    }
}

/// Overlay mode: 0 = off, 1 = simple (1-line FPS), 2 = full HUD (default).
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if std::env::var_os("VICTORY_FPS_COUNTER").is_some_and(|v| v == "0") {
            return 0;
        }
        match std::env::var("VICTORY_OVERLAY").as_deref().map(str::trim) {
            Ok("0") | Ok("off") => 0,
            Ok("simple") | Ok("fps") => 1,
            _ => 2,
        }
    })
}

/// Shortens an adapter description like `"AMD Radeon RX 9070 XT"` to fit the HUD.
fn short_adapter(name: &str) -> String {
    let trimmed = name
        .trim_end_matches('\0')
        .trim()
        .replace("AMD Radeon ", "")
        .replace("NVIDIA GeForce ", "")
        .replace("Intel(R) ", "");
    let s: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ' || *c == '-')
        .take(18)
        .collect();
    s.trim().to_ascii_uppercase()
}

/// Stores the host GPU adapter name once at device startup.
pub(crate) fn set_adapter(name: &str) {
    let short = short_adapter(name);
    if !short.is_empty() {
        *ADAPTER.lock().unwrap_or_else(|e| e.into_inner()) = short;
        STATS_GEN.fetch_add(1, Ordering::Relaxed);
    }
}

/// The frame rate just measured.
pub(crate) fn set(fps: f64) {
    if fps.is_finite() && fps >= 0.0 {
        TENTHS.store((fps * 10.0).round().min(99_999.0) as u32, Ordering::Relaxed);
        STATS_GEN.fetch_add(1, Ordering::Relaxed);
    }
}

/// Updates all rich telemetry fields (called once per second from `Presenter::frame`).
pub(crate) fn set_stats(stats: OverlayStats) {
    if stats.fps.is_finite() && stats.fps >= 0.0 {
        TENTHS.store((stats.fps * 10.0).round().min(99_999.0) as u32, Ordering::Relaxed);
    }
    *STATS.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
    STATS_GEN.fetch_add(1, Ordering::Relaxed);
}

/// A glyph's seven rows, five dots each (bit 4 is the left one).
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        ':' => [0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        ',' => [0, 0, 0, 0, 0, 0b00100, 0b01000],
        '>' => [0b10000, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0b10000],
        _ => [0; 7],
    }
}

/// The text for a frame rate in tenths (used by `simple` mode & unit tests).
fn text(tenths: u32) -> String {
    format!("{}.{} FPS", tenths / 10, tenths % 10)
}

/// Formats the multi-line HUD text and color palette index per line.
/// Palette: 0 = dark bg, 1 = bright yellow (FPS), 2 = cyan (GPU/VRAM), 3 = mint green (CPU/RAM), 4 = light grey (timings).
fn hud_lines(tenths: u32, width: u32, height: u32, stats: Option<&OverlayStats>, adapter: &str) -> Vec<(u8, String)> {
    if mode() == 1 {
        return vec![(1, text(tenths))];
    }
    let Some(s) = stats else {
        return vec![(1, format!("{}  {}X{}", text(tenths), width, height))];
    };
    let draws_k = if s.draws >= 1000 {
        format!("{:.1}K", f64::from(s.draws) / 1000.0)
    } else {
        format!("{}", s.draws)
    };
    let (rw, rh) = (RENDER_W.load(Ordering::Relaxed), RENDER_H.load(Ordering::Relaxed));
    let res_tag = if rw > 0 && rh > 0 && (rw != width || rh != height) {
        format!("{rw}X{rh}>{width}X{height}")
    } else {
        format!("{width}X{height}")
    };
    let rt_tag = crate::pipeline::rt_mode_tag();
    let l1 = format!("{:.1} FPS  {:.1} MS  {}  {} DRW  {}", s.fps, s.ms, res_tag, draws_k, rt_tag);
    let gpu_tag = if adapter.is_empty() { "GPU" } else { adapter };
    let vram_u = f64::from(s.vram_used_mb) / 1024.0;
    let vram_b = f64::from(s.vram_budget_mb) / 1024.0;
    let game_v = f64::from(s.game_vram_mb) / 1024.0;
    let sh_u = f64::from(s.shared_used_mb) / 1024.0;
    let l2 = if s.vram_budget_mb > 0 {
        format!(
            "GPU {:2}% {}  VRAM {:.1}/{:.1}G (GAME {:.1}G +SH {:.1}G)",
            s.gpu_busy_pct, gpu_tag, vram_u, vram_b, game_v, sh_u
        )
    } else {
        format!("GPU {:2}% {}  GAME VRAM {:.1}G", s.gpu_busy_pct, gpu_tag, game_v)
    };
    let ram_app = f64::from(s.ram_private_mb) / 1024.0;
    let ram_ws = f64::from(s.ram_ws_mb) / 1024.0;
    let sys_u = f64::from(s.sys_ram_used_mb) / 1024.0;
    let sys_t = f64::from(s.sys_ram_total_mb) / 1024.0;
    let free_g = f64::from(s.commit_free_mb) / 1024.0;
    let l3 = format!(
        "CPU {:2}%  RAM APP {:.1}G (WS {:.1}G)  PC {:.1}/{:.1}G ({:.1}G FREE)",
        s.cpu_pct, ram_app, ram_ws, sys_u, sys_t, free_g
    );
    let l4 = format!(
        "PREP {:.0}  HEAP {:.0}  SYNC {:.0}  BACK {:.0}MS  DC {}%",
        s.prep_ms, s.heap_ms, s.sync_ms, s.back_ms, s.cache_hit_pct
    );
    vec![(1, l1), (2, l2), (3, l3), (4, l4)]
}

/// Bytes a pixel of a swap chain format this layer presents in, or none.
fn pixel_bytes(format: DXGI_FORMAT) -> Option<usize> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(8),
        _ => None,
    }
}

/// Writes one pixel of `format` for palette color `color` (0 = background, 1..=4 = text lines).
fn pixel_color(format: DXGI_FORMAT, color: u8, out: &mut [u8]) {
    let (r, g, b): (f32, f32, f32) = match color {
        1 => (1.0, 0.92, 0.16), // bright yellow: FPS / res
        2 => (0.38, 0.88, 1.0), // cyan: GPU / VRAM
        3 => (0.48, 0.96, 0.56), // mint green: CPU / RAM
        4 => (0.86, 0.88, 0.92), // soft white: critical-path breakdown
        _ => (0.03, 0.03, 0.03), // dark background box
    };
    let byte = |v: f32| (v * 255.0).round() as u8;
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => out.copy_from_slice(&[byte(r), byte(g), byte(b), 255]),
        DXGI_FORMAT_B8G8R8A8_UNORM => out.copy_from_slice(&[byte(b), byte(g), byte(r), 255]),
        DXGI_FORMAT_R10G10B10A2_UNORM => {
            let ten = |v: f32| (v * 1023.0).round() as u32;
            out.copy_from_slice(&(ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30).to_le_bytes());
        }
        _ => {
            for (i, v) in [r, g, b, 1.0].into_iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&half(v).to_le_bytes());
            }
        }
    }
}

/// One pixel of `format`: of the text (`lit`) or of the box behind it.
#[cfg(test)]
fn pixel(format: DXGI_FORMAT, lit: bool, out: &mut [u8]) {
    pixel_color(format, u8::from(lit), out);
}

/// A value from 0 to 1 as a 16-bit float.
fn half(v: f32) -> u16 {
    let bits = v.clamp(0.0, 1.0).to_bits();
    if v <= 0.0 {
        return 0;
    }
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exponent <= 0 {
        return 0;
    }
    ((exponent as u32) << 10 | (bits >> 13) & 0x3FF) as u16
}

/// Single-line bitmap helper (kept for existing tests).
#[cfg(test)]
fn bitmap(text: &str, scale: u32) -> (u32, u32, Vec<bool>) {
    let (w, h, col) = bitmap_lines(&[(1, text.to_owned())], scale);
    (w, h, col.into_iter().map(|c| c != 0).collect())
}

/// Multi-line bitmap: returns `(width, height, color_indices)`.
fn bitmap_lines(lines: &[(u8, String)], scale: u32) -> (u32, u32, Vec<u8>) {
    let pad = 2 * scale;
    let line_gap = 2 * scale;
    let max_chars = lines.iter().map(|(_, s)| s.chars().count()).max().unwrap_or(1).max(1) as u32;
    let width = 2 * pad + max_chars * 6 * scale - scale;
    let n_lines = lines.len().max(1) as u32;
    let height = 2 * pad + n_lines * 7 * scale + (n_lines - 1) * line_gap;
    let mut pixels = vec![0u8; (width * height) as usize];
    for (li, (color, line)) in lines.iter().enumerate() {
        let base_y = pad + li as u32 * (7 * scale + line_gap);
        for (i, c) in line.chars().enumerate() {
            let rows = glyph(c);
            for (row, bits) in rows.into_iter().enumerate() {
                for column in 0..5u32 {
                    if bits >> (4 - column) & 1 == 0 {
                        continue;
                    }
                    let (x0, y0) = (pad + (i as u32 * 6 + column) * scale, base_y + row as u32 * scale);
                    for y in y0..y0 + scale {
                        for x in x0..x0 + scale {
                            pixels[(y * width + x) as usize] = *color;
                        }
                    }
                }
            }
        }
    }
    (width, height, pixels)
}

/// One slot in the 4-buffer upload ring so stats updates never race in-flight presents
/// and never leak or reallocate D3D12 buffers.
struct RingSlot {
    buffer: ID3D12Resource,
    data: *mut u8,
    capacity: usize,
    width: u32,
    height: u32,
    pitch: u32,
}

// SAFETY: a free-threaded D3D12 upload buffer, its persistently mapped pointer, and dimensions.
unsafe impl Send for RingSlot {}

const RING_LEN: usize = 4;

struct OverlayRing {
    slots: [Option<RingSlot>; RING_LEN],
    current: usize,
    last_gen: u64,
    last_key: (i32, u32, u32), // (format, width, height)
}

impl Default for OverlayRing {
    fn default() -> Self {
        Self {
            slots: [None, None, None, None],
            current: 0,
            last_gen: u64::MAX,
            last_key: (0, 0, 0),
        }
    }
}

static RING: Mutex<Option<OverlayRing>> = Mutex::new(None);

/// Copies the HUD box onto `back`, a back buffer of `width` by `height` pixels
/// of `format` that `list` holds as a copy's destination.
pub(crate) fn draw(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    (width, height, format): (u32, u32, DXGI_FORMAT),
) {
    let m = mode();
    if m == 0 {
        return;
    }
    let tenths = TENTHS.load(Ordering::Relaxed);
    let Some(bytes) = pixel_bytes(format).filter(|_| tenths != u32::MAX) else {
        return;
    };
    let scale = if m == 1 {
        (height / 360).clamp(2, 12)
    } else {
        // Compact, legible scale for the 4-line HUD: 3x at 4K, 2x at 1080p-1440p, 1x at 720p.
        if height >= 1800 {
            3
        } else if height >= 900 {
            2
        } else {
            1
        }
    };
    let generation = STATS_GEN.load(Ordering::Relaxed);
    let key = (format.0, width, height);

    let mut ring_guard = RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = ring_guard.get_or_insert_with(OverlayRing::default);

    if ring.last_gen != generation || ring.last_key != key || ring.slots[ring.current].is_none() {
        let stats_snap = STATS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let adapter = ADAPTER.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let lines = hud_lines(tenths, width, height, stats_snap.as_ref(), &adapter);
        let (w, h, pixels) = bitmap_lines(&lines, scale);
        let pitch = (w as usize * bytes).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize);
        let need = pitch * h as usize;
        let next = (ring.current + 1) % RING_LEN;

        let needs_alloc = ring.slots[next].as_ref().is_none_or(|s| s.capacity < need);
        if needs_alloc {
            // Allocate with 25% headroom so minor text width variations never reallocate.
            let alloc_bytes = (need + need / 4).next_multiple_of(4096) as u64;
            let Some((buffer, data)) = host.shared_buffer(alloc_bytes) else {
                return;
            };
            ring.slots[next] = Some(RingSlot {
                buffer,
                data,
                capacity: alloc_bytes as usize,
                width: w,
                height: h,
                pitch: pitch as u32,
            });
        }
        if let Some(slot) = &mut ring.slots[next] {
            slot.width = w;
            slot.height = h;
            slot.pitch = pitch as u32;
            // Pre-compute the 5 palette colors once per update (fast memcpy per pixel).
            let mut pal = [[0u8; 8]; 5];
            for c in 0..5u8 {
                pixel_color(format, c, &mut pal[c as usize][..bytes]);
            }
            // SAFETY: persistently mapped upload buffer with `capacity >= pitch * h`.
            let out = unsafe { std::slice::from_raw_parts_mut(slot.data, need) };
            for y in 0..h as usize {
                let row_out = &mut out[y * pitch..y * pitch + w as usize * bytes];
                let row_px = &pixels[y * w as usize..(y + 1) * w as usize];
                for (x, &col) in row_px.iter().enumerate() {
                    let at = x * bytes;
                    row_out[at..at + bytes].copy_from_slice(&pal[col as usize][..bytes]);
                }
            }
        }
        ring.current = next;
        ring.last_gen = generation;
        ring.last_key = key;
    }

    let Some(slot) = &ring.slots[ring.current] else {
        return;
    };
    let margin = 3 * scale;
    if slot.width + 2 * margin > width || slot.height + 2 * margin > height {
        return;
    }
    // SAFETY: an open list; the back buffer is a copy's destination in it
    // and the box lies inside it; our upload buffer stays live in the ring.
    unsafe {
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&slot.buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: slot.width,
                        Height: slot.height,
                        Depth: 1,
                        RowPitch: slot.pitch,
                    },
                },
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(back),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, margin, margin, 0, &from, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_is_the_rate_to_a_tenth() {
        assert_eq!(text(103), "10.3 FPS");
        assert_eq!(text(7), "0.7 FPS");
        assert_eq!(text(300), "30.0 FPS");
    }

    #[test]
    fn the_box_holds_every_glyph_with_a_margin() {
        let (w, h, lit) = bitmap("10.3 FPS", 3);
        assert_eq!((w, h), ((8 * 5 + 7 + 4) * 3, (7 + 4) * 3));
        assert_eq!(lit.len(), (w * h) as usize);
        assert!(lit[..(w * 6) as usize].iter().all(|&l| !l), "the top pad");
        assert!((0..h).all(|y| !lit[(y * w) as usize] && !lit[(y * w + w - 1) as usize]), "the side pads");
        let at = |x: u32, y: u32| lit[(y * w + x) as usize];
        assert!(at(6 + 2 * 3, 6) && !at(6, 6));
        assert!((0..7 * 3).all(|y| (0..5 * 3).all(|x| !at(6 + 4 * 18 + x, 6 + y))));
        for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.:/%+-()|,".chars() {
            assert!(glyph(c).iter().any(|&r| r != 0), "{c}");
        }
    }

    #[test]
    fn pixels_are_in_the_formats_the_layer_presents_in() {
        let mut four = [0u8; 4];
        pixel(DXGI_FORMAT_R8G8B8A8_UNORM, true, &mut four);
        assert_eq!(four, [255, 235, 41, 255]);
        pixel(DXGI_FORMAT_B8G8R8A8_UNORM, true, &mut four);
        assert_eq!(four, [41, 235, 255, 255]);
        pixel(DXGI_FORMAT_R10G10B10A2_UNORM, true, &mut four);
        let v = u32::from_le_bytes(four);
        assert_eq!((v & 1023, v >> 10 & 1023, v >> 20 & 1023, v >> 30), (1023, 941, 164, 3));
        let mut eight = [0u8; 8];
        pixel(DXGI_FORMAT_R16G16B16A16_FLOAT, true, &mut eight);
        assert_eq!(u16::from_le_bytes([eight[0], eight[1]]), 0x3C00, "1.0 as a half");
        assert_eq!(u16::from_le_bytes([eight[6], eight[7]]), 0x3C00);
        assert_eq!(half(0.5), 0x3800);
        assert_eq!(half(0.0), 0);
        assert_eq!(pixel_bytes(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(8));
        assert_eq!(pixel_bytes(DXGI_FORMAT_D32_FLOAT), None);
    }
}
