//! Zero-overhead runtime health & anomaly tracker (LiveVI).
//!
//! Collects lock-free counts and deduplicated first-seen diagnostics for every
//! failed/skipped shader, refused pipeline, unimplemented API, refused or
//! unmirrored view, white-out / black-frame visual anomaly, VRAM/RAM pressure
//! event, and CPU/GPU performance bottleneck.
//!
//! Writes a clean, scannable `[HEALTH]` dashboard every 10 seconds to both the
//! main log (`tracing::warn!` / `tracing::info!`) and a standalone `health.log`
//! inside the run folder (derived from `VICTORY_HEALTH_LOG` or the parent of
//! `VICTORY_CAPTURE`), with zero per-draw string formatting overhead.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum Metric {
    ShaderTranslateFailed = 0,
    ShaderGuardOn = 1,
    ShaderGuardOff = 2,
    PipelineRefused = 3,
    RootSigRefused = 4,
    PipelineApiUnimpl = 5,
    DrawDroppedPrepare = 6,
    ViewRefusedSrv = 7,
    ViewRefusedUav = 8,
    ViewPlacedUavTexUnmirrored = 9,
    ViewUnalignedCbvNull = 10,
    ViewAddressZero = 11,
    TextureCardFullPasses = 13,
    PictureBlackFrames = 14,
    PictureWhiteOutFrames = 15,
}

const METRIC_COUNT: usize = 16;
static METRICS: [AtomicU64; METRIC_COUNT] = [const { AtomicU64::new(0) }; METRIC_COUNT];

/// Increments a health metric counter (lock-free, zero allocation).
#[inline]
pub(crate) fn inc(m: Metric) -> u64 {
    METRICS[m as usize].fetch_add(1, Ordering::Relaxed) + 1
}

/// Reads the current value of a health metric counter.
#[inline]
pub(crate) fn get(m: Metric) -> u64 {
    METRICS[m as usize].load(Ordering::Relaxed)
}

/// Deduplicated issue registry: `"[CATEGORY] message" -> hit_count`.
const MAX_UNIQUE_ISSUES: usize = 128;
static ISSUES: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

fn issues_map() -> &'static Mutex<HashMap<String, u64>> {
    ISSUES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Optional map of 16-hex-char blake3 shader hashes -> Rockstar shader names
/// loaded lazily from the optional `VICTORY_SHADER_NAMES` file.
static SHADER_NAMES: OnceLock<HashMap<String, String>> = OnceLock::new();

/// Resolves a 16-hex-char shader blake3 hash to its Rockstar shader name, if known.
pub(crate) fn shader_name(hash: &str) -> Option<&'static str> {
    lookup_shader_name(hash)
}

fn lookup_shader_name(text: &str) -> Option<&'static str> {
    let map = SHADER_NAMES.get_or_init(|| {
        let mut m = HashMap::new();
        let candidates = [std::env::var("VICTORY_SHADER_NAMES").ok()];
        for path in candidates.into_iter().flatten() {
            if let Ok(content) = std::fs::read_to_string(&path) {
                for line in content.lines() {
                    if let Some((hash, name)) = line.split_once(char::is_whitespace) {
                        let h = hash.trim().to_ascii_lowercase();
                        let n = name.trim();
                        if h.len() == 16 && !n.is_empty() {
                            m.insert(h, n.to_owned());
                        }
                    }
                }
                if !m.is_empty() {
                    break;
                }
            }
        }
        m
    });
    if map.is_empty() {
        return None;
    }
    for token in text.split(|c: char| !c.is_ascii_hexdigit()) {
        if token.len() == 16 {
            if let Some(name) = map.get(&token.to_ascii_lowercase()) {
                return Some(name.as_str());
            }
        }
    }
    None
}

/// Last newly-bound pipelines `(frame, stage, hash)` for correlating visual
/// anomalies (white-out / black frames) with freshly introduced shaders.
const RECENT_BINDS_CAP: usize = 24;
static RECENT_BINDS: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();

pub(crate) fn note_first_bind(frame: u64, stage: &str, hash: &str) {
    let q = RECENT_BINDS.get_or_init(|| Mutex::new(VecDeque::with_capacity(RECENT_BINDS_CAP)));
    let mut guard = q.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= RECENT_BINDS_CAP {
        guard.pop_front();
    }
    guard.push_back(format!("f{frame}:{stage}:{hash}"));
}

pub(crate) fn recent_binds() -> Vec<String> {
    RECENT_BINDS
        .get()
        .map(|q| q.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect())
        .unwrap_or_default()
}

/// Optional standalone `health.log` file in the run folder (clean, no fence spam).
static LOG_FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();

fn log_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("VICTORY_HEALTH_LOG")
        && !p.trim().is_empty()
    {
        return Some(std::path::PathBuf::from(p));
    }
    if let Ok(cap) = std::env::var("VICTORY_CAPTURE")
        && !cap.trim().is_empty()
    {
        let p = std::path::PathBuf::from(cap);
        if let Some(parent) = p.parent() {
            return Some(parent.join("health.log"));
        }
    }
    None
}

/// The folder `health.log` is written to (the run folder), if any.
pub(crate) fn run_dir() -> Option<std::path::PathBuf> {
    log_path()?.parent().map(std::path::Path::to_path_buf)
}

fn write_health_line(line: &str) {
    let file = LOG_FILE.get_or_init(|| {
        let path = log_path()?;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(Mutex::new)
    });
    if let Some(mutex) = file {
        if let Ok(mut f) = mutex.lock() {
            let _ = writeln!(f, "{line}");
        }
    }
}

/// Records an issue under `category` with a deduplicated `detail` string.
/// Logs immediately on the 1st occurrence and at powers of 10 (10, 100, 1000, ...).
pub(crate) fn issue(category: &'static str, detail: impl FnOnce() -> String) {
    let raw = detail();
    let key = match lookup_shader_name(&raw) {
        Some(name) => format!("[{category}] {raw} ({name})"),
        None => format!("[{category}] {raw}"),
    };
    let count = {
        let mut map = issues_map().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = map.get_mut(&key) {
            *c += 1;
            *c
        } else if map.len() < MAX_UNIQUE_ISSUES {
            map.insert(key.clone(), 1);
            1
        } else {
            return;
        }
    };
    if count == 1 || count == 10 || count == 100 || count == 1_000 || count == 10_000 || count == 100_000 {
        let msg = format!("[HEALTH] {key} (hits={count})");
        tracing::warn!("{msg}");
        write_health_line(&msg);
    }
}

/// Records a visual white-out frame detected on present (e.g. robbery mission 99% white).
pub(crate) fn note_white_out(frame: u64, mean_luma: u8, white_pixels: u8, total_pixels: u8, draws: u64, dropped: u64) {
    let n = inc(Metric::PictureWhiteOutFrames);
    if n <= 8 || n.is_power_of_two() {
        let binds = recent_binds();
        let tail: Vec<&str> = binds.iter().rev().take(8).map(String::as_str).collect();
        let waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed);
        let msg = format!(
            "[HEALTH:PICTURE_WHITE_OUT] frame={frame} white_frames={n} mean_luma={mean_luma}/255 \
             bright_pixels={white_pixels}/{total_pixels} draws={draws} dropped={dropped} \
             textures_waiting={waiting} placed_uav_unmirrored={} refused_views={} recent_shaders={tail:?}",
            get(Metric::ViewPlacedUavTexUnmirrored),
            get(Metric::ViewRefusedSrv) + get(Metric::ViewRefusedUav),
        );
        tracing::warn!("{msg}");
        write_health_line(&msg);
    }
}

/// Snapshot passed from the periodic 5 s host summary so `health.rs` can
/// diagnose processing bottlenecks and print a clean summary every ~10 s.
#[cfg(windows)]
pub(crate) struct PerfSnapshot {
    pub(crate) fps: f64,
    pub(crate) ms: f64,
    pub(crate) preparing_ms: f64,
    pub(crate) copy_ms: f64,
    pub(crate) texture_ms: f64,
    pub(crate) back_ms: f64,
    pub(crate) heap_ms: f64,
    pub(crate) sync_ms: f64,
    pub(crate) gpu_busy_pct: u8,
    pub(crate) cpu_pct: u8,
    pub(crate) vram_used_mb: u32,
    pub(crate) vram_budget_mb: u32,
    pub(crate) shared_used_mb: u32,
    pub(crate) ram_private_mb: u32,
    pub(crate) commit_free_mb: u32,
    pub(crate) desc_cache_hits: u64,
    pub(crate) desc_cache_misses: u64,
    pub(crate) draws: f64,
    pub(crate) dropped: f64,
    pub(crate) walks_held: f64,
    pub(crate) textures_waiting: u64,
    pub(crate) dred_on: bool,
}

#[cfg(windows)]
pub(crate) fn periodic_report(p: PerfSnapshot, drops: &[(String, u64)], frames: f64) {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    // Emit every second 5 s tick (~10 s) so logs stay concise and scannable.
    let tick = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if tick % 2 != 0 {
        return;
    }

    let mut bottlenecks: Vec<String> = Vec::new();
    if p.dred_on && p.draws > 500.0 {
        bottlenecks.push("DRED=1 is ON (CPU notes formatting cuts FPS ~40-50%; use choice H for full speed)".into());
    }
    if p.preparing_ms > 30.0 {
        bottlenecks.push(format!(
            "CPU_SUBMIT={:.1}ms (copies={:.1}ms, tex={:.1}ms, sync_heaps={:.1}ms)",
            p.preparing_ms, p.copy_ms, p.texture_ms, p.sync_ms
        ));
    }
    if p.sync_ms > 5.0 {
        bottlenecks.push(format!("SYNC_HEAPS={:.1}ms/f", p.sync_ms));
    }
    if p.texture_ms > 12.0 {
        bottlenecks.push(format!("TEXTURE_UPLOADS={:.1}ms/f", p.texture_ms));
    }
    if p.back_ms > 25.0 {
        bottlenecks.push(format!("COPY_BACK={:.1}ms/f", p.back_ms));
    }
    if p.heap_ms > 15.0 {
        bottlenecks.push(format!("HEAP_PASS={:.1}ms/f", p.heap_ms));
    }
    if p.gpu_busy_pct >= 85 {
        bottlenecks.push(format!("GPU_BOUND ({}% busy)", p.gpu_busy_pct));
    }
    if p.shared_used_mb >= 2048 {
        bottlenecks.push(format!(
            "VRAM_PCIE_SPILL ({:.1}/{:.1}G local + {:.1}G shared)",
            f64::from(p.vram_used_mb) / 1024.0,
            f64::from(p.vram_budget_mb) / 1024.0,
            f64::from(p.shared_used_mb) / 1024.0
        ));
    }
    let card_full = get(Metric::TextureCardFullPasses);
    if card_full > 0 && p.textures_waiting > 1000 {
        bottlenecks.push(format!(
            "VRAM_PRESSURE ({} textures waiting, {card_full} full-card passes)",
            p.textures_waiting
        ));
    }

    let region_active = crate::descriptor::host::REGION_STATS[0].load(Ordering::Relaxed);
    let region_full = crate::descriptor::host::REGION_STATS[1].load(Ordering::Relaxed);
    let dc_total = p.desc_cache_hits + p.desc_cache_misses;
    let dc_pct = if dc_total > 0 { (p.desc_cache_hits * 100) / dc_total } else { 0 };

    let rt_tag = crate::pipeline::rt_mode_tag();
    let summary = format!(
        "[HEALTH] tick={tick} | PERF: {:.1} fps ({:.1} ms/f; prep {:.1}, copy {:.1}, tex {:.1}, sync {:.1}, back {:.1}, heap {:.1}; draws {:.0}, dropped {:.0}, {rt_tag} held={:.0}/f) | \
         SYS: gpu={}% cpu={}% vram={:.1}/{:.1}G+sh{:.1}G ram={:.1}G(free {:.1}G) desc_cache={}%({}/{}) | \
         SHADERS: translate_fail={} pso_refused={} rootsig_refused={} unimpl_api={} guard_on={} guard_off={} | \
         VIEWS: srv_refused={} uav_refused={} placed_uav_unmirrored={} cbv_unaligned={} addr_zero={} cow_active={} cow_full={region_full} buf_region_full={region_full} | \
         PICTURE: black={} white_out={} tex_waiting={}",
        p.fps,
        p.ms,
        p.preparing_ms,
        p.copy_ms,
        p.texture_ms,
        p.sync_ms,
        p.back_ms,
        p.heap_ms,
        p.draws,
        p.dropped,
        p.walks_held,
        p.gpu_busy_pct,
        p.cpu_pct,
        f64::from(p.vram_used_mb) / 1024.0,
        f64::from(p.vram_budget_mb) / 1024.0,
        f64::from(p.shared_used_mb) / 1024.0,
        f64::from(p.ram_private_mb) / 1024.0,
        f64::from(p.commit_free_mb) / 1024.0,
        dc_pct,
        p.desc_cache_hits,
        dc_total,
        get(Metric::ShaderTranslateFailed),
        get(Metric::PipelineRefused),
        get(Metric::RootSigRefused),
        get(Metric::PipelineApiUnimpl),
        get(Metric::ShaderGuardOn),
        get(Metric::ShaderGuardOff),
        get(Metric::ViewRefusedSrv),
        get(Metric::ViewRefusedUav),
        get(Metric::ViewPlacedUavTexUnmirrored),
        get(Metric::ViewUnalignedCbvNull),
        get(Metric::ViewAddressZero),
        region_active,
        get(Metric::PictureBlackFrames),
        get(Metric::PictureWhiteOutFrames),
        p.textures_waiting,
    );
    tracing::info!("{summary}");
    write_health_line(&summary);

    if !bottlenecks.is_empty() {
        let bmsg = format!("[HEALTH:BOTTLENECK] {}", bottlenecks.join(" | "));
        tracing::warn!("{bmsg}");
        write_health_line(&bmsg);
    }

    if !drops.is_empty() {
        let top: Vec<String> = drops
            .iter()
            .take(5)
            .map(|(why, n)| format!("{:.1}/f {why}", *n as f64 / frames.max(1.0)))
            .collect();
        let dmsg = format!("[HEALTH:DROPPED] {}", top.join("; "));
        tracing::warn!("{dmsg}");
        write_health_line(&dmsg);
    }

    // Every ~30 s, dump top accumulated unique issues into health.log so the
    // end of health.log always has the complete picture even after a crash.
    if tick % 6 == 0 {
        let mut items: Vec<(String, u64)> = issues_map()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        if !items.is_empty() {
            write_health_line("[HEALTH:TOP_ISSUES]");
            for (k, v) in items.iter().take(20) {
                write_health_line(&format!("  {v:8}x  {k}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_and_issue_dedup_work() {
        let before = get(Metric::PipelineRefused);
        assert_eq!(inc(Metric::PipelineRefused), before + 1);
        assert_eq!(get(Metric::PipelineRefused), before + 1);
        issue("TEST_CAT", || "sample shader failure".to_owned());
        issue("TEST_CAT", || "sample shader failure".to_owned());
        let map = issues_map().lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(map.get("[TEST_CAT] sample shader failure").copied(), Some(2));
    }
}
