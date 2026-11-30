//! Transparent hook for `amd_fidelityfx_loader_xbox.dll` (AMD FidelityFX SDK / FSR).
//!
//! Console titles hardcode their final presentation surface (e.g. 3840x2160 on
//! Series X) and ignore `settings.xml` resolution changes, instead asking
//! FidelityFX (`ffxQuery`) for the internal 3D render resolution or upscale
//! ratio. Wrapping the loader's exports lets us:
//! 1. Observe and report the real internal 3D render resolution to the HUD and logs.
//! 2. Override `ffxQuery` (`GETRENDERRESOLUTIONFROMQUALITYMODE` and
//!    `GETUPSCALERATIOFROMQUALITYMODE`) when `VICTORY_RENDER_RES=WxH` or
//!    `VICTORY_FSR_SCALE=<float>` is set, lowering internal 3D resolution cleanly
//!    while FSR upscales to the console's output surface.
//!
//! This module is intentionally NOT registered in `HleModule` (`registry()`),
//! so `victory-loader` still maps the title's real `amd_fidelityfx_loader_xbox.dll`
//! and its late-loaded `amd_fidelityfx_upscaler_xbox.dll`. Instead, `apps/victory`
//! binds the title's imports of `amd_fidelityfx_loader_xbox.dll` to our wrappers
//! once the real export addresses have been recorded here.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Base header shared by all FidelityFX API (`ffx_api`) descriptors.
#[repr(C)]
pub struct FfxApiHeader {
    pub kind: u64,
    pub p_next: *mut FfxApiHeader,
}

/// `FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE` (`0x00010000`).
const FFX_CREATE_CONTEXT_UPSCALE: u64 = 0x0001_0000;
/// `FFX_API_DISPATCH_DESC_TYPE_UPSCALE` (`0x00010001`).
const FFX_DISPATCH_UPSCALE: u64 = 0x0001_0001;
/// `FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE` (`0x00010002`).
const FFX_QUERY_UPSCALE_RATIO: u64 = 0x0001_0002;
/// `FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE` (`0x00010003`).
const FFX_QUERY_RENDER_RES: u64 = 0x0001_0003;
/// `FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT` (`0x00010004`).
const FFX_QUERY_JITTER_PHASE: u64 = 0x0001_0004;

#[repr(C)]
struct FfxCreateContextDescUpscale {
    header: FfxApiHeader,
    flags: u32,
    max_render_width: u32,
    max_render_height: u32,
    max_upscale_width: u32,
    max_upscale_height: u32,
}

#[repr(C)]
struct FfxQueryUpscaleRatio {
    header: FfxApiHeader,
    quality_mode: u32,
    p_out_upscale_ratio: *mut f32,
}

#[repr(C)]
struct FfxQueryRenderResolution {
    header: FfxApiHeader,
    display_width: u32,
    display_height: u32,
    quality_mode: u32,
    p_out_render_width: *mut u32,
    p_out_render_height: *mut u32,
}

#[repr(C)]
struct FfxQueryJitterPhaseCount {
    header: FfxApiHeader,
    render_width: u32,
    display_width: u32,
    p_out_phase_count: *mut i32,
}

type FnCreateContext = unsafe extern "C" fn(*mut *mut c_void, *mut FfxApiHeader, *const c_void) -> u32;
type FnDestroyContext = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
type FnConfigure = unsafe extern "C" fn(*mut *mut c_void, *const FfxApiHeader) -> u32;
type FnQuery = unsafe extern "C" fn(*mut *mut c_void, *mut FfxApiHeader) -> u32;
type FnDispatch = unsafe extern "C" fn(*mut *mut c_void, *const FfxApiHeader) -> u32;

static MODULE_BASE: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY: AtomicUsize = AtomicUsize::new(0);
static REAL_CONFIGURE: AtomicUsize = AtomicUsize::new(0);
static REAL_QUERY: AtomicUsize = AtomicUsize::new(0);
static REAL_DISPATCH: AtomicUsize = AtomicUsize::new(0);

static LAST_DISPLAY_W: AtomicU32 = AtomicU32::new(3840);
static LAST_DISPLAY_H: AtomicU32 = AtomicU32::new(2160);
static LAST_RENDER_W: AtomicU32 = AtomicU32::new(0);
static LAST_RENDER_H: AtomicU32 = AtomicU32::new(0);
static DISPATCH_CALLS: AtomicU64 = AtomicU64::new(0);

/// User-requested 3D render resolution (`VICTORY_RENDER_RES=WxH`) or upscale
/// ratio (`VICTORY_FSR_SCALE=2.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Override {
    None,
    Resolution(u32, u32),
    Scale(f32),
}

fn parse_override(res_env: Option<&str>, scale_env: Option<&str>) -> Override {
    if let Some(raw) = res_env {
        let trimmed = raw.trim();
        if let Some((w, h)) = trimmed.split_once(['x', 'X'])
            && let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>())
            && (640..=3840).contains(&w)
            && (360..=2160).contains(&h)
        {
            return Override::Resolution(w & !1, h & !1);
        }
    }
    if let Some(raw) = scale_env
        && let Ok(s) = raw.trim().parse::<f32>()
        && s.is_finite()
        && (1.0..=4.0).contains(&s)
    {
        return Override::Scale(s);
    }
    Override::None
}

fn configured_override() -> Override {
    static CFG: OnceLock<Override> = OnceLock::new();
    *CFG.get_or_init(|| {
        let res = std::env::var("VICTORY_RENDER_RES").ok();
        let scale = std::env::var("VICTORY_FSR_SCALE").ok();
        let ov = parse_override(res.as_deref(), scale.as_deref());
        if ov != Override::None {
            tracing::info!(?ov, "FidelityFX FSR internal 3D resolution override requested");
        }
        ov
    })
}

fn compute_render_size(ov: Override, display_w: u32, display_h: u32) -> Option<(u32, u32)> {
    if display_w == 0 || display_h == 0 {
        return None;
    }
    match ov {
        Override::None => None,
        Override::Resolution(tw, th) => {
            let w = tw.min(display_w).max(640) & !1;
            let h = th.min(display_h).max(360) & !1;
            Some((w, h))
        }
        Override::Scale(s) => {
            let w = ((display_w as f32 / s).round() as u32).clamp(640, display_w) & !1;
            let h = ((display_h as f32 / s).round() as u32).clamp(360, display_h) & !1;
            Some((w, h))
        }
    }
}

fn compute_upscale_ratio(ov: Override, display_w: u32) -> Option<f32> {
    let dw = if display_w > 0 { display_w } else { 3840 };
    match ov {
        Override::None => None,
        Override::Resolution(tw, _) => Some((dw as f32 / tw.max(640) as f32).clamp(1.0, 4.0)),
        Override::Scale(s) => Some(s.clamp(1.0, 4.0)),
    }
}

fn note_render_size(w: u32, h: u32) {
    if w == 0 || h == 0 {
        return;
    }
    let prev_w = LAST_RENDER_W.swap(w, Ordering::Relaxed);
    let prev_h = LAST_RENDER_H.swap(h, Ordering::Relaxed);
    if prev_w != w || prev_h != h {
        victory_gpu::set_render_resolution(w, h);
    }
}

/// Records the real export addresses from the title's `amd_fidelityfx_loader_xbox.dll`.
pub fn install(
    module_base: usize,
    create_context: Option<usize>,
    destroy_context: Option<usize>,
    configure: Option<usize>,
    query: Option<usize>,
    dispatch: Option<usize>,
) {
    MODULE_BASE.store(module_base, Ordering::Release);
    if let Some(p) = create_context {
        REAL_CREATE.store(p, Ordering::Release);
    }
    if let Some(p) = destroy_context {
        REAL_DESTROY.store(p, Ordering::Release);
    }
    if let Some(p) = configure {
        REAL_CONFIGURE.store(p, Ordering::Release);
    }
    if let Some(p) = query {
        REAL_QUERY.store(p, Ordering::Release);
    }
    if let Some(p) = dispatch {
        REAL_DISPATCH.store(p, Ordering::Release);
    }
    let _ = configured_override();
    tracing::info!(
        base = format_args!("{module_base:#x}"),
        has_create = create_context.is_some(),
        has_query = query.is_some(),
        has_dispatch = dispatch.is_some(),
        "FidelityFX loader hook installed"
    );
}

/// Returns our wrapper address for an import from `amd_fidelityfx_loader_xbox.dll`
/// when the corresponding real export has been installed.
pub fn resolve_wrapper(dll: &str, symbol: &str) -> Option<usize> {
    if !dll.eq_ignore_ascii_case("amd_fidelityfx_loader_xbox.dll") {
        return None;
    }
    match symbol {
        "ffxCreateContext" if REAL_CREATE.load(Ordering::Acquire) != 0 => {
            Some(ffxCreateContext as *const () as usize)
        }
        "ffxDestroyContext" if REAL_DESTROY.load(Ordering::Acquire) != 0 => {
            Some(ffxDestroyContext as *const () as usize)
        }
        "ffxConfigure" if REAL_CONFIGURE.load(Ordering::Acquire) != 0 => {
            Some(ffxConfigure as *const () as usize)
        }
        "ffxQuery" if REAL_QUERY.load(Ordering::Acquire) != 0 => {
            Some(ffxQuery as *const () as usize)
        }
        "ffxDispatch" if REAL_DISPATCH.load(Ordering::Acquire) != 0 => {
            Some(ffxDispatch as *const () as usize)
        }
        _ => None,
    }
}

/// Intercepts `GetProcAddress(module, name)` when `module` is the mapped
/// `amd_fidelityfx_loader_xbox.dll`.
pub(crate) fn override_proc(module: *mut c_void, name: *const u8) -> Option<*mut c_void> {
    let base = MODULE_BASE.load(Ordering::Acquire);
    if base == 0 || module as usize != base || (name as usize) < 0x1_0000 {
        return None;
    }
    // SAFETY: non-ordinal NUL-terminated export name from caller.
    let sym = unsafe { CStr::from_ptr(name.cast()) }.to_str().ok()?;
    resolve_wrapper("amd_fidelityfx_loader_xbox.dll", sym).map(|a| a as *mut c_void)
}

unsafe extern "C" fn ffxCreateContext(
    context: *mut *mut c_void,
    desc: *mut FfxApiHeader,
    mem_cb: *const c_void,
) -> u32 {
    let mut cur = desc;
    let mut hops = 0usize;
    while !cur.is_null() && hops < 16 {
        // SAFETY: title passed a valid FidelityFX header chain.
        let header = unsafe { &*cur };
        if (header.kind & 0xFFFF_FFFF) == FFX_CREATE_CONTEXT_UPSCALE {
            // SAFETY: header type matches `FfxCreateContextDescUpscale`.
            let u = unsafe { &*cur.cast::<FfxCreateContextDescUpscale>() };
            if u.max_upscale_width > 0 && u.max_upscale_height > 0 {
                LAST_DISPLAY_W.store(u.max_upscale_width, Ordering::Relaxed);
                LAST_DISPLAY_H.store(u.max_upscale_height, Ordering::Relaxed);
            }
            if u.max_render_width > 0 && u.max_render_height > 0 {
                note_render_size(u.max_render_width, u.max_render_height);
            }
            tracing::info!(
                flags = format_args!("{:#x}", u.flags),
                max_render = format_args!("{}x{}", u.max_render_width, u.max_render_height),
                max_upscale = format_args!("{}x{}", u.max_upscale_width, u.max_upscale_height),
                "ffxCreateContext(upscale)"
            );
        }
        cur = header.p_next;
        hops += 1;
    }
    let real = REAL_CREATE.load(Ordering::Acquire);
    // SAFETY: installed export pointer of the real FidelityFX loader.
    let f: FnCreateContext = unsafe { std::mem::transmute(real) };
    unsafe { f(context, desc, mem_cb) }
}

unsafe extern "C" fn ffxDestroyContext(context: *mut *mut c_void, mem_cb: *const c_void) -> u32 {
    let real = REAL_DESTROY.load(Ordering::Acquire);
    // SAFETY: installed export pointer of the real FidelityFX loader.
    let f: FnDestroyContext = unsafe { std::mem::transmute(real) };
    unsafe { f(context, mem_cb) }
}

unsafe extern "C" fn ffxConfigure(context: *mut *mut c_void, desc: *const FfxApiHeader) -> u32 {
    let real = REAL_CONFIGURE.load(Ordering::Acquire);
    // SAFETY: installed export pointer of the real FidelityFX loader.
    let f: FnConfigure = unsafe { std::mem::transmute(real) };
    unsafe { f(context, desc) }
}

unsafe extern "C" fn ffxQuery(context: *mut *mut c_void, desc: *mut FfxApiHeader) -> u32 {
    let real = REAL_QUERY.load(Ordering::Acquire);
    // SAFETY: installed export pointer of the real FidelityFX loader.
    let f: FnQuery = unsafe { std::mem::transmute(real) };
    let rc = unsafe { f(context, desc) };
    if desc.is_null() {
        return rc;
    }
    let ov = configured_override();
    let mut cur = desc;
    let mut hops = 0usize;
    while !cur.is_null() && hops < 16 {
        // SAFETY: title passed a valid FidelityFX header chain.
        let header = unsafe { &*cur };
        let kind = header.kind & 0xFFFF_FFFF;
        match kind {
            FFX_QUERY_UPSCALE_RATIO => {
                // SAFETY: header type matches `FfxQueryUpscaleRatio`.
                let q = unsafe { &*cur.cast::<FfxQueryUpscaleRatio>() };
                let orig = if !q.p_out_upscale_ratio.is_null() {
                    unsafe { *q.p_out_upscale_ratio }
                } else {
                    0.0
                };
                if let Some(ratio) = compute_upscale_ratio(ov, LAST_DISPLAY_W.load(Ordering::Relaxed))
                    && !q.p_out_upscale_ratio.is_null()
                {
                    unsafe { *q.p_out_upscale_ratio = ratio };
                    static LOGGED: std::sync::Once = std::sync::Once::new();
                    LOGGED.call_once(|| {
                        tracing::info!(
                            quality_mode = q.quality_mode,
                            original_ratio = orig,
                            override_ratio = ratio,
                            "ffxQuery(GetUpscaleRatioFromQualityMode) overridden"
                        );
                    });
                } else {
                    static LOGGED_ORIG: std::sync::Once = std::sync::Once::new();
                    LOGGED_ORIG.call_once(|| {
                        tracing::info!(
                            quality_mode = q.quality_mode,
                            ratio = orig,
                            "ffxQuery(GetUpscaleRatioFromQualityMode)"
                        );
                    });
                }
            }
            FFX_QUERY_RENDER_RES => {
                // SAFETY: header type matches `FfxQueryRenderResolution`.
                let q = unsafe { &*cur.cast::<FfxQueryRenderResolution>() };
                if q.display_width > 0 && q.display_height > 0 {
                    LAST_DISPLAY_W.store(q.display_width, Ordering::Relaxed);
                    LAST_DISPLAY_H.store(q.display_height, Ordering::Relaxed);
                }
                let orig_w = if !q.p_out_render_width.is_null() {
                    unsafe { *q.p_out_render_width }
                } else {
                    0
                };
                let orig_h = if !q.p_out_render_height.is_null() {
                    unsafe { *q.p_out_render_height }
                } else {
                    0
                };
                if let Some((rw, rh)) = compute_render_size(ov, q.display_width, q.display_height) {
                    if !q.p_out_render_width.is_null() {
                        unsafe { *q.p_out_render_width = rw };
                    }
                    if !q.p_out_render_height.is_null() {
                        unsafe { *q.p_out_render_height = rh };
                    }
                    note_render_size(rw, rh);
                    static LOGGED: std::sync::Once = std::sync::Once::new();
                    LOGGED.call_once(|| {
                        tracing::info!(
                            display = format_args!("{}x{}", q.display_width, q.display_height),
                            quality_mode = q.quality_mode,
                            original = format_args!("{orig_w}x{orig_h}"),
                            override_res = format_args!("{rw}x{rh}"),
                            "ffxQuery(GetRenderResolutionFromQualityMode) overridden"
                        );
                    });
                } else {
                    if orig_w > 0 && orig_h > 0 {
                        note_render_size(orig_w, orig_h);
                    }
                    static LOGGED_ORIG: std::sync::Once = std::sync::Once::new();
                    LOGGED_ORIG.call_once(|| {
                        tracing::info!(
                            display = format_args!("{}x{}", q.display_width, q.display_height),
                            quality_mode = q.quality_mode,
                            render = format_args!("{orig_w}x{orig_h}"),
                            "ffxQuery(GetRenderResolutionFromQualityMode)"
                        );
                    });
                }
            }
            FFX_QUERY_JITTER_PHASE => {
                // SAFETY: header type matches `FfxQueryJitterPhaseCount`.
                let q = unsafe { &*cur.cast::<FfxQueryJitterPhaseCount>() };
                if q.render_width > 0 && q.display_width > 0 {
                    let dh = LAST_DISPLAY_H.load(Ordering::Relaxed);
                    let rh = ((u64::from(q.render_width) * u64::from(dh) + u64::from(q.display_width) / 2)
                        / u64::from(q.display_width)) as u32
                        & !1;
                    note_render_size(q.render_width, rh.max(2));
                    static LOGGED_JITTER: std::sync::Once = std::sync::Once::new();
                    LOGGED_JITTER.call_once(|| {
                        tracing::info!(
                            render_width = q.render_width,
                            display_width = q.display_width,
                            inferred_render = format_args!("{}x{}", q.render_width, rh.max(2)),
                            "ffxQuery(GetJitterPhaseCount) observed live render width"
                        );
                    });
                }
            }
            other => {
                static SEEN_OTHER: AtomicU64 = AtomicU64::new(0);
                if SEEN_OTHER.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = format_args!("{other:#x}"), rc, "ffxQuery(other)");
                }
            }
        }
        cur = header.p_next;
        hops += 1;
    }
    rc
}

unsafe extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *const FfxApiHeader) -> u32 {
    if !desc.is_null() {
        // SAFETY: title passed a valid header pointer.
        let kind = unsafe { (*desc).kind } & 0xFFFF_FFFF;
        if kind == FFX_DISPATCH_UPSCALE && DISPATCH_CALLS.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(
                render = format_args!(
                    "{}x{}",
                    LAST_RENDER_W.load(Ordering::Relaxed),
                    LAST_RENDER_H.load(Ordering::Relaxed)
                ),
                display = format_args!(
                    "{}x{}",
                    LAST_DISPLAY_W.load(Ordering::Relaxed),
                    LAST_DISPLAY_H.load(Ordering::Relaxed)
                ),
                "ffxDispatch(upscale) first frame"
            );
        }
    }
    let real = REAL_DISPATCH.load(Ordering::Acquire);
    // SAFETY: installed export pointer of the real FidelityFX loader.
    let f: FnDispatch = unsafe { std::mem::transmute(real) };
    unsafe { f(context, desc) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffx_struct_layouts_match_x64_abi() {
        assert_eq!(size_of::<FfxApiHeader>(), 16);
        assert_eq!(std::mem::offset_of!(FfxCreateContextDescUpscale, flags), 16);
        assert_eq!(std::mem::offset_of!(FfxCreateContextDescUpscale, max_render_width), 20);
        assert_eq!(std::mem::offset_of!(FfxCreateContextDescUpscale, max_upscale_width), 28);
        assert_eq!(std::mem::offset_of!(FfxQueryUpscaleRatio, quality_mode), 16);
        assert_eq!(std::mem::offset_of!(FfxQueryUpscaleRatio, p_out_upscale_ratio), 24);
        assert_eq!(std::mem::offset_of!(FfxQueryRenderResolution, display_width), 16);
        assert_eq!(std::mem::offset_of!(FfxQueryRenderResolution, p_out_render_width), 32);
        assert_eq!(std::mem::offset_of!(FfxQueryRenderResolution, p_out_render_height), 40);
        assert_eq!(std::mem::offset_of!(FfxQueryJitterPhaseCount, render_width), 16);
        assert_eq!(std::mem::offset_of!(FfxQueryJitterPhaseCount, p_out_phase_count), 24);
    }

    #[test]
    fn override_parsing_and_scaling_math() {
        assert_eq!(parse_override(None, None), Override::None);
        assert_eq!(parse_override(Some("1920x1080"), None), Override::Resolution(1920, 1080));
        assert_eq!(parse_override(Some("1280 x 720"), None), Override::Resolution(1280, 720));
        assert_eq!(parse_override(None, Some("2.0")), Override::Scale(2.0));
        assert_eq!(compute_render_size(Override::Resolution(1920, 1080), 3840, 2160), Some((1920, 1080)));
        assert_eq!(compute_render_size(Override::Scale(2.0), 3840, 2160), Some((1920, 1080)));
        assert_eq!(compute_upscale_ratio(Override::Resolution(1920, 1080), 3840), Some(2.0));
        assert_eq!(compute_upscale_ratio(Override::Resolution(1280, 720), 3840), Some(3.0));
    }
}
