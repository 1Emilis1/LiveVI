//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
///
/// Off for the rest of the run from the first error the card's driver
/// reports to the system (`crate::drvwatch`): every loss of the card in a
/// run with windows was announced that way seconds ahead.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1")) && !crate::drvwatch::tripped()
}

/// Whether a record that is not on the window's walk opens a window of its
/// own at once, with the step the title was last seen to walk that
/// argument buffer by (`VICTORY_WINDOW_JUMP=1`; `alt`: twenty seconds
/// with, twenty without, in turn, each change said in the log). Off by
/// default. Needs [`windows`].
///
/// Run 243 counted, per frame, 2,370 indirect commands read from a window
/// and 2,370 clamped by a pass of ours; 960 of those passes were for
/// records "off the window's walk": the title draws a few records one
/// after the other and then jumps to another place in the same argument
/// buffer, some 480 times a frame. The record after a jump was clamped
/// alone (its step is not known from one record), and the one after it
/// opened a window of sixteen: two passes a jump, each one a trip of the
/// card from drawing to compute and back (9 microseconds in the game).
///
/// With the switch the step of the last window that draws did read from
/// is remembered with its argument buffer, kind and stride, and a record
/// that would be clamped alone on that buffer opens sixteen records at
/// that step instead: what the next record would have opened anyway, one
/// record earlier, so no more of the list's budget is spent than before.
/// If no draw reads from a window opened that way before the next pass,
/// the step is forgotten until a walk shows it again: a title that draws
/// lone records all over a buffer gets what it had.
fn jump_windows() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_WINDOW_JUMP").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a record off the window's walk opens a window at the remembered step from now (VICTORY_WINDOW_JUMP=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether a single record that misses its window is gathered: given a
/// slot that the list's prelude fills in one pass with the list's other
/// such records, in place of a pass of ours in front of its draw
/// (`crate::indirect::gather`; `VICTORY_INDIRECT_GATHER=1`; `alt`: twenty
/// seconds with, twenty without, in turn, each change said in the log).
/// Off by default. Needs [`windows`].
fn gathers() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_INDIRECT_GATHER").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "single indirect records are gathered for their list's prelude from now (VICTORY_INDIRECT_GATHER=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether a single indirect record is clamped with the others its list
/// reads between the same two barriers of the title's, in one pass
/// (`crate::indirect::epoch_slot`; `VICTORY_INDIRECT_EPOCH=1`; `draws`:
/// draws and mesh dispatches whose shaders store to no buffer only; `alt`:
/// twenty seconds with, twenty without, in turn, each change said in the
/// log). Off by default. 0 off, 1 draws, 2 all.
///
/// Why: each of some 3,100 to 4,100 indirect commands a frame had a pass of
/// ours in front of it with two waits for every earlier shader write: the
/// card ran empty that often, about nine microseconds each.
fn epochs() -> u8 {
    /// 0 off, 1 draws, 2 all, 3 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_INDIRECT_EPOCH").as_deref() {
        Ok("draws") => 1,
        Ok("1") => 2,
        Ok("alt") => 3,
        _ => 0,
    }) {
        3 => {
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (START.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "indirect records between two barriers are clamped in one pass from now (VICTORY_INDIRECT_EPOCH=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            if on { 2 } else { 0 }
        }
        mode => mode,
    }
}

/// The records of a window opened at a remembered step ([`jump_windows`]):
/// what the record after a lone one opens.
const WINDOW_JUMP: u32 = 16;

/// What a record that would be clamped alone opens instead, if the step
/// its argument buffer is walked by is remembered: that step and how many
/// records (never past the buffer, of which `left` bytes are left from
/// the record on). None if nothing is remembered for this buffer, kind
/// and stride, or no second record fits.
fn jump_window(remembered: Option<(u64, u32, u32, u32)>, (copy, kind, stride): (u64, u32, u32), left: u64) -> Option<(u32, u32)> {
    let (c, k, s, step) = remembered?;
    if (c, k, s) != (copy, kind, stride) || step == 0 {
        return None;
    }
    let fit = (left / u64::from(step)).min(u64::from(WINDOW_JUMP)) as u32;
    (fit > 1).then_some((step, fit))
}

/// Diagnostics of [`windows`]: indirect commands since the last line, by
/// what became of their clamp. In order: read from a window (no pass of
/// ours); then clamped by a pass of ours because: it is a dispatch; it
/// asks for more than one record; it has a count buffer; its shaders can
/// store to buffers; it is the list's first; there was no window on its
/// argument buffer (another buffer, kind or stride, or the window was
/// ended); its record does not continue the window's walk; it is past the
/// window's end (the next window: as meant). And the records those passes
/// clamped in all; the passes that opened a window at a remembered step
/// ([`jump_windows`]), and those of them no draw read from; the commands
/// that read a gathered record ([`gathers`]: no pass of ours either), and
/// those that asked for one and got none (the list no longer gathers, or
/// its set is full).
#[cfg(feature = "diagnostics")]
pub(crate) static WINDOW_WHY: [std::sync::atomic::AtomicU64; 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// The line of [`WINDOW_WHY`], per frame over `frames` frames.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_line(frames: f64) {
    let n: Vec<f64> = WINDOW_WHY.iter().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    let g: Vec<f64> = crate::indirect::GATHER_NONE.iter().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    tracing::info!(
        "indirect commands per frame by their clamp: {:.0} read from a window (no pass of ours); a pass of ours for {:.0}: {:.0} dispatches, {:.0} of more than one record, {:.0} with a count \
         buffer, {:.0} whose shaders can store to buffers, {:.0} first on their list, {:.0} with no window on their argument buffer, {:.0} off the window's walk, {:.0} past the window's end; \
         {:.0} records clamped by those passes; {:.0} of the passes opened a window at a remembered step (VICTORY_WINDOW_JUMP=1), {:.0} of those windows were read by no draw; \
         {:.0} read a record gathered for their list's prelude (VICTORY_INDIRECT_GATHER=1), {:.0} asked for one and got none          (no fit for the clamp {:.0}, the list had stopped gathering {:.0}, too many buffers {:.0}, the set full {:.0}, no buffer {:.0})",
        n[0],
        n[1..9].iter().sum::<f64>(),
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        n[8],
        n[9],
        n[10],
        n[11],
        n[12],
        n[13],
        g[0],
        g[1],
        g[2],
        g[3],
        g[4],
    );
}

thread_local! {
    /// Diagnostics: the fresh tables (slot, byte offset) made for the
    /// histogram pass being bound in a white frame (`State::expo_dump`).
    #[cfg(feature = "diagnostics")]
    static EXPO_MADE: std::cell::RefCell<Vec<(u8, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Stack-backed return buffer for `State::tables()` so hot draws with <= 16
/// fresh tables perform zero heap allocations.
pub(crate) struct MadeTables {
    buf: [(u8, u32); 16],
    len: usize,
    overflow: Vec<(u8, u32)>,
}

impl MadeTables {
    fn new() -> Self {
        Self {
            buf: [(0, 0); 16],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, item: (u8, u32)) {
        if self.overflow.is_empty() && self.len < self.buf.len() {
            self.buf[self.len] = item;
            self.len += 1;
        } else {
            if self.overflow.is_empty() {
                self.overflow.reserve(self.len + 4);
                self.overflow.extend_from_slice(&self.buf[..self.len]);
            }
            self.overflow.push(item);
        }
    }

    pub(crate) fn as_slice(&self) -> &[(u8, u32)] {
        if self.overflow.is_empty() {
            &self.buf[..self.len]
        } else {
            &self.overflow
        }
    }
}

impl std::ops::Deref for MadeTables {
    type Target = [(u8, u32)];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// With [`jump_windows`]: the argument buffer (its copy's number), kind
    /// and stride of the last window of several records that a draw read
    /// from, and that window's step.
    walk_step: Option<(u64, u32, u32, u32)>,
    /// Whether [`State::window`] was opened at the remembered step, and
    /// whether a draw has read from it since.
    window_jumped: bool,
    window_read: bool,
    /// Diagnostics: the argument buffer and the offset of the indirect
    /// command before this one on the list.
    #[cfg(feature = "diagnostics")]
    last_indirect: (u64, u64),
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    ambient_floor_table: Option<u32>,
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: crate::host::FastMap<(u64, u32, u64), u32>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: crate::host::FastMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: crate::host::FastMap<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    let n = DROPPED.swap(0, Ordering::Relaxed);
    DROPPED_TOTAL.fetch_add(n, Ordering::Relaxed);
    n
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);

/// Whether the pass over the heap's buffer views for shaders that pick
/// them by index looks at the slots on several threads
/// (`VICTORY_HEAP_WIDE=0` disables it; on by default).
fn heap_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WIDE").is_none_or(|v| v != "0"))
}
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of [`HEAP_BUFFER_MICROS`], the microseconds of the pass over textures
/// picked by index that runs inside it (`heap_textures`), and the buffer
/// slots the pass over buffer views looked at; since the last frame line.
/// [texture pass us, slots looked at, slot pass us, unwatched refresh us,
/// watched refresh us, unwatched bytes refreshed] (LiveVI 2026-11-26 night).
/// [6]: us in `mirror`, [7]: us in `buffer_copy` (summed over threads), [8]: mirrors under 2 us,
/// [9]: slots kept because they show the record they showed at the last look (`VICTORY_HEAP_MEMO`).
/// [10]: us in descriptor `make` (all callers), [11]: us in `region_publish`, [12]: makes.
/// [13..19]: makes by kind: constant, shader view of a texture, shader view of a buffer, unordered, placed, other.
pub(crate) static HEAP_PASS_PARTS: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

fn first_recheck_at(frame: u64, span: (u64, u64)) -> u64 {
    crate::painted::interval(span).map_or(frame + RECHECK_FRAMES[0], |wait| {
        frame.max(crate::frame::current()) + wait
    })
}

fn next_recheck(frame: u64, span: (u64, u64), looks: u8) -> Option<(u64, u8)> {
    if let Some(wait) = crate::painted::interval(span) {
        return Some((frame.max(crate::frame::current()) + wait, looks));
    }
    RECHECK_FRAMES.get(usize::from(looks) + 1).map(|&wait| (frame + wait, looks + 1))
}

/// An incomplete texture without usable recheck metadata waits 120 title
/// frames before being tried again. Whole textures have no such retry.
fn incomplete_texture_retry_at(frame: u64, whole: bool) -> Option<(u64, u64)> {
    (!whole).then_some((frame + 120, 0))
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}

/// Async background texture pre-staging stats (reset every 5 s):
/// [0] prestaged by workers, [1] uploaded on recording thread, [2] bytes uploaded,
/// [3] rechecked by background workers, [4] skipped as already uploaded & unchanged.
static ASYNC_TEX_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static ASYNC_TEX_RETRIES: AtomicU64 = AtomicU64::new(0);

struct ReadyTex {
    heap_ptr: usize,
    index: u32,
    write: u64,
    resource: usize,
    host_tex: std::sync::Arc<crate::resource::HostTexture>,
    staging: std::sync::Arc<crate::texture::Staging>,
    bytes: u64,
    whole: bool,
    partly: Option<u64>,
    memory: Option<(u64, u64)>,
    print: u64,
    dedup: (u64, u64),
}

struct AsyncTexState {
    work: std::collections::VecDeque<(usize, u32, u64, u64, u64)>,
    in_flight: crate::host::FastSet<(usize, u32, u64)>,
    in_flight_res: crate::host::FastSet<usize>,
    ready: std::collections::VecDeque<ReadyTex>,
    ready_bytes: u64,
}

struct AsyncTexPool {
    state: std::sync::Mutex<AsyncTexState>,
    wake: std::sync::Condvar,
}

static ASYNC_TEX_POOL: std::sync::OnceLock<AsyncTexPool> = std::sync::OnceLock::new();

fn async_tex_pool() -> &'static AsyncTexPool {
    ASYNC_TEX_POOL.get_or_init(|| {
        let pool = AsyncTexPool {
            state: std::sync::Mutex::new(AsyncTexState {
                work: std::collections::VecDeque::with_capacity(256),
                in_flight: crate::host::FastSet::default(),
                in_flight_res: crate::host::FastSet::default(),
                ready: std::collections::VecDeque::with_capacity(64),
                ready_bytes: 0,
            }),
            wake: std::sync::Condvar::new(),
        };
        static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let n = *THREADS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_ASYNC_THREADS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, 6)
        });
        for id in 0..n {
            let _ = std::thread::Builder::new()
                .name(format!("victory-tex-{id}"))
                .spawn(async_tex_worker);
        }
        tracing::info!(workers = n, "async background texture pre-staging pool started (VICTORY_TEXTURE_ASYNC=1)");
        pool
    })
}

/// A save can discard a whole descriptor heap. Its queued work cannot drain
/// through another heap, so release it here and let waiting workers continue.
pub(crate) fn forget_texture_heap(heap_ptr: usize) {
    let Some(pool) = ASYNC_TEX_POOL.get() else { return };
    let retired = {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.work.retain(|&(heap, ..)| heap != heap_ptr);
        st.in_flight.retain(|&(heap, _, _)| heap != heap_ptr);
        let mut retired = Vec::new();
        for _ in 0..st.ready.len() {
            let r = st.ready.pop_front().unwrap();
            if r.heap_ptr == heap_ptr {
                st.ready_bytes = st.ready_bytes.saturating_sub(r.staging.allocation_bytes());
                st.in_flight_res.remove(&r.resource);
                retired.push(r);
            } else {
                st.ready.push_back(r);
            }
        }
        retired
    };
    pool.wake.notify_all();
    drop(retired);
}

fn async_tex_worker() {
    const MAX_READY_BYTES: u64 = 16 << 20;
    const MAX_READY_COUNT: usize = 48;
    struct FlightGuard<'a> {
        pool: &'a AsyncTexPool,
        slot: (usize, u32, u64),
        resource: usize,
        keep: bool,
    }
    impl Drop for FlightGuard<'_> {
        fn drop(&mut self) {
            let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            if !self.keep && self.resource != 0 {
                st.in_flight_res.remove(&self.resource);
            }
            if !self.keep {
                st.in_flight.remove(&self.slot);
            }
        }
    }
    let pool = async_tex_pool();
    loop {
        let (heap_ptr, index, write, frame, most) = {
            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !st.work.is_empty()
                    && st.ready_bytes < MAX_READY_BYTES
                    && st.ready.len() < MAX_READY_COUNT
                {
                    break st.work.pop_front().unwrap();
                }
                if !st.work.is_empty() {
                    // Ready queue is full; wait briefly for recording thread to drain.
                    let (guard, _) = pool
                        .wake
                        .wait_timeout(st, std::time::Duration::from_millis(4))
                        .unwrap_or_else(|e| e.into_inner());
                    st = guard;
                } else {
                    st = pool.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        let mut guard = FlightGuard {
            pool,
            slot: (heap_ptr, index, write),
            resource: 0,
            keep: false,
        };
        // Step A: briefly read slot metadata under SHADER_HEAPS.read().
        let snap = crate::descriptor::with_shader_heap(heap_ptr, |heap, host| {
            if !host.texture_slot_is_current(index, write) {
                return None;
            }
            let checked = host.texture_slot_checked(index);
            let handle = heap.handle(index);
            let view = handle.and_then(crate::descriptor::view);
            let prev_mapped = host.texture_slot_mapped(index);
            Some((checked, handle, view, prev_mapped))
        }).flatten();
        let Some((checked, handle, view, prev_mapped)) = snap else {
            continue;
        };
        // Step B: perform fingerprint recheck & mapped_bytes off all locks!
        if let Some((at, len, print, looks, uploaded)) = checked {
            ASYNC_TEX_STATS[3].fetch_add(1, Ordering::Relaxed);
            let current = crate::texture::fingerprint(at, len);
            if current == print {
                HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                    match next_recheck(frame, (at, len), looks) {
                        Some((due, next)) => host.texture_slot_recheck(
                            index, write, due, (at, len), print, next, uploaded,
                        ),
                        None => host.texture_slot_done(index, write, None),
                    }
                });
                continue;
            }
            if current != 0 {
                crate::painted::note((at, len));
            }
            let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
            if n < 200 || n.is_multiple_of(1000) {
                tracing::warn!(
                    slot = index,
                    address = format_args!("{at:#x}"),
                    bytes = len,
                    frames_after_upload = frame.saturating_sub(uploaded),
                    looks,
                    changed = n + 1,
                    "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                );
            }
        }
        let mut partly = None;
        let (placed_addr, placed_len, placed_mapped) = if let Some(View::Placed(false, resource, desc)) = &view {
            let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let len = crate::resource::placed_bytes(resource).unwrap_or(1);
            let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
            if mapped == 0 {
                HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                    host.texture_slot_gone(index, write);
                    host.texture_slot_later(index, write, frame, most);
                });
                continue;
            }
            if mapped < len {
                if mapped <= prev_mapped {
                    HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                    crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                        host.texture_slot_later(index, write, frame, most);
                    });
                    continue;
                }
                if !crate::texture::committed(address as *const u8, 1) {
                    HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                }
                partly = Some(mapped);
            }
            (address, len, mapped)
        } else {
            // Only placed textures are pre-staged asynchronously; non-placed
            // views are either non-textures or handled inline.
            crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                host.texture_slot_done(index, write, None);
            });
            continue;
        };
        let Some(handle) = handle else {
            continue;
        };
        let room = crate::resource::background_room();
        // Step C: create/mirror HostTexture + SRV under SHADER_HEAPS.read().
        let resolved = crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
            if !host.texture_slot_is_current(index, write) {
                return None;
            }
            if !room {
                let has_its_texture =
                    reupload_when_full() && host.texture_slot_made_from(index, handle);
                if !has_its_texture {
                    if full_card_pass() {
                        host.texture_slot_held(index, write, frame + most);
                    }
                    return None;
                }
                HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed);
            }
            let mirrored = host.mirror(index, handle, true);
            let placed = mirrored.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(mirrored.as_ref()) {
                Some(&View::Shader(r, _)) => r as This,
                _ => {
                    host.texture_slot_done(index, write, None);
                    return None;
                }
            };
            let Some(host_tex) = crate::resource::host_copy(resource) else {
                host.texture_slot_done(index, write, None);
                return None;
            };
            if !crate::texture::title_written(&host_tex.texture) {
                host.texture_slot_done(index, write, None);
                return None;
            }
            if crate::texture::is_staged(resource) {
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                let again = partly.map(|mapped| (frame + 1, mapped));
                host.texture_slot_done(index, write, again);
                return None;
            }
            Some((resource as usize, host_tex))
        })
        .flatten();
        let Some((resource, host_tex)) = resolved else {
            continue;
        };
        // Fast content deduplication: if another slot already uploaded this exact
        // `HostTexture` with the same `(fingerprint, mapped_bytes)` and it hasn't
        // been evicted/replaced, skip staging + GPU copy completely (0 bytes!).
        let pre_print = crate::texture::fingerprint(placed_addr, placed_len);
        if pre_print != 0
            && crate::texture::async_is_current(resource, &host_tex.texture, pre_print, placed_mapped)
        {
            ASYNC_TEX_STATS[4].fetch_add(1, Ordering::Relaxed);
            let again = partly.map(|mapped| (frame + 1, mapped));
            crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                if again.is_none() && heap_recheck() {
                    host.texture_slot_recheck(
                        index,
                        write,
                        first_recheck_at(frame, (placed_addr, placed_len)),
                        (placed_addr, placed_len),
                        pre_print,
                        0,
                        frame,
                    );
                } else {
                    host.texture_slot_done(index, write, again);
                }
            });
            continue;
        }
        // Prevent two workers from simultaneously pre-staging the same `resource`
        // via two different descriptor slots.
        let acquired = {
            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            let acquired = st.in_flight_res.insert(resource);
            if acquired {
                guard.resource = resource;
            }
            acquired
        };
        if !acquired {
            // Another slot is already staging this resource. Back off this
            // alias after releasing `pool.state`, preserving the lock order
            // used by the worker completion path.
            crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                host.texture_slot_later(index, write, crate::frame::current(), most);
            });
            continue;
        }
        // Step D: allocate/reuse staging buffer + read + hash + CPU detile with
        // ZERO heap locks held!
        let (staging, bytes, whole, mem_span) = match crate::texture::prestage_owned(resource as This, &host_tex.texture) {
            Ok(ready) => ready,
            Err(reason) => {
                crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
                    if matches!(reason, crate::texture::PrestageError::Retry) {
                        ASYNC_TEX_RETRIES.fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, crate::frame::current(), most);
                    } else if crate::descriptor::host::new_texture_streaming() && !crate::texture::host_wrote(resource) {
                        host.texture_slot_use_sync(index, write, frame);
                    } else {
                        let again = partly.map(|mapped| (frame + 1, mapped));
                        host.texture_slot_done(index, write, again);
                    }
                });
                continue;
            }
        };
        let post_print = if pre_print != 0 {
            pre_print
        } else {
            crate::texture::fingerprint(mem_span.0, mem_span.1)
        };
        let dedup = (if whole && partly.is_none() { post_print } else { 0 }, placed_mapped);
        let want_recheck = partly.is_none() && whole && heap_recheck();
        let (memory, print) = if want_recheck && post_print != 0 {
            (Some(mem_span), post_print)
        } else {
            (None, 0)
        };
        // Publish only while the heap is registered. Otherwise its removal
        // could clear the queue just before this worker adds an orphan.
        crate::descriptor::with_shader_heap(heap_ptr, |_, host| {
            if !host.texture_slot_is_current(index, write) {
                return;
            }
            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            st.ready_bytes = st.ready_bytes.saturating_add(staging.allocation_bytes());
            st.ready.push_back(ReadyTex {
                heap_ptr,
                index,
                write,
                resource,
                host_tex,
                staging,
                bytes,
                whole,
                partly,
                memory,
                print,
                dedup,
            });
            guard.keep = true;
            ASYNC_TEX_STATS[0].fetch_add(1, Ordering::Relaxed);
        });
    }
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static DROPPED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        return Some(gpu);
    }
    if let Some(gpu) = list.gpu_copy_cbv(&shadow, address, len, None) {
        return Some(gpu);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, crate::host::FillSource::RootCbv);
    Some(gpu)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut rtvs = Vec::new();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            rtvs.push(host.rtv(Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, record.depth_desc().as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table.
        // (Local, LiveVI 2026-11-26: a constant buffer view and a whole
        // buffer's view without a description have an address too; both
        // read 0 before, 449,608 times in run 180546.)
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        // `VICTORY_VIEW_ADDRESS_ALL=0`: buffer views with a description only, as before.
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let all = *ALL.get_or_init(|| std::env::var_os("VICTORY_VIEW_ADDRESS_ALL").is_none_or(|v| v != "0"));
        let address = view
            .as_ref()
            .and_then(|view| match all {
                true => crate::descriptor::host::view_address(view),
                false => crate::descriptor::host::buffer_range(view).map(|range| range.0),
            })
            .unwrap_or(0);
        if address == 0 {
            crate::health::inc(crate::health::Metric::ViewAddressZero);
            crate::health::issue("MISSING_VIEW_ADDR_ZERO", || {
                let what = match &view {
                    None => "no view",
                    Some(View::Constant(..)) => "constant",
                    Some(View::Shader(..)) => "shader view of a texture",
                    Some(View::Unordered(..)) => "unordered view of a texture",
                    Some(View::Placed(_, r, _)) if r[0] == 1 => "placed buffer",
                    Some(View::Placed(..)) => "placed texture",
                    Some(_) => "sampler",
                };
                format!("slot={slot} dword={dword} holds={what}")
            });
            once!(slot, dword, "a shader takes the address of a buffer view that is not there: it reads 0");
            if matches!(view, Some(View::Shader(..))) {
                static LOGGED_TEX_ADDR: std::sync::Once = std::sync::Once::new();
                LOGGED_TEX_ADDR.call_once(|| {
                    let hashes: Vec<String> = crate::pipeline::host_pipeline(self.pipeline as This)
                        .map(|p| p.stages.iter().map(|s| s.shader.hash.clone()).collect())
                        .unwrap_or_default();
                    tracing::info!(slot, dword, ?hashes, "first shader reading USER_VIEW_ADDRESS from a texture SRV slot");
                });
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(&self, list: &HostList, compute: bool, writes: bool) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
            list.note_texture_readback(t as This);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(&p.pso);
            list.keep(&p.root);
        }
        let quarantined = crate::pipeline::builder_quarantined(self.pipeline as This);
        let earlier_gpu_writes = list.cbv_gpu_write_count();
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores && !quarantined);
            #[cfg(feature = "diagnostics")]
            let noting = compute && crate::capture::histogram_shader(&stage.shader.hash) && crate::capture::white_frame();
            #[cfg(feature = "diagnostics")]
            crate::capture::set_making(noting);
            let made = self.tables(list, &t.used, t.written.as_deref(), &t.raw, &t.host.root_indexed_views, compute, earlier_gpu_writes);
            #[cfg(feature = "diagnostics")]
            {
                crate::capture::set_making(false);
                if noting {
                    EXPO_MADE.with(|m| *m.borrow_mut() = made.as_slice().to_vec());
                }
            }
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                crate::health::inc(crate::health::Metric::DrawDroppedPrepare);
                crate::health::issue("DYNAMIC_SLOTS_FULL", || "draw dropped: descriptor table found no free dynamic slots".to_owned());
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if compute && crate::ambient_floor::level().is_some()
                && stage.shader.hash == crate::ambient_floor::RESOLVE
            {
                self.ambient_floor_table = made.iter()
                    .find(|m| m.0 == crate::ambient_floor::LIGHT_SLOT)
                    .map(|m| m.1 / 32);
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip()) && !quarantined;
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let mut stack = [0u32; 64];
                let mut heap_vals;
                let values: &mut [u32] = if (dwords as usize) <= stack.len() {
                    &mut stack[..dwords as usize]
                } else {
                    heap_vals = vec![0u32; dwords as usize];
                    &mut heap_vals
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list, compute) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        list.mark_work();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList, compute: bool) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        if compute {
            list.picks_buffers();
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        host.recover_region_buffers(|index| heap.handle(index));
        // Per host heap: dense slot-indexed storage for each buffer view's
        // host copy/range and memo key (replaces HashMap<u32, ...> SipHash
        // overhead across 40k-80k slots/frame).
        struct HeapRanges {
            passes: u64,
            ranges: Vec<Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>>,
            keys: Vec<u64>,
            active: Vec<u32>,
            live: u32,
        }
        impl HeapRanges {
            fn new() -> Self {
                Self {
                    passes: 0,
                    ranges: Vec::new(),
                    keys: Vec::new(),
                    active: Vec::new(),
                    live: 0,
                }
            }
            fn clear(&mut self) {
                for &idx in &self.active {
                    if let Some(slot) = self.ranges.get_mut(idx as usize) {
                        *slot = None;
                        self.keys[idx as usize] = 0;
                    }
                }
                self.active.clear();
                self.live = 0;
            }
            #[inline]
            fn has(&self, index: u32) -> bool {
                self.ranges.get(index as usize).is_some_and(Option::is_some)
            }
            #[inline]
            fn key(&self, index: u32) -> u64 {
                self.keys.get(index as usize).copied().unwrap_or(0)
            }
            fn set(&mut self, index: u32, val: (std::sync::Arc<crate::shadow::Shadow>, u64, u64), key: Option<u64>) {
                let i = index as usize;
                if i >= self.ranges.len() {
                    let new_len = (i + 1).next_power_of_two().max(1024);
                    self.ranges.resize_with(new_len, || None);
                    self.keys.resize(new_len, 0);
                }
                if self.ranges[i].is_none() {
                    self.live += 1;
                    self.active.push(index);
                }
                self.ranges[i] = Some(val);
                self.keys[i] = key.unwrap_or(0);
            }
            fn remove(&mut self, index: u32) {
                let i = index as usize;
                if let Some(slot) = self.ranges.get_mut(i) {
                    if slot.take().is_some() {
                        self.live = self.live.saturating_sub(1);
                    }
                    self.keys[i] = 0;
                }
            }
        }
        static RANGES: std::sync::Mutex<Option<std::collections::HashMap<usize, HeapRanges>>> =
            std::sync::Mutex::new(None);
        let mut kept = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let hr = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_insert_with(HeapRanges::new);
        let changed = host.buffer_changes();
        // `VICTORY_HEAP_RESCAN`: passes between full looks (default 1024 to
        // avoid frequent 50k-slot full-heap rescan hitches).
        static RESCAN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let rescan = *RESCAN.get_or_init(|| {
            std::env::var("VICTORY_HEAP_RESCAN")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(1024)
                .max(1)
        });
        let slots = if hr.passes % rescan == 0 {
            hr.clear();
            host.buffer_slots()
        } else {
            changed
        };
        hr.passes += 1;
        // `VICTORY_HEAP_MEMO=0`: every written slot is made and looked up
        // again. Otherwise a slot written with the record it already shows,
        // and showed when its range was found, keeps that range (LiveVI
        // 2026-11-26 night: the pass looked up 51k such slots a frame, 86 ms
        // of lookups summed over 12 threads). The full look every `rescan`
        // passes still catches copies let go under an unchanged slot, as it
        // does for slots not written at all.
        static MEMO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let memo = *MEMO.get_or_init(|| std::env::var("VICTORY_HEAP_MEMO").map_or(true, |v| v.trim() != "0"));
        // LiveVI 2026-11-27: with the wide pass the memo is asked in its jobs
        // (one thread asked it for ~21,000 slots a frame before them).
        let wide_pass = heap_wide() && slots.len() >= 1024;
        let slots: Vec<u32> = if memo && !wide_pass {
            let before = slots.len();
            let todo: Vec<u32> = slots
                .into_iter()
                .filter(|&index| {
                    let Some(handle) = heap.handle(index) else {
                        return true;
                    };
                    !(hr.has(index)
                        && host.shown_key(index, handle).is_some_and(|key| key != 0 && hr.key(index) == key))
                })
                .collect();
            HEAP_PASS_PARTS[9].fetch_add((before - todo.len()) as u64, Ordering::Relaxed);
            todo
        } else {
            slots
        };
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        if !wide_pass {
            HEAP_PASS_PARTS[1].fetch_add(slots.len() as u64, Ordering::Relaxed);
        }
        // On the threads kept for such work (`VICTORY_HEAP_WIDE=1`): one
        // thread looked at 27,000 to 46,000 slots a frame here, 42 ms of a
        // recording thread (run n20). Each slot is made and looked up on
        // its own; the slots' locks keep the views apart.
        let slots = if wide_pass {
            // Per slot: None = forget its range, Some = its new range and key.
            let found = std::sync::Arc::new(std::sync::Mutex::new(Vec::with_capacity(slots.len())));
            let (heap_at, host_at) = (std::ptr::from_ref(heap) as usize, std::ptr::from_ref(host) as usize);
            // Read only by the jobs; nothing writes them until `wide_run`
            // has waited for all of them.
            let hr_at = std::ptr::from_ref::<HeapRanges>(&*hr) as usize;
            let slots_ptr = slots.as_ptr() as usize;
            let chunk_size = slots.len().div_ceil(96).max(64);
            let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(slots.len().div_ceil(chunk_size));
            let mut offset = 0usize;
            while offset < slots.len() {
                let len = (slots.len() - offset).min(chunk_size);
                let found = found.clone();
                jobs.push(Box::new(move || {
                    // SAFETY: `slots`, `heap`, `host`, and `hr` outlive `wide_run`
                    // which joins every job before returning, and are read-only here.
                    let (some, heap, host, hr) = unsafe {
                        (
                            std::slice::from_raw_parts((slots_ptr as *const u32).add(offset), len),
                            &*(heap_at as *const crate::descriptor::Heap),
                            &*(host_at as *const crate::descriptor::host::HostHeap),
                            &*(hr_at as *const HeapRanges),
                        )
                    };
                    let mut mine = Vec::with_capacity(some.len());
                    let (looked, mut kept) = (some.len() as u64, 0u64);
                    let slot_timing = crate::descriptor::host::slot_timing();
                    let chunk_t0 = (!slot_timing).then(std::time::Instant::now);
                    let mut writing_guard: Option<crate::host::SlotWrite> = None;
                    crate::descriptor::host::begin_region_retire_batch();
                    for &index in some {
                        let Some(handle) = heap.handle(index) else {
                            mine.push((index, None));
                            continue;
                        };
                        if memo
                            && hr.has(index)
                            && host.shown_key(index, handle).is_some_and(|key| key != 0 && hr.key(index) == key)
                        {
                            kept += 1;
                            continue;
                        }
                        if writing_guard.is_none() {
                            writing_guard = host.slot_write();
                        }
                        let t0 = slot_timing.then(std::time::Instant::now);
                        let view = host.mirror_held(index, handle, true);
                        if let Some(t0) = t0 {
                            let us = t0.elapsed().as_micros() as u64;
                            HEAP_PASS_PARTS[6].fetch_add(us, Ordering::Relaxed);
                            if us < 2 {
                                HEAP_PASS_PARTS[8].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let Some(view) = view else {
                            mine.push((index, None));
                            continue;
                        };
                        let t1 = slot_timing.then(std::time::Instant::now);
                        let copy = crate::descriptor::host::buffer_copy(&view);
                        if let Some(t1) = t1 {
                            HEAP_PASS_PARTS[7].fetch_add(t1.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                        let Some((shadow, address, len)) = copy else {
                            mine.push((index, None));
                            continue;
                        };
                        #[cfg(feature = "diagnostics")]
                        if host.shows(index, &shadow.buffer) == Some(false) {
                            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                        }
                        let key = host.shown_key(index, handle);
                        mine.push((index, Some(((shadow, address, address + len), key))));
                    }
                    crate::descriptor::host::end_region_retire_batch();
                    drop(writing_guard);
                    if let Some(chunk_t0) = chunk_t0 {
                        HEAP_PASS_PARTS[6].fetch_add(chunk_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                    HEAP_PASS_PARTS[9].fetch_add(kept, Ordering::Relaxed);
                    HEAP_PASS_PARTS[1].fetch_add(looked - kept, Ordering::Relaxed);
                    if !mine.is_empty() {
                        found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
                    }
                }));
                offset += len;
            }
            crate::shadow::wide_run(jobs);
            let found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
            for (index, made) in found {
                match made {
                    Some((range, key)) => hr.set(index, range, key),
                    None => hr.remove(index),
                }
            }
            if alive && let Some(why) = crate::descriptor::host::device_removed() {
                GONE.store(true, Ordering::Relaxed);
                tracing::error!(why, "the host device went while buffer views of the heap were made (VICTORY_HEAP_WIDE=1)");
                crate::host::log_removal_context();
            }
            Vec::new()
        } else {
            slots
        };
        for (n, &index) in slots.iter().enumerate() {
            hr.remove(index);
            let Some(handle) = heap.handle(index) else {
                continue;
            };
            let Some(view) = host.mirror(index, handle, true) else {
                continue;
            };
            // Every 64 views while the device lives (a cheap query).
            if alive
                && n % 64 == 63
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                alive = false;
                GONE.store(true, Ordering::Relaxed);
                let last: Vec<String> = slots[n - 63..=n]
                    .iter()
                    .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                    .map(|s| s.chars().take(200).collect())
                    .collect();
                tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                crate::host::log_removal_context();
            }
            // The copy the slot shows (`buffer_copy`), not the one the
            // view's range alone would find.
            let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view) else {
                continue;
            };
            #[cfg(feature = "diagnostics")]
            if host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
            let key = host.shown_key(index, handle);
            hr.set(index, (shadow, address, address + len), key);
        }
        HEAP_PASS_PARTS[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        let views = hr.live;
        // Compact `hr.active` if dead tombstones exceed 25% of live entries.
        if hr.active.len() > (hr.live as usize) + (hr.live as usize / 4) + 1024 {
            let ranges_ref = &hr.ranges;
            hr.active.retain(|&idx| ranges_ref.get(idx as usize).is_some_and(Option::is_some));
        }
        // Per host copy, the span its picked views cover (FastMap avoids SipHash).
        let mut spans: crate::host::FastMap<usize, (std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
            crate::host::FastMap::with_capacity_and_hasher(4096, Default::default());
        for &idx in &hr.active {
            let Some((shadow, from, to)) = hr.ranges.get(idx as usize).and_then(Option::as_ref) else {
                continue;
            };
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = spans.get_mut(&key) {
                if *from < span.1 {
                    span.1 = *from;
                }
                if *to > span.2 {
                    span.2 = *to;
                }
            } else {
                spans.insert(key, (shadow.clone(), *from, *to));
            }
        }
        drop(kept);
        let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
        static WHOLE: std::sync::Mutex<Option<crate::host::FastMap<usize, u64>>> = std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
        let whole = whole.get_or_insert_with(Default::default);
        static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let every = *EVERY.get_or_init(|| {
            std::env::var("VICTORY_UNWATCHED_FRAMES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
        });
        let refresh_began = std::time::Instant::now();
        let mut batch_items: Vec<(&std::sync::Arc<crate::shadow::Shadow>, usize, usize)> =
            Vec::with_capacity(spans.len());
        let mut unwatched_bytes = 0u64;
        for (shadow, from, to) in spans.values() {
            if shadow.unwatched() {
                let key = shadow.id() as usize;
                match whole.get(&key) {
                    Some(&last) if frame < last + every => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
                unwatched_bytes += to - from;
            }
            if *to > *from {
                batch_items.push((shadow, *from as usize, (*to - *from) as usize));
            }
        }
        list.defer_refresh_batch(&batch_items);
        let refresh_us = refresh_began.elapsed().as_micros() as u64;
        HEAP_PASS_PARTS[4].fetch_add(refresh_us, Ordering::Relaxed);
        if unwatched_bytes > 0 {
            HEAP_PASS_PARTS[5].fetch_add(unwatched_bytes, Ordering::Relaxed);
        }
        let textures_began = std::time::Instant::now();
        self.heap_textures(list, heap, host);
        HEAP_PASS_PARTS[0].fetch_add(textures_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::info!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views of the heap made ready for shaders that pick them by index"
            );
        }
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(0);
        // The milliseconds this frame's bake draws have taken so far.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let frame_tag = frame.saturating_add(1);
        if !bake && (early_ms == 0 || FRAME.load(Ordering::Relaxed) >= frame_tag) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        // Only a draw that can actually service a view heap claims the pass.
        let first = FRAME.fetch_max(frame_tag, Ordering::Relaxed) < frame_tag;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        if !(bake && left > 0 || first && early_ms > 0) {
            return;
        }
        let in_gameplay = drawn() > 50_000;
        let room_now = crate::resource::background_room();
        let budget = if bake && left > 0 {
            // During loading/pre-world, give decoration bakes full `bake_ms` so
            // character skins bake cleanly; during live gameplay cap tightly so
            // a mid-play bake never freezes a recording thread for 1.5 s.
            let cap = if in_gameplay {
                if room_now { 20 } else { 3 }
            } else {
                left
            };
            (left.min(cap), 2 << 30)
        } else if first && early_ms > 0 {
            let cap = if room_now { early_ms } else { early_ms.min(2) };
            (cap, 64 << 20)
        } else {
            return;
        };
        let bake = bake && left > 0;
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        self.heap_textures(list, heap, host);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` raises it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(192)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::background_room();
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            crate::health::inc(crate::health::Metric::TextureCardFullPasses);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        // Levels on demand: the slots of textures whose first level with
        // memory changed since the last pass are made again from it.
        host.texture_views_remade();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        static ASYNC_TEX_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_async = *ASYNC_TEX_ON
            .get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ASYNC").is_none_or(|v| v != "0"))
            && drawn() > 50_000
            && PASS_BUDGET.get().is_none();
        let new_streaming = crate::descriptor::host::new_texture_streaming();
        // The async lane holds at most 256 queued jobs, 64 ready jobs,
        // and six active workers. Leave headroom for duplicates and inline jobs.
        let max_candidates = if use_async && new_streaming { 768 } else { 4096 };
        let (mut due, census) = host.texture_slots_due(frame, max_candidates);
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog gets three times the byte budget, but time is strictly capped
        // so live gameplay never stalls a recording thread for 40-106 ms/frame.
        // During active gameplay (`drawn() > 50_000`), cap normal passes to
        // `VICTORY_TEXTURE_PLAY_MS` (default 12 ms) and full-VRAM passes (`!room`)
        // to `VICTORY_TEXTURE_FULL_MS` (default 2 ms) so a full card never spins.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        static CATCHUP_MAX_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let catchup_max = std::time::Duration::from_millis(*CATCHUP_MAX_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_CATCHUP_MAX_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(6)
        }));
        static PLAY_MAX_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let play_max = std::time::Duration::from_millis(*PLAY_MAX_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_PLAY_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(4)
        }));
        static PLAY_MAX_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let play_max_bytes = *PLAY_MAX_BYTES.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_PLAY_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(8)
                << 20
        });
        static FULL_MAX_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let full_max = std::time::Duration::from_millis(*FULL_MAX_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_FULL_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(2)
        }));
        let backlog = census[1];
        let (mut per_frame, mut span) = if catchup && backlog >= 512 {
            (per_frame * 3, (span * 3).min(catchup_max))
        } else {
            (per_frame, span)
        };
        if drawn() > 50_000 && PASS_BUDGET.get().is_none() {
            let cap = if !room {
                full_max
            } else if catchup && backlog >= 512 {
                catchup_max
            } else {
                play_max
            };
            span = span.min(cap);
            if play_max_bytes > 0 {
                per_frame = per_frame.min(play_max_bytes);
            }
        } else if !room && PASS_BUDGET.get().is_none() {
            span = span.min(full_max);
        }
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        let mut began = std::time::Instant::now();
        // Async background texture pre-staging pipeline (`VICTORY_TEXTURE_ASYNC=1`,
        // default ON during live gameplay): offloads mapped_bytes, recheck
        // fingerprinting, D3D12 texture/SRV creation, staging allocation,
        // hashing, and CPU detiling onto 3 background worker threads so the
        // recording thread only records `CopyTextureRegion` (~5 us/tex) and
        // `victory-submit` spends 0.0 ms detiling them — draining 5,000+ due
        // world/road textures in ~2-3 seconds instead of 60 seconds.
        if use_async {
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let pool = async_tex_pool();
            // 1. Drain already-detiled textures from background workers and
            // record GPU copies on `list` (capped at 32 tex / 12 MiB / 1.5 ms
            // to keep PCIe & VRAM pressure smooth without flooding RAM).
            static ASYNC_MAX_TEX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let max_tex = *ASYNC_MAX_TEX.get_or_init(|| {
                std::env::var("VICTORY_TEXTURE_ASYNC_COUNT")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(32)
            });
            static ASYNC_MAX_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let max_bytes = *ASYNC_MAX_MB.get_or_init(|| {
                std::env::var("VICTORY_TEXTURE_ASYNC_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(12)
                    << 20
            });
            let mut uploaded_now = 0usize;
            let mut bytes_now = 0u64;
            let mut freed_ready = false;
            let mut sync_objects: Vec<(u32, u64)> = Vec::new();
            let mut sync_placed = Vec::new();
            while uploaded_now < max_tex
                && bytes_now < max_bytes
                && began.elapsed() < std::time::Duration::from_micros(1500)
            {
                let item = {
                    let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                    let pos = st.ready.iter().position(|r| r.heap_ptr == heap_ptr);
                    pos.and_then(|i| {
                        let r = st.ready.remove(i)?;
                        st.ready_bytes = st.ready_bytes.saturating_sub(r.staging.allocation_bytes());
                        st.in_flight.remove(&(r.heap_ptr, r.index, r.write));
                        st.in_flight_res.remove(&r.resource);
                        Some(r)
                    })
                };
                let Some(r) = item else {
                    break;
                };
                freed_ready = true;
                if !host.texture_slot_is_current(r.index, r.write) {
                    continue;
                }
                let recorded = crate::texture::upload_prestaged(
                    list, r.resource as This, &r.host_tex.texture, r.staging, r.dedup,
                );
                #[cfg(feature = "diagnostics")]
                {
                    static SAMPLES: AtomicU64 = AtomicU64::new(0);
                    let present_frame = crate::queue::presented() + 1;
                    if crate::capture::trace_frame(present_frame, &SAMPLES) {
                        // SAFETY: the ready job owns a reference to the host texture.
                        let resource_mips = unsafe { r.host_tex.texture.GetDesc() }.MipLevels;
                        tracing::info!(frame = present_frame, title_frame = frame, heap = heap_ptr,
                            slot = r.index, write = r.write, resource = r.resource,
                            list = std::ptr::from_ref(list) as usize, bytes = r.bytes, resource_mips, recorded,
                            whole = r.whole, mapped = ?r.partly, "render trace: placed texture upload");
                    }
                }
                if !recorded {
                    if crate::texture::host_wrote(r.resource) {
                        host.texture_slot_done(r.index, r.write, None);
                    } else {
                        host.texture_slot_later(r.index, r.write, frame, most);
                    }
                    continue;
                }
                crate::list::ensure_state(list, r.resource as This, SHADER_RESOURCE);
                list.keep(&r.host_tex.texture);
                let again = match r.partly {
                    Some(mapped) => Some((frame + 1, mapped)),
                    None => incomplete_texture_retry_at(frame, r.whole),
                };
                if again.is_some() {
                    HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
                }
                SPENT.fetch_add(r.bytes, Ordering::Relaxed);
                HEAP_TEXTURE_BYTES.fetch_add(r.bytes, Ordering::Relaxed);
                HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
                ASYNC_TEX_STATS[1].fetch_add(1, Ordering::Relaxed);
                ASYNC_TEX_STATS[2].fetch_add(r.bytes, Ordering::Relaxed);
                match (r.memory, r.print) {
                    (Some((at, len)), print) if print != 0 && again.is_none() => {
                        host.texture_slot_recheck(
                            r.index,
                            r.write,
                            first_recheck_at(frame, (at, len)),
                            (at, len),
                            print,
                            0,
                            frame,
                        );
                    }
                    _ => host.texture_slot_done(r.index, r.write, again),
                }
                uploaded_now += 1;
                bytes_now += r.bytes;
            }
            // 2. Feed fresh due slots into the background worker queue (skipping
            // slots already in flight; handle rare View::Shader objects inline).
            let mut pushed = 0usize;
            {
                let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                let max_queue = if room { 256usize } else { 32usize };
                for (index, write) in due {
                    if new_streaming && host.texture_slot_needs_sync(index, write) {
                        if sync_placed.len() < 8 {
                            sync_placed.push((index, write));
                        }
                        continue;
                    }
                    if st.work.len() >= max_queue {
                        break;
                    }
                    if st.in_flight.contains(&(heap_ptr, index, write)) {
                        continue;
                    }
                    if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view) {
                        if crate::resource::buffer_bytes(object as This).is_none()
                            && crate::resource::title_fills(object as This)
                        {
                            if sync_objects.len() < 8 {
                                sync_objects.push((index, write));
                            }
                        } else {
                            host.texture_slot_done(index, write, None);
                        }
                        continue;
                    }
                    st.in_flight.insert((heap_ptr, index, write));
                    st.work.push_back((heap_ptr, index, write, frame, most));
                    pushed += 1;
                }
            }
            if pushed > 0 || freed_ready {
                pool.wake.notify_all();
            }
            // Log async streamer throughput every 5 seconds.
            static LAST_ASYNC_LOG: AtomicU64 = AtomicU64::new(0);
            let t_now = crate::host::now_ms();
            let prev_t = LAST_ASYNC_LOG.load(Ordering::Relaxed);
            if t_now >= prev_t + 5000
                && LAST_ASYNC_LOG
                    .compare_exchange(prev_t, t_now, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                let pre = ASYNC_TEX_STATS[0].swap(0, Ordering::Relaxed);
                let up = ASYNC_TEX_STATS[1].swap(0, Ordering::Relaxed);
                let mb = ASYNC_TEX_STATS[2].swap(0, Ordering::Relaxed) as f64 / 1_048_576.0;
                let rech = ASYNC_TEX_STATS[3].swap(0, Ordering::Relaxed);
                let dedup = ASYNC_TEX_STATS[4].swap(0, Ordering::Relaxed);
                let retries = ASYNC_TEX_RETRIES.swap(0, Ordering::Relaxed);
                let (q_ready, q_work, q_flight, q_mb) = {
                    let st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                    (
                        st.ready.len(),
                        st.work.len(),
                        st.in_flight.len(),
                        st.ready_bytes as f64 / 1_048_576.0,
                    )
                };
                if pre + up + rech + dedup + retries > 0 || q_flight > 0 {
                    tracing::info!(
                        "async texture streamer (5s): prestaged {pre}, uploaded {up} ({mb:.1} MB), deduped {dedup}, bg_rechecked {rech}, restage retries {retries}; \
                         queues: ready {q_ready} ({q_mb:.1} MB), work {q_work}, in_flight {q_flight}"
                    );
                }
            }
            // Handle the rare (<0.5%) non-placed texture objects inline within 1 ms.
            for (index, write) in sync_objects {
                if began.elapsed() > std::time::Duration::from_millis(2) {
                    break;
                }
                if !room {
                    let has_its_texture = reupload_when_full()
                        && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                    if !has_its_texture {
                        host.texture_slot_held(index, write, frame + most);
                        continue;
                    }
                }
                let view = heap.handle(index).and_then(|handle| host.mirror(index, handle, true));
                let Some(View::Shader(resource, _)) = view else {
                    host.texture_slot_done(index, write, None);
                    continue;
                };
                let resource = resource as This;
                if !crate::resource::host_resource(resource).is_some_and(crate::texture::title_written) {
                    host.texture_slot_done(index, write, None);
                    continue;
                }
                let tabled = crate::texture::is_staged(resource);
                if let Some(view) = &view {
                    readable(list, sampled.kind, view);
                }
                let (bytes, whole) = crate::texture::staged(resource).unwrap_or((0, true));
                let again = incomplete_texture_retry_at(frame, whole);
                if tabled {
                    HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_done(index, write, again);
                    continue;
                }
                let memory = if again.is_none() && heap_recheck() {
                    crate::texture::staged_memory(resource)
                } else {
                    None
                };
                crate::texture::unstage(resource);
                SPENT.fetch_add(bytes, Ordering::Relaxed);
                HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
                HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        host.texture_slot_recheck(index, write, first_recheck_at(frame, (at, len)), (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
            }
            if sync_placed.is_empty() {
                return;
            }
            due = sync_placed;
            began = std::time::Instant::now();
        }
        let span = if use_async { span.min(std::time::Duration::from_millis(2)) } else { span };
        for (index, write) in due {
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                break;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                // When hundreds of brand-new textures are waiting (walking outdoors
                // or driving fast), defer re-hashing already-uploaded textures so
                // new road/house/character textures upload immediately instead.
                if backlog >= 256 && room {
                    host.texture_slot_recheck(index, write, frame + 8, (at, len), print, looks, uploaded);
                    continue;
                }
                let current = crate::texture::fingerprint(at, len);
                if current == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match next_recheck(frame, (at, len), looks) {
                        Some((due, next)) => {
                            host.texture_slot_recheck(index, write, due, (at, len), print, next, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if current != 0 {
                    crate::painted::note((at, len));
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    tracing::warn!(
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(&resource).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index, write);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            let view = heap.handle(index).and_then(|handle| host.mirror(index, handle, true));
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let title_fills = crate::resource::host_resource(resource).is_some_and(crate::texture::title_written);
            if !title_fills {
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            if let Some(view) = &view {
                readable(list, sampled.kind, view);
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => incomplete_texture_retry_at(frame, whole),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::background_room();
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, first_recheck_at(frame, (at, len)), (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Whether the shaders of the pipeline bound now can store to buffers
    /// (or the pipeline is not known): a draw with them may write the
    /// arguments of draws after it, which ends a list's gathering
    /// (`crate::indirect::gather`). The same test keeps such a draw out of
    /// a window ([`windows`]).
    fn may_store(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores))
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        list.gather_close();
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // A program that walks ray-tracing structures nothing has built.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)".to_owned());
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        let histogram = crate::capture::white_frame() && p.stages.iter().any(|s| crate::capture::histogram_shader(&s.shader.hash));
        #[cfg(feature = "diagnostics")]
        if histogram {
            self.expo_dump(list, p, "bound");
            if p.stages.iter().any(|s| s.shader.hash.starts_with("e622b718")) {
                self.expo_dump(list, p, "before");
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if histogram {
            self.expo_dump(list, p, "after");
        }
        if let Some(level) = crate::ambient_floor::level()
            && !crate::pipeline::builder_runs()
            && p.stages.first().is_some_and(|stage| stage.shader.hash == crate::ambient_floor::RESOLVE)
            && self.ambient_floor(list, level)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// Resolve the verified shader's output through the same table that it
    /// used, including a fresh dynamic table if binding made one.
    fn ambient_floor(&self, list: &HostList, level: f32) -> bool {
        use crate::ambient_floor::{LIGHT_OFFSET, LIGHT_SLOT};
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};

        let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(LIGHT_SLOT)) else {
            return false;
        };
        let handle = *table + u64::from(LIGHT_OFFSET) * 4;
        let Some(heap) = self.heap_of(handle).filter(|heap| !heap.samplers()) else {
            return false;
        };
        let Some(host_heap) = heap.host() else {
            return false;
        };
        let Some(view) = crate::descriptor::view(handle) else {
            return false;
        };
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        let View::Unordered(resource, 0, Some(words)) = view else {
            return false;
        };
        if resource == 0
            || crate::resource::pc_format(words[0]) != DXGI_FORMAT_R32_UINT.0 as u32
            || words[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32
            || words[2] != 0
            || words[3] != 0
        {
            return false;
        }
        let Some(image) = crate::resource::host_resource(resource as This) else {
            return false;
        };
        let Some(slot) = self.ambient_floor_table
            .map(|first| first + LIGHT_OFFSET / 8)
            .or_else(|| heap.index(handle))
        else {
            return false;
        };
        if host_heap.shown_resource(slot) != Some(image.as_raw() as usize) {
            return false;
        }
        // SAFETY: the live D3D12 resource is the one in the bound UAV slot.
        let desc = unsafe { image.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || !matches!(desc.Format, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS)
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
        {
            return false;
        }
        crate::ambient_floor::after_resolve(
            list, image, host_heap.gpu_handle(slot), [desc.Width as u32, desc.Height], level,
        )
    }

    /// LiveVI (2026-11-26 20:30), diagnostics, in a white frame, for the
    /// histogram passes (clear d511, build 214cae, average e622): their
    /// buffer views of at most 4 KiB. `bound`: logs per view the title
    /// view, the host copy brought up to date for it, the host slot the
    /// shader reads (a fresh table's or the title's) and what that slot
    /// was made on ("exposure slot"); the ranges are watched for the
    /// copy-back ([`crate::capture::watch`]). `before` / `after`: a GPU
    /// copy of each view's bytes in the host copy, recorded before or after
    /// the dispatch ([`crate::capture::gpu_dump`]).
    #[cfg(feature = "diagnostics")]
    fn expo_dump(&self, list: &HostList, p: &HostPipeline, when: &str) {
        let made = EXPO_MADE.with(|m| m.borrow().clone());
        for stage in &p.stages {
            if !crate::capture::histogram_shader(&stage.shader.hash) {
                continue;
            }
            let t = stage.translated();
            for (k, u) in t.used.iter().enumerate() {
                if u.root != RootType::Table || !matches!(u.kind, ResourceType::Uav | ResourceType::Srv) {
                    continue;
                }
                let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let Some(title_view) = crate::descriptor::view(handle) else {
                    continue;
                };
                let raw = t.raw.get(k).copied().unwrap_or(false);
                let view = if raw { crate::descriptor::host::as_raw(&title_view).unwrap_or(title_view.clone()) } else { title_view.clone() };
                let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view) else {
                    continue;
                };
                if len > 4096 {
                    continue;
                }
                let label = format!("{} {when} {:?} s{}+{} title {address:#x}+{len:#x} copy {}", stage.shader.hash, u.kind, u.slot, u.table_offset_dwords, shadow.id());
                if when != "bound" {
                    crate::capture::gpu_dump(list, label, &shadow, address, len);
                    continue;
                }
                if u.kind == ResourceType::Uav {
                    crate::capture::watch(address, len);
                }
                // SAFETY: a live buffer.
                let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                let (start, span) = shadow.span();
                let heap = self.heap_of(table);
                let title_index = heap.and_then(|h| h.index(handle));
                let fresh = made.iter().find(|m| m.0 == u.slot).map(|m| m.1);
                let host_index = match fresh {
                    Some(offset) => Some(offset / 32 + u.table_offset_dwords / 8),
                    None => title_index,
                };
                let host_heap = heap.and_then(|h| h.host());
                let shown = host_index.and_then(|i| host_heap.and_then(|h| h.shown_resource(i)));
                let copy_buffer = Interface::as_raw(&shadow.buffer) as usize;
                let wrote = t.written.as_ref().and_then(|w| w.get(k).copied());
                let shows = shown.map_or("nothing".into(), |r| {
                    format!("{r:#x}{}", if r == copy_buffer { " (the copy)" } else { " (ANOTHER buffer)" })
                });
                let made_on = host_index.and_then(crate::capture::made_of).unwrap_or_else(|| "not noted".into());
                let title_slot: String = host_index
                    .and_then(|i| host_heap.and_then(|h| h.describe_slot(i)))
                    .unwrap_or_default()
                    .chars()
                    .take(160)
                    .collect();
                let title_text: String = format!("{title_view:?}").chars().take(140).collect();
                let host_text: String = if raw { format!("{view:?}").chars().take(140).collect() } else { "same".into() };
                tracing::info!(
                    what = %label,
                    raw,
                    stores = t.stores,
                    wrote = ?wrote,
                    title_view = %title_text,
                    host_view = %host_text,
                    copy_buffer = format_args!("{copy_buffer:#x}"),
                    copy_span = format_args!("{start:#x}+{span:#x}"),
                    copy_offset = format_args!("{:#x}", shadow.gpu(address).wrapping_sub(base)),
                    carded = shadow.carded(),
                    title_table = format_args!("{table:#x}"),
                    title_index = ?title_index,
                    fresh_offset = ?fresh,
                    host_index = ?host_index,
                    host_slot_shows = %shows,
                    made = %made_on,
                    slot_described = %title_slot,
                    "exposure slot"
                );
            }
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool, wrote: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        let view = host.mirror(index, handle, true);
        #[cfg(feature = "diagnostics")]
        if u.kind == ResourceType::Srv {
            static SAMPLES: AtomicU64 = AtomicU64::new(0);
            let frame = crate::queue::presented() + 1;
            if crate::capture::trace_frame(frame, &SAMPLES) {
                let shown_generation = host.shown_key(index, handle);
                let (texture, delta) = match view.as_ref() {
                    Some(View::Placed(false, words, desc)) if words[0] != 1 => {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        (Some(address), Some(host.texture_slot_state(index, crate::frame::current())))
                    }
                    _ => (None, None),
                };
                tracing::info!(frame, list = std::ptr::from_ref(list) as usize, heap = std::ptr::from_ref(heap) as usize,
                    slot = index, root = u.slot, handle, ?shown_generation, ?texture, queue = ?delta,
                    "render trace: shader resource table binding");
            }
        }
        if let Some(view) = view {
            #[cfg(feature = "diagnostics")]
            crate::capture::made_note(index, || format!("title slot s{}+{} (mirrored; none: made before)", u.slot, u.table_offset_dwords));
            readable_as(list, u.kind, &view, wrote);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        written: Option<&[bool]>,
        raw: &[bool],
        indexed: &[RootIndexedView],
        compute: bool,
        earlier_gpu_writes: usize,
    ) -> MadeTables {
        // O(1) index of `u` inside `used` (was O(N) linear scan per check).
        let used_index = |u: &UsedResource| -> Option<usize> {
            let base = used.as_ptr() as usize;
            let ptr = std::ptr::from_ref(u) as usize;
            let diff = ptr.checked_sub(base)?;
            let idx = diff / std::mem::size_of::<UsedResource>();
            (idx < used.len()).then_some(idx)
        };
        // Whether the shader may store through entry `u` of `used`.
        let wrote = |u: &UsedResource| {
            written.is_none_or(|w| {
                used_index(u).is_none_or(|k| w.get(k).copied().unwrap_or(true))
            })
        };
        // Whether the translation reaches entry `u` only as raw bytes
        // (`crate::written::raw_read`): its typed buffer view is made raw.
        let is_raw = |u: &UsedResource| {
            !raw.is_empty() && used_index(u).is_some_and(|k| raw.get(k).copied().unwrap_or(false))
        };
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        // Stack-allocated set of table slots to snapshot into dynamic slots
        // (bitmask covers slots 0..64, fallback Vec only for rare slot >= 64).
        struct FreshSlots {
            mask: u64,
            buf: [u8; 64],
            len: usize,
            hi: Vec<u8>,
        }
        impl FreshSlots {
            #[inline]
            fn has(&self, slot: u8) -> bool {
                if slot < 64 {
                    (self.mask & (1u64 << slot)) != 0
                } else {
                    self.hi.contains(&slot)
                }
            }
            #[inline]
            fn add(&mut self, slot: u8) {
                if slot < 64 {
                    let bit = 1u64 << slot;
                    if self.mask & bit == 0 {
                        self.mask |= bit;
                        self.buf[self.len] = slot;
                        self.len += 1;
                    }
                } else if !self.hi.contains(&slot) {
                    self.hi.push(slot);
                }
            }
        }
        let mut fresh = FreshSlots {
            mask: 0,
            buf: [0u8; 64],
            len: 0,
            hi: Vec::new(),
        };
        for u in used.iter().filter(tables) {
            if u.kind == ResourceType::Cbv {
                fresh.add(u.slot);
            }
        }
        // `VICTORY_FRESH_ALL_TABLES` (default on, LiveVI 2026-11-26): snapshot
        // every non-sampler descriptor table (whose span fits) into per-list
        // dynamic slots, not only tables with a CBV. Non-CBV tables (including
        // the meshlet culling chain fc5e/0452/9146) otherwise pointed directly
        // at the title's live ring-buffer heap slots, which another frame or
        // thread could overwrite with a texture descriptor (T#) while the list
        // was recording or executing, causing a T#-as-V# GPU page fault.
        static FRESH_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fresh_all = *FRESH_ALL.get_or_init(|| {
            std::env::var_os("VICTORY_FRESH_ALL_TABLES").is_none_or(|v| v != "0")
        });
        // Precompute per-slot max entry index & raw-access bitmask in ONE O(N) pass
        // instead of O(N^2) nested scans over `used` and `indexed` on every draw.
        let mut slot_max = [0u32; 64];
        let mut slot_raw_mask = 0u64;
        for u in used.iter().filter(tables) {
            if u.slot < 64 {
                let s = usize::from(u.slot);
                slot_max[s] = slot_max[s].max(u.table_offset_dwords / 8);
                if is_raw(u) {
                    slot_raw_mask |= 1u64 << u.slot;
                }
            }
        }
        for ix in indexed {
            if ix.table_slot < 64 {
                let constant = self.user_value(
                    compute,
                    ix.constant_slot,
                    RootType::Constants,
                    ix.constant_dword,
                );
                let idx = ix.byte_offset.wrapping_add(constant << ix.shift) / 32;
                let s = usize::from(ix.table_slot);
                slot_max[s] = slot_max[s].max(idx);
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        let mut checked_slots = 0u64;
        for u in used.iter().filter(tables) {
            if fresh.has(u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.add(u.slot);
                continue;
            }
            if u.slot < 64 {
                let bit = 1u64 << u.slot;
                if checked_slots & bit != 0 {
                    continue;
                }
                checked_slots |= bit;
            }
            // A table with an entry made raw for this shader is made afresh
            // too: the title's own slot holds the typed view other shaders read.
            let raw_slot = if u.slot < 64 {
                (slot_raw_mask & (1u64 << u.slot)) != 0
            } else {
                used.iter().filter(tables).any(|e| e.slot == u.slot && is_raw(e))
            };
            if (fresh_all || raw_slot) && !heap.samplers() && (table - heap.start).is_multiple_of(32) {
                let n = if u.slot < 64 {
                    slot_max[usize::from(u.slot)] + 1
                } else {
                    used.iter()
                        .filter(tables)
                        .filter(|e| e.slot == u.slot)
                        .map(|e| e.table_offset_dwords / 8)
                        .chain(
                            indexed
                                .iter()
                                .filter(|ix| ix.table_slot == u.slot)
                                .map(|ix| {
                                    let constant = self.user_value(
                                        compute,
                                        ix.constant_slot,
                                        RootType::Constants,
                                        ix.constant_dword,
                                    );
                                    ix.byte_offset.wrapping_add(constant << ix.shift) / 32
                                }),
                        )
                        .max()
                        .unwrap_or(0)
                        + 1
                };
                let max_fresh = 1024.min(crate::descriptor::host::dynamic_slots());
                if n <= max_fresh
                    && table
                        .checked_add(u64::from(n - 1) * 32)
                        .and_then(|h| heap.index(h))
                        .is_some()
                {
                    fresh.add(u.slot);
                }
            }
        }
        fresh.buf[..fresh.len].sort_unstable();
        if !fresh.hi.is_empty() {
            fresh.hi.sort_unstable();
        }
        for u in used.iter().filter(tables) {
            if !fresh.has(u.slot) {
                self.table_entry(list, u, compute, wrote(u));
            }
        }
        let mut made = MadeTables::new();
        for &slot in fresh.buf[..fresh.len].iter().chain(fresh.hi.iter()) {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            // Stack-allocated entry index list (zero heap alloc for <= 64 entries).
            let mut entries_stack = [0usize; 64];
            let mut entries_len = 0usize;
            let mut entries_overflow: Vec<usize> = Vec::new();
            for (idx, u) in used.iter().enumerate() {
                if u.root == RootType::Table && u.slot == slot {
                    if entries_overflow.is_empty() && entries_len < entries_stack.len() {
                        entries_stack[entries_len] = idx;
                        entries_len += 1;
                    } else {
                        if entries_overflow.is_empty() {
                            entries_overflow.extend_from_slice(&entries_stack[..entries_len]);
                        }
                        entries_overflow.push(idx);
                    }
                }
            }
            let entry_indices: &[usize] = if entries_overflow.is_empty() {
                &entries_stack[..entries_len]
            } else {
                &entries_overflow
            };
            // Stack-allocated root-indexed descriptor offsets (zero heap alloc for <= 32).
            let mut sel_stack = [0u32; 32];
            let mut sel_len = 0usize;
            let mut sel_overflow: Vec<u32> = Vec::new();
            for index in indexed.iter().filter(|index| index.table_slot == slot) {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                if sel_overflow.is_empty() && sel_len < sel_stack.len() {
                    sel_stack[sel_len] = k;
                    sel_len += 1;
                } else {
                    if sel_overflow.is_empty() {
                        sel_overflow.extend_from_slice(&sel_stack[..sel_len]);
                    }
                    sel_overflow.push(k);
                }
            }
            let selected: &[u32] = if sel_overflow.is_empty() {
                let s = &mut sel_stack[..sel_len];
                s.sort_unstable();
                let mut uniq = 0usize;
                for i in 0..s.len() {
                    if uniq == 0 || s[i] != s[uniq - 1] {
                        s[uniq] = s[i];
                        uniq += 1;
                    }
                }
                &sel_stack[..uniq]
            } else {
                sel_overflow.sort_unstable();
                sel_overflow.dedup();
                &sel_overflow
            };
            let n = entry_indices
                .iter()
                .map(|&idx| used[idx].table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::dynamic_slots()
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words), hashed with
            // an inline multiply-shift mixer (replaces SipHash on every draw).
            let key = {
                const K: u64 = 0x517c_c1b7_2722_0a95;
                let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ u64::from(n);
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let [a, b, c] = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    let lo = u64::from(a) | (u64::from(b) << 32);
                    h = (h.rotate_left(5) ^ lo).wrapping_mul(K);
                    h = (h.rotate_left(5) ^ u64::from(c)).wrapping_mul(K);
                }
                // The same table seen raw by one shader and typed by another
                // is made twice.
                for &idx in entry_indices {
                    let u = &used[idx];
                    if is_raw(u) {
                        h = (h.rotate_left(5) ^ u64::from(u.table_offset_dwords) ^ 0x1000_0000_0000_0000).wrapping_mul(K);
                    }
                }
                (table, n, h)
            };
            if let Some(&first) = self.fresh_tables.get(&key) {
                #[cfg(feature = "diagnostics")]
                if crate::capture::making() {
                    tracing::info!(slot, first, n, table = format_args!("{table:#x}"), "exposure slot: fresh table reused from earlier in the list");
                }
                for &idx in entry_indices {
                    let u = &used[idx];
                    if u.kind == ResourceType::Cbv {
                        continue;
                    }
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        // Read-only buffer views in a reused fresh table were already
                        // refreshed on this list when `key` was first built, and buffers
                        // have no texture state transitions. Skip redundant `defer_refresh`
                        // mutex locks on every repeated draw!
                        let can_write = u.kind == ResourceType::Uav && wrote(u);
                        if !can_write && view.is_buffer() {
                            continue;
                        }
                        let view = if is_raw(u) { crate::descriptor::host::as_raw(&view).unwrap_or(view) } else { view };
                        readable_as(list, u.kind, &view, wrote(u));
                    }
                }
                for &k in selected {
                    if entry_indices.iter().any(|&idx| used[idx].table_offset_dwords / 8 == k) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, first);
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            let mut copy_batch = crate::descriptor::host::CopyBatch::new();
            for k in 0..n {
                let index = first + k;
                let used_entry = entry_indices
                    .iter()
                    .map(|&idx| &used[idx])
                    .find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        // Direct GPU-side table CBV binding (`VICTORY_TABLE_CBV_SHADOW=1`,
                        // default ON; `=0` reverts to CPU `defer_fill` scratch): when a
                        // 256-byte-aligned table CBV points into an ALREADY-EXISTING host
                        // shadow buffer, bind `shadow.gpu(address)` directly + `defer_refresh`
                        // instead of `list.defer_fill` (which stalled `victory-submit` for
                        // 38.5-53.2 ms/frame in `relay_wait` waiting on GPU-written CBVs!).
                        static TABLE_CBV_SHADOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        if address == 0 || !(1..=65536).contains(&size) {
                            host.constant_at(index, 0, 0);
                            continue;
                        }
                        let aligned = u64::from(size).next_multiple_of(256);
                        let title_aligned = address.is_multiple_of(256);
                        let hint = || crate::host::gpu_copy_cbv_on()
                            && crate::host::stalling_cbv_fill(address, u64::from(size));
                        let learned_unaligned = !title_aligned && hint();
                        if *TABLE_CBV_SHADOW.get_or_init(|| {
                            std::env::var_os("VICTORY_TABLE_CBV_SHADOW").is_none_or(|v| v != "0")
                        }) && (title_aligned || learned_unaligned)
                            && let Some(shadow) = crate::shadow::find_existing(address, aligned)
                        {
                            let gpu = shadow.gpu(address);
                            if (gpu & 255) == 0 {
                                list.defer_refresh(&shadow, address as usize, aligned as usize);
                                list.keep(&shadow.buffer);
                                host.constant_at(index, gpu, size);
                                continue;
                            }
                        }
                        let learned = learned_unaligned || title_aligned && hint();
                        if learned {
                            if let Some(shadow) = crate::shadow::find_existing(address, u64::from(size)) {
                                if let Some(gpu) = list.gpu_copy_cbv(&shadow, address, u64::from(size), Some(earlier_gpu_writes)) {
                                    host.constant_at(index, gpu, size);
                                    continue;
                                }
                            } else {
                                crate::host::note_cbv_reject(crate::host::CbvReject::NoShadow);
                            }
                        }
                        #[cfg(feature = "diagnostics")]
                        {
                            static SAMPLES: AtomicU64 = AtomicU64::new(0);
                            let frame = crate::queue::presented() + 1;
                            if crate::capture::trace_frame(frame, &SAMPLES) {
                                tracing::info!(frame, list = std::ptr::from_ref(list) as usize, slot, entry = k,
                                    address, size, aligned = title_aligned,
                                    bounce_enabled = crate::host::gpu_copy_cbv_on(), learned,
                                    "render trace: dynamic table CBV uses CPU fill");
                            }
                        }
                        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
                            host.constant_at(index, 0, 0);
                            continue;
                        };
                        list.defer_fill(to, address as *const u8, size as usize, crate::host::FillSource::TableCbv);
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        let view = match used_entry {
                            Some(u) if is_raw(u) => crate::descriptor::host::as_raw(&view).unwrap_or(view),
                            _ => view,
                        };
                        host.make_at_batched(index, &view, &mut copy_batch);
                        #[cfg(feature = "diagnostics")]
                        crate::capture::made_note(index, || format!(
                            "fresh table s{slot} entry {k} (title table {table:#x}) raw {}",
                            used_entry.is_some_and(|u| is_raw(u))
                        ));
                        let kind = used_entry.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable_as(list, kind, &view, used_entry.is_none_or(|u| wrote(u)));
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                let title_handle = table + u64::from(k) * 32;
                                if host.shown_key(title + k, title_handle).is_none() {
                                    host.mirror(title + k, title_handle, true);
                                }
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used_entry.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            copy_batch.flush();
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let view = crate::descriptor::view(handle);
                        if crate::capture::exposure_shader(&stage.shader.hash)
                            && let Some(v) = view.as_ref()
                            && let Some((address, size)) = match v {
                                &View::Constant(address, size) => Some((address, u64::from(size))),
                                v => crate::descriptor::host::buffer_range(v),
                            }
                        {
                            let desc: String = format!("{v:?}").chars().take(120).collect();
                            crate::capture::note_buffer(
                                format!("{} {:?} s{}+{} {desc}", stage.shader.hash, u.kind, u.slot, u.table_offset_dwords),
                                address,
                                size,
                            );
                        }
                        describe(view.as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading();
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if let Some(hash) = crate::pipeline::skipped_indirect_compute(self.pipeline as This, kind, max) {
            crate::pipeline::note_why(format!("skipped single indirect compute dispatch {hash}"));
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        // A program that walks ray-tracing structures nothing has built:
        // dropped before the argument clamp, like a skipped one.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)".to_owned());
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let stores = kind == DISPATCH || p.stages.iter().any(|stage| stage.translated().stores);
        // Clamped with the records read between the same two barriers.
        let epoch = if max == 1 && count.is_none() && epochs() > u8::from(stores) {
            let got = crate::indirect::epoch_slot(list, (&args.buffer, args.id()), offset, (kind, stride));
            if let Some((scratch, at, recorded)) = &got {
                // The record's bytes are up to date when the list is
                // submitted, as for a record clamped alone.
                args.refresh(list, arguments, len);
                // Diagnostics: the record clamped again here and compared.
                let checked = crate::indirect::window_check()
                    && crate::indirect::check_hit(list, (&args.buffer, offset), (kind, stride), scratch, *at);
                if *recorded || checked {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                self.window = None;
                #[cfg(feature = "diagnostics")]
                WINDOW_WHY[12].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            got.map(|(scratch, at, _)| (scratch, at))
        } else {
            None
        };
        let windowed = epoch.is_none()
            && windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        let first_on_list = list.first_use(WINDOW_USE);
        if !windowed || first_on_list {
            self.window = None;
        }
        // LiveVI (2026-11-26 21:00): shaders that store, in a window too,
        // are something a later barrier of the title's waits for
        // (`VICTORY_GROUPS`); before, a windowed one left the list "clean"
        // and the barrier after it was left out. `VICTORY_GROUPS_SAFE=0`:
        // as before.
        if stores && windowed && std::env::var_os("VICTORY_GROUPS_SAFE").is_none_or(|v| v != "0") {
            list.epoch_stores();
        }
        if !windowed && (stores || epoch.is_none()) {
            // A dispatch, or shaders that store to buffers: arguments may
            // be written from here on.
            list.gather_close();
        }
        // Diagnostics: why this command gets a pass of ours, if it does.
        #[cfg(feature = "diagnostics")]
        let why_not = if !windows() {
            usize::MAX
        } else if kind == DISPATCH {
            1
        } else if max != 1 {
            2
        } else if count.is_some() {
            3
        } else if !windowed {
            4
        } else if first_on_list {
            5
        } else {
            match &self.window {
                None => 6,
                Some(w) if !(w.copy == args.id() && w.kind == kind && w.stride == stride) => 6,
                Some(w) if offset >= w.base && (offset - w.base) % u64::from(w.step) == 0 => 8,
                Some(_) => 7,
            }
        };
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step));
        // A record that misses its window: a slot the list's prelude fills,
        // if the list still gathers ([`gathers`]).
        let gathered = if hit.is_none() && windowed && gathers() {
            let slot = crate::indirect::gather(list, (&args.buffer, args.id()), offset, (kind, stride));
            #[cfg(feature = "diagnostics")]
            WINDOW_WHY[if slot.is_some() { 12 } else { 13 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            slot
        } else {
            None
        };
        let (bounded, at) = if let Some(place) = epoch { place } else { match (hit, gathered) {
            (Some((scratch, at, step)), _) => {
                // Diagnostics of windows: the record clamped again and
                // compared (`crate::indirect::window_check`).
                if crate::indirect::window_check()
                    && crate::indirect::check_hit(
                        list,
                        (&args.buffer, offset),
                        (kind, step),
                        &scratch,
                        at,
                    )
                {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                #[cfg(feature = "diagnostics")]
                WINDOW_WHY[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if !self.window_read {
                    self.window_read = true;
                    if let Some(w) = self.window.as_ref().filter(|w| w.records > 1) {
                        self.walk_step = Some((w.copy, w.kind, w.stride, w.step));
                    }
                }
                (scratch, at)
            }
            (None, Some((scratch, at))) => {
                // The record's bytes are up to date when the list is
                // submitted, as for a record clamped in the list.
                args.refresh(list, arguments, len);
                // Diagnostics of windows, for gathered records too: the
                // record clamped again here and compared.
                if crate::indirect::window_check() && crate::indirect::check_hit(list, (&args.buffer, offset), (kind, stride), &scratch, at) {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                (scratch, at)
            }
            (None, None) => {
                // A window opened at the remembered step that no draw read
                // from: the title does not walk here by that step.
                if self.window_jumped && !self.window_read {
                    self.walk_step = None;
                    #[cfg(feature = "diagnostics")]
                    WINDOW_WHY[11].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.window_jumped = false;
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                // A record that would be clamped alone, on a buffer whose
                // step is remembered: the window the next record would
                // open, opened here ([`jump_windows`]).
                let (step, records) = match (windowed && records == 1 && jump_windows())
                    .then(|| jump_window(self.walk_step, (args.id(), kind, stride), args.left(arguments)))
                    .flatten()
                {
                    Some(jumped) => {
                        self.window_jumped = true;
                        #[cfg(feature = "diagnostics")]
                        WINDOW_WHY[10].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        jumped
                    }
                    None => (step, records),
                };
                self.window_read = false;
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                if why_not < WINDOW_WHY.len() {
                    WINDOW_WHY[why_not].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    WINDOW_WHY[9].fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
                    // One in 256 of the draws that miss their window, said:
                    // where the record lies against the window and against
                    // the record drawn before it.
                    if (6..=8).contains(&why_not) {
                        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 0 {
                            let (last_copy, last_offset) = self.last_indirect;
                            tracing::info!(
                                "a window miss (one in 256): cause {why_not}, kind {kind}, stride {stride}, buffer {} offset {offset:#x} ({} left); the command before it on the list: buffer {last_copy} offset \
                                 {last_offset:#x} (this one is {} bytes on); the window it missed: {}; clamped now: {records} records at step {step}",
                                args.id(),
                                args.left(arguments),
                                offset as i64 - last_offset as i64,
                                match &self.window {
                                    Some(w) => format!("buffer {} kind {} stride {} base {:#x} step {} records {} (this record is {} bytes from its base)", w.copy, w.kind, w.stride, w.base, w.step, w.records, offset as i64 - w.base as i64),
                                    None => "none".to_string(),
                                }
                            );
                        }
                    }
                }
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        } };
        #[cfg(feature = "diagnostics")]
        {
            self.last_indirect = (args.id(), offset);
        }
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// [`readable`] for a view the shader stores through (`wrote`) or, as
/// [`crate::pipeline::Translated::written`] tells, only reads.
fn readable_as(list: &HostList, kind: ResourceType, view: &View, wrote: bool) {
    let before = STORES.get();
    STORES.set(before && wrote);
    readable(list, kind, view);
    STORES.set(before);
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav && !matches!(view, View::Constant(..)) {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_resource(*resource as This)
                && crate::texture::title_written(t)
            {
                crate::texture::upload(list, *resource as This, t);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(*resource as This) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
                list.note_texture_readback(*resource as This);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_incomplete_texture_uses_the_120_frame_retry_delay() {
        assert_eq!(incomplete_texture_retry_at(77, false), Some((197, 0)));
        assert_eq!(incomplete_texture_retry_at(77, true), None);
    }

    #[test]
    fn a_lone_record_opens_a_window_at_the_remembered_step() {
        // (a mesh dispatch is kind 10, a draw kind 0)
        let remembered = Some((7u64, 10u32, 12u32, 32u32));
        // the same buffer, kind and stride: sixteen records at the title's step
        assert_eq!(jump_window(remembered, (7, 10, 12), 1 << 20), Some((32, 16)));
        // never past the buffer: 100 bytes left hold three records 32 apart
        assert_eq!(jump_window(remembered, (7, 10, 12), 100), Some((32, 3)));
        // one record fits: nothing to open
        assert_eq!(jump_window(remembered, (7, 10, 12), 40), None);
        // another buffer, kind or stride, or nothing remembered: alone, as before
        assert_eq!(jump_window(remembered, (8, 10, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 0, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 10, 16), 1 << 20), None);
        assert_eq!(jump_window(None, (7, 10, 12), 1 << 20), None);
    }
}
