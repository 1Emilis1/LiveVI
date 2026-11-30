//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`dynamic_slots`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    /// Changed with the slot's lock held ([`HostHeap::slot`]).
    made: Vec<std::sync::atomic::AtomicU64>,
    /// The locks of the slots, each for the slots that share it: whoever
    /// makes a slot holds its lock while the view is made. One lock for all
    /// of them held the recording threads up 50 ms a frame, summed (making
    /// a view may make its texture's host copy: milliseconds). Never two of
    /// them at a time.
    slots: Vec<Mutex<()>>,
    /// For each slot: the record it shows, as `made` has it, once the slot
    /// is written; 0 from before it changes until then. Asked without the
    /// lock by every draw ([`HostHeap::mirror`]), changed with it held.
    shown: Vec<std::sync::atomic::AtomicU64>,
    /// A fingerprint of the record each slot held when the pass over
    /// records copied in as bytes last looked at it
    /// ([`HostHeap::mirror_copied`]; 0: never looked at). Made on first use.
    copied: std::sync::OnceLock<Vec<std::sync::atomic::AtomicU64>>,
    /// Per-4 KiB chunk (128 view slots) fast content hash + `valid_until_frame`
    /// pair for `mirror_copied_page`, skipping unchanged 4 KiB chunks inside
    /// dirty 64 KiB guarded pages even when slots in the chunk are `tabled_lately`.
    chunk_hashes: std::sync::OnceLock<Vec<(std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Viewed,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset), stored as a word-packed `u64` bitset.
    next: Mutex<DynamicBits>,
    /// Optional CPU-only staging descriptor cache (`CopyDescriptorsSimple`)
    /// for repeated `View::Placed` buffer descriptors (zero strong refs).
    desc_cache: Option<CpuDescCache>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<std::collections::BTreeSet<u32>>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them (lock-free bitmap, LiveVI
    /// 2026-11-27: `note_buffer` waited ~5 ms/frame on a single Mutex<HashSet>).
    changed: Bits,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, whether it may be in `textures`, in [`Spans`]
    /// (`placed`) and whether it is in `buffers` (local, LiveVI 2026-11-27):
    /// a write of a slot leaves the sets it is not in without taking their
    /// locks. A CPU profile of the heap pass showed its threads waiting
    /// for these locks in 45% of `note_buffer`'s time. Set under the set's
    /// lock wherever a slot goes in; the first two cleared only where it
    /// surely went out (under the lock, so a clear bit is never wrong),
    /// `in_buffers` exact (a slot's writes hold the slot's lock).
    maybe_queued: Bits,
    maybe_placed: Bits,
    in_buffers: Bits,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// Bitset of title slots that have shown a real buffer view since the last
    /// GPU-idle rewrite (LiveVI: avoids overwriting a live buffer slot with
    /// a texture `T#` while in-flight shaders read the heap).
    had_buffer: Vec<std::sync::atomic::AtomicU64>,
    /// Bitset of title slots that have shown a real texture view (`T#`) since
    /// the last GPU-idle rewrite (LiveVI: avoids turning off SLOT_NOT_BUFFER
    /// for a slot whose old `T#` may still sit in the GPU's K$ cache).
    had_texture: Vec<std::sync::atomic::AtomicU64>,
    /// Title slots whose host descriptor rewrite was deferred while the GPU
    /// was busy (`VICTORY_SLOT_KIND_DEFER`): `index -> (title_handle, for_draw)`,
    /// with `handle == 0` meaning make-null.
    deferred_rewrites: Mutex<std::collections::HashMap<u32, (u64, bool)>>,
    /// The buffer-only region ([`Region`]); `None`: off.
    region: Option<Region>,
}

/// Copy-on-write (RCU) buffer-only region of a view heap (local, LiveVI
/// 2026-11-26, the GPU-hang fix): between the dynamic slots and the null
/// buffer slot.
///
/// Every slot in this region is pre-filled with a null buffer view and only
/// ever written with buffer views, never textures. On every buffer view update
/// for a title slot, a fresh unused region slot is allocated and written
/// BEFORE atomically publishing `(stride, new_slot)` into `SLOT_STRIDES`, and
/// the previous region slot (together with its `ID3D12Resource`) is retired
/// through [`crate::host::retire`] so it is never overwritten or freed while
/// in-flight GPU work may still read it. This eliminates both T#-as-V# faults
/// and in-place V# descriptor tearing with zero GPU stalls.
/// `VICTORY_BUFFER_REGION`: 0 disables the region; unset uses all room between
/// dynamic slots and `null_buffer_slot`.
const REGION_SHARDS: usize = 16;

struct RegionShard {
    free: Vec<u32>,
    next: u32,
    end: u32,
}

struct Region {
    base: u32,
    len: u32,
    /// Per title slot: its currently published region slot + 1 - `base` (0: none).
    of: Vec<std::sync::atomic::AtomicU32>,
    /// 16-way sharded free-lists eliminating cross-thread contention across
    /// `heap_buffers`'s 8 wide workers and background retirement drops.
    shards: std::sync::Arc<[Mutex<RegionShard>; REGION_SHARDS]>,
    /// Title slots with a normal descriptor but no buffer-only mirror.
    pending: Bits,
    retry_pending: std::sync::atomic::AtomicBool,
    retry_cursor: Mutex<usize>,
}

/// A single retired buffer-only region slot (used when no thread-local batch
/// is active).
struct RetiredRegionSlot {
    shards: std::sync::Arc<[Mutex<RegionShard>; REGION_SHARDS]>,
    shard: usize,
    offset: u32,
    _resource: Option<ID3D12Resource>,
}

impl Drop for RetiredRegionSlot {
    fn drop(&mut self) {
        self.shards[self.shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free
            .push(self.offset);
        REGION_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Batched retired region slots collected across a `heap_buffers` chunk or
/// `sync_heaps` page: one `crate::host::retire()` call + one lock per shard on
/// drop instead of ~8,360 individual Box allocations and mutex locks per frame.
struct RetiredRegionBatch {
    shards: std::sync::Arc<[Mutex<RegionShard>; REGION_SHARDS]>,
    items: Vec<(u8, u32, Option<ID3D12Resource>)>,
}

impl Drop for RetiredRegionBatch {
    fn drop(&mut self) {
        let count = self.items.len() as u64;
        if count == 0 {
            return;
        }
        let mut by_shard: [Vec<u32>; REGION_SHARDS] = std::array::from_fn(|_| Vec::new());
        for (shard, offset, res) in self.items.drain(..) {
            by_shard[shard as usize].push(offset);
            drop(res);
        }
        for (s, offsets) in by_shard.into_iter().enumerate() {
            if !offsets.is_empty() {
                self.shards[s]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .free
                    .extend(offsets);
            }
        }
        REGION_STATS[0].fetch_sub(count, std::sync::atomic::Ordering::Relaxed);
    }
}

thread_local! {
    static REGION_RETIRE_BATCH: std::cell::RefCell<Option<Option<RetiredRegionBatch>>> =
        const { std::cell::RefCell::new(None) };
}

/// Begins thread-local batching of retired CoW region slots (call
/// [`end_region_retire_batch`] at the end of the chunk/page).
pub(crate) fn begin_region_retire_batch() {
    REGION_RETIRE_BATCH.with(|b| {
        let mut slot = b.borrow_mut();
        if slot.is_none() {
            *slot = Some(None);
        }
    });
}

/// Flushes any accumulated retired CoW region slots on this thread in a single
/// [`crate::host::retire`] call.
pub(crate) fn end_region_retire_batch() {
    let batch = REGION_RETIRE_BATCH.with(|b| b.borrow_mut().take().flatten());
    if let Some(batch) = batch
        && !batch.items.is_empty()
    {
        crate::host::retire(batch);
    }
}

impl Region {
    fn new(base: u32, len: u32, count: u32) -> Self {
        let per = len / REGION_SHARDS as u32;
        let shards = std::sync::Arc::new(std::array::from_fn(|i| {
            let start = i as u32 * per;
            let end = if i + 1 == REGION_SHARDS { len } else { start + per };
            Mutex::new(RegionShard {
                free: Vec::new(),
                next: start,
                end,
            })
        }));
        Self {
            base,
            len,
            of: (0..count).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            shards,
            pending: Bits::new(count),
            retry_pending: std::sync::atomic::AtomicBool::new(false),
            retry_cursor: Mutex::new(0),
        }
    }

    fn retry(&self, index: u32) {
        self.pending.set(index);
        self.retry_pending.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Select only as many retries as currently fit, with a per-pass ceiling.
    fn retries(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Release};
        const MAX_RETRIES: usize = 1024;
        if !self.retry_pending.swap(false, AcqRel) {
            return Vec::new();
        }
        let mut room = 0;
        for shard in self.shards.iter() {
            let shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            room += shard.free.len() + (shard.end - shard.next) as usize;
            if room >= MAX_RETRIES {
                break;
            }
        }
        if room == 0 {
            self.retry_pending.store(true, Release);
            return Vec::new();
        }
        let limit = room.min(MAX_RETRIES);
        let mut cursor = self.retry_cursor.lock().unwrap_or_else(|e| e.into_inner());
        let slots = self.pending.drain_bounded(&mut cursor, limit);
        if slots.len() == limit {
            self.retry_pending.store(true, Release);
        }
        slots
    }

    #[inline]
    fn shard_of(offset: u32, len: u32) -> usize {
        let per = (len / REGION_SHARDS as u32).max(1);
        ((offset / per) as usize).min(REGION_SHARDS - 1)
    }

    fn alloc(&self, index: u32) -> Option<u32> {
        let start_shard = (index as usize) & (REGION_SHARDS - 1);
        for probe in 0..REGION_SHARDS {
            let s = (start_shard + probe) & (REGION_SHARDS - 1);
            let mut shard = self.shards[s].lock().unwrap_or_else(|e| e.into_inner());
            if let Some(off) = shard.free.pop() {
                return Some(off);
            }
            if shard.next < shard.end {
                let off = shard.next;
                shard.next += 1;
                return Some(off);
            }
        }
        None
    }

    fn return_unused(&self, offset: u32) {
        let shard = Self::shard_of(offset, self.len);
        self.shards[shard].lock().unwrap_or_else(|e| e.into_inner()).free.push(offset);
    }

    fn retire_offset(&self, offset: u32, mut resource: Option<ID3D12Resource>) {
        let shard = Self::shard_of(offset, self.len);
        let pushed = REGION_RETIRE_BATCH.with(|b| {
            let mut slot = b.borrow_mut();
            let Some(inner) = slot.as_mut() else {
                return false;
            };
            if let Some(batch) = inner.as_mut()
                && std::sync::Arc::ptr_eq(&batch.shards, &self.shards)
            {
                batch.items.push((shard as u8, offset, resource.take()));
                return true;
            }
            if inner.is_none() {
                let mut items = Vec::with_capacity(64);
                items.push((shard as u8, offset, resource.take()));
                *inner = Some(RetiredRegionBatch {
                    shards: std::sync::Arc::clone(&self.shards),
                    items,
                });
                return true;
            }
            false
        });
        if !pushed {
            crate::host::retire(RetiredRegionSlot {
                shards: std::sync::Arc::clone(&self.shards),
                shard,
                offset,
                _resource: resource,
            });
        }
    }

    fn base(&self) -> u32 {
        self.base
    }

    fn len(&self) -> u32 {
        self.len
    }
}

/// Title slots written again with the same buffer view and left as made
/// ([`same_view_skip`]), since the start.
pub(crate) static SAME_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_SAME_VIEW` (default on): a slot written again with the buffer
/// view it shows is not made again.
fn same_view_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SAME_VIEW").is_none_or(|v| v != "0"))
}

/// Region slots taken now, allocation failures since startup, and
/// successful retries since the last report.
pub(crate) static REGION_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_BUFFER_REGION`: slots of the buffer-only region; unset: `u32::MAX`
/// (direct 1:1 if `room >= count`, else as many pooled slots as fit).
fn buffer_region_wanted() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_BUFFER_REGION")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(u32::MAX)
    })
}

/// How live descriptor overwrites on slots that previously held a buffer are
/// handled while the GPU has work in flight (`VICTORY_SLOT_KIND_DEFER`; local, LiveVI).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotDefer {
    Off,
    /// Defer only buffer -> non-buffer (`T#` / null) transitions.
    Kind,
    /// Defer all rewrites of a live buffer slot (including buffer -> buffer).
    All,
    /// `Kind`, and also a slot that showed no buffer becoming one while
    /// the card is busy, whatever it showed (LiveVI, local, 2026-11-26;
    /// `VICTORY_SLOT_KIND_DEFER=strict`). Slots never made, nulled or of a
    /// released resource hold a null texture view with neither bit set:
    /// `Kind` let them turn into a buffer's at once, and the card's scalar
    /// cache may still hold the old bytes (a 64-byte line holds two slots,
    /// so reading the neighbour is enough) when the stride table already
    /// says buffer. Run d32 faulted at 0x7648000: a null view's zero base
    /// plus an offset.
    Strict,
}

fn slot_defer_mode() -> SlotDefer {
    #[cfg(test)]
    if let Some(m) = TEST_SLOT_DEFER.get() {
        return m;
    }
    static MODE: std::sync::OnceLock<SlotDefer> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("VICTORY_SLOT_KIND_DEFER").unwrap_or_default();
        let mode = match v.as_str() {
            "1" | "kind" => SlotDefer::Kind,
            "all" => SlotDefer::All,
            "strict" => SlotDefer::Strict,
            _ => SlotDefer::Off,
        };
        if mode != SlotDefer::Off {
            tracing::info!(mode = %v, "deferring live buffer-slot descriptor rewrites while GPU is busy (VICTORY_SLOT_KIND_DEFER)");
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    static TEST_SLOT_DEFER: std::cell::Cell<Option<SlotDefer>> = const { std::cell::Cell::new(None) };
}

/// Pending deferred descriptor rewrites across all heaps, sequence counters
/// for draw-time (`for_draw = true`) vs sync/record-time (`for_draw = false`)
/// deferrals, and stats `[from_draw, from_sync, settles]`.
pub(crate) static DEFERRED_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) static DEFERRED_DRAW_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DEFERRED_SYNC_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static FLUSHED_DRAW_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static FLUSHED_SYNC_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DEFERRED_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// One bit per title slot ([`HostHeap::maybe_queued`]). A slot past the
/// end reads as set: the caller then takes the lock, as before.
struct Bits(Vec<std::sync::atomic::AtomicU64>);

impl Bits {
    fn new(count: u32) -> Self {
        Self((0..(count as usize).div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    fn get(&self, index: u32) -> bool {
        self.0
            .get((index / 64) as usize)
            .is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (index % 64)) != 0)
    }

    /// As [`Bits::get`], but a slot past the end reads as clear.
    fn has(&self, index: u32) -> bool {
        self.0
            .get((index / 64) as usize)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (index % 64)) != 0)
    }

    fn set(&self, index: u32) {
        if let Some(w) = self.0.get((index / 64) as usize) {
            w.fetch_or(1u64 << (index % 64), std::sync::atomic::Ordering::Release);
        }
    }

    fn clear(&self, index: u32) {
        if let Some(w) = self.0.get((index / 64) as usize) {
            w.fetch_and(!(1u64 << (index % 64)), std::sync::atomic::Ordering::Release);
        }
    }

    /// Takes up to `limit` entries, rotating the first word between passes.
    fn drain_bounded(&self, cursor: &mut usize, limit: usize) -> Vec<u32> {
        use std::sync::atomic::Ordering::{Acquire, AcqRel, Release};
        let mut out = Vec::new();
        for _ in 0..self.0.len() {
            if out.len() == limit {
                break;
            }
            let wi = *cursor;
            *cursor = (wi + 1) % self.0.len();
            let word = &self.0[wi];
            if word.load(Acquire) == 0 {
                continue;
            }
            let mut bits = word.swap(0, AcqRel);
            while bits != 0 && out.len() < limit {
                out.push(wi as u32 * 64 + bits.trailing_zeros());
                bits &= bits - 1;
            }
            if bits != 0 {
                word.fetch_or(bits, Release);
            }
        }
        out
    }

    /// Atomically clears and returns every set slot index in ascending order.
    fn drain(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (wi, word) in self.0.iter().enumerate() {
            let mut bits = word.swap(0, std::sync::atomic::Ordering::AcqRel);
            if bits == 0 {
                continue;
            }
            let base = (wi as u32) * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros();
                out.push(base + tz);
                bits &= bits - 1;
            }
        }
        out
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at ([`Spans::shows`]).
    first: std::collections::HashMap<u32, u32>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture.
    fn shows(&mut self, index: u32, first: u32) {
        self.first.insert(index, first);
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).min().copied()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    synchronous: bool,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
}

// Worker jobs can outlive a title heap. A replacement heap at the same
// address must never accept a job from the old heap.
fn next_texture_write() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

pub(crate) fn new_texture_streaming() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_STREAMING").is_some_and(|v| v == "new"))
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        let write = next_texture_write();
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, synchronous: false, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let balanced = new_texture_streaming();
        self.due_with_policy(frame, max, balanced, None)
    }

    fn due_with_policy(&self, frame: u64, max: usize, balanced: bool, fair_override: Option<bool>) -> Vec<(u32, u64)> {
        let mut partly: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            if w.mapped > 0 {
                partly.push((w.written, index, w.write));
            } else if w.looks == 0 {
                fresh.push((w.written, index, w.write));
            } else {
                again.push((w.written, index, w.write));
            }
        }
        if balanced {
            return Self::balanced(partly, fresh, again, max);
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        partly.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        again.sort_unstable_by(newest_first);
        // When the retry queue is small (<= 16, including unit tests), serve
        // retries first as before; under heavy open-world streaming backlogs,
        // prioritize actively streaming (`partly`) and brand-new (`fresh`)
        // textures FIRST (75% of the batch) so road/world textures never starve
        // behind thousands of unmapped distant slots.
        let mut order: Vec<(u32, u64)> = Vec::with_capacity(max.min(partly.len() + fresh.len() + again.len()));
        // Preserve the production OnceLock read point; tests can pass explicit policy without
        // mutating process-wide environment state.
        let fair = fair_override.unwrap_or_else(|| {
            static FAIR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FAIR.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FAIR_QUEUE").is_some_and(|v| v == "1"))
        });
        if fair {
            let mut queues = [partly, fresh, again].map(|queue| queue.into_iter());
            // Keep room for each kind even if another has thousands due.
            // Old retries get their turn before newly failed textures.
            while order.len() < max {
                let before = order.len();
                for lane in [0, 0, 1, 1, 2] {
                    let item = if lane == 2 { queues[lane].next_back() } else { queues[lane].next() };
                    if let Some((_, index, write)) = item {
                        order.push((index, write));
                        if order.len() == max {
                            break;
                        }
                    }
                }
                if order.len() == before {
                    break;
                }
            }
            return order;
        }
        if again.len() <= 16 {
            for &(_, index, write) in &partly {
                order.push((index, write));
            }
            for &(_, index, write) in &again {
                order.push((index, write));
            }
            let (mut new, mut old) = (0, fresh.len());
            while new < old && order.len() < max {
                order.push((fresh[new].1, fresh[new].2));
                new += 1;
                if new < old && order.len() < max {
                    old -= 1;
                    order.push((fresh[old].1, fresh[old].2));
                }
            }
            order.truncate(max);
            return order;
        }
        let primary_cap = (max * 3 / 4).max(1);
        for &(_, index, write) in &partly {
            if order.len() >= primary_cap {
                break;
            }
            order.push((index, write));
        }
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < primary_cap {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < primary_cap {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        for &(_, index, write) in &again {
            if order.len() >= max {
                break;
            }
            order.push((index, write));
        }
        // Fill any remaining capacity with leftover fresh/partly slots.
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        order
    }

    fn balanced(
        mut partly: Vec<(u64, u32, u64)>,
        mut fresh: Vec<(u64, u32, u64)>,
        mut retry: Vec<(u64, u32, u64)>,
        max: usize,
    ) -> Vec<(u32, u64)> {
        // Sort only candidates the caller could consume. Fresh slots can
        // be taken from either end, so retain both ends of a large backlog.
        let oldest = |a: &(u64, u32, u64), b: &(u64, u32, u64)| a.2.cmp(&b.2);
        let newest = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        if partly.len() > max {
            partly.select_nth_unstable_by(max, newest);
            partly.truncate(max);
        }
        if retry.len() > max {
            retry.select_nth_unstable_by(max, oldest);
            retry.truncate(max);
        }
        if fresh.len() > max.saturating_mul(2) {
            let newest_start = fresh.len() - max;
            fresh.select_nth_unstable_by(newest_start, oldest);
            fresh[..newest_start].select_nth_unstable_by(max, oldest);
            fresh.drain(max..newest_start);
        }
        partly.sort_unstable_by(newest);
        fresh.sort_unstable_by(oldest);
        retry.sort_unstable_by(oldest);

        let mut order = Vec::with_capacity(max.min(partly.len() + fresh.len() + retry.len()));
        let mut partly = partly.into_iter();
        let mut fresh = fresh.into_iter();
        let mut retry = retry.into_iter();
        while order.len() < max {
            let before = order.len();
            // The first few entries matter when the worker queue has
            // only a handful of free slots.
            for lane in [0, 1, 2, 1, 3] {
                let entry = match lane {
                    0 => partly.next(),
                    1 => fresh.next_back(),
                    2 => retry.next(),
                    _ => fresh.next(),
                };
                if let Some((_, index, write)) = entry {
                    order.push((index, write));
                    if order.len() == max {
                        break;
                    }
                }
            }
            if order.len() == before {
                break;
            }
        }
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        let write = next_texture_write();
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, synchronous: false, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(r, Some(d))
            if d[1] == BUFFER
                && crate::resource::host_resource(*r as crate::object::This).is_none() =>
        {
            (d, false)
        }
        View::Unordered(r, _, Some(d))
            if d[1] == BUFFER
                && crate::resource::host_resource(*r as crate::object::This).is_none() =>
        {
            (d, true)
        }
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// What the table of strides by heap slot says of a slot that shows `view`:
/// a buffer view's bytes per element, 0 for a constant buffer,
/// [`victory_shader::emit::SLOT_NOT_BUFFER`] for a texture and for nothing.
fn slot_word(view: Option<&View>) -> u32 {
    match view {
        None => victory_shader::emit::SLOT_NOT_BUFFER,
        Some(View::Constant(..)) => 0,
        Some(view) => view_stride(view).unwrap_or(match view {
            // A whole buffer's view without a description.
            View::Shader(r, None) | View::Unordered(r, _, None)
                if crate::resource::buffer_bytes(*r as crate::object::This).is_some() =>
            {
                0
            }
            _ => victory_shader::emit::SLOT_NOT_BUFFER,
        }),
    }
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// The size of every host view heap on a Tier-3 host that supports 4M views
/// (AMD RDNA2/3/4): holds the title's ~1.25M views, 1M dynamic slots (so all
/// per-draw tables can be snapshotted per list), AND a full 1:1 direct-mapped
/// buffer-only mirror of every title slot (~1.25M) with room to spare.
const BIG_VIEWS: u32 = 1 << 22;
/// Fallback size for hosts accepting 2M views.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(BIG_VIEWS) {
            BIG_VIEWS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a view heap: [`DYNAMIC`], or twice as many on a
/// host whose view heaps hold [`UNCAPPED_VIEWS`] (AMD), where the title's
/// slots (a little over 1,000,000) and 2^19 leave more than 500,000 before
/// the null slot. With submissions sent ahead (`VICTORY_RELAY=2`,
/// `VICTORY_LATE_WAIT=3`) more lists hold their slots at once: 2^18 ran out
/// in the robbery mission (run of 2026-11-26 07:00: 33,321 tables a frame
/// asked, 698 refused, hundreds of draws a frame dropped as "prepare
/// failed", a white screen). `VICTORY_DYNAMIC_SLOTS` sets another number
/// (65,536 up to that number; 262,144 is the old one).
/// Word-packed `u64` bitset for dynamic descriptor slot allocation (64 slots
/// per word: 8x smaller and up to 64x faster scanning than `Vec<bool>`).
struct DynamicBits {
    next: u32,
    len: u32,
    words: Vec<u64>,
}

impl DynamicBits {
    fn new(len: u32) -> Self {
        let nwords = (len as usize).div_ceil(64);
        let mut words = vec![0u64; nwords];
        // Mark trailing padding bits >= len as taken (1) so word scans never
        // allocate past `len`.
        let rem = (len as usize) & 63;
        if rem != 0 && let Some(last) = words.last_mut() {
            *last = !0u64 << rem;
        }
        Self { next: 0, len, words }
    }

    fn find_run(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        if start + n > end {
            return None;
        }
        let start_w = start / 64;
        let end_w = end.div_ceil(64);
        if n == 1 {
            for w in start_w..end_w {
                let mut word = self.words[w];
                if w == start_w {
                    let lo = start & 63;
                    if lo != 0 {
                        word |= (1u64 << lo) - 1;
                    }
                }
                if word != u64::MAX {
                    let pos = w * 64 + (!word).trailing_zeros() as usize;
                    if pos < end {
                        return Some(pos);
                    }
                    return None;
                }
            }
            return None;
        }
        let mut run = 0usize;
        let mut run_start = start;
        for w in start_w..end_w {
            let word = self.words[w];
            let b0 = if w == start_w { start & 63 } else { 0 };
            let b1 = if w + 1 == end_w {
                let r = end & 63;
                if r == 0 { 64 } else { r }
            } else {
                64
            };
            if b0 == 0 && b1 == 64 {
                if word == 0 {
                    if run == 0 {
                        run_start = w * 64;
                    }
                    run += 64;
                    if run >= n {
                        return Some(run_start);
                    }
                    continue;
                }
                if word == u64::MAX {
                    run = 0;
                    continue;
                }
            }
            let mut b = b0;
            while b < b1 {
                let shifted = word >> b;
                if shifted & 1 != 0 {
                    run = 0;
                    b += shifted.trailing_ones() as usize;
                } else {
                    let zeros = (shifted.trailing_zeros() as usize).min(b1 - b);
                    if run == 0 {
                        run_start = w * 64 + b;
                    }
                    run += zeros;
                    if run >= n {
                        return Some(run_start);
                    }
                    b += zeros;
                }
            }
        }
        None
    }

    fn set_range(&mut self, first: usize, n: usize) {
        let end = first + n;
        let mut w = first / 64;
        let mut b = first & 63;
        let mut left = n;
        while left > 0 {
            let take = (64 - b).min(left);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << b };
            self.words[w] |= mask;
            w += 1;
            b = 0;
            left -= take;
        }
        debug_assert!(end <= self.len as usize);
    }

    fn clear_range(&mut self, first: usize, n: usize) -> u32 {
        let end = (first + n).min(self.len as usize);
        if first >= end {
            return 0;
        }
        let mut given = 0u32;
        let mut w = first / 64;
        let mut b = first & 63;
        let mut left = end - first;
        while left > 0 {
            let take = (64 - b).min(left);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << b };
            given += (self.words[w] & mask).count_ones();
            self.words[w] &= !mask;
            w += 1;
            b = 0;
            left -= take;
        }
        given
    }
}

const DESC_CACHE_SHARDS: usize = 64;
const DESC_CACHE_PER_SHARD: usize = 1024;
const DESC_CACHE_SLOTS: usize = DESC_CACHE_SHARDS * DESC_CACHE_PER_SHARD;

/// Live hit/miss counters for `CpuDescCache`: `[hits, misses]` (diagnostics & overlay).
pub(crate) static DESC_CACHE_STATS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

fn desc_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESC_CACHE").is_none_or(|v| v != "0"))
}

#[derive(Clone, PartialEq, Eq)]
enum DescCacheKey {
    Empty,
    PlacedBuf {
        unordered: bool,
        resource: [u32; 14],
        desc: [u32; 16],
    },
    ObjBuf {
        unordered: bool,
        address: u64,
        len: u64,
        desc: [u32; 10],
    },
    TexSrv {
        tex_arc: usize,
        first_shown: u32,
        desc: Option<[u32; 10]>,
    },
}

enum DescCacheOwner {
    None,
    Shadow(std::sync::Weak<crate::shadow::Shadow>),
    Texture(std::sync::Weak<crate::resource::HostTexture>),
}

struct DescCacheEntry {
    key: DescCacheKey,
    buffers_epoch: u64,
    owner: DescCacheOwner,
}

impl Default for DescCacheEntry {
    fn default() -> Self {
        Self {
            key: DescCacheKey::Empty,
            buffers_epoch: 0,
            owner: DescCacheOwner::None,
        }
    }
}

/// CPU-only staging descriptor heap (`D3D12_DESCRIPTOR_HEAP_FLAG_NONE`, 65,536 slots)
/// caching repeated buffer (`Placed` + object SRV/UAV) and texture (`Shader` + `Placed`)
/// descriptors per `HostHeap` so hot draws and `heap_buffers` copy via
/// `CopyDescriptorsSimple` instead of rebuilding views from scratch.
/// Holds only `Weak<Shadow>` / `Weak<HostTexture>` so eviction/sweep is never blocked.
struct CpuDescCache {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    shards: Vec<Mutex<Box<[DescCacheEntry; DESC_CACHE_PER_SHARD]>>>,
}

impl CpuDescCache {
    fn new(device: &ID3D12Device, step: u32) -> Option<Self> {
        if !desc_cache_on() {
            return None;
        }
        // SAFETY: plain CPU-only descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: DESC_CACHE_SLOTS as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .ok()?;
        // SAFETY: a live CPU descriptor heap.
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let shards = (0..DESC_CACHE_SHARDS)
            .map(|_| Mutex::new(Box::new(std::array::from_fn(|_| DescCacheEntry::default()))))
            .collect();
        Some(Self {
            _heap: heap,
            cpu,
            step,
            shards,
        })
    }

    #[inline]
    fn cpu(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + slot as usize * self.step as usize,
        }
    }

    #[inline]
    fn hash_key(key: &DescCacheKey) -> usize {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        match key {
            DescCacheKey::Empty => return 0,
            DescCacheKey::PlacedBuf { unordered, resource, desc } => {
                h ^= 1u64 | (u64::from(*unordered) << 8);
                for &w in resource {
                    h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
                }
                for &w in desc {
                    h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
                }
            }
            DescCacheKey::ObjBuf { unordered, address, len, desc } => {
                h ^= 2u64 | (u64::from(*unordered) << 8);
                h = (h.rotate_left(5) ^ *address).wrapping_mul(K);
                h = (h.rotate_left(5) ^ *len).wrapping_mul(K);
                for &w in desc {
                    h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
                }
            }
            DescCacheKey::TexSrv { tex_arc, first_shown, desc } => {
                h ^= 3u64;
                h = (h.rotate_left(5) ^ (*tex_arc as u64)).wrapping_mul(K);
                h = (h.rotate_left(5) ^ u64::from(*first_shown)).wrapping_mul(K);
                if let Some(d) = desc {
                    for &w in d {
                        h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
                    }
                }
            }
        }
        ((h ^ (h >> 32)) as usize) & (DESC_CACHE_SLOTS - 1)
    }
}

const LOCAL_DESC_CACHE_SLOTS: usize = 4096;

fn desc_batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESC_BATCH").is_none_or(|v| v != "0"))
}

/// Thread-local lock-free CPU-only staging descriptor heap (`4,096` slots = ~128 KiB
/// per recording thread) enabling zero-lock descriptor hits and batched
/// `ID3D12Device::CopyDescriptors` for `draw::State::tables` fresh tables.
/// Holds only `Weak<Shadow>` / `Weak<HostTexture>` (zero strong refs).
struct LocalDescCache {
    device_raw: usize,
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    entries: Box<[DescCacheEntry]>,
}

impl LocalDescCache {
    fn new(device: &ID3D12Device, step: u32) -> Option<Self> {
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: LOCAL_DESC_CACHE_SLOTS as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .ok()?;
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let entries: Box<[DescCacheEntry]> = (0..LOCAL_DESC_CACHE_SLOTS)
            .map(|_| DescCacheEntry::default())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Some(Self {
            device_raw: windows::core::Interface::as_raw(device) as usize,
            _heap: heap,
            cpu,
            step,
            entries,
        })
    }

    #[inline]
    fn cpu(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + slot as usize * self.step as usize,
        }
    }
}

thread_local! {
    static LOCAL_DESC_CACHE: std::cell::RefCell<Option<LocalDescCache>> =
        const { std::cell::RefCell::new(None) };
}

/// Stack-backed batch of `(dst, src)` CPU descriptor copies flushed via ONE
/// `ID3D12Device::CopyDescriptors` COM call per fresh table instead of up to
/// 64 individual `CopyDescriptorsSimple(1)` calls.
pub(crate) struct CopyBatch {
    dsts: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    srcs: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    len: usize,
}

impl CopyBatch {
    pub(crate) fn new() -> Self {
        Self {
            dsts: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            srcs: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, dst: D3D12_CPU_DESCRIPTOR_HANDLE, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.len == self.dsts.len() {
            self.flush();
        }
        self.dsts[self.len] = dst;
        self.srcs[self.len] = src;
        self.len += 1;
    }

    #[inline]
    fn flush_if_src(&mut self, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.srcs[..self.len].iter().any(|s| s.ptr == src.ptr) {
            self.flush();
        }
    }

    pub(crate) fn flush(&mut self) {
        if self.len == 0 {
            return;
        }
        let n = self.len;
        self.len = 0;
        let Some(host) = host() else { return };
        // SAFETY: every `src` is in the thread-local CPU-only staging heap and
        // was guarded against overwrite by `flush_if_src`; every `dst` is a
        // unique dynamic slot in the target shader-visible heap. Passing `None`
        // for range sizes specifies 1 descriptor per range per D3D12 spec.
        unsafe {
            if n == 1 {
                host.device.CopyDescriptorsSimple(
                    1,
                    self.dsts[0],
                    self.srcs[0],
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            } else {
                host.device.CopyDescriptors(
                    n as u32,
                    self.dsts.as_ptr(),
                    None,
                    n as u32,
                    self.srcs.as_ptr(),
                    None,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
    }
}

impl Drop for CopyBatch {
    fn drop(&mut self) {
        self.flush();
    }
}

pub(crate) fn dynamic_slots() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        probe_view_limit();
        let limit = victory_shader::emit::view_heap_limit();
        let most = if limit >= UNCAPPED_VIEWS - 1 {
            // 786,432 slots on uncapped (AMD) heaps: prevents table refusals
            // at 9k+ draws/frame with 3-4 frames in flight while leaving >200k
            // headroom before UNCAPPED_VIEWS.
            3 << 18
        } else {
            DYNAMIC
        };
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(most, |n| n.clamp(1 << 16, most))
    })
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        let extra = if sampler { 0 } else { dynamic_slots() };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // (The slot in front of the null slot is the null buffer slot.)
            let fitted = if count + extra < null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - 1 - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        // The copy-on-write buffer-only region: all room from the end of the
        // dynamic slots to the null buffer slot (`null - 1`). On a 4M-view
        // Tier-3 heap this gives ~2.4M CoW buffer slots (zero in-place tears,
        // zero stalls).
        let region = (!sampler && null != 0)
            .then(|| {
                let wanted = buffer_region_wanted();
                if wanted == 0 {
                    return None;
                }
                let base = count + extra;
                let room = (null - 1).saturating_sub(base);
                let len = wanted.min(room);
                if len < 4096 {
                    tracing::warn!(base, room, "no room for the buffer-only region: guarded shaders read title slots");
                    return None;
                }
                tracing::info!(base, len, mode = "cow-sharded", "buffer-only view region");
                Some(Region::new(base, len, count))
            })
            .flatten();
        let region_len = region.as_ref().map_or(0, Region::len);
        let strides = (!sampler)
            .then(|| {
                let words = victory_shader::emit::SLOT_WORDS as usize;
                let entries = victory_shader::emit::SLOT_STRIDES_COUNT as usize;
                let bytes = (entries * words * 4) as u64;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    let table = std::slice::from_raw_parts_mut(data.cast::<u32>(), entries * words);
                    // Every slot (title, dynamic, region, null) starts as
                    // SLOT_NOT_BUFFER -> null_buffer_slot: only live title
                    // buffer views ever publish a region slot, so an
                    // out-of-range ResourceHeap index can never read a live
                    // texture descriptor in the dynamic slots or null_view.
                    let null_buffer = victory_shader::emit::null_buffer_slot();
                    for entry in table.chunks_exact_mut(words) {
                        entry[0] = victory_shader::emit::SLOT_NOT_BUFFER;
                        entry[1] = null_buffer;
                    }
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let h = HostHeap {
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            made: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            slots: (0..SLOT_LOCKS).map(|_| Mutex::new(())).collect(),
            shown: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: std::sync::OnceLock::new(),
            chunk_hashes: std::sync::OnceLock::new(),
            kept: Viewed::new((count + extra + region_len) as usize),
            next: Mutex::new(DynamicBits::new(extra)),
            desc_cache: (!sampler).then(|| CpuDescCache::new(&host.device, step)).flatten(),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            buffers: Mutex::default(),
            changed: Bits::new(if sampler { 0 } else { count }),
            textures: Mutex::default(),
            maybe_queued: Bits::new(if sampler { 0 } else { count }),
            maybe_placed: Bits::new(if sampler { 0 } else { count }),
            in_buffers: Bits::new(if sampler { 0 } else { count }),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            had_buffer: (0..if sampler { 0 } else { (count as usize).div_ceil(64) })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            had_texture: (0..if sampler { 0 } else { (count as usize).div_ceil(64) })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            deferred_rewrites: Mutex::default(),
            region,
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        // The buffer-only region starts filled with null buffer views (never
        // null texture views), and the null buffer slot sits at `null - 1`.
        if !sampler && null != 0 {
            if let Some(r) = &h.region
                && let Err(e) = h.fill_null_buffer(r.base(), r.len())
            {
                tracing::warn!(error = %e, "buffer-only view region not pre-filled with null buffers");
            }
            null_buffer_view(h.cpu(victory_shader::emit::null_buffer_slot()));
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Fills slots `start..start + total` with null buffer views via block copies.
    fn fill_null_buffer(&self, start_slot: u32, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            null_buffer_view(start);
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device
                    .CopyDescriptorsSimple(n, self.cpu(start_slot + done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = slot_timing().then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut bits = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n_usize = n as usize;
        let len = bits.len as usize;
        let next = bits.next as usize;
        let found = if enough {
            bits.find_run(next, len, n_usize).or_else(|| {
                if next > 0 {
                    bits.find_run(0, (next + n_usize - 1).min(len), n_usize)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                if let Some(started) = started {
                    add(C::DynamicNs, started.elapsed().as_nanos() as u64);
                }
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        if let Some(started) = started {
            crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        }
        bits.set_range(first, n_usize);
        self.free.fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
        bits.next = ((first + n_usize) % len) as u32;
        Some(self.count + first as u32)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (if max == 0 { Vec::new() } else { textures.due(frame, max) }, textures.census(frame))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// The slot still contains the write that a worker used to prepare it.
    pub(crate) fn texture_slot_is_current(&self, index: u32, write: u64) -> bool {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).same(index, write).is_some()
    }

    pub(crate) fn texture_slot_needs_sync(&self, index: u32, write: u64) -> bool {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).same(index, write).is_some_and(|w| w.synchronous)
    }

    pub(crate) fn texture_slot_use_sync(&self, index: u32, write: u64, frame: u64) {
        if let Some(w) = self.textures.lock().unwrap_or_else(|e| e.into_inner()).same(index, write) {
            w.synchronous = true;
            w.due = frame + 1;
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            self.maybe_queued.set(slot);
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            self.maybe_queued.set(slot);
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        let _slot = self.slot(index);
        let made = self.made_key(index);
        made != 0 && made == key && self.kept.any(index)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            self.maybe_queued.set(slot);
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _slot = self.slot(slot);
            let key = self.made_key(slot);
            if key == 0 {
                continue;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.cpu(slot)) {
                if kept.is_some() {
                    self.had_texture_set(slot);
                }
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    pub(crate) fn texture_slot_gone(&self, index: u32, write: u64) -> bool {
        let _slot = self.slot(index);
        if self.made_key(index) == 0 || !self.texture_slot_is_current(index, write) {
            return false;
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    fn had_buffer_get(&self, index: u32) -> bool {
        self.had_buffer
            .get((index / 64) as usize)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (index % 64)) != 0)
    }

    fn had_buffer_set(&self, index: u32) {
        if let Some(w) = self.had_buffer.get((index / 64) as usize) {
            w.fetch_or(1u64 << (index % 64), std::sync::atomic::Ordering::Release);
        }
    }

    fn had_buffer_clear(&self, index: u32) {
        if let Some(w) = self.had_buffer.get((index / 64) as usize) {
            w.fetch_and(!(1u64 << (index % 64)), std::sync::atomic::Ordering::Release);
        }
    }

    fn had_texture_get(&self, index: u32) -> bool {
        self.had_texture
            .get((index / 64) as usize)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (index % 64)) != 0)
    }

    fn had_texture_set(&self, index: u32) {
        if let Some(w) = self.had_texture.get((index / 64) as usize) {
            w.fetch_or(1u64 << (index % 64), std::sync::atomic::Ordering::Release);
        }
    }

    fn had_texture_clear(&self, index: u32) {
        if let Some(w) = self.had_texture.get((index / 64) as usize) {
            w.fetch_and(!(1u64 << (index % 64)), std::sync::atomic::Ordering::Release);
        }
    }

    /// With `VICTORY_SLOT_KIND_DEFER`: this rewrite counts as in progress
    /// for submissions starting meanwhile ([`crate::host::slot_write`]),
    /// from before its look at whether the card is busy to its last write.
    pub(crate) fn slot_write(&self) -> Option<crate::host::SlotWrite> {
        (!self.sampler && slot_defer_mode() != SlotDefer::Off).then(crate::host::slot_write)
    }

    fn queue_deferred_rewrite(&self, index: u32, handle: u64, for_draw: bool) {
        let mut q = self.deferred_rewrites.lock().unwrap_or_else(|e| e.into_inner());
        let inserted = match q.get_mut(&index) {
            Some(entry) => {
                entry.0 = handle;
                entry.1 |= for_draw;
                false
            }
            None => {
                q.insert(index, (handle, for_draw));
                true
            }
        };
        drop(q);
        if inserted {
            DEFERRED_PENDING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        if for_draw {
            DEFERRED_DRAW_SEQ.fetch_add(1, std::sync::atomic::Ordering::Release);
            DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            DEFERRED_SYNC_SEQ.fetch_add(1, std::sync::atomic::Ordering::Release);
            DEFERRED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Flushes deferred live-buffer-slot rewrites once the GPU is idle.
    pub(crate) fn flush_deferred(&self) {
        let items: Vec<(u32, (u64, bool))> = {
            let mut q = self.deferred_rewrites.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                return;
            }
            q.drain().collect()
        };
        DEFERRED_PENDING.fetch_sub(items.len(), std::sync::atomic::Ordering::AcqRel);
        for (index, (handle, for_draw)) in items {
            if handle == 0 {
                let _slot = self.slot(index);
                let _writing = self.slot_write();
                if self.made_key(index) == 0 {
                    self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
                    self.make_null(index);
                    self.had_buffer_clear(index);
                    self.had_texture_clear(index);
                }
            } else {
                let _ = self.mirror(index, handle, for_draw);
            }
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. With the slot's lock held.
    fn unmake(&self, index: u32) {
        let _writing = self.slot_write();
        self.unshown(index);
        let Some(made) = self.made.get(index as usize) else {
            return;
        };
        let key = made.swap(0, std::sync::atomic::Ordering::AcqRel);
        if key == 0 {
            return;
        }
        if !self.sampler {
            self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
            if slot_defer_mode() != SlotDefer::Off && self.had_buffer_get(index) && crate::host::gpu_busy() {
                self.queue_deferred_rewrite(index, 0, false);
                return;
            }
            self.had_buffer_clear(index);
            self.had_texture_clear(index);
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => null_view(self.cpu(index)),
        }
        self.keep(index, None);
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() && self.maybe_queued.get(index) {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
                self.maybe_queued.clear(index);
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// If `index` is `tabled_lately` in `frame`, returns the last frame number
    /// for which its current `tabled` stamp remains within `TABLED_FRAMES`.
    fn tabled_until(&self, index: u32, frame: u64) -> Option<u64> {
        if !tabled_out() {
            return None;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        if stamp == 0 {
            return None;
        }
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let age = u64::from(now.wrapping_sub(stamp));
        (age <= TABLED_FRAMES).then(|| frame.saturating_add(TABLED_FRAMES - age))
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let queue = texture && !read_now;
        if !queue && !self.maybe_queued.get(index) {
            return;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if queue {
            self.maybe_queued.set(index);
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
            self.maybe_queued.clear(index);
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.iter().copied().collect()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.drain()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]): out of the queue of textures already, their host
    /// slots are the caller's to make null (it holds `made`).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                Some((resource, u64::from(desc[10]) | u64::from(desc[11]) << 32, desc[4]))
            }
            _ => None,
        };
        let stale = if placed_view.is_none() && !self.maybe_placed.get(index) {
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first))
            });
            match span {
                Some((start, end, first)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.maybe_placed.set(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first);
                    stale
                }
                None => {
                    placed.forget(index);
                    self.maybe_placed.clear(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in &stale {
                textures.remove(slot);
            }
        }
        let stride = view.and_then(view_stride);
        // Before the slot shows a texture or nothing the table says so; that it shows
        // a buffer is said when it does (`say_slot`, after the slot was
        // made): a shader of a submission that still runs must not find a
        // texture where the table promised a buffer.
        let word = slot_word(view);
        if word == victory_shader::emit::SLOT_NOT_BUFFER {
            self.say_slot(index, word);
        }
        // Constant buffer views too (local, LiveVI 2026-11-26): a shader
        // that picks one by index reads it as a constant buffer (stride 0
        // in the table), and only the pass over these slots makes it (a
        // title write leaves a buffer's slot for a draw) and brings its
        // bytes up to date. Left out, such a slot said "no buffer" and read
        // zeros. `VICTORY_HEAP_CBVS=0`: left out, as before.
        let constant = heap_cbvs() && matches!(view, Some(View::Constant(..)));
        let is_buffer = stride.is_some() || constant;
        let was = if is_buffer {
            if !self.in_buffers.has(index) {
                self.buffers.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
                self.in_buffers.set(index);
            }
            true
        } else if self.in_buffers.get(index) {
            let removed = self.buffers.lock().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.in_buffers.clear(index);
            removed
        } else {
            false
        };
        if was {
            self.changed.set(index);
        }
        stale
    }

    /// Writes a single `(stride_word, heap_slot)` pair into `SLOT_STRIDES[index]`
    /// as one aligned 64-bit volatile store after an `SFENCE` (flushing
    /// write-combined descriptor writes without a full-pipeline `MFENCE` load
    /// stall); the caller's subsequent `of.swap(..., AcqRel)` provides full
    /// release ordering before any region slot retirement.
    fn write_stride_entry(&self, index: u32, word: u32, at: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            debug_assert_eq!(victory_shader::emit::SLOT_WORDS, 2);
            let packed = u64::from(word) | (u64::from(at) << 32);
            // Flush write-combined descriptor bytes before publishing `SLOT_STRIDES`.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                std::arch::x86_64::_mm_sfence();
            }
            #[cfg(not(target_arch = "x86_64"))]
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            // SAFETY: upload buffer is 8-byte aligned and covers `SLOT_STRIDES_COUNT` u64 entries.
            unsafe {
                (*data as *mut u64).add(index as usize).write_volatile(packed);
            }
        }
    }

    /// Says in the table of strides by heap slot what slot `index` shows
    /// ([`slot_word`]).
    ///
    /// The entry's second word (`victory_shader::emit::SLOT_WORDS`): where
    /// a guarded shader reads the slot's buffer. The null buffer slot for
    /// a slot that shows no buffer (and its old CoW region slot is retired
    /// after the word); its region slot for one that does, made already
    /// ([`HostHeap::region_make_and_publish`]); without a region, the slot itself.
    fn say_slot(&self, index: u32, word: u32) {
        let not_buffer = word == victory_shader::emit::SLOT_NOT_BUFFER;
        let null = victory_shader::emit::null_buffer_slot();
        let at = match &self.region {
            _ if not_buffer => null,
            Some(region) => region
                .of
                .get(index as usize)
                .map(|r| r.load(std::sync::atomic::Ordering::Acquire))
                .filter(|&r| r != 0)
                .map_or(null, |r| region.base + r - 1),
            None => index,
        };
        self.write_stride_entry(index, word, at);
        if not_buffer {
            self.region_release(index);
        }
    }

    /// Copy-on-write buffer publish for title slot `index` (called with the
    /// slot's lock held): allocates a fresh unused slot from the 16-way sharded
    /// buffer-only region, populates BOTH `index` and `new_slot` via lock-free
    /// thread-local `LocalDescCache` + a single 2-descriptor `CopyDescriptors`
    /// call (falling back to `try_make_cached` / `make_into`), atomically
    /// publishes `(word, new_slot)` into `SLOT_STRIDES`, and batch-retires the
    /// previous region slot.
    fn region_make_and_publish(&self, index: u32, view: &View, word: u32) -> Option<Kept> {
        let Some(region) = &self.region else {
            let kept = make(view, self.cpu(index));
            return kept;
        };
        let Some(of) = region.of.get(index as usize) else {
            let kept = make(view, self.cpu(index));
            self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
            return kept;
        };
        use std::sync::atomic::Ordering::Relaxed;
        let Some(new_off) = region.alloc(index) else {
            REGION_STATS[1].fetch_add(1, Relaxed);
            let kept = make(view, self.cpu(index));
            // Keep the normal table descriptor and retry its bindless mirror.
            self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
            if kept.as_ref().is_some_and(Option::is_some) {
                region.retry(index);
            }
            return kept;
        };
        region.pending.clear(index);
        REGION_STATS[0].fetch_add(1, Relaxed);
        let new_slot = region.base + new_off;
        // Resolve via lock-free LocalDescCache first (1 CopyDescriptors(2) call,
        // zero global shard mutex), then shared CpuDescCache, then `make_into`.
        let local_res = if !self.sampler && desc_cache_on() && desc_batch_on() {
            let mut batch = CopyBatch::new();
            let r = self.try_make_local_pair(index, new_slot, view, &mut batch);
            batch.flush();
            r
        } else {
            None
        };
        let kept = match local_res {
            Some(Some(KeptHit::New(k))) => Some(k),
            Some(Some(KeptHit::Same)) => unreachable!(),
            Some(None) => None,
            None => match self.try_make_cached(index, Some(new_slot), view, None) {
                Some(Some(KeptHit::New(k))) => Some(k),
                Some(Some(KeptHit::Same)) => unreachable!(),
                Some(None) => None,
                None => make_into(view, self.cpu(index), Some(self.cpu(new_slot))),
            },
        };
        if kept.is_none() {
            null_for(view, self.cpu(new_slot));
        }
        // Keep the host resource alive on `new_slot` until this slot is retired.
        let _prev = self.kept.swap(new_slot, kept.as_ref().and_then(Clone::clone));
        // Publish `(word, new_slot)` atomically before retiring the old slot.
        self.write_stride_entry(index, word, new_slot);
        let old_r = of.swap(new_off + 1, std::sync::atomic::Ordering::AcqRel);
        if old_r != 0 {
            let old_off = old_r - 1;
            let old_res = self.kept.swap(region.base + old_off, None);
            region.retire_offset(old_off, old_res);
        }
        kept
    }

    /// Lock-free thread-local cached lookup that populates BOTH `index` and
    /// `extra` via ONE `CopyBatch` (single `ID3D12Device::CopyDescriptors` call
    /// of 2 descriptors on hit). Used by `region_make_and_publish`.
    fn try_make_local_pair(
        &self,
        index: u32,
        extra: u32,
        view: &View,
        batch: &mut CopyBatch,
    ) -> Option<Option<KeptHit>> {
        #[cfg(feature = "diagnostics")]
        if crate::capture::making() {
            return None;
        }
        let host = host()?;
        let device_raw = windows::core::Interface::as_raw(&host.device) as usize;
        LOCAL_DESC_CACHE.with(|cell| {
            let mut opt = cell.borrow_mut();
            let need_init = match opt.as_ref() {
                Some(c) => c.device_raw != device_raw || c.step != self.step,
                None => true,
            };
            if need_init {
                *opt = LocalDescCache::new(&host.device, self.step);
            }
            let cache = opt.as_mut()?;
            match view {
                View::Placed(unordered, resource, desc) if resource[0] == 1 => {
                    let len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                    if len == 0 {
                        return None;
                    }
                    let key = DescCacheKey::PlacedBuf {
                        unordered: *unordered,
                        resource: *resource,
                        desc: *desc,
                    };
                    let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                    let epoch = crate::shadow::buffers_epoch();
                    let cached_cpu = cache.cpu(slot as u32);
                    let entry = &mut cache.entries[slot];
                    if entry.buffers_epoch == epoch
                        && entry.key == key
                        && let DescCacheOwner::Shadow(w) = &entry.owner
                        && let Some(shadow) = w.upgrade()
                    {
                        batch.push(self.cpu(index), cached_cpu);
                        batch.push(self.cpu(extra), cached_cpu);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&shadow.buffer, None)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                    let made = if *unordered {
                        buffer_uav_with_weak(address, len, uav_desc(words), self.cpu(index), Some(cached_cpu), None)
                    } else {
                        buffer_srv_with_weak(address, len, srv_desc(words), self.cpu(index), Some(cached_cpu), None)
                    };
                    match made {
                        Some((hit, weak)) => {
                            batch.push(self.cpu(extra), cached_cpu);
                            entry.key = key;
                            entry.buffers_epoch = epoch;
                            entry.owner = DescCacheOwner::Shadow(weak);
                            Some(Some(hit))
                        }
                        None => Some(None),
                    }
                }
                View::Shader(res, Some(words)) => {
                    let res_ptr = *res as crate::object::This;
                    if crate::resource::host_resource(res_ptr).is_some() {
                        return None;
                    }
                    let Some((data, len)) = crate::resource::buffer_bytes(res_ptr) else {
                        return Some(None);
                    };
                    let address = data as u64;
                    let key = DescCacheKey::ObjBuf {
                        unordered: false,
                        address,
                        len,
                        desc: *words,
                    };
                    let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                    let epoch = crate::shadow::buffers_epoch();
                    let cached_cpu = cache.cpu(slot as u32);
                    let entry = &mut cache.entries[slot];
                    if entry.buffers_epoch == epoch
                        && entry.key == key
                        && let DescCacheOwner::Shadow(w) = &entry.owner
                        && let Some(shadow) = w.upgrade()
                    {
                        batch.push(self.cpu(index), cached_cpu);
                        batch.push(self.cpu(extra), cached_cpu);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&shadow.buffer, None)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    match buffer_srv_with_weak(address, len, srv_desc(words), self.cpu(index), Some(cached_cpu), None) {
                        Some((hit, weak)) => {
                            batch.push(self.cpu(extra), cached_cpu);
                            entry.key = key;
                            entry.buffers_epoch = epoch;
                            entry.owner = DescCacheOwner::Shadow(weak);
                            Some(Some(hit))
                        }
                        None => Some(None),
                    }
                }
                View::Unordered(res, _, Some(words)) => {
                    let res_ptr = *res as crate::object::This;
                    if crate::resource::host_resource(res_ptr).is_some() {
                        return None;
                    }
                    let Some((data, len)) = crate::resource::buffer_bytes(res_ptr) else {
                        return Some(None);
                    };
                    let address = data as u64;
                    let key = DescCacheKey::ObjBuf {
                        unordered: true,
                        address,
                        len,
                        desc: *words,
                    };
                    let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                    let epoch = crate::shadow::buffers_epoch();
                    let cached_cpu = cache.cpu(slot as u32);
                    let entry = &mut cache.entries[slot];
                    if entry.buffers_epoch == epoch
                        && entry.key == key
                        && let DescCacheOwner::Shadow(w) = &entry.owner
                        && let Some(shadow) = w.upgrade()
                    {
                        batch.push(self.cpu(index), cached_cpu);
                        batch.push(self.cpu(extra), cached_cpu);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&shadow.buffer, None)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    match buffer_uav_with_weak(address, len, uav_desc(words), self.cpu(index), Some(cached_cpu), None) {
                        Some((hit, weak)) => {
                            batch.push(self.cpu(extra), cached_cpu);
                            entry.key = key;
                            entry.buffers_epoch = epoch;
                            entry.owner = DescCacheOwner::Shadow(weak);
                            Some(Some(hit))
                        }
                        None => Some(None),
                    }
                }
                _ => None,
            }
        })
    }

    /// Restore buffer mirrors that fell back to null while the region was full.
    /// The title slot already holds the table descriptor, so only write into a
    /// fresh region slot and publish it after the resource is kept alive.
    pub(crate) fn recover_region_buffers(&self, handle: impl Fn(u32) -> Option<u64>) {
        let Some(region) = &self.region else {
            return;
        };
        let pending = region.retries();
        if pending.is_empty() {
            return;
        }
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let _writing = self.slot_write();
        for index in pending {
            let Some(handle) = handle(index) else {
                continue;
            };
            let _slot = self.slot(index);
            // SAFETY: the caller supplies a live title descriptor slot for this heap.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag != VIEW_TAG || key == 0 || key != self.made_key(index) || self.region_has(index)
                || !self.kept.any(index)
            {
                continue;
            }
            let Some(view) = view_at(i, generation) else {
                continue;
            };
            let word = slot_word(Some(&view));
            if word == victory_shader::emit::SLOT_NOT_BUFFER {
                continue;
            }
            let Some(offset) = region.alloc(index) else {
                region.retry(index);
                continue;
            };
            let slot = region.base + offset;
            let Some(Some(kept)) = make(&view, self.cpu(slot)) else {
                region.return_unused(offset);
                region.retry(index);
                continue;
            };
            let _previous = self.kept.swap(slot, Some(kept));
            self.write_stride_entry(index, word, slot);
            region.of[index as usize].store(offset + 1, Release);
            self.shown[index as usize].store(key, Release);
            self.changed.set(index);
            REGION_STATS[0].fetch_add(1, Relaxed);
            REGION_STATS[2].fetch_add(1, Relaxed);
        }
    }

    /// Whether title slot `index` currently has a published region slot (or no
    /// region is in use).
    fn region_has(&self, index: u32) -> bool {
        match &self.region {
            None => true,
            Some(region) => region
                .of
                .get(index as usize)
                .is_some_and(|r| r.load(std::sync::atomic::Ordering::Acquire) != 0),
        }
    }

    /// Retires title slot `index`'s current region slot (if any) once
    /// `SLOT_STRIDES[index]` no longer points to it.
    fn region_release(&self, index: u32) {
        let Some(region) = &self.region else {
            return;
        };
        let Some(of) = region.of.get(index as usize) else {
            return;
        };
        region.pending.clear(index);
        let old_r = of.swap(0, std::sync::atomic::Ordering::AcqRel);
        if old_r != 0 {
            let old_off = old_r - 1;
            let old_res = self.kept.swap(region.base + old_off, None);
            region.retire_offset(old_off, old_res);
        }
    }

    /// What the table of strides says of slot `index` (tests).
    #[cfg(test)]
    pub(crate) fn said(&self, index: u32) -> Option<u32> {
        let (_, _, data) = self.strides.as_ref()?;
        let entry = index as usize * victory_shader::emit::SLOT_WORDS as usize;
        // SAFETY: inside the mapping (an index of this heap).
        Some(unsafe { (*data as *const u32).add(entry).read_volatile() })
    }

    /// Where the table of strides says a shader reads slot `index`'s
    /// buffer (tests).
    #[cfg(test)]
    pub(crate) fn said_at(&self, index: u32) -> Option<u32> {
        let (_, _, data) = self.strides.as_ref()?;
        let entry = index as usize * victory_shader::emit::SLOT_WORDS as usize;
        // SAFETY: inside the mapping (an index of this heap).
        Some(unsafe { (*data as *const u32).add(entry + 1).read_volatile() })
    }

    /// The first slot of the buffer-only region, if there is one (tests).
    #[cfg(test)]
    pub(crate) fn region_base(&self) -> Option<u32> {
        self.region.as_ref().map(Region::base)
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut bits = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let given = bits.clear_range(at as usize, n as usize);
        if given > 0 {
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    /// Tries to satisfy `view` via the per-`HostHeap` CPU-only descriptor cache
    /// (`CopyDescriptorsSimple`), populating `index` (and optionally `extra`).
    /// Returns:
    /// - `None`: view kind not eligible for cache (caller falls back to `make_into_checked`).
    /// - `Some(Some(hit))`: descriptor written (from cache or freshly built & cached).
    /// - `Some(None)`: view creation failed / refused (caller should write null).
    fn try_make_cached(
        &self,
        index: u32,
        extra: Option<u32>,
        view: &View,
        cur_raw: Option<usize>,
    ) -> Option<Option<KeptHit>> {
        let cache = self.desc_cache.as_ref()?;
        #[cfg(feature = "diagnostics")]
        if crate::capture::making() {
            return None;
        }
        // Unwrap placed textures (`View::Placed` texture -> `View::Shader`) once.
        let placed_tex = if matches!(view, View::Placed(_, r, _) if r[0] != 1) {
            placed_texture(view)
        } else {
            None
        };
        let eff = placed_tex.as_ref().unwrap_or(view);
        let host = host()?;

        match eff {
            View::Placed(unordered, resource, desc) if resource[0] == 1 => {
                let len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                if len == 0 {
                    return None;
                }
                let key = DescCacheKey::PlacedBuf {
                    unordered: *unordered,
                    resource: *resource,
                    desc: *desc,
                };
                let slot = CpuDescCache::hash_key(&key);
                let shard_idx = slot / DESC_CACHE_PER_SHARD;
                let local_idx = slot & (DESC_CACHE_PER_SHARD - 1);
                let epoch = crate::shadow::buffers_epoch();
                let cached_cpu = cache.cpu(slot as u32);
                let mut shard = cache.shards[shard_idx].lock().unwrap_or_else(|e| e.into_inner());
                let entry = &mut shard[local_idx];
                if entry.buffers_epoch == epoch
                    && entry.key == key
                    && let DescCacheOwner::Shadow(w) = &entry.owner
                    && let Some(shadow) = w.upgrade()
                {
                    // SAFETY: `cached_cpu` is in a live CPU-only heap; targets are in `self`.
                    unsafe {
                        host.device.CopyDescriptorsSimple(
                            1,
                            self.cpu(index),
                            cached_cpu,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                        if let Some(ex) = extra {
                            host.device.CopyDescriptorsSimple(
                                1,
                                self.cpu(ex),
                                cached_cpu,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    drop(shard);
                    DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Some(Some(kept_hit(&shadow.buffer, cur_raw)));
                }
                DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                let made = if *unordered {
                    buffer_uav_with_weak(address, len, uav_desc(words), self.cpu(index), Some(cached_cpu), cur_raw)
                } else {
                    buffer_srv_with_weak(address, len, srv_desc(words), self.cpu(index), Some(cached_cpu), cur_raw)
                };
                match made {
                    Some((hit, weak)) => {
                        if let Some(ex) = extra {
                            // SAFETY: `cached_cpu` was just populated above.
                            unsafe {
                                host.device.CopyDescriptorsSimple(
                                    1,
                                    self.cpu(ex),
                                    cached_cpu,
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                );
                            }
                        }
                        entry.key = key;
                        entry.buffers_epoch = epoch;
                        entry.owner = DescCacheOwner::Shadow(weak);
                        drop(shard);
                        Some(Some(hit))
                    }
                    None => {
                        drop(shard);
                        Some(None)
                    }
                }
            }
            View::Shader(res, desc) => {
                let res_ptr = *res as crate::object::This;
                if let Some(tex_arc) = crate::resource::host_copy(res_ptr) {
                    let first_shown = crate::resource::first_shown(res_ptr).unwrap_or(0);
                    let tex_key = std::sync::Arc::as_ptr(&tex_arc) as usize;
                    let key = DescCacheKey::TexSrv {
                        tex_arc: tex_key,
                        first_shown,
                        desc: *desc,
                    };
                    let slot = CpuDescCache::hash_key(&key);
                    let shard_idx = slot / DESC_CACHE_PER_SHARD;
                    let local_idx = slot & (DESC_CACHE_PER_SHARD - 1);
                    let cached_cpu = cache.cpu(slot as u32);
                    let mut shard = cache.shards[shard_idx].lock().unwrap_or_else(|e| e.into_inner());
                    let entry = &mut shard[local_idx];
                    if entry.key == key
                        && let DescCacheOwner::Texture(w) = &entry.owner
                        && let Some(alive) = w.upgrade()
                        && std::sync::Arc::ptr_eq(&alive, &tex_arc)
                    {
                        // SAFETY: `cached_cpu` is in a live CPU-only heap and `tex_arc` is live.
                        unsafe {
                            host.device.CopyDescriptorsSimple(
                                1,
                                self.cpu(index),
                                cached_cpu,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                            if let Some(ex) = extra {
                                host.device.CopyDescriptorsSimple(
                                    1,
                                    self.cpu(ex),
                                    cached_cpu,
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                );
                            }
                        }
                        drop(shard);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&tex_arc.texture, cur_raw)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // Build SRV into both `self.cpu(index)` and `cached_cpu`.
                    // SAFETY: live texture resource.
                    let own_desc = unsafe { tex_arc.texture.GetDesc() };
                    let mut d = desc.as_ref().map(srv_desc);
                    if !fits_desc(&own_desc, d.as_mut().map(|x| &mut x.Format), false) {
                        drop(shard);
                        return Some(None);
                    }
                    if first_shown > 0 {
                        let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: own_desc.Format,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: 5768,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: u32::MAX,
                                    PlaneSlice: 0,
                                    ResourceMinLODClamp: 0.0,
                                },
                            },
                        };
                        crate::tiles::show_from(d.get_or_insert(whole), first_shown, u32::from(own_desc.MipLevels));
                    }
                    // SAFETY: live texture and descriptor heap slots.
                    unsafe {
                        host.device.CreateShaderResourceView(
                            &tex_arc.texture,
                            d.as_ref().map(std::ptr::from_ref),
                            self.cpu(index),
                        );
                        host.device.CreateShaderResourceView(
                            &tex_arc.texture,
                            d.as_ref().map(std::ptr::from_ref),
                            cached_cpu,
                        );
                        if let Some(ex) = extra {
                            host.device.CopyDescriptorsSimple(
                                1,
                                self.cpu(ex),
                                cached_cpu,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    entry.key = key;
                    entry.buffers_epoch = 0;
                    entry.owner = DescCacheOwner::Texture(std::sync::Arc::downgrade(&tex_arc));
                    drop(shard);
                    Some(Some(kept_hit(&tex_arc.texture, cur_raw)))
                } else if let (Some((data, len)), Some(words)) =
                    (crate::resource::buffer_bytes(res_ptr), desc.as_ref())
                {
                    let address = data as u64;
                    let key = DescCacheKey::ObjBuf {
                        unordered: false,
                        address,
                        len,
                        desc: *words,
                    };
                    let slot = CpuDescCache::hash_key(&key);
                    let shard_idx = slot / DESC_CACHE_PER_SHARD;
                    let local_idx = slot & (DESC_CACHE_PER_SHARD - 1);
                    let epoch = crate::shadow::buffers_epoch();
                    let cached_cpu = cache.cpu(slot as u32);
                    let mut shard = cache.shards[shard_idx].lock().unwrap_or_else(|e| e.into_inner());
                    let entry = &mut shard[local_idx];
                    if entry.buffers_epoch == epoch
                        && entry.key == key
                        && let DescCacheOwner::Shadow(w) = &entry.owner
                        && let Some(shadow) = w.upgrade()
                    {
                        unsafe {
                            host.device.CopyDescriptorsSimple(
                                1,
                                self.cpu(index),
                                cached_cpu,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                            if let Some(ex) = extra {
                                host.device.CopyDescriptorsSimple(
                                    1,
                                    self.cpu(ex),
                                    cached_cpu,
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                );
                            }
                        }
                        drop(shard);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&shadow.buffer, cur_raw)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    match buffer_srv_with_weak(address, len, srv_desc(words), self.cpu(index), Some(cached_cpu), cur_raw) {
                        Some((hit, weak)) => {
                            if let Some(ex) = extra {
                                unsafe {
                                    host.device.CopyDescriptorsSimple(
                                        1,
                                        self.cpu(ex),
                                        cached_cpu,
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                    );
                                }
                            }
                            entry.key = key;
                            entry.buffers_epoch = epoch;
                            entry.owner = DescCacheOwner::Shadow(weak);
                            drop(shard);
                            Some(Some(hit))
                        }
                        None => {
                            drop(shard);
                            Some(None)
                        }
                    }
                } else {
                    Some(None)
                }
            }
            View::Unordered(res, _, Some(words)) => {
                let res_ptr = *res as crate::object::This;
                // Only cache buffer UAVs here (texture UAVs may use depth twins).
                if crate::resource::host_resource(res_ptr).is_some() {
                    return None;
                }
                let Some((data, len)) = crate::resource::buffer_bytes(res_ptr) else {
                    return Some(None);
                };
                let address = data as u64;
                let key = DescCacheKey::ObjBuf {
                    unordered: true,
                    address,
                    len,
                    desc: *words,
                };
                let slot = CpuDescCache::hash_key(&key);
                let shard_idx = slot / DESC_CACHE_PER_SHARD;
                let local_idx = slot & (DESC_CACHE_PER_SHARD - 1);
                let epoch = crate::shadow::buffers_epoch();
                let cached_cpu = cache.cpu(slot as u32);
                let mut shard = cache.shards[shard_idx].lock().unwrap_or_else(|e| e.into_inner());
                let entry = &mut shard[local_idx];
                if entry.buffers_epoch == epoch
                    && entry.key == key
                    && let DescCacheOwner::Shadow(w) = &entry.owner
                    && let Some(shadow) = w.upgrade()
                {
                    unsafe {
                        host.device.CopyDescriptorsSimple(
                            1,
                            self.cpu(index),
                            cached_cpu,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                        if let Some(ex) = extra {
                            host.device.CopyDescriptorsSimple(
                                1,
                                self.cpu(ex),
                                cached_cpu,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    drop(shard);
                    DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Some(Some(kept_hit(&shadow.buffer, cur_raw)));
                }
                DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                match buffer_uav_with_weak(address, len, uav_desc(words), self.cpu(index), Some(cached_cpu), cur_raw) {
                    Some((hit, weak)) => {
                        if let Some(ex) = extra {
                            unsafe {
                                host.device.CopyDescriptorsSimple(
                                    1,
                                    self.cpu(ex),
                                    cached_cpu,
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                );
                            }
                        }
                        entry.key = key;
                        entry.buffers_epoch = epoch;
                        entry.owner = DescCacheOwner::Shadow(weak);
                        drop(shard);
                        Some(Some(hit))
                    }
                    None => {
                        drop(shard);
                        Some(None)
                    }
                }
            }
            _ => None,
        }
    }

    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let cur_raw = self.kept.raw(index);
        if let Some(res) = self.try_make_cached(index, None, view, cur_raw) {
            match res {
                Some(KeptHit::Same) => {}
                Some(KeptHit::New(kept)) => self.keep(index, kept),
                None => {
                    null_for(view, self.cpu(index));
                    if cur_raw.is_some() {
                        self.keep(index, None);
                    }
                }
            }
            return;
        }
        match make_into_checked(view, self.cpu(index), None, cur_raw) {
            Some(KeptHit::Same) => {}
            Some(KeptHit::New(kept)) => self.keep(index, kept),
            None => {
                null_for(view, self.cpu(index));
                if cur_raw.is_some() {
                    self.keep(index, None);
                }
            }
        }
    }

    /// Lock-free thread-local cached variant of [`HostHeap::make_at`] that
    /// queues cache-hit copies into `batch` so an entire fresh descriptor table
    /// flushes in ONE `ID3D12Device::CopyDescriptors` call.
    pub(crate) fn make_at_batched(&self, index: u32, view: &View, batch: &mut CopyBatch) {
        if self.sampler || !desc_cache_on() || !desc_batch_on() {
            self.make_at(index, view);
            return;
        }
        #[cfg(feature = "diagnostics")]
        if crate::capture::making() {
            self.make_at(index, view);
            return;
        }
        let cur_raw = self.kept.raw(index);
        if let Some(res) = self.try_make_local_batched(index, view, cur_raw, batch) {
            match res {
                Some(KeptHit::Same) => {}
                Some(KeptHit::New(kept)) => self.keep(index, kept),
                None => {
                    null_for(view, self.cpu(index));
                    if cur_raw.is_some() {
                        self.keep(index, None);
                    }
                }
            }
            return;
        }
        match make_into_checked(view, self.cpu(index), None, cur_raw) {
            Some(KeptHit::Same) => {}
            Some(KeptHit::New(kept)) => self.keep(index, kept),
            None => {
                null_for(view, self.cpu(index));
                if cur_raw.is_some() {
                    self.keep(index, None);
                }
            }
        }
    }

    fn try_make_local_batched(
        &self,
        index: u32,
        view: &View,
        cur_raw: Option<usize>,
        batch: &mut CopyBatch,
    ) -> Option<Option<KeptHit>> {
        let host = host()?;
        let placed_tex = if matches!(view, View::Placed(_, r, _) if r[0] != 1) {
            placed_texture(view)
        } else {
            None
        };
        let eff = placed_tex.as_ref().unwrap_or(view);
        let device_raw = windows::core::Interface::as_raw(&host.device) as usize;

        LOCAL_DESC_CACHE.with(|cell| {
            let mut opt = cell.borrow_mut();
            let need_init = match opt.as_ref() {
                Some(c) => c.device_raw != device_raw || c.step != self.step,
                None => true,
            };
            if need_init {
                batch.flush();
                *opt = LocalDescCache::new(&host.device, self.step);
            }
            let cache = opt.as_mut()?;

            match eff {
                View::Placed(unordered, resource, desc) if resource[0] == 1 => {
                    let len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                    if len == 0 {
                        return None;
                    }
                    let key = DescCacheKey::PlacedBuf {
                        unordered: *unordered,
                        resource: *resource,
                        desc: *desc,
                    };
                    let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                    let epoch = crate::shadow::buffers_epoch();
                    let cached_cpu = cache.cpu(slot as u32);
                    let entry = &mut cache.entries[slot];
                    if entry.buffers_epoch == epoch
                        && entry.key == key
                        && let DescCacheOwner::Shadow(w) = &entry.owner
                        && let Some(shadow) = w.upgrade()
                    {
                        batch.push(self.cpu(index), cached_cpu);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&shadow.buffer, cur_raw)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    batch.flush_if_src(cached_cpu);
                    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                    let made = if *unordered {
                        buffer_uav_with_weak(address, len, uav_desc(words), self.cpu(index), Some(cached_cpu), cur_raw)
                    } else {
                        buffer_srv_with_weak(address, len, srv_desc(words), self.cpu(index), Some(cached_cpu), cur_raw)
                    };
                    match made {
                        Some((hit, weak)) => {
                            entry.key = key;
                            entry.buffers_epoch = epoch;
                            entry.owner = DescCacheOwner::Shadow(weak);
                            Some(Some(hit))
                        }
                        None => Some(None),
                    }
                }
                View::Shader(res, desc) => {
                    let res_ptr = *res as crate::object::This;
                    if let Some(tex_arc) = crate::resource::host_copy(res_ptr) {
                        let first_shown = crate::resource::first_shown(res_ptr).unwrap_or(0);
                        let tex_key = std::sync::Arc::as_ptr(&tex_arc) as usize;
                        let key = DescCacheKey::TexSrv {
                            tex_arc: tex_key,
                            first_shown,
                            desc: *desc,
                        };
                        let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                        let cached_cpu = cache.cpu(slot as u32);
                        let entry = &mut cache.entries[slot];
                        if entry.key == key
                            && let DescCacheOwner::Texture(w) = &entry.owner
                            && let Some(alive) = w.upgrade()
                            && std::sync::Arc::ptr_eq(&alive, &tex_arc)
                        {
                            batch.push(self.cpu(index), cached_cpu);
                            DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            return Some(Some(kept_hit(&tex_arc.texture, cur_raw)));
                        }
                        DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        batch.flush_if_src(cached_cpu);
                        let own_desc = unsafe { tex_arc.texture.GetDesc() };
                        let mut d = desc.as_ref().map(srv_desc);
                        if !fits_desc(&own_desc, d.as_mut().map(|x| &mut x.Format), false) {
                            return Some(None);
                        }
                        if first_shown > 0 {
                            let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: own_desc.Format,
                                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                Shader4ComponentMapping: 5768,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Texture2D: D3D12_TEX2D_SRV {
                                        MostDetailedMip: 0,
                                        MipLevels: u32::MAX,
                                        PlaneSlice: 0,
                                        ResourceMinLODClamp: 0.0,
                                    },
                                },
                            };
                            crate::tiles::show_from(d.get_or_insert(whole), first_shown, u32::from(own_desc.MipLevels));
                        }
                        unsafe {
                            host.device.CreateShaderResourceView(
                                &tex_arc.texture,
                                d.as_ref().map(std::ptr::from_ref),
                                self.cpu(index),
                            );
                            host.device.CreateShaderResourceView(
                                &tex_arc.texture,
                                d.as_ref().map(std::ptr::from_ref),
                                cached_cpu,
                            );
                        }
                        entry.key = key;
                        entry.buffers_epoch = 0;
                        entry.owner = DescCacheOwner::Texture(std::sync::Arc::downgrade(&tex_arc));
                        Some(Some(kept_hit(&tex_arc.texture, cur_raw)))
                    } else if let (Some((data, len)), Some(words)) =
                        (crate::resource::buffer_bytes(res_ptr), desc.as_ref())
                    {
                        let address = data as u64;
                        let key = DescCacheKey::ObjBuf {
                            unordered: false,
                            address,
                            len,
                            desc: *words,
                        };
                        let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                        let epoch = crate::shadow::buffers_epoch();
                        let cached_cpu = cache.cpu(slot as u32);
                        let entry = &mut cache.entries[slot];
                        if entry.buffers_epoch == epoch
                            && entry.key == key
                            && let DescCacheOwner::Shadow(w) = &entry.owner
                            && let Some(shadow) = w.upgrade()
                        {
                            batch.push(self.cpu(index), cached_cpu);
                            DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            return Some(Some(kept_hit(&shadow.buffer, cur_raw)));
                        }
                        DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        batch.flush_if_src(cached_cpu);
                        match buffer_srv_with_weak(address, len, srv_desc(words), self.cpu(index), Some(cached_cpu), cur_raw) {
                            Some((hit, weak)) => {
                                entry.key = key;
                                entry.buffers_epoch = epoch;
                                entry.owner = DescCacheOwner::Shadow(weak);
                                Some(Some(hit))
                            }
                            None => Some(None),
                        }
                    } else {
                        Some(None)
                    }
                }
                View::Unordered(res, _, Some(words)) => {
                    let res_ptr = *res as crate::object::This;
                    if crate::resource::host_resource(res_ptr).is_some() {
                        return None;
                    }
                    let Some((data, len)) = crate::resource::buffer_bytes(res_ptr) else {
                        return Some(None);
                    };
                    let address = data as u64;
                    let key = DescCacheKey::ObjBuf {
                        unordered: true,
                        address,
                        len,
                        desc: *words,
                    };
                    let slot = CpuDescCache::hash_key(&key) & (LOCAL_DESC_CACHE_SLOTS - 1);
                    let epoch = crate::shadow::buffers_epoch();
                    let cached_cpu = cache.cpu(slot as u32);
                    let entry = &mut cache.entries[slot];
                    if entry.buffers_epoch == epoch
                        && entry.key == key
                        && let DescCacheOwner::Shadow(w) = &entry.owner
                        && let Some(shadow) = w.upgrade()
                    {
                        batch.push(self.cpu(index), cached_cpu);
                        DESC_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(Some(kept_hit(&shadow.buffer, cur_raw)));
                    }
                    DESC_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    batch.flush_if_src(cached_cpu);
                    match buffer_uav_with_weak(address, len, uav_desc(words), self.cpu(index), Some(cached_cpu), cur_raw) {
                        Some((hit, weak)) => {
                            entry.key = key;
                            entry.buffers_epoch = epoch;
                            entry.owner = DescCacheOwner::Shadow(weak);
                            Some(Some(hit))
                        }
                        None => Some(None),
                    }
                }
                _ => None,
            }
        })
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        if self.kept.any(index) {
            self.keep(index, None);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        // A running submission may still read the old resource through
        // this slot.
        let new = resource.as_ref().map(|r| windows::core::Interface::as_raw(r) as usize);
        if let Some(old) = self.kept.swap(index, resource) {
            if new == Some(windows::core::Interface::as_raw(&old) as usize) {
                // Held by the slot all the same.
                return;
            }
            LET_GO.with(|l| match &mut *l.borrow_mut() {
                Some(all) => all.push(old),
                None => crate::host::retire(old),
            });
        }
    }

    /// Like [`HostHeap::keep`], skipping COM AddRef/Release when `index`
    /// already holds `resource`.
    fn keep_ref(&self, index: u32, resource: &ID3D12Resource) {
        let raw = windows::core::Interface::as_raw(resource) as usize;
        if self.kept.raw(index) == Some(raw) {
            return;
        }
        self.keep(index, Some(resource.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index))
        };
        self.keep_ref(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        if self.kept.any(index) {
            self.keep(index, None);
        }
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        self.keep_ref(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        if gpu == 0 || !gpu.is_multiple_of(256) || !(1..=65536).contains(&size) {
            return null_for(&View::Constant(0, 0), self.cpu(index));
        }
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: size.next_multiple_of(256),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// For every record of one changed page of the title's heap
    /// (`super::sync_heaps`: the title copies records into its heap as
    /// bytes): [`HostHeap::mirror`], if the record's bytes are not the ones
    /// this last saw there. Title slots `slots`, the record of slot `i` at
    /// title address `start + i * step`, and `page` the bytes read from
    /// title address `from` on (through the kernel, which fails on a page
    /// the title unmapped meanwhile where a read in place would fault).
    /// Returns the records looked at and those mirrored. Several threads
    /// may be here with different pages.
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    ///
    /// A slot draws read through a table lately is left to its draws, as
    /// the passes over slots picked by index leave it
    /// (`texture_slots_remapped`, `slots_written_under`): the title writes
    /// its per-draw tables into the same heap every frame, and each draw
    /// makes what its table shows in a slot of its own. Asked before the
    /// record is looked at: two thirds of the records are such
    /// (`VICTORY_HEAP_SYNC_TABLES=1`: they are mirrored too).
    pub(crate) fn mirror_copied_page(
        &self,
        slots: std::ops::Range<u64>,
        (start, step): (u64, u64),
        from: usize,
        page: &[u8],
    ) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let (frame, tables) = (crate::frame::current(), sync_tables());
        let copied = self
            .copied
            .get_or_init(|| (0..self.count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect());
        static CHUNK_HASH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_chunk_hash = step == 32
            && *CHUNK_HASH_ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_CHUNK_HASH").is_none_or(|v| v != "0"));
        let chunk_hashes = use_chunk_hash.then(|| {
            self.chunk_hashes.get_or_init(|| {
                (0..self.count.div_ceil(128))
                    .map(|_| {
                        (
                            std::sync::atomic::AtomicU64::new(0),
                            std::sync::atomic::AtomicU64::new(0),
                        )
                    })
                    .collect()
            })
        });
        let hash_4k = |bytes: &[u8]| -> u64 {
            const K1: u64 = 0x517c_c1b7_2722_0a95;
            const K2: u64 = 0x9e37_79b9_7f4a_7c15;
            let (mut h0, mut h1, mut h2, mut h3) = (K1, K2, K1 ^ K2, 0x243f_6a88_85a3_08d3u64);
            let mut ptr = bytes.as_ptr();
            let mut rem = bytes.len() / 32;
            while rem > 0 {
                // SAFETY: `bytes.len() == 4096`, aligned loop of 128 x 32 bytes.
                let [a, b, c, d] = unsafe { ptr.cast::<[u64; 4]>().read_unaligned() };
                h0 = (h0 ^ a).wrapping_mul(K1).rotate_left(13);
                h1 = (h1 ^ b).wrapping_mul(K2).rotate_left(17);
                h2 = (h2 ^ c).wrapping_mul(K1).rotate_left(23);
                h3 = (h3 ^ d).wrapping_mul(K2).rotate_left(29);
                // SAFETY: advancing within `bytes`.
                ptr = unsafe { ptr.add(32) };
                rem -= 1;
            }
            ((h0 ^ h1.rotate_left(7)) ^ (h2.rotate_left(19) ^ h3.rotate_left(31))).wrapping_mul(K1) | 1
        };
        let (mut looked, mut mirrored, mut tabled) = (0u64, 0u64, 0u64);
        let mut let_go_on = false;
        let mut writing_guard: Option<crate::host::SlotWrite> = None;
        let mut index = slots.start;
        while index < slots.end {
            // Fast 4 KiB chunk-level skip (128 x 32-byte slots): when a 64 KiB guarded
            // heap page is dirtied by writing only a few slots, skip the ~15 untouched
            // 4 KiB chunks in ~150 ns each instead of scanning all 2,048 slots.
            let mut chunk_end = slots.end;
            let mut active_chunk: Option<(usize, u64)> = None;
            if let Some(hashes) = chunk_hashes
                && index % 128 == 0
                && index + 128 <= slots.end
            {
                let handle = start + index * 32;
                if let Some(at) = (handle as usize).checked_sub(from)
                    && let Some(chunk_bytes) = page.get(at..at + 4096)
                {
                    let cidx = (index / 128) as usize;
                    if let Some(slot_pair) = hashes.get(cidx) {
                        let ch = hash_4k(chunk_bytes);
                        if slot_pair.0.load(std::sync::atomic::Ordering::Acquire) == ch
                            && frame <= slot_pair.1.load(Relaxed)
                        {
                            index += 128;
                            continue;
                        }
                        chunk_end = index + 128;
                        active_chunk = Some((cidx, ch));
                    }
                }
            }
            let mut chunk_valid_until = u64::MAX;
            while index < chunk_end {
                let handle = start + index * step;
                let cur_idx = index;
                index += 1;
                // A record that straddles the range's ends is left to the
                // range that holds its first byte.
                let Some(at) = (handle as usize).checked_sub(from) else {
                    continue;
                };
                let Some(record) = page.get(at..at + step as usize) else {
                    continue;
                };
                looked += 1;
                // None past the host heap's slots.
                let Some(last) = copied.get(cur_idx as usize) else {
                    continue;
                };
                // Left to its draws, and looked at again once its `TABLED_FRAMES`
                // window expires (or immediately if any byte in this 4 KiB chunk changes).
                if !tables
                    && let Some(until) = self.tabled_until(cur_idx as u32, frame)
                {
                    chunk_valid_until = chunk_valid_until.min(until);
                    tabled += 1;
                    continue;
                }
                let was = last.load(Relaxed);
                // Fast 4-word zero check before hashing: avoids `record_print` on untouched slots.
                if was == 0 && record.len() == 32 {
                    // SAFETY: `record.len() == 32`.
                    let [w0, w1, w2, w3] = unsafe { record.as_ptr().cast::<[u64; 4]>().read_unaligned() };
                    if (w0 | w1 | w2 | w3) == 0 {
                        continue;
                    }
                }
                // Fast VIEW_TAG + shown check BEFORE `record_print`: if this host slot
                // already displays the exact record now in title memory, skip hashing & mirroring.
                let mut non_view_empty = false;
                if record.len() >= 12 {
                    // SAFETY: `record.len() >= 12`.
                    let [tag, i, generation] = unsafe { record.as_ptr().cast::<[u32; 3]>().read_unaligned() };
                    let key = u64::from(generation) << 32 | u64::from(i);
                    if tag == VIEW_TAG
                        && key != 0
                        && self.shown[cur_idx as usize].load(std::sync::atomic::Ordering::Acquire) == key
                    {
                        continue;
                    }
                    if tag != VIEW_TAG && self.made[cur_idx as usize].load(Relaxed) == 0 {
                        non_view_empty = true;
                    }
                }
                // Never 0, which is "never looked at".
                let print = record_print(record) | 1;
                // The record last seen, or a slot never looked at that holds
                // nothing: as it was.
                if was == print || (was == 0 && record.iter().all(|&b| b == 0)) {
                    continue;
                }
                last.store(print, Relaxed);
                if non_view_empty {
                    continue;
                }
                if !let_go_on {
                    LET_GO.with(|l| *l.borrow_mut() = Some(Vec::new()));
                    begin_region_retire_batch();
                    let_go_on = true;
                }
                if writing_guard.is_none() {
                    writing_guard = self.slot_write();
                }
                mirrored += 1;
                self.mirror_held(cur_idx as u32, handle, false);
            }
            if let (Some(hashes), Some((cidx, ch))) = (chunk_hashes, active_chunk) {
                // Store `valid_until` before publishing `ch` with Release so any
                // reader observing `ch` with Acquire also sees `chunk_valid_until`.
                hashes[cidx].1.store(chunk_valid_until, Relaxed);
                hashes[cidx].0.store(ch, std::sync::atomic::Ordering::Release);
            }
        }
        drop(writing_guard);
        COPIED_TABLED.fetch_add(tabled, Relaxed);
        // What the slots viewed before, all at once (each on its own was a
        // quarter of this pass).
        if let_go_on {
            end_region_retire_batch();
            if let Some(all) = LET_GO.with(|l| l.borrow_mut().take())
                && !all.is_empty()
            {
                crate::host::retire(all);
            }
        }
        (looked, mirrored)
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    /// The record key slot `index` shows, when it shows the record now in
    /// title slot `handle` ([`HostHeap::mirror`]'s quick case); `None`
    /// otherwise. Lets the heap pass skip slots that were written with what
    /// they already show (LiveVI 2026-11-26 night: 51k of 57k a frame).
    pub(crate) fn shown_key(&self, index: u32, handle: u64) -> Option<u64> {
        if index >= self.count {
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        (tag == VIEW_TAG
            && key != 0
            && self.shown[index as usize].load(std::sync::atomic::Ordering::Acquire) == key)
            .then_some(key)
    }

    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // The slot shows this record: nearly every time (the recording
        // threads waited 90 ms a frame, summed, for the lock of `made`).
        {
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG
                && key != 0
                && self.shown[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
                && let Some(view) = view_at(i, generation)
            {
                return Some(view);
            }
        }
        self.mirror_in(index, handle, for_draw)
    }

    /// The lock of slot `index`.
    fn slot(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.slots[index as usize % SLOT_LOCKS].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The record slot `index` was last made from; 0: none.
    fn made_key(&self, index: u32) -> u64 {
        self.made
            .get(index as usize)
            .map_or(0, |made| made.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Slot `index` is about to change: it shows nothing for sure until
    /// the change is done. With the slot's lock held.
    fn unshown(&self, index: u32) {
        if let Some(shown) = self.shown.get(index as usize) {
            shown.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// [`HostHeap::mirror`] when the caller already holds `slot_write()` for a batch
    /// (eliminates ~64k global `SeqCst` `SLOT_WRITERS` bounces/frame in `sync_heaps`).
    pub(crate) fn mirror_held(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            return None;
        }
        {
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG
                && key != 0
                && self.shown[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
                && let Some(view) = view_at(i, generation)
            {
                return Some(view);
            }
        }
        self.mirror_in_core(index, handle, for_draw, true)
    }

    /// [`HostHeap::mirror`] for a slot of this heap.
    fn mirror_in(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_in_core(index, handle, for_draw, false)
    }

    fn mirror_in_core(&self, index: u32, handle: u64, for_draw: bool, held_slot_write: bool) -> Option<View> {
        let mut stale = Vec::new();
        let view = {
            let _slot = self.slot(index);
            let _writing = if held_slot_write { None } else { self.slot_write() };
            self.mirror_slot(index, handle, for_draw, &mut stale)
        };
        // Views of other textures in the memory this one describes are
        // stale: their host slots read nothing from here on, and let go of
        // the host copies they held. Unless one was written again since
        // (it is noted again then: `Spans`).
        for old in stale {
            if old == index {
                continue;
            }
            let _slot = self.slot(old);
            let again = {
                let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                placed.by_slot.contains_key(&old)
            };
            if !again {
                self.unmake(old);
            }
        }
        view
    }

    /// [`HostHeap::mirror_in`] with the slot's lock held; the slots whose
    /// views it made stale go to `stale`.
    fn mirror_slot(&self, index: u32, handle: u64, for_draw: bool, stale: &mut Vec<u32>) -> Option<View> {
        let made = &self.made[index as usize];
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made.load(std::sync::atomic::Ordering::Acquire) != 0 {
                self.unshown(index);
                made.store(0, std::sync::atomic::Ordering::Release);
                // Set SLOT_NOT_BUFFER before overwriting the descriptor slot
                // with a null texture view (LiveVI ordering fix).
                let _ = self.note_buffer(index, None, false);
                if !self.sampler
                    && slot_defer_mode() != SlotDefer::Off
                    && self.had_buffer_get(index)
                    && crate::host::gpu_busy()
                {
                    self.queue_deferred_rewrite(index, 0, false);
                } else {
                    self.make_null(index);
                    self.had_buffer_clear(index);
                }
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        let was = made.load(std::sync::atomic::Ordering::Acquire);
        // The title wrote the slot again with the same buffer view, and the
        // slot shows the old record, made: the same descriptor. Only the
        // record it shows changes (local, LiveVI 2026-11-26, package C2;
        // `VICTORY_SAME_VIEW=0`: made again, as before).
        if was != key
            && was != 0
            && !self.sampler
            && same_view_skip()
            && view.is_buffer()
            && self.region_has(index)
            && self.shown[index as usize].load(std::sync::atomic::Ordering::Acquire) == was
            && view_at(was as u32, (was >> 32) as u32).is_some_and(|old| old == view)
        {
            made.store(key, std::sync::atomic::Ordering::Release);
            self.shown[index as usize].store(key, std::sync::atomic::Ordering::Release);
            SAME_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(view);
        }
        if was != key {
            self.unshown(index);
            stale.extend(self.note_buffer(index, Some(&view), for_draw));
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && view_at(was as u32, (was >> 32) as u32)
                    .is_some_and(|old| same_placed_texture(&old, &view))
            {
                KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(view);
            }
            let new_word = slot_word(Some(&view));
            let new_is_buf = new_word != victory_shader::emit::SLOT_NOT_BUFFER;
            let defer_mode = if self.sampler { SlotDefer::Off } else { slot_defer_mode() };
            // When `later` is true (`!for_draw` for a buffer or waiting texture),
            // do not overwrite a live descriptor or prematurely unlock SLOT_STRIDES
            // while the GPU is busy: keep SLOT_NOT_BUFFER and leave `made = 0` so
            // the actual `for_draw` pass builds (or defers) it safely.
            if later && defer_mode != SlotDefer::Off {
                made.store(0, std::sync::atomic::Ordering::Release);
                self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
                if !crate::host::gpu_busy() {
                    null_for(&view, self.cpu(index));
                    self.keep(index, None);
                    self.had_buffer_clear(index);
                    self.had_texture_clear(index);
                }
                self.shown[index as usize].store(0, std::sync::atomic::Ordering::Release);
                return Some(view);
            }
            if defer_mode != SlotDefer::Off && crate::host::gpu_busy() {
                let was_buf = self.had_buffer_get(index);
                let was_tex = self.had_texture_get(index);
                let defer = match defer_mode {
                    SlotDefer::Off => false,
                    // Block BOTH V# -> T# (stale SLOT_STRIDES in L2) and
                    // T# -> V# (stale T# in GPU K$ cache when SLOT_STRIDES unlocks).
                    SlotDefer::Kind => (was_buf && !new_is_buf) || (was_tex && new_is_buf),
                    SlotDefer::All => was_buf || (was_tex && new_is_buf),
                    SlotDefer::Strict => was_buf != new_is_buf || (was_tex && new_is_buf),
                };
                if defer {
                    if !new_is_buf {
                        self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
                    }
                    made.store(0, std::sync::atomic::Ordering::Release);
                    self.queue_deferred_rewrite(index, handle, for_draw);
                    return Some(view);
                }
            }
            let shows = if later { 0 } else { key };
            made.store(shows, std::sync::atomic::Ordering::Release);
            let timing = slot_timing();
            let make_began = timing.then(std::time::Instant::now);
            let combined_region = !self.sampler && !later && new_is_buf && self.region.is_some();
            let kept = if later {
                None
            } else if combined_region {
                self.region_make_and_publish(index, &view, new_word)
            } else {
                match self.try_make_cached(index, None, &view, None) {
                    Some(Some(KeptHit::New(k))) => Some(k),
                    Some(Some(KeptHit::Same)) => unreachable!(),
                    Some(None) => None,
                    None => make(&view, self.cpu(index)),
                }
            };
            if !later && timing {
                if let Some(make_began) = make_began {
                    crate::draw::HEAP_PASS_PARTS[10]
                        .fetch_add(make_began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                crate::draw::HEAP_PASS_PARTS[12].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let kind = match &view {
                    View::Constant(..) => 13,
                    View::Shader(r, _) if crate::resource::host_resource(*r as crate::object::This).is_some() => 14,
                    View::Shader(..) => 15,
                    View::Unordered(..) => 16,
                    View::Placed(..) => 17,
                    _ => 18,
                };
                crate::draw::HEAP_PASS_PARTS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let made_live = kept.as_ref().is_some_and(Option::is_some);
            if kept.is_none() && !self.sampler {
                // When deferring a buffer view (`later && new_is_buf`) on a heap with
                // a CoW buffer-only region, `SLOT_STRIDES[index]` is set to
                // `SLOT_NOT_BUFFER -> null_buffer_slot` right below: skip the redundant
                // D3D12 COM `CreateShaderResourceView(NULL)` call unless the slot
                // previously held a live texture (which bindless texture reads could
                // still sample at `index`).
                let skip_null = later && new_is_buf && self.region.is_some() && !self.had_texture_get(index);
                if !skip_null {
                    null_for(&view, self.cpu(index));
                }
            }
            self.keep(index, kept.flatten());
            if !self.sampler {
                if !later && new_is_buf {
                    self.had_buffer_set(index);
                    self.had_texture_clear(index);
                    if !combined_region {
                        self.say_slot(index, new_word);
                    }
                } else if !later && !new_is_buf {
                    self.had_buffer_clear(index);
                    if made_live {
                        self.had_texture_set(index);
                    } else {
                        self.had_texture_clear(index);
                    }
                    self.say_slot(index, new_word);
                } else {
                    self.had_buffer_clear(index);
                    self.had_texture_clear(index);
                    // Not made yet (a null view of its kind): no region
                    // slot named until it is.
                    self.say_slot(index, victory_shader::emit::SLOT_NOT_BUFFER);
                }
            }
            self.shown[index as usize].store(shows, std::sync::atomic::Ordering::Release);
        }
        Some(view)
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made_key(index) != 0
    }

    /// The identity of the resource at this host slot, for comparison with
    /// the resource a recorded GPU pass expects to access.
    pub(crate) fn shown_resource(&self, index: u32) -> Option<usize> {
        self.kept.raw(index)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept.raw(index)?;
        Some(shown == windows::core::Interface::as_raw(buffer) as usize)
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made_key(index);
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title address of the bytes a buffer or constant buffer view reads,
/// as the console's descriptor holds it (a translated shader that takes it
/// out of the descriptor: `victory_shader::emit::USER_VIEW_ADDRESS`); a
/// whole buffer's view without a description, the buffer's start.
pub(crate) fn view_address(view: &View) -> Option<u64> {
    match view {
        &View::Constant(address, _) => Some(address),
        View::Shader(r, None) | View::Unordered(r, _, None) => {
            Some(crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
    .filter(|&address| address != 0)
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    // A constant buffer view: the copy `make` made it on (local, LiveVI
    // 2026-11-26: none before, so a constant buffer a slot of the heap
    // showed kept what its first use copied, or nothing).
    if let &View::Constant(address, size) = view {
        if size == 0 {
            return None;
        }
        let (shadow, _) = constant_copy(address, size)?;
        return Some((shadow, address, u64::from(size)));
    }
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    // A view off its buffer's elements is made on a copy of its own bytes
    // (`own_bytes`): the same question `buffer_srv` and `buffer_uav` ask,
    // of the copy they find, so that the copy brought up to date is the
    // one the slot shows.
    let extent = buffer_extent(view);
    let whole_extent = extent.and_then(|(base, width)| crate::shadow::find(base, width));
    if let Some((base, _width)) = extent
        && let Some(ref whole) = whole_extent
        && let Some((first, count, element, stride, unknown, raw)) = buffer_fields(view)
        && let Some((start, bytes)) = own_bytes(whole.offset(base), base, first, count, element, stride, unknown, raw)
        && let Some(own) = crate::shadow::exact(start, bytes)
    {
        return Some((own, start, bytes));
    }
    if view_extent()
        && let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = whole_extent
    {
        return Some((shadow, address, len));
    }
    crate::shadow::find(address, len).map(|shadow| (shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// Locks of a host heap's slots ([`HostHeap::slot`]).
const SLOT_LOCKS: usize = 4096;

/// What each slot of a host heap views, held for it: changed by whoever
/// makes the slot, without a lock (the recording threads and the submitting
/// thread waited for each other here, thousands of times a frame).
struct Viewed(Vec<std::sync::atomic::AtomicUsize>);

impl Viewed {
    fn new(count: usize) -> Viewed {
        Viewed((0..count).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect())
    }

    /// Slot `index` views `resource` now; gives what it viewed before.
    fn swap(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        let slot = self.0.get(index as usize)?;
        let new = resource.map_or(0, |r| windows::core::Interface::into_raw(r) as usize);
        let old = slot.swap(new, std::sync::atomic::Ordering::AcqRel);
        // SAFETY: a reference put here by `into_raw`, and taken out once.
        (old != 0).then(|| unsafe { windows::core::Interface::from_raw(old as *mut core::ffi::c_void) })
    }

    /// Whether slot `index` views anything.
    fn any(&self, index: u32) -> bool {
        self.raw(index).is_some()
    }

    /// The address of what slot `index` views (to compare, not to use).
    fn raw(&self, index: u32) -> Option<usize> {
        let at = self.0.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
        (at != 0).then_some(at)
    }
}

impl Drop for Viewed {
    fn drop(&mut self) {
        for index in 0..self.0.len() as u32 {
            drop(self.swap(index, None));
        }
    }
}

thread_local! {
    /// What the slots this thread makes viewed before, kept to be retired
    /// together ([`HostHeap::mirror_copied_page`]).
    static LET_GO: std::cell::RefCell<Option<Vec<ID3D12Resource>>> = const { std::cell::RefCell::new(None) };
}

/// Whether the pass over records copied in as bytes also mirrors slots
/// that draws read through tables lately (`VICTORY_HEAP_SYNC_TABLES=1`;
/// off by default: [`HostHeap::mirror_copied`]).
fn sync_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_TABLES").is_some_and(|v| v == "1"))
}

/// Since the last frame line: slots on changed heap pages that
/// [`HostHeap::mirror_copied`] left to their draws (tables' slots).
pub(crate) static COPIED_TABLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A 64-bit fingerprint of a descriptor record's bytes (16 or 32 of them):
/// equal records give equal prints, and two different records the same
/// print about once in 2^64. Not a hash anyone can attack: the records
/// are our own.
fn record_print(record: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ record.len() as u64;
    let mut words = record.chunks_exact(8);
    for word in &mut words {
        let w = u64::from_le_bytes(word.try_into().unwrap_or([0; 8]));
        h = (h ^ w).wrapping_mul(K);
        h ^= h >> 29;
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(K);
    }
    h ^ (h >> 32)
}

/// Whether a buffer view off its buffer's elements gets a copy of its own
/// bytes (`VICTORY_VIEW_OWN_COPY=0`: it is refused and reads zeros, as
/// before).
fn own_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_OWN_COPY").is_none_or(|v| v != "0"))
}

/// The title memory (start, bytes) of a buffer view that cannot be made on
/// the host copy of its buffer: `count` elements of `element` bytes from
/// element `first` of the buffer at `base`, which lies `offset` bytes into
/// that copy, where `offset` is not a whole number of elements and the view
/// cannot be a raw view of the same bytes either ([`raw_window`]:
/// `unknown`, the view has no format, and `stride` is its structure's).
/// The host counts a view's first element from its buffer's start, so such
/// a view has no host view there; it is made on a copy of its own bytes
/// (`crate::shadow::exact`), where it starts at element 0. `None`: the
/// view is made on its buffer's copy, as every other.
/// `raw`: a raw view, which the host starts on 16 bytes and the console on
/// 4 ([`raw_own_bytes`]).
#[allow(clippy::too_many_arguments)]
fn own_bytes(offset: u64, base: u64, first: u64, count: u32, element: u64, stride: u32, unknown: bool, raw: bool) -> Option<(u64, u64)> {
    // `VICTORY_RAW_OWN_COPY=0`: raw views off 16 refused, as before.
    static RAW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let raw_on = *RAW.get_or_init(|| std::env::var_os("VICTORY_RAW_OWN_COPY").is_none_or(|v| v != "0"));
    let on = own_copy_on();
    own_bytes_if(on, offset, base, first, count, element, stride, unknown)
        .or_else(|| raw_own_bytes(on && raw_on, offset, base, first, count, raw))
}

/// [`own_bytes`] of a raw view (dwords) whose bytes start on 4 in its
/// buffer's copy but not on 16, where the host starts raw views (local,
/// LiveVI 2026-11-26: `FirstElement` 1 and 2 of 16 dwords, refused and
/// left null 994 times in run 180546). On a copy of its own bytes it
/// starts at element 0.
fn raw_own_bytes(on: bool, offset: u64, base: u64, first: u64, count: u32, raw: bool) -> Option<(u64, u64)> {
    if !on || !raw || count == 0 {
        return None;
    }
    let at = offset.checked_add(first.checked_mul(4)?)?;
    if at.is_multiple_of(16) || !at.is_multiple_of(4) {
        return None;
    }
    Some((base.checked_add(first * 4)?, u64::from(count) * 4))
}

#[allow(clippy::too_many_arguments)]
fn own_bytes_if(
    on: bool,
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
) -> Option<(u64, u64)> {
    if !on || element == 0 || count == 0 || offset.is_multiple_of(element) {
        return None;
    }
    if unknown && raw_window(offset, first, count, stride).is_some() {
        return None;
    }
    let start = base.checked_add(first.checked_mul(element)?)?;
    Some((start, u64::from(count) * element))
}

/// Of a buffer view: its first element, its elements, the bytes of one (a
/// raw view's: 4), its structure's stride, whether it has no format, and
/// whether it is raw. As [`buffer_srv`] and [`buffer_uav`] read them from
/// the same words.
#[allow(clippy::type_complexity)]
fn buffer_fields(view: &View) -> Option<(u64, u32, u64, u32, bool, bool)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (d[..10].try_into().ok()?, *unordered),
        _ => return None,
    };
    if unordered {
        let d = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(d.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        Some((b.FirstElement, b.NumElements, element, b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN, raw))
    } else {
        let d = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        Some((b.FirstElement, b.NumElements, element_size(&d), b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN, raw))
    }
}

/// A typed buffer view as a raw view of the same bytes (local, LiveVI
/// 2026-11-26): for a shader whose translation reaches it only as raw bytes
/// (`crate::written::raw_read`; a raw access through a typed view is
/// undefined on the host). Its elements must be whole dwords and not a block
/// format. `None` for other views, raw and structured ones among them (the
/// host makes structured views raw where it can already, `raw_window`).
pub(crate) fn as_raw(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    // The words with the first element, elements and flags of a raw view.
    let convert = |words: &[u32; 10], unordered: bool| -> Option<[u32; 10]> {
        if words[1] != BUFFER {
            return None;
        }
        let (first, count, stride, flags, format) = if unordered {
            let d = uav_desc(words);
            // SAFETY: a buffer view's union member.
            let b = unsafe { d.Anonymous.Buffer };
            (b.FirstElement, b.NumElements, b.StructureByteStride, b.Flags.0 as u32, d.Format)
        } else {
            let d = srv_desc(words);
            // SAFETY: a buffer view's union member.
            let b = unsafe { d.Anonymous.Buffer };
            (b.FirstElement, b.NumElements, b.StructureByteStride, b.Flags.0 as u32, d.Format)
        };
        if stride != 0 || flags & 1 != 0 || format == DXGI_FORMAT_UNKNOWN {
            return None;
        }
        let (bytes, 1) = crate::resource::element(format.0 as u32)? else {
            return None;
        };
        if bytes == 0 || !bytes.is_multiple_of(4) {
            return None;
        }
        let per = bytes / 4;
        let first = first.checked_mul(per)?;
        let count = u32::try_from(u64::from(count).checked_mul(per)?).ok()?;
        let mut out = *words;
        out[0] = DXGI_FORMAT_R32_TYPELESS.0 as u32;
        if unordered {
            // FirstElement (2, 3), NumElements (4), Flags (8): D3D12_BUFFER_UAV at byte 8.
            out[2] = first as u32;
            out[3] = (first >> 32) as u32;
            out[4] = count;
            out[8] |= D3D12_BUFFER_UAV_FLAG_RAW.0 as u32;
        } else {
            // FirstElement (4, 5), NumElements (6), Flags (8): D3D12_BUFFER_SRV at byte 16.
            out[4] = first as u32;
            out[5] = (first >> 32) as u32;
            out[6] = count;
            out[8] |= D3D12_BUFFER_SRV_FLAG_RAW.0 as u32;
        }
        Some(out)
    };
    match view {
        View::Shader(r, Some(d)) => Some(View::Shader(*r, Some(convert(d, false)?))),
        View::Unordered(r, c, Some(d)) => Some(View::Unordered(*r, *c, Some(convert(d, true)?))),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            let mut out = *d;
            out[..10].copy_from_slice(&convert(d[..10].try_into().ok()?, *unordered)?);
            Some(View::Placed(*unordered, *resource, out))
        }
        _ => None,
    }
}

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extra: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    cur_raw: Option<usize>,
) -> Option<KeptHit> {
    buffer_srv_with_weak(address, len, desc, at, extra, cur_raw).map(|(hit, _)| hit)
}

fn buffer_srv_with_weak(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extra: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    cur_raw: Option<usize>,
) -> Option<(KeptHit, std::sync::Weak<crate::shadow::Shadow>)> {
    let shadow = crate::shadow::find(address, len)?;
    let offset = shadow.offset(address);
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, offset) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        match own_bytes(offset, address, b.FirstElement, b.NumElements, element_size(&desc), b.StructureByteStride, unknown, raw)
            .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, 0)
            }
            None => (shadow, offset),
        }
    };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::health::inc(crate::health::Metric::ViewRefusedSrv);
        crate::health::issue("VIEW_SRV_REFUSED", || {
            format!("format={} first={first} count={count} stride={stride} raw={raw} width={width}", desc.Format.0)
        });
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::made_on(|| {
        let (start, span) = shadow.span();
        format!(
            "srv on copy {} buffer {:#x} span {start:#x}+{span:#x} carded {} first {first} count {count} stride {stride} raw {raw} format {} (title {address:#x}+{len:#x})",
            shadow.id(),
            windows::core::Interface::as_raw(&shadow.buffer) as usize,
            shadow.carded(),
            desc.Format.0
        )
    });
    let host = host()?;
    // SAFETY: a live buffer and slot(s) of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at);
        if let Some(b) = extra {
            host.device
                .CreateShaderResourceView(&shadow.buffer, Some(&desc), b);
        }
    };
    Some((kept_hit(&shadow.buffer, cur_raw), std::sync::Arc::downgrade(&shadow)))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extra: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    cur_raw: Option<usize>,
) -> Option<KeptHit> {
    buffer_uav_with_weak(address, len, desc, at, extra, cur_raw).map(|(hit, _)| hit)
}

fn buffer_uav_with_weak(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extra: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    cur_raw: Option<usize>,
) -> Option<(KeptHit, std::sync::Weak<crate::shadow::Shadow>)> {
    let shadow = crate::shadow::find(address, len)?;
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, own) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        match own_bytes(shadow.offset(address), address, b.FirstElement, b.NumElements, element, b.StructureByteStride, unknown, raw)
            .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, true)
            }
            None => (shadow, false),
        }
    };
    if !shadow.allow_uav() {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = if own { 0 } else { shadow.offset(address) };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::health::inc(crate::health::Metric::ViewRefusedUav);
        crate::health::issue("VIEW_UAV_REFUSED", || {
            format!("format={} first={first} count={count} stride={stride} raw={raw} width={width}", desc.Format.0)
        });
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::made_on(|| {
        let (start, span) = shadow.span();
        format!(
            "uav on copy {} buffer {:#x} span {start:#x}+{span:#x} carded {} own {own} first {first} count {count} stride {stride} raw {raw} format {} (title {address:#x}+{len:#x})",
            shadow.id(),
            windows::core::Interface::as_raw(&shadow.buffer) as usize,
            shadow.carded(),
            desc.Format.0
        )
    });
    let host = host()?;
    // SAFETY: a live buffer and slot(s) of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at);
        if let Some(b) = extra {
            host.device
                .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), b);
        }
    };
    Some((kept_hit(&shadow.buffer, cur_raw), std::sync::Arc::downgrade(&shadow)))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    fits_desc(&d, format, unordered)
}

fn fits_desc(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A block-compressed texture's twin in blocks (R32G32 or R32G32B32A32
    // uint: `crate::resource::block_twin`): the view in the twin's format,
    // whatever the title's view names (an integer format as wide as a
    // block, or the texture's own).
    if matches!(d.Format.0, 3 | 17) {
        if desc.Format.0 != d.Format.0 {
            once!(title = desc.Format.0, twin = d.Format.0, "unordered access view of a block-compressed texture: made in its twin's format");
        }
        desc.Format = d.Format;
        return Some(desc);
    }
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// Whether slots of the heap that show a constant buffer view are made and
/// brought up to date by the pass over buffers shaders pick by index
/// (`HostHeap::note_buffer`); `VICTORY_HEAP_CBVS=0`: not, as before.
fn heap_cbvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_CBVS").is_none_or(|v| v != "0"))
}

/// Whether a constant buffer view off 256 bytes in its host copy gets a
/// copy where it is on 256 ([`constant_copy`]); `VICTORY_CBV_COPY=0`: it is
/// left null, as before.
fn cbv_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CBV_COPY").is_none_or(|v| v != "0"))
}

/// The host copy a constant buffer view of `size` bytes at title `address`
/// is made on, and the view's host GPU address there (on 256 bytes).
///
/// The console wants constant buffers on 16 bytes, the host on 256 (local,
/// LiveVI 2026-11-26: 19.9 million such views were left null in run
/// 180546, the robbery and the open world). One off 256 in its buffer's
/// copy is made on a copy of its own (`crate::shadow::exact`) that starts
/// where the view is on 256: at the view's 64 KiB line plus the view's
/// offset in 256 bytes. Every view in that 64 KiB with that offset shares
/// it (the title's constants lie in rings: a copy per view would be one
/// per ring position and frame). 128 KiB: the view's start lies in the
/// first 64, and a view is at most 64 KiB. The copy is brought up to date
/// as any other ([`buffer_copy`]).
fn constant_copy(address: u64, size: u32) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64)> {
    // Memory the host has a copy of at all (none: not the title's).
    let shadow = crate::shadow::find(address, u64::from(size))?;
    let gpu = shadow.gpu(address);
    if gpu % 256 == 0 {
        return Some((shadow, gpu));
    }
    let (start, len) = constant_window(address, size)?;
    if !cbv_copy_on() {
        return None;
    }
    let shadow = crate::shadow::exact(start, len)?;
    let gpu = shadow.gpu(address);
    (gpu % 256 == 0).then_some((shadow, gpu))
}

/// The title memory (start, bytes) of the copy [`constant_copy`] makes for
/// a view off 256 bytes; `None` for a view past 64 KiB, which the host has
/// no constant buffers of.
fn constant_window(address: u64, size: u32) -> Option<(u64, u64)> {
    const BLOCK: u64 = 1 << 16;
    if size == 0 || u64::from(size) > BLOCK {
        return None;
    }
    let start = (address & !(BLOCK - 1)) | (address % 256);
    Some((start, 2 * BLOCK))
}

/// Whether per-slot `Instant::now()` timing counters are enabled
/// (`VICTORY_SLOT_TIMING=1`, off by default: ~40k QPC calls/frame otherwise).
pub(crate) fn slot_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLOT_TIMING").is_some_and(|v| v == "1"))
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_into(view, at, None)
}

/// Result of [`make_into_checked`]: avoids COM `AddRef`/`Release` when the
/// target slot already holds the same host resource.
enum KeptHit {
    Same,
    New(Kept),
}

#[inline]
fn kept_hit(resource: &ID3D12Resource, cur_raw: Option<usize>) -> KeptHit {
    if cur_raw == Some(windows::core::Interface::as_raw(resource) as usize) {
        KeptHit::Same
    } else {
        KeptHit::New(Some(resource.clone()))
    }
}

/// Like [`make`], optionally populating a second descriptor slot `extra` in the
/// same pass (used by `region_make_and_publish` so buffer views do not run
/// `shadow::find` / `constant_copy` twice).
fn make_into(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extra: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    match make_into_checked(view, at, extra, None)? {
        KeptHit::New(kept) => Some(kept),
        KeptHit::Same => unreachable!(),
    }
}

fn make_into_checked(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extra: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    cur_raw: Option<usize>,
) -> Option<KeptHit> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let Some((shadow, gpu)) = constant_copy(address, size) else {
                crate::health::inc(crate::health::Metric::ViewUnalignedCbvNull);
                crate::health::issue("CBV_UNALIGNED", || format!("addr_mod_256={:#x} size={size}", address % 256));
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            };
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: size.next_multiple_of(256),
            };
            // SAFETY: slot(s) of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(b) = extra {
                    device.CreateConstantBufferView(Some(&desc), b);
                }
            };
            Some(kept_hit(&shadow.buffer, cur_raw))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // Single COM `GetDesc()` reused across stencil diag, `fits_desc`,
                // and `first_shown` (was up to 3 COM calls per texture view).
                // SAFETY: a live resource.
                let own_desc = unsafe { texture.GetDesc() };
                #[cfg(feature = "diagnostics")]
                {
                    let own = own_desc.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits_desc(&own_desc, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own_desc.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own_desc.MipLevels));
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(kept_hit(texture, cur_raw))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, extra, cur_raw)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, extra, cur_raw)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A block-compressed texture's is its twin's in blocks, made
            // on the first such view (local, LiveVI 2026-11-27).
            crate::resource::block_twin(resource);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(kept_hit(texture, cur_raw))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(KeptHit::New(None))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(KeptHit::New(None))
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make_into_checked(&view, at, None, cur_raw);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                if *unordered {
                    let addr = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                    crate::health::inc(crate::health::Metric::ViewPlacedUavTexUnmirrored);
                    crate::health::issue("PLACED_UAV_TEX_UNMIRRORED", || {
                        format!(
                            "dim={} w={} h={} fmt={} flags={:#x} addr={:#x}",
                            resource[0], resource[4], resource[6], resource[8], resource[12], addr
                        )
                    });
                    once!(dimension = resource[0], "placed unordered texture view not mirrored");
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, extra, cur_raw)
            } else {
                buffer_srv(address, len, srv_desc(words), at, extra, cur_raw)
            }
        }
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            resource[0] != 1 && resource == other && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let &View::Placed(unordered, ref resource, ref desc) = view else {
        return None;
    };
    if resource[0] == BUFFER || (unordered && !placed_unordered_mirrored(resource)) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    // A block-compressed texture's unordered access is its twin's in
    // blocks, made now (null as before if it cannot be).
    if unordered && crate::resource::block_bytes(crate::resource::pc_format(resource[8])) != 0 && !crate::resource::block_twin(texture) {
        return None;
    }
    Some(if unordered {
        View::Unordered(texture as usize, 0, desc[..10].try_into().ok())
    } else {
        View::Shader(texture as usize, desc[..10].try_into().ok())
    })
}

/// Whether unordered access to a texture the title placed itself is made
/// on the resource made for that memory, as its shader views are (local,
/// LiveVI 2026-11-26: left null before, 16,034 times in run 180546).
/// Only for a texture the title allows unordered access to (word 12 of its
/// description, the flags), which the host then fills itself
/// (`crate::texture::title_written`), and not block-compressed (the host
/// has no unordered access to those; the console's encoders write them
/// through a view in another format). `VICTORY_PLACED_UAV=0`: none, as
/// before. Block-compressed textures (whatever their flags say) get a twin
/// in blocks instead (`crate::resource::block_twin`; local, LiveVI
/// 2026-11-27; `VICTORY_BC_UAV_ALIAS=0`: none).
fn placed_unordered_mirrored(resource: &[u32; 14]) -> bool {
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_UAV").is_none_or(|v| v != "0"));
    let format = crate::resource::pc_format(resource[8]);
    if crate::resource::block_bytes(format) != 0 {
        return resource[0] == 3 && crate::resource::block_twins();
    }
    on && resource[12] & ALLOW_UNORDERED_ACCESS != 0 && !matches!(format, 70..=84 | 94..=99)
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Recovery work is bounded to 1,024 pending slots per frame; the cursor
    /// must resume and cover the whole synthetic pending set over later passes.
    #[test]
    fn region_recovery_retry_batches_are_capped_at_1024() {
        const SLOTS: u32 = 2_500;
        let region = Region::new(0, SLOTS, SLOTS);
        for index in 0..SLOTS {
            region.retry(index);
        }

        let first = region.retries();
        let second = region.retries();
        let third = region.retries();
        assert_eq!((first.len(), second.len(), third.len()), (1024, 1024, 452));

        let mut recovered = first;
        recovered.extend(second);
        recovered.extend(third);
        recovered.sort_unstable();
        assert_eq!(recovered, (0..SLOTS).collect::<Vec<_>>());
        assert!(region.retries().is_empty(), "all pending slots were drained");
    }

    /// A typed buffer view becomes a raw view of the same bytes; structured,
    /// raw and texture views do not.
    #[test]
    fn typed_buffer_views_become_raw_views_of_the_same_bytes() {
        // An R32_UINT UAV of 256 elements from element 5 (the histogram's).
        let mut w = [0u32; 10];
        (w[0], w[1], w[2], w[4]) = (42, 1, 5, 256);
        let Some(View::Unordered(_, _, Some(o))) = as_raw(&View::Unordered(1, 0, Some(w))) else {
            panic!("not made raw");
        };
        assert_eq!((o[0], o[2], o[3], o[4], o[8] & 1), (39, 5, 0, 256, 1));
        assert_eq!(buffer_fields(&View::Unordered(1, 0, Some(o))).map(|f| (f.0, f.1, f.2, f.5)), Some((5, 256, 4, true)));
        // An RGBA32F SRV of 2 elements from element 3: dwords 12 to 19.
        let mut s = [0u32; 10];
        (s[0], s[1], s[2], s[4], s[6]) = (2, 1, 5768, 3, 2);
        let Some(View::Shader(_, Some(o))) = as_raw(&View::Shader(1, Some(s))) else {
            panic!("not made raw");
        };
        assert_eq!((o[0], o[4], o[6], o[8] & 1), (39, 12, 8, 1));
        // Structured, already raw, and a texture (dimension 4): left alone.
        let mut st = w;
        (st[0], st[5]) = (0, 16);
        assert!(as_raw(&View::Unordered(1, 0, Some(st))).is_none());
        assert!(as_raw(&View::Unordered(1, 0, Some(o))).is_none());
        let mut t = w;
        t[1] = 4;
        assert!(as_raw(&View::Unordered(1, 0, Some(t))).is_none());
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn balanced_texture_queue_keeps_both_ends_and_serves_each_lane() {
        let candidates = |range: std::ops::Range<u32>| range.map(|i| (1, i, u64::from(i))).collect();
        let order = TextureQueue::balanced(candidates(1..20), candidates(20..40), candidates(40..60), 7);
        assert_eq!(order.iter().map(|&(i, _)| i).collect::<Vec<_>>(), [19, 39, 40, 38, 20, 18, 37]);
        assert_eq!(TextureQueue::balanced(Vec::new(), candidates(1..4), Vec::new(), 7).len(), 3);
    }

    #[test]
    fn fair_texture_queue_serves_2_2_1_cadence_and_advances_rechecks_behind_backlog() {
        let mut q = TextureQueue::default();
        let frame = 100u64;

        // `again` is ordered oldest first: one post-upload recheck, then retries.
        q.written(300, 1, 0, false);
        let w300 = q.slots[&300].write;
        q.recheck(300, w300, 10, (0x1000, 4096), 0xdead_beef, 0, 5);
        for slot in [301u32, 302] {
            q.written(slot, 2, 0, false);
            let write = q.slots[&slot].write;
            q.later(slot, write, 10, 4);
        }

        for slot in 400..406u32 {
            q.written(slot, 3, 0, false);
            let write = q.slots[&slot].write;
            q.partly(slot, write, 10, 4096);
        }
        for slot in 500..506u32 {
            q.written(slot, 4, 0, false);
        }

        // Explicit policy inputs keep this test independent of the process-wide OnceLock.
        let cadence: Vec<u32> = q.due_with_policy(frame, 10, false, Some(true)).into_iter().map(|(i, _)| i).collect();
        assert_eq!(cadence, [405, 404, 505, 504, 300, 403, 402, 503, 502, 301]);
        let drained = q.due_with_policy(frame, 20, false, Some(true));
        assert_eq!(drained.len(), 15, "remaining lanes should keep draining after the retry lane empties");

        // If the partly/fresh lanes empty first, keep serving the remaining retry lane oldest-first.
        let mut short = TextureQueue::default();
        short.written(601, 1, 0, false);
        let write = short.slots[&601].write;
        short.partly(601, write, 10, 4096);
        short.written(701, 2, 0, false);
        for slot in 801..804u32 {
            short.written(slot, 3, 0, false);
            let write = short.slots[&slot].write;
            short.later(slot, write, 10, 4);
        }
        let tail = short.due_with_policy(frame, 10, false, Some(true));
        assert_eq!(tail.iter().map(|&(slot, _)| slot).collect::<Vec<_>>(), [601, 701, 801, 802, 803]);

        // Larger-than-worker backlog: verify retries/rechecks still receive 20% of the batch.
        let mut big = TextureQueue::default();
        let oldest_recheck = 10_000u32;
        big.written(oldest_recheck, 1, 0, false);
        let write = big.slots[&oldest_recheck].write;
        big.recheck(oldest_recheck, write, 10, (0x2000, 4096), 0xcafe_babe, 0, 5);

        for i in 0..39u32 {
            let slot = 10_001 + i;
            big.written(slot, 2, 0, false);
            let write = big.slots[&slot].write;
            big.later(slot, write, 10, 4);
        }
        let mid_recheck = 10_040u32;
        big.written(mid_recheck, 3, 0, false);
        let write = big.slots[&mid_recheck].write;
        big.recheck(mid_recheck, write, 10, (0x3000, 4096), 0xfeed_face, 1, 8);
        for i in 0..60u32 {
            let slot = 10_041 + i;
            big.written(slot, 4, 0, false);
            let write = big.slots[&slot].write;
            big.later(slot, write, 10, 4);
        }
        for i in 0..500u32 {
            let slot = 20_000 + i;
            big.written(slot, 5, 0, false);
            let write = big.slots[&slot].write;
            big.partly(slot, write, 10, 8192);
        }
        for i in 0..500u32 {
            big.written(30_000 + i, 6, 0, false);
        }

        let batch = big.due_with_policy(frame, 256, false, Some(true));
        assert_eq!(batch.len(), 256);
        let (mut partly_n, mut fresh_n, mut again_n) = (0usize, 0usize, 0usize);
        for &(slot, _) in &batch {
            if slot >= 30_000 {
                fresh_n += 1;
            } else if slot >= 20_000 {
                partly_n += 1;
            } else {
                again_n += 1;
            }
        }
        assert_eq!((partly_n, fresh_n, again_n), (103, 102, 51));
        assert_eq!(batch[4].0, oldest_recheck);
        assert_eq!(batch[204].0, mid_recheck);
    }

    /// Offline CPU microbenchmark for `TextureQueue::due` under legacy
    /// streaming with `VICTORY_TEXTURE_FAIR_QUEUE=1`.
    #[test]
    #[ignore = "offline CPU microbenchmark; run explicitly with --ignored --nocapture"]
    fn bench_texture_queue_due_fair_backlog() {
        const MAX_CANDIDATES: usize = 4096;
        const DRAIN_PER_FRAME: usize = 32;
        const WARMUP: usize = 10;
        const SAMPLES: usize = 100;
        const FRAME: u64 = 1_000;

        let env_fair = !new_texture_streaming()
            && std::env::var_os("VICTORY_TEXTURE_FAIR_QUEUE").is_some_and(|v| v == "1");
        let entry = if env_fair {
            "TextureQueue::due (legacy + fair=1)"
        } else {
            "TextureQueue::due_with_policy (forced legacy + fair=1; set env for due())"
        };

        for total in [30_000usize, 50_000usize] {
            let partly_n = total * 20 / 100;
            let fresh_n = total * 40 / 100;
            let retry_n = total * 30 / 100;
            let recheck_n = total - partly_n - fresh_n - retry_n;
            let mut q = TextureQueue::default();
            // Scramble slot IDs against write order so BTreeMap iteration does not hand
            // sort_unstable_by an artificially reverse-ordered best case.
            let mut slot_order: Vec<u32> = (1..=total as u32).collect();
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            for i in (1..slot_order.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                slot_order.swap(i, (rng as usize) % (i + 1));
            }
            let mut slots = slot_order.into_iter();

            for _ in 0..recheck_n {
                let slot = slots.next().unwrap();
                q.written(slot, 10, 0, false);
                let write = q.slots[&slot].write;
                q.recheck(slot, write, 20, (0x1_0000 + u64::from(slot) * 4096, 65_536), u64::from(slot) | 1, 0, 15);
            }
            for _ in 0..retry_n {
                let slot = slots.next().unwrap();
                q.written(slot, 20, 0, false);
                let write = q.slots[&slot].write;
                q.later(slot, write, 30, 16);
            }
            for _ in 0..partly_n {
                let slot = slots.next().unwrap();
                q.written(slot, 30, 0, false);
                let write = q.slots[&slot].write;
                q.partly(slot, write, 40, 16_384);
            }
            for _ in 0..fresh_n {
                let slot = slots.next().unwrap();
                q.written(slot, 40, 0, false);
            }

            assert_eq!(q.census(FRAME)[..2], [total as u64, total as u64]);
            let run_once = || {
                let out = if env_fair {
                    q.due(FRAME, MAX_CANDIDATES)
                } else {
                    q.due_with_policy(FRAME, MAX_CANDIDATES, false, Some(true))
                };
                out
            };
            for _ in 0..WARMUP {
                std::hint::black_box(run_once());
            }

            let mut samples_ns = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                let started = std::time::Instant::now();
                let out = run_once();
                samples_ns.push(started.elapsed().as_nanos() as u64);
                assert_eq!(out.len(), MAX_CANDIDATES);
                std::hint::black_box(out);
            }
            samples_ns.sort_unstable();
            let percentile_us = |percentile: usize| -> f64 {
                let index = (samples_ns.len() * percentile).div_ceil(100).saturating_sub(1);
                samples_ns[index] as f64 / 1_000.0
            };
            let p50_us = percentile_us(50);
            let p95_us = percentile_us(95);
            let max_us = *samples_ns.last().unwrap() as f64 / 1_000.0;
            println!(
                "[BENCH] entry={entry} total={total} partly={partly_n} fresh={fresh_n} retry={retry_n} recheck={recheck_n} max_candidates={MAX_CANDIDATES} samples={SAMPLES}: p50={p50_us:.1} us p95={p95_us:.1} us max={max_us:.1} us"
            );

            // Arithmetic-only simulation: assumes 32 useful textures per title tick; title
            // ticks are not necessarily the present-FPS counter. Not game FPS or per-slot latency.
            let passes = total.div_ceil(DRAIN_PER_FRAME);
            println!(
                "[SIMULATION ONLY — NOT PREDICTED GAME FPS] backlog={total} @ {DRAIN_PER_FRAME} tex/title-tick => {passes} ticks: assumed title tick rate 5/s={:.1}s, 10/s={:.1}s, 30/s={:.1}s",
                passes as f64 / 5.0,
                passes as f64 / 10.0,
                passes as f64 / 30.0,
            );
        }
    }

    #[test]
    fn a_reused_texture_heap_rejects_a_previous_heaps_write() {
        let mut old = TextureQueue::default();
        old.written(1, 0, 0, false);
        let write = old.slots[&1].write;
        let mut replacement = TextureQueue::default();
        replacement.written(1, 0, 0, false);
        assert!(replacement.same(1, write).is_none());
    }

    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// WARP proof of the copied-page tabled-slot guard: a recent tabled
    /// slot is counted but not mirrored or queued for indexed texture work.
    #[test]
    #[ignore = "run with --features diagnostics and VICTORY_D3D12_WARP=1"]
    fn mirror_copied_page_skips_a_recently_tabled_slot_for_240_frames() {
        assert_eq!(std::env::var("VICTORY_D3D12_WARP").as_deref(), Ok("1"));
        assert_ne!(std::env::var("VICTORY_TABLED_TEXTURES").as_deref(), Ok("1"));
        assert_ne!(std::env::var("VICTORY_HEAP_SYNC_TABLES").as_deref(), Ok("1"));

        let Some(heap) = HostHeap::new(false, 8) else {
            panic!("WARP must create the host heap");
        };
        let frame = crate::frame::current();
        heap.tabled_in(0, true, frame);
        assert_eq!(heap.tabled_until(0, frame), Some(frame + TABLED_FRAMES));
        assert_eq!(heap.tabled_until(0, frame + TABLED_FRAMES), Some(frame + TABLED_FRAMES));
        assert_eq!(heap.tabled_until(0, frame + TABLED_FRAMES + 1), None);

        // The tabled check precedes descriptor decoding; a synthetic 32-byte
        // record is sufficient to prove this page pass does not mirror it.
        let page = [0x5au8; 32];
        let from = page.as_ptr() as usize;
        let (looked, mirrored) = heap.mirror_copied_page(0..1, (from as u64, 32), from, &page);
        assert_eq!((looked, mirrored), (1, 0));
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [1]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    /// What the table of strides says of a slot: a buffer's element size,
    /// 0 for a constant buffer, "not a buffer" for a texture and for
    /// nothing. Said before the slot shows a texture or nothing, and left
    /// to [`HostHeap::mirror`] (after the slot was made) for a buffer.
    #[test]
    fn the_stride_table_tells_textures_from_constant_buffers() {
        use victory_shader::emit::SLOT_NOT_BUFFER;
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        let written = View::Placed(true, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        // A raw buffer view (flag 1) and a structured one of 72 bytes.
        let mut raw = [0u32; 16];
        (raw[0], raw[1], raw[6], raw[8]) = (39, 1, 64, 1);
        let mut structured = [0u32; 16];
        (structured[1], structured[6], structured[7]) = (1, 4, 72);
        let memory = [1, 0, 0, 0, 288, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(slot_word(None), SLOT_NOT_BUFFER);
        assert_eq!(slot_word(Some(&texture)), SLOT_NOT_BUFFER);
        assert_eq!(slot_word(Some(&written)), SLOT_NOT_BUFFER);
        assert_eq!(slot_word(Some(&View::Constant(0x1000, 256))), 0);
        assert_eq!(slot_word(Some(&View::Placed(false, memory, raw))), 1);
        assert_eq!(slot_word(Some(&View::Placed(false, memory, structured))), 72);

        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        assert_eq!(heap.said(3), Some(SLOT_NOT_BUFFER), "a slot never made");
        assert_eq!(
            heap.said(8),
            Some(SLOT_NOT_BUFFER),
            "dynamic/out-of-range slots are blocked in SLOT_STRIDES"
        );
        heap.say_slot(3, 72);
        let _ = heap.note_buffer(3, Some(&texture), false);
        assert_eq!(heap.said(3), Some(SLOT_NOT_BUFFER), "before the texture is there");
        let _ = heap.note_buffer(3, Some(&View::Constant(0x1000, 256)), false);
        assert_eq!(heap.said(3), Some(SLOT_NOT_BUFFER), "the texture is still there");
        heap.say_slot(3, 0);
        let _ = heap.note_buffer(3, None, false);
        assert_eq!(heap.said(3), Some(SLOT_NOT_BUFFER));
        // The null buffer slot is no title slot and no dynamic one.
        let null = victory_shader::emit::null_buffer_slot();
        assert!(null > 0 && heap.count + heap.dynamic <= null);
    }

    /// The buffer-only region (local, LiveVI, package A1): a title slot
    /// that shows a buffer names a region slot in its entry's second word,
    /// made from the same view; one that shows a texture or nothing names
    /// the null buffer slot and gives its region slot back, which the next
    /// buffer slot takes (still a buffer view). Identical rewrites of a
    /// buffer slot keep it as made (package C2).
    #[test]
    fn guarded_shaders_read_buffers_in_the_buffer_only_region() {
        use std::sync::atomic::Ordering;
        use victory_shader::emit::SLOT_NOT_BUFFER;
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let null = victory_shader::emit::null_buffer_slot();
        assert_eq!(heap.said_at(3), Some(null), "a title slot never made reads the null buffer");
        assert_eq!(heap.said_at(8), Some(null), "dynamic/out-of-range slots read the null buffer");
        let Some(base) = heap.region_base() else {
            return; // a capped host heap: no room
        };
        assert!(heap.count + heap.dynamic <= base && base < null);
        TEST_SLOT_DEFER.set(Some(SlotDefer::Off));
        crate::host::TEST_GPU_BUSY.store(false, Ordering::Release);
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        let mut a = [0u32; 8];
        let mut b = [0u32; 8];
        let (ha, hb) = (a.as_mut_ptr() as u64, b.as_mut_ptr() as u64);
        crate::descriptor::record(ha, View::Constant(0x1000, 256));
        let _ = heap.mirror(2, ha, true);
        assert_eq!(heap.said(2), Some(0));
        let first = heap.said_at(2).expect("a table");
        assert!(base <= first && first < null, "region slot {first} in {base}..{null}");
        // The same view written again: still made, same region slot (package C2).
        crate::descriptor::record(ha, View::Constant(0x1000, 256));
        let _ = heap.mirror(2, ha, true);
        assert_eq!(heap.said_at(2), Some(first));
        assert!(heap.made(2));
        // A different buffer view at the same slot gets a brand-new CoW region
        // slot (never overwrites `first` in-place while the GPU may read it).
        crate::descriptor::record(ha, View::Constant(0x3000, 256));
        let _ = heap.mirror(2, ha, true);
        let second = heap.said_at(2).expect("a table");
        assert!(base <= second && second < null);
        assert_ne!(second, first, "CoW buffer update must publish a fresh region slot");
        // A texture takes the title slot over: the null buffer is named.
        crate::descriptor::record(ha, texture);
        let _ = heap.mirror(2, ha, true);
        assert_eq!(heap.said(2), Some(SLOT_NOT_BUFFER));
        assert_eq!(heap.said_at(2), Some(null));
        // Another title slot gets a valid region slot.
        crate::descriptor::record(hb, View::Constant(0x2000, 256));
        let _ = heap.mirror(5, hb, true);
        let other = heap.said_at(5).expect("a table");
        assert!(base <= other && other < null);
        TEST_SLOT_DEFER.set(None);
    }

    #[test]
    fn saturated_buffer_region_recovers_an_unchanged_descriptor() {
        let warp = std::env::var_os("VICTORY_D3D12_WARP").is_some_and(|v| v == "1");
        struct Cleanup {
            heap: Option<HostHeap>,
            title: *mut std::ffi::c_void,
            previous_mode: Option<SlotDefer>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                drop(self.heap.take());
                crate::shadow::unregister(self.title as usize, self.title as u64);
                // SAFETY: no descriptor or registered mapping uses this title memory now.
                unsafe { VirtualFree(self.title, 0, MEM_RELEASE) };
                TEST_SLOT_DEFER.set(self.previous_mode);
            }
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            assert!(!warp, "WARP must create the host heap");
            return;
        };
        let Some(base) = heap.region_base() else {
            assert!(!warp, "WARP must expose the buffer region");
            return;
        };
        let previous_mode = TEST_SLOT_DEFER.replace(Some(SlotDefer::Off));
        let size = 64 * 1024;
        // SAFETY: this committed range is used as title memory until after unregister.
        let title = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if title.is_null() {
            TEST_SLOT_DEFER.set(previous_mode);
            panic!("VirtualAlloc failed");
        }
        crate::shadow::register(title as usize, title as u64, size as u64);
        let mut cleanup = Cleanup {
            heap: Some(heap),
            title,
            previous_mode,
        };
        let heap = cleanup.heap.as_mut().unwrap();
        heap.region = Some(Region::new(base, REGION_SHARDS as u32, heap.count));
        let region = heap.region.as_ref().unwrap();
        let offsets: Vec<_> = (0..REGION_SHARDS).map(|_| region.alloc(0).unwrap()).collect();

        const SLOTS: [u32; 4] = [1, 2, 3, 4];
        let mut records = [[0u32; 8]; 4];
        let handles = records.each_mut().map(|record| record.as_mut_ptr() as u64);
        let null = victory_shader::emit::null_buffer_slot();
        for (i, &slot) in SLOTS.iter().enumerate() {
            crate::descriptor::record(
                handles[i],
                View::Constant(title as u64 + (i as u64) * 256, 256),
            );
            assert!(heap.mirror(slot, handles[i], true).is_some());
            assert!(heap.kept.any(slot), "the normal table descriptor has a real buffer");
            assert_eq!(heap.said_at(slot), Some(null));
        }
        let handle_for = |index| SLOTS.iter().position(|&slot| slot == index).map(|i| handles[i]);
        heap.recover_region_buffers(handle_for);
        for &slot in &SLOTS {
            assert_eq!(heap.said_at(slot), Some(null), "there is still no room");
        }
        let _ = heap.buffer_changes();

        for &slot in &SLOTS {
            region.return_unused(offsets[slot as usize]);
        }
        heap.recover_region_buffers(handle_for);
        let changes = heap.buffer_changes();
        for &slot in &SLOTS {
            let expected = base + offsets[slot as usize];
            assert_eq!(heap.said(slot), Some(0));
            assert_eq!(heap.said_at(slot), Some(expected));
            assert!(heap.kept.any(expected));
            assert!(changes.contains(&slot));
        }
        heap.recover_region_buffers(handle_for);
        for &slot in &SLOTS {
            assert_eq!(heap.said_at(slot), Some(base + offsets[slot as usize]));
        }
    }

    #[test]
    fn deferred_buffer_to_texture_rewrite_waits_for_gpu_idle() {
        use std::sync::atomic::Ordering;
        use victory_shader::emit::SLOT_NOT_BUFFER;

        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        let mut slot_mem = [0u32; 8];
        let handle = slot_mem.as_mut_ptr() as u64;

        // First record a constant buffer at slot 2 while GPU is idle (for_draw = true makes it live).
        TEST_SLOT_DEFER.set(Some(SlotDefer::Kind));
        crate::host::TEST_GPU_BUSY.store(false, Ordering::Release);
        crate::descriptor::record(handle, View::Constant(0x1000, 256));
        let _ = heap.mirror(2, handle, true);
        assert!(heap.had_buffer_get(2));
        assert_eq!(heap.said(2), Some(0));

        // Now mark GPU busy and overwrite the title record with a texture:
        // SLOT_STRIDES flips to SLOT_NOT_BUFFER, while the live slot rewrite is deferred.
        crate::host::TEST_GPU_BUSY.store(true, Ordering::Release);
        crate::descriptor::record(handle, texture);
        let before_pending = DEFERRED_PENDING.load(Ordering::Acquire);
        let _ = heap.mirror(2, handle, true);
        assert_eq!(heap.said(2), Some(SLOT_NOT_BUFFER));
        assert!(heap.had_buffer_get(2), "had_buffer stays set until flushed while idle");
        assert_eq!(DEFERRED_PENDING.load(Ordering::Acquire), before_pending + 1);

        // Once GPU is idle, flush completes the rewrite and clears had_buffer.
        crate::host::TEST_GPU_BUSY.store(false, Ordering::Release);
        heap.flush_deferred();
        assert_eq!(DEFERRED_PENDING.load(Ordering::Acquire), before_pending);
        assert!(!heap.had_buffer_get(2));
        assert_eq!(heap.said(2), Some(SLOT_NOT_BUFFER));

        // Reverse direction: a live texture slot transitioning to a buffer while GPU is busy
        // must keep SLOT_NOT_BUFFER and defer so stale T# in GPU K$ cannot be read as V#.
        heap.had_texture_set(2);
        crate::host::TEST_GPU_BUSY.store(true, Ordering::Release);
        crate::descriptor::record(handle, View::Constant(0x1000, 256));
        let _ = heap.mirror(2, handle, true);
        assert_eq!(heap.said(2), Some(SLOT_NOT_BUFFER), "T# -> V# keeps SLOT_NOT_BUFFER while busy");
        assert!(heap.had_texture_get(2));
        assert_eq!(DEFERRED_PENDING.load(Ordering::Acquire), before_pending + 1);

        crate::host::TEST_GPU_BUSY.store(false, Ordering::Release);
        heap.flush_deferred();
        assert_eq!(DEFERRED_PENDING.load(Ordering::Acquire), before_pending);
        assert!(!heap.had_texture_get(2));
        assert!(heap.had_buffer_get(2));
        assert_eq!(heap.said(2), Some(0));

        // A slot never made (a null texture view, neither bit set) becoming
        // a buffer while busy: `Kind` makes it at once, `Strict` defers.
        let mut other = [0u32; 8];
        let other_handle = other.as_mut_ptr() as u64;
        crate::descriptor::record(other_handle, View::Constant(0x1000, 256));
        crate::host::TEST_GPU_BUSY.store(true, Ordering::Release);
        let _ = heap.mirror(5, other_handle, true);
        assert_eq!(heap.said(5), Some(0), "Kind: a null slot becomes a buffer at once");
        TEST_SLOT_DEFER.set(Some(SlotDefer::Strict));
        let _ = heap.mirror(6, other_handle, true);
        assert_eq!(heap.said(6), Some(SLOT_NOT_BUFFER), "Strict: deferred while busy");
        assert!(!heap.had_buffer_get(6));
        assert_eq!(DEFERRED_PENDING.load(Ordering::Acquire), before_pending + 1);
        crate::host::TEST_GPU_BUSY.store(false, Ordering::Release);
        heap.flush_deferred();
        assert_eq!(DEFERRED_PENDING.load(Ordering::Acquire), before_pending);
        assert!(heap.had_buffer_get(6));
        assert_eq!(heap.said(6), Some(0));
        TEST_SLOT_DEFER.set(None);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }
}

#[cfg(test)]
mod record_print_tests {
    use super::record_print;

    /// Equal records print alike; a record that differs in any one byte,
    /// or in its length, prints otherwise.
    #[test]
    fn a_record_that_changed_prints_otherwise() {
        let record: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37).wrapping_add(5)).collect();
        let print = record_print(&record);
        assert_eq!(print, record_print(&record.clone()));
        for at in 0..32 {
            for bit in 0..8 {
                let mut other = record.clone();
                other[at] ^= 1 << bit;
                assert_ne!(record_print(&other), print, "byte {at} bit {bit}");
            }
        }
        assert_ne!(record_print(&record[..16]), print);
        assert_ne!(record_print(&[0u8; 32]), record_print(&[0u8; 16]));
        // A record of zeros is told from "never looked at" by the caller's `| 1`.
        assert_ne!(record_print(&[0u8; 32]) | 1, 0);
    }
}

#[cfg(test)]
mod own_copy_tests {
    use super::{constant_window, own_bytes_if, raw_own_bytes};

    /// A buffer view gets a copy of its own bytes only when it has no host
    /// view on its buffer's copy: off that copy's elements, and not a
    /// structured view that can be a raw view of the same bytes.
    /// A constant buffer view off 256 bytes: a 128 KiB copy from its 64 KiB
    /// line plus its offset in 256, which holds the whole view on 256.
    #[test]
    fn an_unaligned_constant_buffer_gets_a_copy_where_it_is_on_256() {
        for (address, size) in [(0xd_9908_f970u64, 16u32), (0xe97_d570, 160), (0xe4b_04f0, 128), (0xc36_9620, 480), (0x1_0000_fff0, 65536)] {
            let (start, len) = constant_window(address, size).unwrap();
            assert_eq!((address - start) % 256, 0, "{address:#x}");
            assert!(start <= address && address - start < 1 << 16);
            assert!(address - start + u64::from(size.next_multiple_of(256)) <= len, "{address:#x} {size}");
            assert_eq!(start % 256, address % 256);
        }
        // Views of one 64 KiB with one offset share a copy.
        assert_eq!(constant_window(0xe97_d570, 160), constant_window(0xe97_e270, 480));
        assert_ne!(constant_window(0xe97_d570, 160), constant_window(0xe97_e220, 160));
        assert_eq!(constant_window(0x1000, 0), None);
        assert_eq!(constant_window(0x1000, 65537), None);
    }

    /// A raw view on 4 bytes of its copy but not on 16 gets its own bytes;
    /// on 16, or not raw, it does not.
    #[test]
    fn a_raw_view_off_sixteen_gets_its_own_bytes() {
        let base = 0x10_0000;
        assert_eq!(raw_own_bytes(true, 0, base, 1, 16, true), Some((base + 4, 64)));
        assert_eq!(raw_own_bytes(true, 0, base, 2, 16, true), Some((base + 8, 64)));
        assert_eq!(raw_own_bytes(true, 8, base, 2, 16, true), None);
        assert_eq!(raw_own_bytes(true, 0, base, 4, 16, true), None);
        assert_eq!(raw_own_bytes(true, 0, base, 1, 16, false), None);
        assert_eq!(raw_own_bytes(false, 0, base, 1, 16, true), None);
        assert_eq!(raw_own_bytes(true, 0, base, 1, 0, true), None);
        assert_eq!(raw_own_bytes(true, 2, base, 1, 16, true), None);
    }

    #[test]
    fn a_view_off_its_copys_elements_gets_its_own_bytes() {
        let base = 0xd_9000_0000u64;
        // On an element: the buffer's copy (the two cases of every run's
        // log are the ones below).
        assert_eq!(own_bytes_if(true, 24, base, 3, 10, 12, 0, false), None);
        assert_eq!(own_bytes_if(true, 0, base, 0, 10, 12, 0, false), None);
        // A typed view of 12-byte elements, 5,222,240 bytes into its copy
        // (8 past an element): its own bytes, from its first element.
        assert_eq!(own_bytes_if(true, 5_222_240, base, 3, 10, 12, 0, false), Some((base + 36, 120)));
        // A structured view of 32-byte elements 8 bytes in: not on 16, so
        // no raw view of the copy either.
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 32, 32, true), Some((base + 64, 128)));
        // The same 16 bytes in: off its elements, but a raw view of the
        // copy's bytes does (as before).
        assert_eq!(own_bytes_if(true, 16, base, 2, 4, 32, 32, true), None);
        // No elements, no size, or the switch off: as before.
        assert_eq!(own_bytes_if(true, 8, base, 2, 0, 32, 32, true), None);
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 0, 0, false), None);
        assert_eq!(own_bytes_if(false, 8, base, 2, 4, 32, 32, true), None);
    }
}
