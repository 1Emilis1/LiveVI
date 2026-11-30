//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).

use crate::blockset::BlockSet;
use std::collections::BTreeMap;
use std::sync::Mutex;

const FAILED_BATCH_SLOTS: usize = 256;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Failed multi-range write-watch queries, retried on the next frame.
    failed_batches: [(usize, usize, u64); FAILED_BATCH_SLOTS],
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    /// Coalesced view-memory page ranges guarded ahead by [`ask_once`]:
    /// answered from the journal only when `writes(..., true)` / `asked()`.
    ahead_views: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// Page number → (the asking that last found it written, the asking
    /// that had found it before, its 4 KiB pieces that asking found), for
    /// pages the kernel found; none for pages noted whole ([`note_found`]).
    masks: BTreeMap<usize, (u64, u64, u16)>,
}

static JOURNAL: std::sync::RwLock<Journal> = std::sync::RwLock::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    failed_batches: [(0, 0, 0); FAILED_BATCH_SLOTS],
    ahead: Vec::new(),
    ahead_views: Vec::new(),
    ahead_asked: 0,
    kept: false,
    masks: BTreeMap::new(),
});

/// LiveVI 2026-11-27: notes that the kernel found the 4 KiB page at `at`
/// written, at asking `now`. Per 64 KiB page the journal also keeps which
/// 4 KiB pieces the asking that last found it written found, and the asking
/// that had found it before (`Journal::masks`); every asking posts all it
/// found under one hold of the journal, so a number's pieces are complete.
fn note_found(j: &mut Journal, at: usize, now: u64) {
    let page = at / PAGE;
    let bit = 1u16 << ((at % PAGE) / KERNEL_PAGE);
    let before = j.written.insert(page, now).unwrap_or(0);
    if before == now {
        // Found again under the same number: one more piece. Without an
        // entry of this number the page was noted whole at it and stays so.
        if let Some(m) = j.masks.get_mut(&page)
            && m.0 == now
        {
            m.2 |= bit;
        }
    } else {
        j.masks.insert(page, (now, before, bit));
    }
}

/// The page counts as written whole at `now` (guards, our own writes).
fn note_whole(j: &mut Journal, page: usize, now: u64) {
    j.written.insert(page, now);
    j.masks.remove(&page);
}

thread_local! {
    /// The pieces ([`note_found`]) of the pages of the range the last
    /// [`writes`] or [`asked`] of this thread answered for, in page order:
    /// (page, asking, asking before it, 4 KiB pieces).
    static MASKS: std::cell::RefCell<Vec<(usize, u64, u64, u16)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn keep_masks(j: &Journal, first: usize, last: usize) {
    MASKS.with_borrow_mut(|m| {
        m.clear();
        m.extend(j.masks.range(first..last).map(|(&p, &(a, b, k))| (p, a, b, k)));
    });
}

/// The pieces the last answer of this thread's [`writes`] came with (see
/// [`keep_masks`]); taken, so asked only right after it.
pub(crate) fn take_masks() -> Vec<(usize, u64, u64, u16)> {
    MASKS.take()
}

/// The page ranges `[first, last)` some thread is asking the kernel about
/// without holding [`JOURNAL`] ([`writes`], [`ask_once`], [`ask_ahead`]).
/// View-memory guard askings (`VIEW_ASKING`) are tracked separately because
/// view memory (`MEM_MAPPED`) is disjoint from write-watched memory: this
/// lets `ask_once(0, usize::MAX)` run immediately without stalling behind
/// `known_view` `guard()` calls on other threads, while overlapping view
/// askings still serialize with each other before posting to `JOURNAL`.
static ASKING: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ASKED: std::sync::Condvar = std::sync::Condvar::new();
static VIEW_ASKING: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static VIEW_ASKED: std::sync::Condvar = std::sync::Condvar::new();

/// A place in [`ASKING`] or [`VIEW_ASKING`], given up when dropped.
struct Asking {
    range: (usize, usize),
    view: bool,
}

impl Asking {
    /// Waits for write-watch askings about the same pages to be posted; then
    /// this one is under way.
    fn begin(first: usize, last: usize) -> Asking {
        Self::begin_in(first, last, false)
    }

    /// Waits for view-guard askings about the same pages to be posted; then
    /// this one is under way.
    fn begin_view(first: usize, last: usize) -> Asking {
        Self::begin_in(first, last, true)
    }

    fn begin_in(first: usize, last: usize, view: bool) -> Asking {
        let (lock, cv) = if view {
            (&VIEW_ASKING, &VIEW_ASKED)
        } else {
            (&ASKING, &ASKED)
        };
        let mut under_way = lock.lock().unwrap_or_else(|e| e.into_inner());
        while under_way.iter().any(|&(a, b)| a < last && first < b) {
            under_way = cv.wait(under_way).unwrap_or_else(|e| e.into_inner());
        }
        under_way.push((first, last));
        Asking {
            range: (first, last),
            view,
        }
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let (lock, cv) = if self.view {
            (&VIEW_ASKING, &VIEW_ASKED)
        } else {
            (&ASKING, &ASKED)
        };
        let mut under_way = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = under_way.iter().position(|&r| r == self.range) {
            under_way.swap_remove(i);
        }
        drop(under_way);
        cv.notify_all();
    }
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let _alone = Asking::begin(0, usize::MAX);
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    // View memory the guards hold is left to `writes`, which answers it
    // from the guards ([`known_view`]): the kernel's write watch can only
    // fail there. Asked here with the others, a run holding such a range
    // failed, was asked again by halves down to single ranges, failing
    // each time, and the range then went to `writes` all the same (after
    // triippywhale d0581a55). `VICTORY_VIEW_ASK=1` asks as before.
    #[cfg(feature = "diagnostics")]
    let all = pieces.len();
    pieces.retain(|&(first, _)| !known_view(first * PAGE));
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add((all - pieces.len()) as u64, std::sync::atomic::Ordering::Relaxed);
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    j.ahead_views.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
    normalize_ahead(&mut j.ahead);
}

/// Sorts and merges `ahead` intervals so [`asked`] can use O(log N) binary search.
fn normalize_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() <= 1 {
        return;
    }
    ahead.sort_unstable();
    let mut out = 0usize;
    for i in 1..ahead.len() {
        let (a, b) = ahead[i];
        if a <= ahead[out].1 {
            ahead[out].1 = ahead[out].1.max(b);
        } else {
            out += 1;
            ahead[out] = (a, b);
        }
    }
    ahead.truncate(out + 1);
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// Since the last frame line: ranges of view memory the guards hold that a
/// submission's askings ahead ([`ask_ahead`], [`ask_once`]) left out. Each
/// was a kernel asking that failed, or several, before.
#[cfg(feature = "diagnostics")]
pub(crate) static AHEAD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
        j.ahead.clear();
        j.ahead_views.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// Bumped whenever `title_memory_remapped` removes blocks from `Guards::absent`
/// or `XMemVirtualAlloc` commits memory, so per-frame `UNCOMMITTED_CACHE`
/// entries are invalidated immediately on any commit or remap.
static ABSENT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Called by `xmem::XMemVirtualAlloc` when `MEM_COMMIT` succeeds so per-frame
/// uncommitted-block cache entries are invalidated immediately.
pub fn title_memory_committed() {
    ABSENT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Active `ask_once` generation (non-zero only while a submission's `ask_once`
/// window is open, cleared in `ask_once_end`): lets overlapping refreshes in
/// the same submission share `uncommitted_end` queries without ever skipping a
/// check between submissions or in standalone calls.
static ASK_ONCE_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASK_ONCE_NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) under ONE hold of `JOURNAL`, coalescing both write-watched ranges
/// AND guarded view-memory ranges (guarding coalesced view spans once instead
/// of ~8,000 individual `VIEW_ASKING`/`guard()`/`JOURNAL` calls per frame),
/// and lets that asking stand until [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    static REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *REUSE.get_or_init(|| std::env::var_os("VICTORY_WATCH_REUSE_SCRATCH").is_none_or(|v| v != "0")) {
        thread_local! {
            static SCRATCH: std::cell::RefCell<AskScratch> = const { std::cell::RefCell::new(AskScratch::new()) };
        }
        SCRATCH.with_borrow_mut(|scratch| ask_once_ranges(ranges, scratch));
    } else {
        ask_once_ranges(ranges, &mut AskScratch::new());
    }
}

struct AskScratch {
    pieces: Vec<(usize, usize)>,
    view_pieces: Vec<(usize, usize)>,
    covered_views: Vec<(usize, usize)>,
    view_written: Vec<usize>,
}

impl AskScratch {
    const fn new() -> Self {
        Self {
            pieces: Vec::new(),
            view_pieces: Vec::new(),
            covered_views: Vec::new(),
            view_written: Vec::new(),
        }
    }
}

fn ask_once_ranges(ranges: &[(usize, usize)], scratch: &mut AskScratch) {
    let ask_id = ASK_ONCE_NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ASK_ONCE_GEN.store(ask_id, std::sync::atomic::Ordering::Release);

    let AskScratch { pieces, view_pieces, covered_views, view_written } = scratch;
    pieces.clear();
    pieces.reserve(ranges.len());
    view_pieces.clear();
    covered_views.clear();
    view_written.clear();
    #[cfg(feature = "diagnostics")]
    let mut skipped_views = 0u64;
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let range = (start / PAGE, end.div_ceil(PAGE));
        if known_view(start) {
            view_pieces.push(range);
            continue;
        }
        if known_non_watchable(start) {
            #[cfg(feature = "diagnostics")]
            {
                skipped_views += 1;
            }
            continue;
        }
        pieces.push(range);
    }
    #[cfg(feature = "diagnostics")]
    if skipped_views > 0 {
        AHEAD_VIEWS.fetch_add(skipped_views, std::sync::atomic::Ordering::Relaxed);
    }

    // Coalesce overlapping/adjacent view spans ONLY (never across gaps so we
    // never guard unrelated memory), then run `guard()` once per merged span
    // BEFORE taking `ASKING` / `JOURNAL.write()`.
    let _alone_view = if !view_pieces.is_empty() {
        view_pieces.sort_unstable();
        let mut merged_len = 0usize;
        for i in 1..view_pieces.len() {
            let (a, b) = view_pieces[i];
            if a <= view_pieces[merged_len].1 {
                view_pieces[merged_len].1 = view_pieces[merged_len].1.max(b);
            } else {
                merged_len += 1;
                view_pieces[merged_len] = (a, b);
            }
        }
        view_pieces.truncate(merged_len + 1);
        Some(Asking::begin_view(0, usize::MAX))
    } else {
        None
    };

    covered_views.reserve(view_pieces.len());
    if !view_pieces.is_empty() {
        #[cfg(feature = "diagnostics")]
        let timing = {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_TIMING").is_some_and(|v| v == "1"))
        };
        for &(first, last) in view_pieces.iter() {
            #[cfg(feature = "diagnostics")]
            let started = timing.then(std::time::Instant::now);
            if let Some(written) = guard(first * PAGE, last * PAGE) {
                covered_views.push((first, last));
                view_written.extend(written);
                #[cfg(feature = "diagnostics")]
                if let Some(started) = started {
                    crate::copystat::add(
                        crate::copystat::C::GuardUs,
                        started.elapsed().as_micros() as u64,
                    );
                }
            }
        }
    }

    let _alone = Asking::begin(0, usize::MAX);
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.kept = false;
    j.ahead.clear();
    j.ahead_views.clear();
    if pieces.is_empty() && covered_views.is_empty() {
        return;
    }

    j.asked += 1;
    j.ahead_asked = j.asked;
    let now = j.ahead_asked;
    for page in view_written.drain(..) {
        note_whole(j, page, now);
    }
    if !covered_views.is_empty() {
        // The guarded spans are a subset of the already coalesced view spans.
        j.ahead_views.extend_from_slice(covered_views);
    }

    if !pieces.is_empty() {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cache_frame = if *CACHE.get_or_init(|| {
            std::env::var_os("VICTORY_WATCH_FAILED_BATCH_CACHE").is_none_or(|v| v != "0")
        }) {
            crate::frame::current()
        } else {
            0
        };
        pieces.sort_unstable();
        // Merge overlapping/adjacent page ranges before grouping into kernel calls.
        let mut merged_len = 0usize;
        for i in 1..pieces.len() {
            let (a, b) = pieces[i];
            if a <= pieces[merged_len].1 {
                pieces[merged_len].1 = pieces[merged_len].1.max(b);
            } else {
                merged_len += 1;
                pieces[merged_len] = (a, b);
            }
        }
        pieces.truncate(merged_len + 1);

        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].0 <= last + AHEAD_GAP
                && last.max(pieces[k].1) - first <= AHEAD_MAX
            {
                last = last.max(pieces[k].1);
                k += 1;
            }
            if k - i == 1 {
                if ask_kernel(j, first, last) {
                    j.ahead.push((first, last));
                } else {
                    note_non_watchable_range(first, last);
                }
            } else {
                ask_run_once(j, &pieces[i..k], cache_frame);
            }
            i = k;
        }
        normalize_ahead(&mut j.ahead);
    }
    j.kept = !j.ahead.is_empty() || !j.ahead_views.is_empty();
}

/// Like [`ask_run`], but also asks leaf singletons directly and remembers
/// non-watchable ranges so later submissions skip failed kernel syscalls.
fn ask_run_once(j: &mut Journal, pieces: &[(usize, usize)], cache_frame: u64) {
    if pieces.is_empty() {
        return;
    }
    let first = pieces[0].0;
    // ask_once_ranges merged overlaps before taking this sorted slice.
    let last = pieces[pieces.len() - 1].1;
    // A batch can span reservation boundaries. Remember the failed combined
    // query briefly, while still asking all of its constituent ranges.
    let slot = (first.wrapping_mul(31) ^ last) % FAILED_BATCH_SLOTS;
    let cached = cache_frame != 0 && pieces.len() > 1;
    if !cached || j.failed_batches[slot] != (first, last, cache_frame) {
        if ask_kernel(j, first, last) {
            j.ahead.push((first, last));
            return;
        }
        if cached {
            j.failed_batches[slot] = (first, last, cache_frame);
        }
    }
    if pieces.len() == 1 {
        note_non_watchable_range(first, last);
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_once(j, a, cache_frame);
    ask_run_once(j, b, cache_frame);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    ASK_ONCE_GEN.store(0, std::sync::atomic::Ordering::Release);
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        j.ahead.clear();
        j.ahead_views.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        note_whole(&mut j, page, now);
    }
}

/// We wrote the 64 KiB page numbered `page` of title memory through a
/// view of our own (`crate::inplace::write_own`): no guard was opened and
/// no kernel write-watch bit set, so the journal is told here. The page,
/// and the same physical page at its other title addresses (`others`,
/// page numbers), count as written at a new asking, which every host copy
/// that holds them takes at its next refresh. Returns the asking that had
/// last found `page` written (0: never) and the new one, for the copy
/// that wrote to note itself current.
pub(crate) fn wrote_own(page: usize, others: &[usize]) -> (u64, u64) {
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.asked += 1;
    let now = j.asked;
    // As in [`wrote`]: an asking that stands for a submission, or for a
    // flush, moves with it, or a copy taking the page at the standing
    // asking would find it written "later" at every refresh.
    if j.kept || !j.ahead.is_empty() || !j.ahead_views.is_empty() {
        j.ahead_asked = now;
    }
    let before = j.written.insert(page, now).unwrap_or(0);
    j.masks.remove(&page);
    for &other in others {
        if other != page {
            note_whole(j, other, now);
        }
    }
    (before, now)
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let timing = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_TIMING").is_some_and(|v| v == "1"))
    };
    #[cfg(feature = "diagnostics")]
    let started = timing.then(std::time::Instant::now);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        if let Some(started) = started {
            let us = started.elapsed().as_micros() as u64;
            add(C::WatchUs, us);
            slow(us);
        }
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let at = j.found[k];
        note_found(j, at, now);
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
fn subpage_masks_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SUBPAGE").is_ok_and(|v| v.trim() == "1"))
}

pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    asked_in(start, end, true, subpage_masks_on())
}

fn asked_in(start: usize, end: usize, guarded: bool, with_masks: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.read().unwrap_or_else(|e| e.into_inner());
    let pos = j.ahead.partition_point(|&(a, _)| a <= first);
    let mut covered = pos > 0 && j.ahead[pos - 1].1 >= last;
    if !covered && guarded && !j.ahead_views.is_empty() {
        let vpos = j.ahead_views.partition_point(|&(a, _)| a <= first);
        covered = vpos > 0 && j.ahead_views[vpos - 1].1 >= last;
    }
    covered.then(|| {
        if with_masks {
            keep_masks(&j, first, last);
        }
        (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect())
    })
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_inner(start, end, guarded, subpage_masks_on())
}

fn writes_inner(start: usize, end: usize, guarded: bool, with_masks: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Asked ahead with the submission's other ranges: the journal has it.
    if let Some(known) = asked_in(start, end, guarded, with_masks) {
        return Some(known);
    }
    #[cfg(feature = "diagnostics")]
    let timing = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_TIMING").is_some_and(|v| v == "1"))
    };
    #[cfg(feature = "diagnostics")]
    let started = timing.then(std::time::Instant::now);
    // View memory the guards already hold (or ranges known non-watchable from
    // `ask_once`) cannot be write-watched: skip `Asking::begin` (write-watch
    // queue) and `GetWriteWatch` completely so `ask_once(0, usize::MAX)` never
    // stalls behind `known_view` guard calls and we never repeat doomed kernel
    // syscalls on non-watchable ranges.
    let known_view = guarded && (known_view(first * PAGE) || known_non_watchable(first * PAGE));
    let mut watch_asking = if known_view {
        None
    } else {
        Some(Asking::begin(first, last))
    };
    let mut view_asking: Option<Asking> = None;
    thread_local! {
        /// Room for the kernel's answer.
        static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    let mut found = if known_view {
        Vec::new()
    } else {
        let mut f = FOUND.take();
        f.resize(count.max(f.len()), 0);
        f
    };
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = known_view
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    #[cfg(feature = "diagnostics")]
    if failed && !known_view && guarded {
        failed_asking(first * PAGE, last * PAGE);
    }
    let guarded = if failed {
        count = 0;
        // Release the write-watch asking slot BEFORE entering `guard()` so
        // `ask_once` never blocks on view-memory `VirtualQuery`/`VirtualProtect`.
        drop(watch_asking.take());
        if !guarded {
            if !known_view {
                FOUND.set(found);
            }
            return None;
        }
        view_asking = Some(Asking::begin_view(first, last));
        #[cfg(feature = "diagnostics")]
        let guarding = timing.then(std::time::Instant::now);
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        if let Some(guarding) = guarding {
            crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
        }
        match written {
            Some(written) => written,
            None => {
                if !known_view {
                    FOUND.set(found);
                }
                return None;
            }
        }
    } else {
        Vec::new()
    };
    // The kernel's answers are 4 KiB pages (`note_found` keeps which); the
    // guards' are whole pages.
    let nothing = count == 0 && guarded.is_empty();
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        if let Some(started) = started {
            let us = started.elapsed().as_micros() as u64;
            add(C::WatchUs, us);
            slow(us);
        }
    }
    if nothing {
        // Nothing to post: the number that stands is this asking's. Every
        // page in the journal was posted at it or before it.
        let j = JOURNAL.read().unwrap_or_else(|e| e.into_inner());
        if j.asked != 0 {
            if !known_view {
                FOUND.set(found);
            }
            keep_masks(&j, first, last);
            return Some((j.asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()));
        }
    }
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // Numbered as it is posted: a number taken before the asking could lie
    // below that of a copy which took one of these pages meanwhile.
    j.asked += 1;
    let now = j.asked;
    for &at in &found[..count] {
        note_found(j, at, now);
    }
    if !known_view {
        FOUND.set(found);
    }
    for page in guarded {
        note_whole(j, page, now);
    }
    keep_masks(j, first, last);
    let _ = (&watch_asking, &view_asking);
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2048 != 0 {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    let (protected, clean, absent, viewed, aliased) = {
        let g = guards();
        let b = start / BLOCK;
        (g.protected.contains(b), g.clean.contains(b), g.absent.contains(b), g.viewed.contains(b), g.aliased.contains(b))
    };
    tracing::info!(
        "a failed write-watch asking (one in 2048): {start:#x}+{:#x}; Windows says (answered {n}): base {:#x} region {:#x} state {:#x} type {:#x} protect {:#x} allocation protect {:#x}; \
         the guards of its first block: protected {protected} clean {clean} absent {absent} viewed {viewed} aliased {aliased}; is a view: {}",
        end - start,
        info.BaseAddress as usize,
        info.RegionSize,
        info.State,
        info.Type,
        info.Protect,
        info.AllocationProtect,
        is_view(start, end)
    );
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes_inner(from, to, true, true) else {
            return Vec::new();
        };
        let masks = take_masks();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut push_range = |start: usize, end: usize| {
            if start >= end {
                return;
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        };
        for (page, write) in pages {
            let last_seen = seen.get(&page).copied().unwrap_or(0);
            if last_seen >= write {
                continue;
            }
            let page_start = page * PAGE;
            let page_end = (page + 1) * PAGE;
            if page_start.max(from) >= page_end.min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if page_start.max(self.start) >= from && page_end.min(self.end) <= to {
                seen.insert(page, write);
            }
            // When `GetWriteWatch` gave us the exact 4 KiB subpage mask for
            // this asking (and `last_seen >= before`), return only the dirty
            // 4 KiB runs instead of the whole 64 KiB page (up to 16x less work
            // in `descriptor::sync_heaps`).
            if let Ok(mi) = masks.binary_search_by_key(&page, |m| m.0)
                && let (_, asked, before, bits) = masks[mi]
                && asked == write
                && last_seen >= before
                && bits != 0
                && bits != u16::MAX
            {
                let mut m = bits;
                while m != 0 {
                    let b0 = m.trailing_zeros() as usize;
                    let shifted = m >> b0;
                    let run = shifted.trailing_ones() as usize;
                    let s = (page_start + b0 * KERNEL_PAGE).max(from);
                    let e = (page_start + (b0 + run) * KERNEL_PAGE).min(to);
                    push_range(s, e);
                    if b0 + run >= 16 {
                        break;
                    }
                    m &= !(((1u16 << run) - 1) << b0);
                }
            } else {
                push_range(page_start.max(from), page_end.min(to));
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
/// Whether any 64 KiB block in `[start, start + len)` has an aliased virtual
/// view mapped to the same physical pages (`Guards::aliased`).
pub(crate) fn has_alias_in(start: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let end = start.saturating_add(len);
    let g = guards_seen();
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    (first..last).any(|b| g.aliased.contains(b))
}

fn known_view(start: usize) -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ask = *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    });
    if ask {
        return false;
    }
    let g = guards_seen();
    let first = start / BLOCK;
    g.protected.contains(first)
        || g.absent.contains(first)
        || g.hot.contains(first)
        || (view_known() && g.viewed.contains(first))
}

/// Faults on the same 64 KiB view block within a single frame before leaving it
/// read-write (`VICTORY_HOT_UNGUARD`, default 0 = off). Leaving blocks
/// read-write causes `guard()` to report them dirty on every single submission
/// of a frame (36-80x/frame), inflating copies from ~280 MB to 400-1,600 MB
/// and tripling card hash passes; keep opt-in only.
fn hot_unguard_threshold() -> u64 {
    static THRESH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("VICTORY_HOT_UNGUARD")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

/// Lock-free per-block in-frame fault counter:
/// `(block_tag: 38 bits) | (frame: 20 bits << 38) | (count: 6 bits << 58)`.
static HOT_TRACK: [std::sync::atomic::AtomicU64; 16384] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16384];
/// Last 120-frame cooldown bucket cleared from `Guards::hot`.
static HOT_COOL_BUCKET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Guards {
    /// Blocks we made read-only.
    protected: BlockSet,
    /// Of those, the ones not written since a copy took them.
    clean: BlockSet,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BlockSet,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: BlockSet,
    /// With [`view_known`]: blocks made read-only at least once since the
    /// runtime last mapped or unmapped them. They are view memory whether
    /// their guard stands now or a write has opened it.
    viewed: BlockSet,
    /// Blocks whose single-range `GetWriteWatch` failed (non-watchable memory);
    /// cleared on `title_memory_remapped` so `ask_once` never repeats hundreds
    /// of doomed kernel syscalls per frame.
    non_watchable: BlockSet,
    /// Hot view blocks faulting >= `hot_unguard_threshold()` times in one frame:
    /// left `PAGE_READWRITE` and reported written until cooled down every 120
    /// frames or remapped.
    hot: BlockSet,
}

fn known_non_watchable(start: usize) -> bool {
    guards_seen().non_watchable.contains(start / BLOCK)
}

fn note_non_watchable_range(first_page: usize, last_page: usize) {
    let end = last_page.max(first_page + 1).min(first_page.saturating_add(4096));
    guards_seen().non_watchable.extend(first_page..end);
}

/// Whether a block once guarded stays known as view memory while its
/// guard is open (`VICTORY_VIEW_KNOWN=1`; off by default).
///
/// A range whose first block the title wrote since the last check has
/// that block neither read-only nor noted absent, so nothing says it is a
/// view: the kernel's write watch is asked and fails, and then Windows is
/// asked what the memory is (`is_view`), a walk of the page tables to the
/// end of the pages that share the first one's state. In runs 222 and 225
/// that was 338-450 failed askings a frame and 6.5-7.8 ms a frame of the
/// submitting thread in `VirtualQuery`. With the switch the block is
/// remembered from the time it was first made read-only until the runtime
/// maps or unmaps it ([`title_memory_remapped`]).
///
/// `VICTORY_VIEW_KNOWN=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log, for measuring it in one scene. (Blocks
/// noted in one phase are forgotten at a remapping in either.)
fn view_known() -> bool {
    /// 0 off, 1 on (default), 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_VIEW_KNOWN").as_deref() {
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => 1,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "view memory stays known while its guard is open from now (VICTORY_VIEW_KNOWN=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

static GUARDS: Guards = Guards {
    protected: BlockSet::new(),
    clean: BlockSet::new(),
    absent: BlockSet::new(),
    aliased: BlockSet::new(),
    viewed: BlockSet::new(),
    non_watchable: BlockSet::new(),
    hot: BlockSet::new(),
};

/// Held by whoever changes [`GUARDS`], or the protection that goes with
/// them; looking ([`guards_seen`]) needs no lock.
static GUARDING: Mutex<()> = Mutex::new(());

/// The guards, held to be changed.
struct Held(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        &GUARDS
    }
}

fn guards() -> Held {
    Held(GUARDING.lock().unwrap_or_else(|e| e.into_inner()))
}

/// [`guards`], to look only.
fn guards_seen() -> &'static Guards {
    &GUARDS
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards_seen().clean.contains(page)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && {
        let g = guards_seen();
        if first < last && g.clean.all(first..last) {
            // Nothing written, mapped or new since the range was last taken.
            return Some(Vec::new());
        }
        g.protected.contains(first)
            || g.absent.contains(first)
            || g.hot.contains(first)
            || (view_known() && g.viewed.contains(first))
    };
    if !known && !is_view(start, end) {
        return None;
    }
    if !known && view_known() {
        guards().viewed.extend(first..last.min(first.saturating_add(4096)));
    }
    install();
    let hot_thresh = hot_unguard_threshold();
    if hot_thresh > 0 {
        let bucket = crate::frame::current() / 120;
        if HOT_COOL_BUCKET.load(std::sync::atomic::Ordering::Relaxed) != bucket
            && HOT_COOL_BUCKET.swap(bucket, std::sync::atomic::Ordering::Relaxed) != bucket
        {
            guards().hot.clear();
        }
    }
    // Blocks noted absent and still uncommitted: Windows is asked about
    // them before the guards are held (it walks page tables). Ordinary
    // commits need no runtime mapping notification; one query serves the
    // following blocks in the same region.
    // LiveVI Wave 14: cache verified-uncommitted blocks per frame + ABSENT_EPOCH
    // (invalidated immediately when `title_memory_remapped` clears any absent
    // block) instead of per submission (11x/frame), avoiding ~1,000 redundant
    // `VirtualQuery` syscalls per frame over 4 MiB windows. When `frame == 0`
    // (unit tests / pre-frame), falls back to per-`ask_once` `ask_gen`.
    static ABSENT_CACHE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let absent_cache = *ABSENT_CACHE_ON.get_or_init(|| {
        std::env::var_os("VICTORY_ABSENT_CACHE").is_none_or(|v| v != "0")
    });
    const UNCOMMITTED_SLOTS: usize = 32768;
    const UNCOMMITTED_MASK: usize = UNCOMMITTED_SLOTS - 1;
    static UNCOMMITTED_CACHE: [std::sync::atomic::AtomicU64; UNCOMMITTED_SLOTS] =
        [const { std::sync::atomic::AtomicU64::new(0) }; UNCOMMITTED_SLOTS];
    let ep = ABSENT_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let cache_tag: u64 = if !absent_cache {
        0
    } else if crate::draw::drawn() > 1_000 {
        let frame = crate::frame::current().max(1);
        (((frame.wrapping_mul(0x9e37) ^ ep.wrapping_mul(0x517c)) & 0xffff_fffe) | 1) & 0xffff_ffff
    } else {
        let ask_gen = ASK_ONCE_GEN.load(std::sync::atomic::Ordering::Acquire);
        if ask_gen > 0 {
            (((ask_gen.wrapping_mul(0x9e37) ^ ep.wrapping_mul(0x517c)) & 0xffff_fffe) | 1) & 0xffff_ffff
        } else {
            0
        }
    };
    // Compute `clean.missing(first..last)` ONCE (eliminates duplicate BlockSet
    // scans + `absent.list()` allocation) and filter verified-uncommitted absent
    // blocks in a single pass before touching `guards()`.
    let g_seen = guards_seen();
    let missing = g_seen.clean.missing(first..last);
    if missing.is_empty() {
        return Some(Vec::new());
    }
    let mut to_guard: Vec<usize> = Vec::new();
    let mut uncommitted_until = first;
    for &block in &missing {
        if g_seen.absent.contains(block) {
            if block < uncommitted_until {
                continue;
            }
            if cache_tag != 0 {
                let want = ((block as u64) << 32) | cache_tag;
                if UNCOMMITTED_CACHE[block & UNCOMMITTED_MASK].load(std::sync::atomic::Ordering::Relaxed) == want {
                    continue;
                }
            }
            uncommitted_until = uncommitted_end(block);
            if block < uncommitted_until {
                if cache_tag != 0 {
                    let cap = uncommitted_until.min(block + 512);
                    for b in block..cap {
                        UNCOMMITTED_CACHE[b & UNCOMMITTED_MASK]
                            .store(((b as u64) << 32) | cache_tag, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                continue;
            }
        }
        to_guard.push(block);
    }
    if to_guard.is_empty() {
        return Some(Vec::new());
    }
    let mut written = Vec::with_capacity(to_guard.len());
    // The guards are held a chunk of blocks at a time, not for the whole
    // range (local, LiveVI 2026-11-27): a title thread whose write faults
    // waits for them in `on_write`, and a CPU profile showed those threads
    // waiting in half of `on_write`'s time while a pass here made a long
    // range read-only. Between chunks a block of the range may be written
    // (it was not clean, so it is made read-only and copied after the write)
    // or taken by another pass (then made read-only and copied twice).
    const CHUNK: usize = 64;
    for chunk in to_guard.chunks(CHUNK) {
    let g = guards();
    // Blocks to make read-only, one after the other.
    let mut run: Option<(usize, usize)> = None;
    for &block in chunk {
        if g.clean.contains(block) {
            // Taken by another pass since the list was made.
            continue;
        }
        if g.absent.contains(block) {
            g.absent.remove(block);
        }
        written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
        if g.protected.contains(block) {
            // Written through the runtime or at another view of its
            // pages, still read-only here.
            g.clean.insert(block);
            link(&g, block);
            continue;
        }
        if hot_thresh > 0 && g.hot.contains(block) {
            // Hot block faulting many times per frame: leave read-write so we
            // avoid repeated kernel TLB shootdowns until the next cooldown.
            if let Some((from, until)) = run.take() {
                protect(&g, from, until);
            }
            continue;
        }
        match &mut run {
            Some((_, until)) if *until == block => *until = block + 1,
            _ => {
                if let Some((from, until)) = run.replace((block, block + 1)) {
                    protect(&g, from, until);
                }
            }
        }
    }
    if let Some((from, until)) = run {
        protect(&g, from, until);
    }
    }
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    if !view_guard() {
        return;
    }
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            let shown = crate::inplace::pages_of(block * BLOCK);
            // One view (nothing else to guard), or the page the title shows
            // wherever it has nothing (thousands of views): each view of
            // that one is guarded by itself.
            if shown.len() < 2 || shown.len() > MANY_VIEWS {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for alias in shown {
                let alias = alias / BLOCK;
                g.aliased.insert(alias);
                if alias != block {
                    protect_alias(g, alias);
                }
            }
        }
    }
}

/// `block` is read-only and has just been noted clean: its pages may have
/// been opened at another view meanwhile (with [`keep_aliases`], `open`
/// opens the written view alone). Every view of them is made read-only
/// again and noted guarded together, as [`protect`] does for a block it
/// makes read-only itself. Nothing to do while they still are.
fn link(g: &Guards, block: usize) {
    if !view_guard() || g.aliased.contains(block) {
        return;
    }
    let shown = crate::inplace::pages_of(block * BLOCK);
    if shown.len() < 2 || shown.len() > MANY_VIEWS {
        return;
    }
    for alias in shown {
        let alias = alias / BLOCK;
        g.aliased.insert(alias);
        if alias != block {
            protect_alias(g, alias);
        }
    }
}

/// Whether a write to a guarded page opens the written view alone: the
/// other views of the page count as written and stay read-only (a write
/// through one of them faults, as any write to a guarded block does).
///
/// Opened with the written view, all of them were made read-only again at
/// the next check: in the opening cutscene 513 written pages of four views
/// each are some 4,000 calls of `VirtualProtect` a frame, 20 ms, one after
/// the other under the guards' lock. `VICTORY_VIEW_KEEP=0` opens them all,
/// as before.
fn keep_aliases() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_KEEP").is_none_or(|v| v != "0"))
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it.
fn protect_alias(g: &Guards, block: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if g.protected.contains(block) {
        return;
    }
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
        g.protected.insert(block);
        if view_known() {
            g.viewed.insert(block);
        }
    }
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    let note = |g: &Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if view_known() {
            g.viewed.extend(from..to);
        }
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else {
            #[cfg(feature = "diagnostics")]
            let error = std::io::Error::last_os_error();
            if block < uncommitted_end(block) {
                g.absent.insert(block);
            } else {
                // Diagnostics: a committed block that will not be made
                // read-only is reported written at every asking and never
                // known to the guards (one in 1,024 said).
                #[cfg(feature = "diagnostics")]
                {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 1024 == 0 {
                        tracing::info!("a block of title memory could not be made read-only (one in 1024): {:#x}: {error}", block * BLOCK);
                    }
                }
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them count as written too ([`keep_aliases`]): the
/// write that faulted (or is ours, `crate::host::copy_mapped`) goes through
/// one view, and every guard over the pages must copy them again.
fn open(g: &Guards, start: usize, end: usize) -> bool {
    let any = open_here(g, start, end);
    if start >= end {
        return any;
    }
    let aliased: Vec<usize> = g.aliased.list(start / BLOCK..end.div_ceil(BLOCK));
    for block in aliased {
        g.aliased.remove(block);
        for alias in crate::inplace::pages_of(block * BLOCK) {
            let other = alias / BLOCK;
            let opened = other != block
                && if keep_aliases() && !(start / BLOCK..end.div_ceil(BLOCK)).contains(&other) {
                    g.protected.contains(other) && {
                        g.clean.remove(other);
                        true
                    }
                } else {
                    open_here(g, alias, alias.saturating_add(BLOCK))
                };
            if opened {
                #[cfg(feature = "diagnostics")]
                ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g.aliased.remove(alias / BLOCK);
        }
    }
    any
}

/// [`open`] for one range, without the other views of its pages.
fn open_here(g: &Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .list(start / BLOCK..end.div_ceil(BLOCK));
    for &block in &blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    !blocks.is_empty()
}

/// Whether [`open`] of `[start, end)` would find anything, asked with the
/// guards held shared: most of our own writes go to blocks that stand open.
fn any_guarded(start: usize, end: usize) -> bool {
    let blocks = start / BLOCK..end.div_ceil(BLOCK);
    if blocks.is_empty() {
        return false;
    }
    let g = guards_seen();
    g.protected.any(blocks.clone()) || g.aliased.any(blocks)
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let end = at.saturating_add(len);
    if any_guarded(at, end) {
        open(&guards(), at, end);
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("guards") => 1,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        // Default: bit 1 (open guards) + bit 2 (re-queue already-uploaded
        // placed textures written behind guards by DirectStorage — fixes
        // ~10k DirectStorage-race black textures at ~2.5 slots/frame).
        _ => 3,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    let range = at / BLOCK..end.div_ceil(BLOCK);
    if range.clone().any(|b| guards_seen().protected.contains(b)) {
        let g = guards();
        let guarded = g.protected.list(range).len() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    let g = guards();
    for &(at, n) in &ranges {
        if open_here(&g, at, at.saturating_add(n)) {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>, std::time::Instant);

impl Drop for Remapping {
    fn drop(&mut self) {
        // From asking for the lock until it is let go (the frame log).
        crate::framelog::add(crate::framelog::T::RemapUs, self.1.elapsed().as_micros() as u64);
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    let asked = std::time::Instant::now();
    let held = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(crate::framelog::T::RemapWaitUs, asked.elapsed().as_micros() as u64);
    Remapping(held, asked)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.list(range.clone());
    if !absent.is_empty() {
        for block in absent {
            g.absent.remove(block);
        }
        ABSENT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    let blocks: Vec<usize> = g.protected.list(range);
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
    }
    let aliased: Vec<usize> = g.aliased.list(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
    for block in aliased {
        g.aliased.remove(block);
    }
    let non_watch: Vec<usize> = g.non_watchable.list(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
    for block in non_watch {
        g.non_watchable.remove(block);
    }
    let hot_blocks: Vec<usize> = g.hot.list(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
    for block in hot_blocks {
        g.hot.remove(block);
    }
    if view_known() {
        // The runtime calls this for two things only (`xmem`: `map` and
        // `unmap`): a range it has just mapped a section's pages into,
        // and a view it is about to make a placeholder again. Either way
        // what stands there is view memory or a hole in it, which is what
        // `is_view` would answer for a range that begins there; and the
        // write watch's asking can only fail there. The title remaps some
        // 83 times a frame, and each time the blocks were forgotten, so
        // that the next asking about each range went to the kernel twice
        // (run 235: 266 to 565 failed askings a frame with the blocks
        // remembered from their guards alone, no fewer than without).
        g.viewed.extend(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
        return;
    }
    // What the range shows is new: no longer known to be a view.
    let viewed: Vec<usize> = g.viewed.list(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
    for block in viewed {
        g.viewed.remove(block);
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let g = guards();
        if open(&g, at, at + 1) {
            let thresh = hot_unguard_threshold();
            if thresh > 0 {
                let block = at / BLOCK;
                let tag = (block as u64) & 0x3f_ffff_ffff;
                let frame = crate::frame::current() & 0xf_ffff;
                let idx = (block ^ (block >> 14)) & (HOT_TRACK.len() - 1);
                let prev = HOT_TRACK[idx].load(std::sync::atomic::Ordering::Relaxed);
                let count = if (prev & 0x3f_ffff_ffff) == tag && ((prev >> 38) & 0xf_ffff) == frame {
                    ((prev >> 58) + 1).min(63)
                } else {
                    1
                };
                HOT_TRACK[idx].store(
                    tag | (frame << 38) | (count << 58),
                    std::sync::atomic::Ordering::Relaxed,
                );
                if count >= thresh && !g.hot.contains(block) {
                    g.hot.insert(block);
                    g.viewed.insert(block);
                    if view_guard() {
                        let shown = crate::inplace::pages_of(block * BLOCK);
                        if shown.len() >= 2 && shown.len() <= MANY_VIEWS {
                            for alias in shown {
                                let ab = alias / BLOCK;
                                if ab != block {
                                    open_here(&g, alias, alias.saturating_add(BLOCK));
                                    g.hot.insert(ab);
                                    g.viewed.insert(ab);
                                }
                                g.aliased.remove(ab);
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            crate::framelog::add(crate::framelog::T::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later >= now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// With [`keep_aliases`] a write opens its own view alone. Checked again
    /// at the other view only, the pages are guarded at both once more: the
    /// next write through the first view is not missed, however often it
    /// goes on.
    #[test]
    fn a_view_left_read_only_by_a_write_still_sees_the_next_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]));
        for n in 0..3 {
            // SAFETY: the first view, read-write once the handler opened it.
            unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(n) };
            assert!(writable(one + BLOCK));
            assert_eq!(writable(two + BLOCK), !keep_aliases());
            assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "write {n}");
            assert!(!writable(one + BLOCK), "guarded again at the view it was written through");
            assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        }
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        // Through the view that stayed read-only, after one through the other.
        // SAFETY: both views, opened by the handler as they are written.
        unsafe {
            ((one + BLOCK + 8) as *mut u8).write_volatile(7);
            ((two + BLOCK + 9) as *mut u8).write_volatile(8);
        }
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]));
        // SAFETY: the first view, as above.
        unsafe { ((two + 8) as *mut u8).write_volatile(9) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// Scenario S6 (Tier 1): benchmark 400 disjoint 64-KiB `Tracked::take`
    /// ranges (25 MiB / 6,400 dirty 4-KiB subpages per iteration).
    #[test]
    #[ignore = "S6 Tier-1 offline benchmark; run single-process with --profile diag -- --ignored --exact --nocapture --test-threads=1"]
    fn s6_bench_tracked_take_400x64k_write_watch() {
        const RANGES: usize = 400;
        const SUBPAGES: usize = PAGE / KERNEL_PAGE;
        const TOTAL_BYTES: usize = RANGES * PAGE;
        const SAMPLES: usize = 200;

        struct WatchRegion {
            base: usize,
        }
        impl Drop for WatchRegion {
            fn drop(&mut self) {
                // SAFETY: `base` came from a write-watched VirtualAlloc reservation.
                unsafe {
                    VirtualFree(self.base as *mut _, 0, MEM_RELEASE);
                }
            }
        }

        // SAFETY: fresh write-watched allocation; `WatchRegion` releases it.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                TOTAL_BYTES,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0, "VirtualAlloc(MEM_WRITE_WATCH) failed");
        let _region = WatchRegion { base };

        let tracked: Vec<(usize, Tracked)> = (0..RANGES)
            .map(|i| {
                let start = base + i * PAGE;
                let range = track(start, PAGE, false).expect("write-watched range must track");
                (start, range)
            })
            .collect();

        let dirty_all = |value: u8| {
            for i in 0..RANGES {
                let page_base = base + i * PAGE;
                for sub in 0..SUBPAGES {
                    // SAFETY: each byte is inside the committed allocation.
                    unsafe { ((page_base + sub * KERNEL_PAGE) as *mut u8).write_volatile(value) };
                }
            }
        };

        let take_all = || -> (usize, usize) {
            let (mut ranges, mut bytes) = (0usize, 0usize);
            for (start, tracked) in &tracked {
                for (from, to) in tracked.take(*start, *start + PAGE) {
                    ranges += 1;
                    bytes += to - from;
                }
            }
            (ranges, bytes)
        };

        // Check both the dirty-page result and the kernel reset before timing.
        dirty_all(1);
        assert_eq!(take_all(), (RANGES, TOTAL_BYTES));
        assert_eq!(take_all(), (0, 0), "a second take without writes must be empty");

        let mut samples_ms = Vec::with_capacity(SAMPLES);
        for iteration in 0..SAMPLES {
            dirty_all((iteration as u8).wrapping_add(2));
            let started = std::time::Instant::now();
            let (ranges, bytes) = take_all();
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!((ranges, bytes), (RANGES, TOTAL_BYTES));
            samples_ms.push(elapsed_ms);
        }

        samples_ms.sort_by(f64::total_cmp);
        let p50 = samples_ms[(SAMPLES * 50).div_ceil(100) - 1];
        let p95 = samples_ms[(SAMPLES * 95).div_ceil(100) - 1];
        println!(
            "s6_watch_take: ranges={RANGES} dirty_pages={} samples={SAMPLES} p50={p50:.3}ms p95={p95:.3}ms min={:.3}ms max={:.3}ms",
            RANGES * SUBPAGES,
            samples_ms[0],
            samples_ms[SAMPLES - 1],
        );
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}
