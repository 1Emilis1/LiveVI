//! Sets of 64 KiB blocks of the address space that any thread may ask
//! without a lock.
//!
//! The guards over view memory (`crate::watch`) are asked some thousand
//! times a frame, by the submitting thread and by the threads that refresh
//! host copies, nearly always with the answer "nothing": as sorted sets
//! behind one lock those questions were waited for (12 ms a frame on the
//! submitting thread, 50 ms over the four refreshing ones, with the lock
//! shared between readers). Changes are made by one thread at a time (the
//! guards' lock); what is asked without it is as it was at some moment
//! during the asking.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// Blocks to a part of the set (2 GiB of addresses).
const PART: usize = 1 << 15;
const WORDS: usize = PART / 64;
/// Parts: 47 bits of address, all that a process has.
const PARTS: usize = 1 << 16;

type Part = [AtomicU64; WORDS];

pub(crate) struct BlockSet {
    parts: [AtomicPtr<Part>; PARTS],
}

impl BlockSet {
    pub(crate) const fn new() -> BlockSet {
        BlockSet { parts: [const { AtomicPtr::new(std::ptr::null_mut()) }; PARTS] }
    }

    fn part(&self, part: usize) -> Option<&Part> {
        let at = self.parts.get(part)?.load(Ordering::Acquire);
        // SAFETY: null, or made below and never given back.
        unsafe { at.as_ref() }
    }

    pub(crate) fn contains(&self, block: usize) -> bool {
        self.part(block / PART)
            .is_some_and(|p| p[block % PART / 64].load(Ordering::Acquire) >> (block % 64) & 1 != 0)
    }

    /// Adds `block`.
    pub(crate) fn insert(&self, block: usize) {
        let Some(slot) = self.parts.get(block / PART) else {
            return;
        };
        if slot.load(Ordering::Acquire).is_null() {
            let new: Box<Part> = Box::new([const { AtomicU64::new(0) }; WORDS]);
            let new = Box::into_raw(new);
            if slot
                .compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                // SAFETY: made just above and shown to no one.
                drop(unsafe { Box::from_raw(new) });
            }
        }
        if let Some(part) = self.part(block / PART) {
            part[block % PART / 64].fetch_or(1 << (block % 64), Ordering::AcqRel);
        }
    }

    pub(crate) fn extend(&self, blocks: std::ops::Range<usize>) {
        for block in blocks.start..blocks.end.min(PART * PARTS) {
            self.insert(block);
        }
    }

    /// Takes `block` out; true if it was in the set.
    pub(crate) fn remove(&self, block: usize) -> bool {
        self.part(block / PART).is_some_and(|p| {
            let bit = 1 << (block % 64);
            p[block % PART / 64].fetch_and(!bit, Ordering::AcqRel) & bit != 0
        })
    }

    /// Removes every block from the set (keeps allocated part tables).
    pub(crate) fn clear(&self) {
        for slot in &self.parts {
            let at = slot.load(Ordering::Acquire);
            if !at.is_null() {
                // SAFETY: non-null parts live for the program's lifetime.
                let part = unsafe { &*at };
                for word in part {
                    word.store(0, Ordering::Relaxed);
                }
            }
        }
    }

    /// Calls `with` for every block of `blocks` in the set, in order, until
    /// it gives false.
    fn each(&self, blocks: std::ops::Range<usize>, mut with: impl FnMut(usize) -> bool) {
        let end = blocks.end.min(PART * PARTS);
        let mut at = blocks.start;
        while at < end {
            let Some(part) = self.part(at / PART) else {
                at = (at / PART + 1) * PART;
                continue;
            };
            let base = at / 64 * 64;
            let mut word = part[at % PART / 64].load(Ordering::Acquire) & (!0u64 << (at % 64));
            while word != 0 {
                let block = base + word.trailing_zeros() as usize;
                if block >= end || !with(block) {
                    return;
                }
                word &= word - 1;
            }
            at = base + 64;
        }
    }

    /// Whether any block of `blocks` is in the set.
    pub(crate) fn any(&self, blocks: std::ops::Range<usize>) -> bool {
        let mut any = false;
        self.each(blocks, |_| {
            any = true;
            false
        });
        any
    }

    /// The blocks of `blocks` in the set, in order.
    pub(crate) fn list(&self, blocks: std::ops::Range<usize>) -> Vec<usize> {
        let mut list = Vec::new();
        self.each(blocks, |block| {
            list.push(block);
            true
        });
        list
    }

    /// The blocks of `blocks` that are not in the set, in order.
    pub(crate) fn missing(&self, blocks: std::ops::Range<usize>) -> Vec<usize> {
        let mut missing = Vec::new();
        let mut at = blocks.start;
        while at < blocks.end {
            let base = at / 64 * 64;
            let word = self.part(at / PART).map_or(0, |p| p[at % PART / 64].load(Ordering::Acquire));
            let mut word = !word & (!0u64 << (at % 64));
            while word != 0 {
                let block = base + word.trailing_zeros() as usize;
                if block >= blocks.end {
                    break;
                }
                missing.push(block);
                word &= word - 1;
            }
            at = base + 64;
        }
        missing
    }

    /// Whether the set holds every block of `blocks`.
    pub(crate) fn all(&self, blocks: std::ops::Range<usize>) -> bool {
        let mut at = blocks.start;
        while at < blocks.end {
            let base = at / 64 * 64;
            let word = self.part(at / PART).map_or(0, |p| p[at % PART / 64].load(Ordering::Acquire));
            let mut wanted = !0u64 << (at % 64);
            if blocks.end < base + 64 {
                wanted &= !(!0u64 << (blocks.end - base));
            }
            if word & wanted != wanted {
                return false;
            }
            at = base + 64;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_answers_as_a_sorted_one_does() {
        static SET: BlockSet = BlockSet::new();
        let mut sorted = std::collections::BTreeSet::new();
        let mut x = 0x1234_5678_9abc_def1u64;
        let base = 3 * PART - 200;
        for _ in 0..4000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let block = base + (x % 400) as usize;
            if x >> 40 & 3 == 0 {
                assert_eq!(SET.remove(block), sorted.remove(&block));
            } else {
                SET.insert(block);
                sorted.insert(block);
            }
            let from = base + (x >> 20 & 0xff) as usize;
            let to = from + (x >> 50 & 0x7f) as usize;
            let there: Vec<usize> = sorted.range(from..to).copied().collect();
            assert_eq!(SET.list(from..to), there);
            assert_eq!(SET.any(from..to), !there.is_empty());
            assert_eq!(SET.all(from..to), there.len() == to - from);
            let gone: Vec<usize> = (from..to).filter(|b| !sorted.contains(b)).collect();
            assert_eq!(SET.missing(from..to), gone);
            assert_eq!(SET.contains(block), sorted.contains(&block));
        }
        // Past what a process can address: never in it.
        SET.insert(usize::MAX / PART);
        assert!(!SET.contains(usize::MAX));
        assert!(!SET.any(usize::MAX - 5..usize::MAX));
    }
}
