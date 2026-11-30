//! Remember texture spans found to change after upload so a rewritten
//! descriptor can keep checking that memory on the shorter schedule.
//! Adapted from Chris James's trustno1-coder/VIctory-NVIDIA commit 76db3ec
//! (GPL-3.0-or-later). This cache keys the address and span together.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

type Span = (u64, u64);
const CAPACITY: usize = 4096;

#[derive(Default)]
struct History {
    spans: HashSet<Span>,
}

impl History {
    fn note(&mut self, span: Span) {
        if self.spans.len() >= CAPACITY && !self.spans.contains(&span) {
            self.spans.clear();
        }
        self.spans.insert(span);
    }
}

static HISTORY: OnceLock<Mutex<History>> = OnceLock::new();

fn configured_interval() -> Option<u64> {
    static INTERVAL: OnceLock<Option<u64>> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("VICTORY_PAINTED_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(120))
    })
}

pub(crate) fn note(span: Span) {
    if configured_interval().is_some() {
        HISTORY.get_or_init(Mutex::default)
            .lock().unwrap_or_else(|e| e.into_inner()).note(span);
    }
}

pub(crate) fn interval(span: Span) -> Option<u64> {
    let wait = configured_interval()?;
    let known = HISTORY.get()?.lock().unwrap_or_else(|e| e.into_inner());
    known.spans.contains(&span).then_some(wait)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_texture_spans_are_bounded_and_include_the_length() {
        let mut known = History::default();
        let first = (64, 2048);
        for i in 0..CAPACITY as u64 {
            known.note((64 + i * 4096, 2048));
        }
        assert!(known.spans.contains(&first));
        assert!(!known.spans.contains(&(first.0, 4096)));
        known.note(first);
        assert_eq!(known.spans.len(), CAPACITY);
        known.note((64, 4096));
        assert_eq!(known.spans.len(), 1);
        assert!(!known.spans.contains(&first));
    }
}
