//! Safely make previously observed host pipelines before a game run. Each
//! compiler batch runs in a child process so a driver crash is isolated.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use victory_hle::known_pipelines as known;

const AT_ONCE: usize = 40;
const MAX_AT_ONCE: usize = 256;
const LONGEST: Duration = Duration::from_secs(180);
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

pub fn run(
    jobs: Option<usize>,
    limit: Option<usize>,
    again: bool,
    all: bool,
    these: Option<String>,
) -> Result<()> {
    let dir = folder()?;
    std::fs::create_dir_all(&dir)?;
    if let Some(these) = these {
        return make(&dir, &these);
    }

    let began = Instant::now();
    anyhow::ensure!(
        known::use_translations(dir.with_file_name("shaders")),
        "could not initialize the host D3D12 device; refusing to mark pipelines warm"
    );
    let fingerprint = known::fingerprint();
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let keys = known::keys(&dir);

    let mut done = HashSet::new();
    for line in std::fs::read_to_string(&done_file)
        .unwrap_or_default()
        .lines()
    {
        if let Some((fp, key)) = line.split_once(' ')
            && fp == fingerprint
        {
            done.insert(key.to_owned());
        }
    }
    let mut bad = HashSet::new();
    for line in std::fs::read_to_string(&bad_file)
        .unwrap_or_default()
        .lines()
    {
        let mut parts = line.splitn(3, ' ');
        if let (Some(fp), Some(key)) = (parts.next(), parts.next())
            && fp == fingerprint
        {
            bad.insert(key.to_owned());
        }
    }

    // Default to keys used in a previous run's early list. `--all` is an
    // explicit opt-in because compiling every observed pipeline can be huge.
    let early_text = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early_text.lines().collect();
    let mut selected: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = &keys[n];
            (again || !done.contains(key))
                && !bad.contains(key)
                && (all || early.contains(key.as_str()))
        })
        .collect();
    selected.sort_by_key(|&n| (!early.contains(keys[n].as_str()), keys[n].clone()));
    selected.truncate(limit.unwrap_or(usize::MAX));

    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    let jobs = jobs.unwrap_or((cores / 2).clamp(1, 4)).clamp(1, 16);
    println!(
        "{} pipelines known, {} already warm, {} quarantined for this fingerprint; {} selected, {jobs} workers, fingerprint {fingerprint}",
        keys.len(),
        done.len(),
        bad.len(),
        selected.len()
    );

    let chunks: Vec<Vec<usize>> = selected
        .chunks(AT_ONCE.min(MAX_AT_ONCE))
        .map(<[usize]>::to_vec)
        .collect();
    let next = AtomicUsize::new(0);
    let done_out = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&done_file)?,
    );
    let bad_out = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&bad_file)?,
    );
    let slow_out = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("slow-pipelines.txt"))?,
    );
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize));
    let spawn_error = Mutex::new(None::<String>);

    std::thread::scope(|scope| {
        for _ in 0..jobs.min(chunks.len()) {
            scope.spawn(|| {
                while let Some(chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut rest = chunk.as_slice();
                    while !rest.is_empty() {
                        let outcome = child(rest, |n, ms, made| {
                            if ms >= SLOW_MS {
                                let _ = writeln!(lock(&slow_out), "{} {ms:.0}", keys[n]);
                            }
                            let mut totals = lock(&state);
                            totals.0.push(ms);
                            totals.1 += usize::from(made);
                            drop(totals);
                            if made {
                                let _ = writeln!(lock(&done_out), "{fingerprint} {}", keys[n]);
                            } else {
                                let _ = writeln!(lock(&bad_out), "{fingerprint} {} host pipeline refused", keys[n]);
                                lock(&state).2 += 1;
                            }
                        });
                        match outcome {
                            ChildOutcome::Complete => break,
                            ChildOutcome::FailedToStart(error) => {
                                *lock(&spawn_error) = Some(error);
                                break;
                            }
                            ChildOutcome::Interrupted { completed, failed, reason } => {
                                let completed = completed.min(rest.len());
                                rest = &rest[completed..];
                                if let Some(index) = failed {
                                    if let Some(pos) = rest.iter().position(|&n| n == index) {
                                        println!("pipeline {} {}: {reason}", index, keys[index]);
                                        let _ = writeln!(lock(&bad_out), "{fingerprint} {} {reason}", keys[index]);
                                        lock(&state).2 += 1;
                                        rest = &rest[pos + 1..];
                                    } else {
                                        *lock(&spawn_error) = Some(format!("warm child stopped on unexpected pipeline index {index}"));
                                        break;
                                    }
                                } else if completed == 0 {
                                    *lock(&spawn_error) = Some(reason);
                                    break;
                                } else {
                                    println!("warm child ended after {completed} completed pipelines ({reason}); resuming at the next key");
                                }
                            }
                        }
                    }
                    if lock(&spawn_error).is_some() { break; }
                }
            });
        }
    });

    if let Some(error) = lock(&spawn_error).take() {
        bail!("pipeline warm-up stopped: {error}");
    }

    let (mut times, made, quarantined) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| {
        times
            .get((times.len() as f64 * q) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    println!(
        "{made} host pipelines made in {:.0}s; {quarantined} refused; ms each median {:.1}, p90 {:.1}, p99 {:.1}, max {:.0}",
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0)
    );
    Ok(())
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

enum ChildOutcome {
    Complete,
    Interrupted {
        completed: usize,
        failed: Option<usize>,
        reason: String,
    },
    FailedToStart(String),
}

fn child(these: &[usize], mut each: impl FnMut(usize, f64, bool)) -> ChildOutcome {
    let list = these
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        Command::new(exe)
            .args(["warm", "--these", &list])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(IDLE_PRIORITY_CLASS)
            .spawn()
    });
    let mut process = match spawned {
        Ok(process) => process,
        Err(error) => return ChildOutcome::FailedToStart(error.to_string()),
    };
    let Some(out) = process.stdout.take() else {
        let _ = process.kill();
        let _ = process.wait();
        return ChildOutcome::FailedToStart("warm child did not provide stdout".to_owned());
    };

    let last_output = Mutex::new(Instant::now());
    let timed_out = std::sync::atomic::AtomicBool::new(false);
    let done = std::sync::atomic::AtomicBool::new(false);
    let child_mutex = Mutex::new(process);
    let mut completed_indices = HashSet::new();
    let mut current = None::<usize>;
    let mut protocol_error = None;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if lock(&last_output).elapsed() > LONGEST {
                    timed_out.store(true, Ordering::Relaxed);
                    let _ = lock(&child_mutex).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines() {
            match line {
                Ok(line) => {
                    *lock(&last_output) = Instant::now();
                    let mut words = line.split_ascii_whitespace();
                    match words.next() {
                        Some("at") => {
                            // Progress is heartbeat only. The completion record
                            // remains the sole source of successful pipeline IDs.
                            current = words.next().and_then(|n| n.parse::<usize>().ok());
                        }
                        Some("made") => {
                            let parsed = (|| {
                                let n = words.next()?.parse::<usize>().ok()?;
                                let ms = words.next()?.parse::<f64>().ok()?;
                                let made = match words.next()? {
                                    "1" => true,
                                    "0" => false,
                                    _ => return None,
                                };
                                Some((n, ms, made))
                            })();
                            if let Some((n, ms, made)) = parsed {
                                if current.is_some_and(|expected| expected != n) {
                                    protocol_error = Some(format!(
                                        "child reported pipeline {n} after starting {current:?}"
                                    ));
                                    let _ = lock(&child_mutex).kill();
                                    break;
                                }
                                completed_indices.insert(n);
                                each(n, ms, made);
                                current = None;
                            } else {
                                protocol_error = Some(format!("invalid child output: {line}"));
                                let _ = lock(&child_mutex).kill();
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                Err(error) => {
                    protocol_error = Some(format!("reading warm child output: {error}"));
                    let _ = lock(&child_mutex).kill();
                    break;
                }
            }
        }
        done.store(true, Ordering::Relaxed);
    });

    let status = lock(&child_mutex).wait();
    let completed = these
        .iter()
        .take_while(|n| completed_indices.contains(n))
        .count();
    if status.as_ref().is_ok_and(|status| status.success()) && protocol_error.is_none() {
        if completed == these.len() {
            return ChildOutcome::Complete;
        }
        let failed = these.get(completed).copied();
        return ChildOutcome::Interrupted {
            completed,
            failed,
            reason: "child exited before reporting completion".into(),
        };
    }
    let failed = current;
    let reason = if let Some(error) = protocol_error {
        error
    } else if timed_out.load(Ordering::Relaxed) {
        format!("no pipeline progress for {} seconds", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("child exited with {s}"))
    };
    ChildOutcome::Interrupted {
        completed,
        failed,
        reason,
    }
}

/// The child makes its selected pipelines and reports progress/completion.
fn make(dir: &Path, these: &str) -> Result<()> {
    let these: Vec<usize> = these
        .split(',')
        .map(|n| n.parse().context("--these index"))
        .collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    anyhow::ensure!(
        known::use_translations(cfg.cache_subdir("shaders")?),
        "could not initialize the host D3D12 device"
    );
    let mut out = std::io::stdout();
    known::make(dir, &these, |n, outcome| {
        let result = match outcome {
            None => writeln!(out, "at {n}"),
            Some((ms, made)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(made)),
        };
        if result.and_then(|()| out.flush()).is_err() {
            std::process::exit(1);
        }
    });
    out.flush()?;
    std::process::exit(0)
}
