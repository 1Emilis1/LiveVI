//! Observed title pipelines, kept on disk (`VICTORY_PIPELINE_BOOK=used`), and
//! their host pipelines made ahead of a run
//! (`victory warm`), so that the driver's own cache on disk has them before
//! a draw asks for one.
//!
//! The title creates 84,000 pipelines while it loads and draws with some
//! 2,000 of them; which ones is known from earlier runs (`library`), and
//! those are made during loading. One met for the first time (a place never
//! seen, or everything after a change of the translator or of the driver) is
//! compiled when a draw wants it. Making all of them in the running title
//! (`VICTORY_EARLY_ALL=1`) ended it inside the driver's compiler; made here,
//! a compiler that crashes or hangs ends a child process, costs that pipeline
//! alone and is named in `warm-bad.txt`.
//!
//! Two files beside the library, both only ever added to (a torn end is cut
//! off): `known-shaders.bin` (stage, hash, length, container) and
//! `known-pipelines.bin` (length, then the key, the shaders' stages and
//! hashes, and the graphics state). They hold the title's own code: they stay
//! in the cache folder.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

const SHADERS: &str = "known-shaders.bin";
const PIPELINES: &str = "known-pipelines.bin";
/// Stages by their number in the files.
const STAGES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];

/// By default record only pipelines that are actually submitted for a draw.
/// `all` opts into recording every title pipeline creation; `0` disables it.
fn mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_BOOK")
            .unwrap_or_else(|_| "used".to_owned())
            .to_ascii_lowercase()
    })
}

struct Book {
    dir: PathBuf,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
    /// A failed disk rollback means appending again could hide a torn entry.
    disabled: bool,
}

static BOOK: OnceLock<Option<Mutex<Book>>> = OnceLock::new();

fn book() -> Option<&'static Mutex<Book>> {
    BOOK.get_or_init(|| {
        let dir = super::library::folder().filter(|_| mode() != "0")?;
        std::fs::create_dir_all(&dir).ok()?;
        let mut keys = HashSet::new();
        let mut shaders = HashSet::new();
        let ends = [
            walk_shaders(&dir, |_, hash, _, _| {
                shaders.insert(hash);
            }),
            walk_pipelines(&dir, |_, bytes| {
                keys.extend(bytes.first_chunk::<16>().copied());
            }),
        ];
        for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
            let path = dir.join(file);
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > end)
                && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path)
            {
                let _ = f.set_len(end);
            }
        }
        tracing::info!(
            pipelines = keys.len(),
            shaders = shaders.len(),
            "title pipelines known from earlier runs"
        );
        let spawned = std::thread::Builder::new()
            .name("victory-known".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    flush();
                }
            });
        spawned.ok()?;
        Some(Mutex::new(Book {
            dir,
            keys,
            shaders,
            new: Default::default(),
            added: 0,
            disabled: false,
        }))
    })
    .as_ref()
}

/// A pipeline title code created. Stored only in explicit `all` mode.
pub(super) fn note_created(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    if mode() == "all" {
        note(key, shaders, graphics);
    }
}

/// A pipeline the title actually used. This is the default book mode.
pub(super) fn note_used(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    if mode() != "0" {
        note(key, shaders, graphics);
    }
}

fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(book) = book() else { return };
    if key.len() != 32
        || !key.bytes().all(|b| b.is_ascii_hexdigit())
        || shaders.is_empty()
        || shaders.len() > u8::MAX as usize
    {
        return;
    }
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        let Some(decoded) = key
            .get(2 * at..2 * at + 2)
            .and_then(|x| u8::from_str_radix(x, 16).ok())
        else {
            return;
        };
        *b = decoded;
    }
    let mut graphics_bytes = Vec::new();
    if graphics.is_some_and(|g| !g.put(&mut graphics_bytes))
        || shaders
            .iter()
            .any(|s| !STAGES.contains(&s.stage) || u32::try_from(s.container.len()).is_err())
    {
        return;
    }
    let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
    if book.disabled {
        return;
    }
    if shaders.is_empty() || !book.keys.insert(id) {
        return;
    }
    let mut entry = id.to_vec();
    entry.push(shaders.len() as u8);
    for s in shaders {
        let hash = *blake3::hash(&s.container).as_bytes();
        let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
        entry.push(stage);
        entry.extend(hash);
        if book.shaders.insert(hash) {
            let new = &mut book.new[0];
            new.push(stage);
            new.extend(hash);
            new.extend(u32::try_from(s.container.len()).unwrap().to_le_bytes());
            new.extend(&s.container);
        }
    }
    entry.push(u8::from(graphics.is_some()));
    if graphics.is_some() {
        entry.extend(graphics_bytes);
    }
    let Ok(size) = u32::try_from(entry.len()) else {
        book.keys.remove(&id);
        return;
    };
    book.new[1].extend(size.to_le_bytes());
    book.new[1].extend(entry);
    book.added += 1;
}

/// Writes what was noted.
pub(super) fn flush() {
    let Some(Some(book)) = BOOK.get() else { return };
    static FLUSHING: Mutex<()> = Mutex::new(());
    let _flushing = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, new, added) = {
        let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
        if book.added == 0 {
            return;
        }
        (
            book.dir.clone(),
            std::mem::take(&mut book.new),
            std::mem::take(&mut book.added),
        )
    };
    for (index, file) in [SHADERS, PIPELINES].iter().enumerate() {
        let bytes = &new[index];
        if bytes.is_empty() {
            continue;
        }
        let path = dir.join(file);
        let written = (|| -> Result<(), (std::io::Error, bool)> {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .append(true)
                .open(&path)
                .map_err(|e| (e, true))?;
            let original_len = f.metadata().map_err(|e| (e, true))?.len();
            if let Err(write_error) = f.write_all(bytes) {
                // A partial append must be removed before these bytes can be retried.
                if let Err(rollback_error) = f.set_len(original_len) {
                    return Err((
                        std::io::Error::other(format!(
                            "append failed ({write_error}); rollback failed ({rollback_error})"
                        )),
                        false,
                    ));
                }
                return Err((write_error, true));
            }
            Ok(())
        })();
        if let Err((e, safe_to_retry)) = written {
            tracing::error!(error = %e, file, "title pipeline book append failed; preserving unwritten entries");
            let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
            if !safe_to_retry {
                book.disabled = true;
            }
            // The shader data is always appended first. If that succeeded but
            // the pipeline file failed, retry only the pipeline records.
            for i in index..2 {
                let mut pending = new[i].clone();
                pending.extend(std::mem::take(&mut book.new[i]));
                book.new[i] = pending;
            }
            book.added += added;
            return;
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// Calls `f` with each container's stage, hash, place and length; where the
/// last whole one ends.
fn walk_shaders(dir: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else {
        return 0;
    };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len || file.seek_relative(i64::from(size)).is_err() {
            break;
        }
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at += 37 + u64::from(size);
    }
    at
}

/// Calls `f` with each pipeline's number and entry; where the last whole one
/// ends.
fn walk_pipelines(dir: &Path, mut f: impl FnMut(usize, &[u8])) -> u64 {
    let bytes = std::fs::read(dir.join(PIPELINES)).unwrap_or_default();
    let (mut at, mut n) = (0, 0);
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(end) = at.checked_add(4).and_then(|start| start.checked_add(size)) else {
            break;
        };
        let Some(entry) = bytes.get(at + 4..end) else {
            break;
        };
        f(n, entry);
        (at, n) = (at + 4 + size, n + 1);
    }
    at as u64
}

/// How many pipelines are known in `dir`.
pub fn count(dir: &Path) -> usize {
    let mut n = 0;
    walk_pipelines(dir, |_, _| n += 1);
    n
}

/// The key of each pipeline known in `dir`, as the early list has it.
pub fn keys(dir: &Path) -> Vec<String> {
    let mut all = Vec::new();
    walk_pipelines(dir, |_, e| {
        all.push(
            e.get(..16)
                .unwrap_or_default()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
        );
    });
    all
}

/// What a driver's cached pipelines depend on besides the title's: the
/// translator with its settings, and the driver.
pub fn fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(&crate::shader_cache::translation());
    if let Some(host) = crate::host::host() {
        // SAFETY: the live D3D12 device owns a valid adapter identifier.
        let luid = unsafe { host.device.GetAdapterLuid() };
        h.update(&luid.LowPart.to_le_bytes());
        h.update(&luid.HighPart.to_le_bytes());
        // Driver version from the adapter's DXGI device interface, when the
        // driver exposes it. The LUID still scopes the cache if this query fails.
        if let Ok(device) = host.device.cast::<windows::Win32::Graphics::Dxgi::IDXGIDevice>()
            // SAFETY: `device` is a live DXGI device returned from the live D3D12 device.
            && let Ok(adapter) = unsafe { device.GetAdapter() }
            && let Ok(adapter) = adapter.cast::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>()
            // SAFETY: `adapter` is a live DXGI interface.
            && let Ok(desc) = unsafe { adapter.GetDesc1() }
        {
            h.update(&desc.VendorId.to_le_bytes());
            h.update(&desc.DeviceId.to_le_bytes());
            h.update(&desc.SubSysId.to_le_bytes());
            h.update(&desc.Revision.to_le_bytes());
            // SAFETY: IID is a static interface identifier and adapter is live.
            if let Ok(driver) = unsafe {
                adapter.CheckInterfaceSupport(&windows::Win32::Graphics::Dxgi::IDXGIDevice::IID)
            } {
                h.update(&driver.to_le_bytes());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        h.update(exe.to_string_lossy().as_bytes());
    }
    h.finalize().to_hex()[..16].to_owned()
}

/// The translations of earlier runs are in `dir` (the pipeline library is
/// not used: what is made here is the driver's to keep).
pub fn use_translations(dir: PathBuf) -> bool {
    if crate::host::host().is_none() {
        return false;
    }
    let _ = crate::descriptor::host::probe_view_limit();
    crate::shader_cache::use_shader_cache(dir);
    true
}

/// Makes the host pipelines of those of `which` (numbers in the file) and
/// lets each go again: the driver's cache on disk keeps them. `each` is told
/// the number before, and what came of it after: milliseconds and whether
/// there is one.
pub fn make(dir: &Path, which: &[usize], mut each: impl FnMut(usize, Option<(f64, bool)>)) {
    let _ = crate::host::host();
    let _ = crate::descriptor::host::probe_view_limit();
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else {
        return;
    };
    let wanted: HashSet<usize> = which.iter().copied().collect();
    let mut entries = HashMap::new();
    walk_pipelines(dir, |n, bytes| {
        if wanted.contains(&n) {
            entries.insert(n, bytes.to_vec());
        }
    });
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    for n in which {
        let Some(entry) = entries.get(n) else {
            continue;
        };
        each(*n, None);
        let began = std::time::Instant::now();
        let made = parse(entry, &mut read)
            .and_then(|(shaders, g)| HostPipeline::new(&shaders, g.as_deref()))
            .is_some();
        each(*n, Some((began.elapsed().as_secs_f64() * 1e3, made)));
    }
}

#[allow(clippy::type_complexity)]
fn parse(
    entry: &[u8],
    read: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut rest = entry.get(16..)?;
    let (&count, after) = rest.split_first()?;
    rest = after;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..]);
        shaders.push(super::shader(
            STAGES.get(usize::from(head[0]))?,
            &read(&hash)?,
        ));
    }
    let (&graphics, rest) = rest.split_first()?;
    let g = match graphics {
        0 => None,
        _ => Some(Box::new(GraphicsState::get(rest)?)),
    };
    Some((shaders, g))
}

/// Calls `$f` with each number of a graphics state but its input elements',
/// as a place of 32 bits, in one order.
macro_rules! numbers {
    ($g:expr, $f:ident) => {{
        $f!($g.blend.AlphaToCoverageEnable.0);
        $f!($g.blend.IndependentBlendEnable.0);
        for t in &mut $g.blend.RenderTarget {
            $f!(t.BlendEnable.0);
            $f!(t.LogicOpEnable.0);
            $f!(t.SrcBlend.0);
            $f!(t.DestBlend.0);
            $f!(t.BlendOp.0);
            $f!(t.SrcBlendAlpha.0);
            $f!(t.DestBlendAlpha.0);
            $f!(t.BlendOpAlpha.0);
            $f!(t.LogicOp.0);
            $f!(t.RenderTargetWriteMask);
        }
        $f!($g.sample_mask);
        $f!($g.rasterizer.FillMode.0);
        $f!($g.rasterizer.CullMode.0);
        $f!($g.rasterizer.FrontCounterClockwise.0);
        $f!($g.rasterizer.DepthBias);
        $f!($g.rasterizer.DepthClipEnable.0);
        $f!($g.rasterizer.MultisampleEnable.0);
        $f!($g.rasterizer.AntialiasedLineEnable.0);
        $f!($g.rasterizer.ForcedSampleCount);
        $f!($g.rasterizer.ConservativeRaster.0);
        $f!($g.depth.DepthEnable.0);
        $f!($g.depth.DepthWriteMask.0);
        $f!($g.depth.DepthFunc.0);
        $f!($g.depth.StencilEnable.0);
        $f!($g.depth.StencilReadMask);
        $f!($g.depth.StencilWriteMask);
        for face in [&mut $g.depth.FrontFace, &mut $g.depth.BackFace] {
            $f!(face.StencilFailOp.0);
            $f!(face.StencilDepthFailOp.0);
            $f!(face.StencilPassOp.0);
            $f!(face.StencilFunc.0);
        }
        $f!($g.strip_cut.0);
        $f!($g.topology.0);
        $f!($g.targets.NumRenderTargets);
        for format in &mut $g.targets.RTFormats {
            $f!(format.0);
        }
        $f!($g.depth_format.0);
        $f!($g.samples.Count);
        $f!($g.samples.Quality);
    }};
}

impl GraphicsState {
    /// The state as bytes.
    fn put(&self, out: &mut Vec<u8>) -> bool {
        if self.inputs.len() > u8::MAX as usize
            || self.inputs.len() != self.names.len()
            || self
                .names
                .iter()
                .any(|n| n.as_bytes().len() > u8::MAX as usize)
        {
            return false;
        }
        out.push(u8::from(self.depth_bounds));
        for f in [
            self.rasterizer.DepthBiasClamp,
            self.rasterizer.SlopeScaledDepthBias,
        ] {
            out.extend(f.to_le_bytes());
        }
        let mut plain = GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            ..Default::default()
        };
        macro_rules! write {
            ($x:expr) => {
                out.extend(($x as u32).to_le_bytes())
            };
        }
        numbers!(plain, write);
        out.push(self.inputs.len() as u8);
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            out.push(name.len() as u8);
            out.extend(name);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
        true
    }

    fn get(bytes: &[u8]) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let mut next = || {
            let (head, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            Some(u32::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next()?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next()?);
        macro_rules! read {
            ($x:expr) => {
                $x = next()? as _
            };
        }
        numbers!(g, read);
        let (&count, mut rest) = rest.split_first()?;
        let mut elements = Vec::new();
        for _ in 0..count {
            let (&len, after) = rest.split_first()?;
            let (name, after) = after.split_at_checked(usize::from(len))?;
            let (numbers, after) = after.split_first_chunk::<24>()?;
            rest = after;
            let mut v = [0u32; 6];
            for (v, b) in v.iter_mut().zip(numbers.chunks_exact(4)) {
                *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            elements.push((CString::new(name).ok()?, v));
        }
        g.names = elements.iter().map(|e| e.0.clone()).collect();
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, (_, v))| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }
}
