//! Computes linear copy footprints for compatible, fully mapped textures.
//! The prelude runs on the direct queue immediately before the title list
//! containing the texture copy, so it never changes the title's binding state.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_formats::texture::{Dimension, Layout, Swizzle};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{Host, compile, transition};

const SCRATCH_CAP: u64 = 32 << 20;
static SCRATCH_BYTES: AtomicU64 = AtomicU64::new(0);
const UPLOAD_PAGE: usize = 64 << 10;
const UPLOAD_PAGES: usize = 1024;

const SHADER: &str = r#"
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer output : register(u0);
cbuffer Mip : register(b0) {
    uint width, height, depth, elementSize, pitch, outputOffset, columnTable, rowTable;
};
[RootSignature("SRV(t0), UAV(u0), RootConstants(num32BitConstants=8,b0)")]
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint elementsPerWord = max(1, 4 / elementSize);
    uint x = id.x * elementsPerWord;
    if (x >= width || id.y >= height || id.z >= depth) return;
    uint y = id.z * height + id.y;
    uint row = source.Load(rowTable + 4 * y);
    uint to = outputOffset + y * pitch + x * elementSize;
    if (elementSize < 4) {
        uint packed = 0;
        for (uint lane = 0; lane < elementsPerWord && x + lane < width; ++lane) {
            uint address = row + source.Load(columnTable + 4 * (x + lane));
            uint bits = source.Load(address & ~3u) >> (8 * (address & 3u));
            uint mask = (1u << (8 * elementSize)) - 1u;
            packed |= (bits & mask) << (8 * lane * elementSize);
        }
        output.Store(to, packed);
        return;
    }
    uint from = row + source.Load(columnTable + 4 * x);
    for (uint offset = 0; offset < elementSize; offset += 4)
        output.Store(to + offset, source.Load(from + offset));
}
"#;

struct RingRanges {
    occupied: [bool; UPLOAD_PAGES],
    cursor: usize,
}

impl RingRanges {
    fn new() -> Self {
        Self { occupied: [false; UPLOAD_PAGES], cursor: 0 }
    }

    fn reserve(&mut self, pages: usize) -> Option<usize> {
        let find = |start: usize| {
            let mut length = 0;
            for (index, &busy) in self.occupied.iter().enumerate().skip(start) {
                length = if busy { 0 } else { length + 1 };
                if length == pages {
                    return Some(index + 1 - pages);
                }
            }
            None
        };
        let start = find(self.cursor).or_else(|| find(0))?;
        self.occupied[start..start + pages].fill(true);
        self.cursor = (start + pages) % UPLOAD_PAGES;
        Some(start)
    }

    fn release(&mut self, start: usize, pages: usize) {
        self.occupied[start..start + pages].fill(false);
    }
}

struct UploadRing {
    buffer: ID3D12Resource,
    mapped: usize,
    gpu: u64,
    ranges: Mutex<RingRanges>,
}

struct UploadRange {
    ring: &'static UploadRing,
    start: usize,
    pages: usize,
    bytes: u64,
}

impl UploadRange {
    fn allocate(host: &Host, bytes: u64) -> Option<Self> {
        let pages = usize::try_from(bytes).ok()?.div_ceil(UPLOAD_PAGE);
        if pages == 0 || pages > UPLOAD_PAGES {
            return None;
        }
        static RING: OnceLock<Option<UploadRing>> = OnceLock::new();
        let ring = RING.get_or_init(|| {
            let (buffer, mapped) = host.upload_buffer((UPLOAD_PAGE * UPLOAD_PAGES) as u64)?;
            crate::host::name(&buffer, || "GPU detile upload ring".to_owned());
            // SAFETY: the upload buffer is live and kept in the ring.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            tracing::info!("GPU detile upload ring reserved 64 MiB");
            Some(UploadRing { buffer, mapped: mapped as usize, gpu, ranges: Mutex::new(RingRanges::new()) })
        }).as_ref()?;
        let start = ring.ranges.lock().unwrap_or_else(|e| e.into_inner()).reserve(pages)?;
        Some(Self { ring, start, pages, bytes })
    }

    fn mapped(&self) -> *mut u8 {
        (self.ring.mapped as *mut u8).wrapping_add(self.start * UPLOAD_PAGE)
    }

    fn gpu(&self) -> u64 {
        self.ring.gpu + (self.start * UPLOAD_PAGE) as u64
    }
}

impl Drop for UploadRange {
    fn drop(&mut self) {
        self.ring.ranges.lock().unwrap_or_else(|e| e.into_inner()).release(self.start, self.pages);
    }
}

struct ScratchBudget(u64);

impl ScratchBudget {
    fn reserve(bytes: u64) -> Option<Self> {
        SCRATCH_BYTES.fetch_update(Relaxed, Relaxed, |used| {
            used.checked_add(bytes).filter(|&total| total <= SCRATCH_CAP)
        }).ok()?;
        Some(Self(bytes))
    }
}

impl Drop for ScratchBudget {
    fn drop(&mut self) {
        SCRATCH_BYTES.fetch_sub(self.0, Relaxed);
    }
}

pub(super) struct Work {
    pub(super) linear: ID3D12Resource,
    pub(super) commands: ID3D12CommandList,
    _allocator: ID3D12CommandAllocator,
    _budget: ScratchBudget,
    /// The staging object keeps this range until its command list is reset
    /// after its fence, or dropped without ever submitting it.
    input: UploadRange,
}

impl Work {
    pub(super) fn staging(&self) -> (ID3D12Resource, *mut u8, u64) {
        (self.input.ring.buffer.clone(), self.input.mapped(), self.input.bytes)
    }
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_DETILE").is_some_and(|v| v == "1"))
}

fn pipeline(host: &Host) -> Option<&'static (ID3D12RootSignature, ID3D12PipelineState)> {
    static PIPELINE: OnceLock<Option<(ID3D12RootSignature, ID3D12PipelineState)>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        let code = compile(SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the bytecode contains the root signature used by the kernel.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            }).ok()?;
            Some((root, pso))
        }
    }).as_ref()
}

/// Prepares the raw upload and command list. Returning None leaves the
/// caller on the existing CPU detiler and per-mip residency path.
pub(super) fn prepare(
    host: &Host,
    layout: &Layout,
    memory: *const u8,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    total: u64,
) -> Option<Work> {
    let bytes = layout.desc.element_bytes;
    let volume = layout.desc.dimension == Dimension::Tex3d;
    let levels = layout.mips.len();
    let layers = if volume { 1 } else { layout.slices as usize };
    if !enabled()
        || crate::host::streaming_commit_low()
        || !matches!(layout.desc.dimension, Dimension::Tex2d | Dimension::Tex3d)
        || layout.desc.samples != 1
        || !matches!(bytes, 1 | 2 | 4 | 8 | 16)
        || layout.desc.swizzle == Swizzle::LINEAR
        || !layout.addressable()
        || !((64 << 10)..=(4 << 20)).contains(&layout.size)
        || !(1..=(4 << 20)).contains(&total)
        || footprints.len() != levels.checked_mul(layers)?
        || rows.len() != footprints.len()
    {
        return None;
    }
    let (root, pso) = pipeline(host)?;
    let mut offsets = Vec::<u32>::new();
    let mut constants = Vec::with_capacity(footprints.len());
    let table_at = |words: usize| u32::try_from(layout.size + words as u64 * 4).ok();
    for (subresource, (fp, &rows)) in footprints.iter().zip(rows).enumerate() {
        let level = subresource % levels;
        let layer = (subresource / levels) as u32;
        let mip = &layout.mips[level];
        let depth = if volume { mip.depth } else { 1 };
        if mip.width == 0
            || mip.height == 0
            || depth == 0
            || rows != mip.height
            || mip.width.checked_mul(bytes)? > fp.Footprint.RowPitch
            || fp.Footprint.RowPitch % 4 != 0
            || fp.Offset % 4 != 0
            || fp.Footprint.Depth != depth
            || fp.Offset + (u64::from(mip.height) * u64::from(depth) - 1) * u64::from(fp.Footprint.RowPitch)
                + u64::from(mip.width * bytes) > total
        {
            return None;
        }
        let level = level as u32;
        let base = layout.offset(level, 0, 0, layer).ok()?;
        let col = table_at(offsets.len())?;
        for x in 0..mip.width {
            offsets.push(u32::try_from(layout.offset(level, x, 0, layer).ok()?.checked_sub(base)?).ok()?);
        }
        let row = table_at(offsets.len())?;
        for z in 0..depth {
            for y in 0..mip.height {
                offsets.push(u32::try_from(layout.offset(level, 0, y, layer + z).ok()?).ok()?);
            }
        }
        constants.push([mip.width, mip.height, depth, bytes, fp.Footprint.RowPitch, fp.Offset as u32, col, row]);
    }
    let input_bytes = u64::from(table_at(offsets.len())?);
    let scratch_bytes = total.next_multiple_of(64 << 10);
    let budget = ScratchBudget::reserve(scratch_bytes)?;
    let input = UploadRange::allocate(host, input_bytes)?;
    let mapped = input.mapped();
    {
        let _mapped = crate::watch::title_memory_reading_now()?;
        // SAFETY: the upload mapping holds at least input_bytes bytes.
        let raw = unsafe { std::slice::from_raw_parts_mut(mapped, layout.size as usize) };
        if !crate::host::read_into(memory, raw) {
            return None;
        }
        // SAFETY: offsets are appended at their validated table address.
        unsafe {
            std::ptr::copy_nonoverlapping(offsets.as_ptr().cast::<u8>(), mapped.add(raw.len()), offsets.len() * 4);
        }
    }
    let linear = host.uav_buffer(scratch_bytes)?;
    // SAFETY: this is a new dedicated allocator and list. Both buffers
    // outlive its execution, and the validated constants address their data.
    let (allocator, commands) = unsafe {
        let allocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
        // A first use starts in COMMON, which accepts this promotable
        // before-state. A repeated use in the same submission left COPY_SOURCE.
        list.ResourceBarrier(&[transition(&linear, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        list.SetComputeRootShaderResourceView(0, input.gpu());
        list.SetComputeRootUnorderedAccessView(1, linear.GetGPUVirtualAddress());
        for mip in constants {
            list.SetComputeRoot32BitConstants(2, mip.len() as u32, mip.as_ptr().cast(), 0);
            let elements_per_word = (4 / bytes).max(1);
            list.Dispatch(mip[0].div_ceil(elements_per_word).div_ceil(8), mip[1].div_ceil(8), mip[2]);
        }
        list.ResourceBarrier(&[transition(&linear, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.Close().ok()?;
        (allocator, list.cast().ok()?)
    };
    Some(Work { linear, commands, _allocator: allocator, _budget: budget, input })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "diagnostics")]
    use victory_formats::texture::Desc;

    #[test]
    fn upload_ranges_wrap_and_wait_for_their_own_release() {
        let mut ring = RingRanges::new();
        assert_eq!(ring.reserve(400), Some(0));
        assert_eq!(ring.reserve(400), Some(400));
        assert_eq!(ring.reserve(300), None);
        ring.release(0, 400);
        assert_eq!(ring.reserve(300), Some(0));
        assert_eq!(ring.reserve(300), None);
        ring.release(400, 400);
        assert_eq!(ring.reserve(600), Some(300));
        ring.release(300, 600);
        ring.release(0, 300);
        assert_eq!(ring.reserve(UPLOAD_PAGES), Some(0));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    #[ignore = "run with VICTORY_D3D12_WARP=1 and VICTORY_GPU_DETILE=1"]
    fn warp_gpu_detile_matches_cpu_rows() {
        assert!(std::env::var_os("VICTORY_D3D12_WARP").is_some());
        assert!(enabled());
        let host = crate::host::host().unwrap();
        assert!(pipeline(host).is_some(), "the detile shader and root signature compile");
        let mut cases = Vec::new();
        for (dimension, block, element_bytes, width, height, depth) in [
            (Dimension::Tex2d, 4, 8, 512, 256, 1),
            (Dimension::Tex2d, 4, 16, 512, 256, 2),
            (Dimension::Tex2d, 1, 4, 512, 256, 1),
            (Dimension::Tex2d, 1, 1, 513, 257, 1),
            (Dimension::Tex2d, 1, 2, 513, 257, 1),
            (Dimension::Tex3d, 1, 4, 128, 64, 8),
        ] {
            let volume = dimension == Dimension::Tex3d;
            let layout = Layout::new(&Desc {
                dimension,
                width,
                height,
                depth,
                mips: if volume { 8 } else { 9 },
                element_bytes,
                block,
                samples: 1,
                swizzle: if volume { Swizzle::SW_64KB_S } else { Swizzle::SW_64KB_D },
            }).unwrap();
            let mut seed = 0x517c_965du32 ^ element_bytes ^ depth;
            let tiled: Vec<u8> = (0..layout.size).map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            }).collect();
            let mut total = 0u64;
            let layers = if volume { 1 } else { layout.slices as usize };
            let mips = layout.mips.iter().cycle().take(layers * layout.mips.len());
            let footprints: Vec<_> = mips.clone().map(|mip| {
                let offset = total.next_multiple_of(512);
                let pitch = (mip.width * element_bytes).next_multiple_of(256);
                total = offset + u64::from(pitch) * u64::from(mip.height) * u64::from(mip.depth);
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: pitch, Depth: mip.depth, ..Default::default() },
                }
            }).collect();
            let rows: Vec<_> = mips.map(|mip| mip.height).collect();
            let work = prepare(host, &layout, tiled.as_ptr(), &footprints, &rows, total)
                .unwrap_or_else(|| panic!("a supported {dimension:?} texture, block {block}, element size {element_bytes}"));
            let back = host.read_back_buffer(total).unwrap();
            cases.push((layout, tiled, footprints, work, back, total));
        }
        let ring = cases[0].3.input.ring;
        for (_, _, _, work, _, _) in &cases {
            assert!(std::ptr::eq(work.input.ring, ring));
        }
        for adjacent in cases.windows(2) {
            let left = &adjacent[0].3.input;
            let right = &adjacent[1].3.input;
            assert!(left.start + left.pages <= right.start, "live uploads overlap");
        }
        let list = host.new_list().unwrap();
        for (_, _, _, work, back, total) in cases.iter().rev() {
            list.defer_gpu_detile(&work.commands);
            // SAFETY: the recorded prelude leaves the linear buffer ready to
            // read, and both buffers are at least total bytes long.
            unsafe { list.list.CopyBufferRegion(back, 0, &work.linear, 0, *total) };
        }
        list.close();
        host.execute(&[&list]);
        for (layout, tiled, footprints, work, back, total) in cases {
            let mut data = std::ptr::null_mut();
            // SAFETY: execution finished, and the readback resource holds total bytes.
            unsafe { back.Map(0, None, Some(&mut data)).unwrap() };
            let actual = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total as usize) };
            let levels = layout.mips.len();
            let element_bytes = layout.desc.element_bytes;
            for (subresource, fp) in footprints.iter().enumerate() {
                let level = subresource % levels;
                let layer = subresource / levels;
                let mip = &layout.mips[level];
                let pitch = fp.Footprint.RowPitch as usize;
                let depth_pitch = pitch * mip.height as usize;
                let mut expected = vec![0u8; depth_pitch * mip.depth as usize];
                layout.detile(&tiled, level as u32, layer as u32, &mut expected, pitch, depth_pitch).unwrap();
                let row_bytes = (mip.width * element_bytes) as usize;
                let base = fp.Offset as usize;
                for row in 0..(mip.height * mip.depth) as usize {
                    let at = row * pitch;
                    assert_eq!(&actual[base + at..base + at + row_bytes], &expected[at..at + row_bytes],
                        "{:?}, element bytes {element_bytes}, layer {layer}, mip {level}, row {row}", layout.desc.dimension);
                }
            }
            unsafe { back.Unmap(0, None) };
            drop(work);
        }
        assert_eq!(SCRATCH_BYTES.load(Relaxed), 0);
        assert!(ring.ranges.lock().unwrap().occupied.iter().all(|&used| !used));
        let message = host.log_messages();
        assert!(message.is_none(), "D3D12 debug error: {message:?}");
    }
}
