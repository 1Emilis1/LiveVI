//! Reserved card buffers backed by independent tile ranges in shared heaps.
//! The existing shadow still owns CPU/GPU coherence and keeps its staging copy.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, IUnknown, Interface};

use crate::host::Host;

const TILE: u64 = 64 << 10;
const HEAP_TILES: u32 = 1024;
const MAX_HEAPS: usize = 4;
const ZERO_BYTES: u64 = 4 << 20;
const LEASE_KEY: GUID = GUID::from_u128(0xf54b0de7_7d8b_4341_9e14_344bb36b6e77);

struct TileHeap {
    heap: ID3D12Heap,
    free: Mutex<Vec<(u32, u32)>>,
}

impl TileHeap {
    fn allocate(self: &Arc<Self>, tiles: u32) -> Option<Lease> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let at = free.iter().position(|&(_, count)| count >= tiles)?;
        let (start, count) = free[at];
        if tiles == count {
            free.remove(at);
        } else {
            free[at] = (start + tiles, count - tiles);
        }
        Some(Lease { heap: self.clone(), start, tiles })
    }

    fn idle(&self) -> bool {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).as_slice() == [(0, HEAP_TILES)]
    }
}

/// D3D12 retains this interface on the resource. Descriptors and recorded
/// lists can hold the resource after its Shadow has already gone away.
#[windows_core::implement()]
struct Lease {
    heap: Arc<TileHeap>,
    start: u32,
    tiles: u32,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut free = self.heap.free.lock().unwrap_or_else(|e| e.into_inner());
        let at = free.partition_point(|&(start, _)| start < self.start);
        let mut start = self.start;
        let mut count = self.tiles;
        if at < free.len() && start + count == free[at].0 {
            count += free.remove(at).1;
        }
        if at > 0 && free[at - 1].0 + free[at - 1].1 == start {
            let left = free.remove(at - 1);
            start = left.0;
            count += left.1;
            free.insert(at - 1, (start, count));
        } else {
            free.insert(at, (start, count));
        }
    }
}

type Commands = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

#[derive(Default)]
struct Init {
    sent: u64,
    pending: VecDeque<(u64, ID3D12Resource, Commands)>,
    spare: Vec<Commands>,
}

struct Arena {
    heaps: Mutex<Vec<Arc<TileHeap>>>,
    init: Mutex<Init>,
    fence: ID3D12Fence,
    zero: ID3D12Resource,
}

impl Arena {
    fn new(host: &Host) -> Option<Self> {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: the feature output and fence description are plain data.
        let fence = unsafe {
            host.device().CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32,
            ).ok()?;
            if options.TiledResourcesTier == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
                return None;
            }
            host.device().CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?
        };
        let (zero, mapped) = host.upload_buffer(ZERO_BYTES)?;
        // The upload pool can hand back a buffer that a previous owner wrote.
        // SAFETY: the returned upload mapping has at least ZERO_BYTES bytes.
        unsafe { mapped.write_bytes(0, ZERO_BYTES as usize) };
        Some(Self { heaps: Mutex::default(), init: Mutex::default(), fence, zero })
    }

    fn lease(&self, host: &Host, tiles: u32) -> Option<Lease> {
        let mut heaps = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lease) = heaps.iter().find_map(|heap| heap.allocate(tiles)) {
            return Some(lease);
        }
        if heaps.len() == MAX_HEAPS {
            return None;
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: TILE * u64::from(HEAP_TILES),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: the description and output belong to this call.
        unsafe { host.device().CreateHeap(&desc, &mut heap).ok()? };
        let heap = Arc::new(TileHeap { heap: heap?, free: Mutex::new(vec![(0, HEAP_TILES)]) });
        let lease = heap.allocate(tiles)?;
        heaps.push(heap);
        Some(lease)
    }

    fn reap(&self) {
        // SAFETY: plain fence query.
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX {
            return;
        }
        let mut released = Vec::new();
        {
            let mut init = self.init.lock().unwrap_or_else(|e| e.into_inner());
            while init.pending.front().is_some_and(|entry| entry.0 <= completed) {
                let (_, resource, commands) = init.pending.pop_front().unwrap();
                released.push(resource);
                if init.spare.len() < 8 {
                    init.spare.push(commands);
                }
            }
        }
        drop(released);
    }

    fn make(&self, host: &Host, size: u64) -> Option<ID3D12Resource> {
        let tiles = u32::try_from(size / TILE).ok()?;
        if !size.is_multiple_of(TILE) || tiles == 0 || tiles > HEAP_TILES {
            return None;
        }
        self.reap();
        let lease = self.lease(host, tiles)?;
        let heap = lease.heap.heap.clone();
        let start = lease.start;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a buffer description with no clear value and a local output.
        unsafe { host.device().CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made).ok()? };
        let resource = made?;
        let lease: IUnknown = lease.into();
        // SAFETY: D3D12 takes a reference to the lease for the resource's lifetime.
        unsafe { resource.SetPrivateDataInterface(&LEASE_KEY, &lease).ok()? };
        let mut init = self.init.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: allocator and list are either new or were returned after
        // their previous initialization passed the arena's fence.
        let (allocator, list) = unsafe {
            if let Some((allocator, list)) = init.spare.pop() {
                allocator.Reset().ok()?;
                list.Reset(&allocator, None).ok()?;
                (allocator, list)
            } else {
                let allocator = host.device().CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList =
                    host.device().CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                (allocator, list)
            }
        };
        // SAFETY: an open list and live buffer resources. Reused tiles can
        // contain bytes from the old resource. Initialize the full buffer.
        let command = unsafe {
            list.ResourceBarrier(&[crate::host::new_owner(&resource)]);
            for offset in (0..size).step_by(ZERO_BYTES as usize) {
                list.CopyBufferRegion(&resource, offset, &self.zero, 0, (size - offset).min(ZERO_BYTES));
            }
            list.Close().ok()?;
            list.cast::<ID3D12CommandList>().ok()?
        };
        let queue = host.queue();
        let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() };
        // SAFETY: a single linear region starting at tile zero, with backing
        // tiles reserved for this lease. The initialization runs behind it.
        unsafe {
            queue.UpdateTileMappings(
                &resource, 1, None, Some(&region), &heap, 1, None, Some(&start), Some(&tiles),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
            queue.ExecuteCommandLists(&[Some(command)]);
            init.sent += 1;
            let sent = init.sent;
            if let Err(error) = queue.Signal(&self.fence, sent) {
                crate::host::fail(format_args!("tiled buffer initialization could not be fenced ({error})"));
            }
            init.pending.push_back((sent, resource.clone(), (allocator, list)));
        }
        Some(resource)
    }
}

static ARENA: OnceLock<Option<Arena>> = OnceLock::new();

pub(crate) fn make(host: &Host, size: u64) -> Option<ID3D12Resource> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TILED_BUFFERS").is_some_and(|v| v == "1"))
        || size > TILE * u64::from(HEAP_TILES)
    {
        return None;
    }
    ARENA.get_or_init(|| {
        let arena = Arena::new(host);
        tracing::info!(available = arena.is_some(), "tiled buffer arena requested (VICTORY_TILED_BUFFERS=1)");
        arena
    }).as_ref()?.make(host, size)
}

pub(crate) fn trim() {
    if let Some(Some(arena)) = ARENA.get() {
        arena.reap();
        arena.heaps.lock().unwrap_or_else(|e| e.into_inner()).retain(|heap| !heap.idle());
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires WARP and the D3D12 debug layer"]
    fn warp_reuses_tiles_only_after_the_resource_drops_and_clears_them() {
        assert_eq!(std::env::var("VICTORY_D3D12_WARP").as_deref(), Ok("1"));
        let host = crate::host::host().expect("WARP device");
        let arena = Arena::new(host).expect("WARP tiled buffer support");
        let a = arena.make(host, TILE).expect("tiled buffer");
        let kept = a.clone();
        let b = arena.make(host, TILE).expect("another tiled buffer");
        let (upload, mapped) = host.upload_buffer(TILE).expect("test upload buffer");
        let mut readback: Option<ID3D12Resource> = None;
        let desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..unsafe { a.GetDesc() } };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        unsafe {
            mapped.write_bytes(0xA5, TILE as usize);
            host.device().CreateCommittedResource(
                &props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
            ).expect("test readback buffer");
        }
        let readback = readback.unwrap();
        let copy = |dst: &ID3D12Resource, src: &ID3D12Resource| unsafe {
            let allocator: ID3D12CommandAllocator =
                host.device().CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                host.device().CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(dst, 0, src, 0, TILE);
            list.Close().unwrap();
            let fence: ID3D12Fence = host.device().CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            host.queue().Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while fence.GetCompletedValue() == 0 {
                assert!(std::time::Instant::now() < deadline, "copy queue did not finish");
                std::thread::yield_now();
            }
            assert_eq!(fence.GetCompletedValue(), 1);
        };
        let check = |resource: &ID3D12Resource, value: u8| unsafe {
            copy(&readback, resource);
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            assert!(std::slice::from_raw_parts(ptr.cast::<u8>(), TILE as usize).iter().all(|&v| v == value));
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
        };
        copy(&a, &upload);
        check(&a, 0xA5);
        check(&b, 0);
        let heap = arena.heaps.lock().unwrap()[0].clone();
        arena.reap();
        drop(a);
        assert_eq!(*heap.free.lock().unwrap(), [(2, HEAP_TILES - 2)]);
        drop(kept);
        assert_eq!(*heap.free.lock().unwrap(), [(0, 1), (2, HEAP_TILES - 2)]);
        let reused = arena.make(host, TILE).expect("reused tiles");
        assert_eq!(*heap.free.lock().unwrap(), [(2, HEAP_TILES - 2)]);
        check(&reused, 0);
        drop(b);
        drop(reused);
        arena.reap();
        assert!(heap.idle());
        assert_eq!(host.log_messages(), None);
    }
}
