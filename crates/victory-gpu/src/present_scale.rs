use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{Host, compile};

/// One descriptor pair for the synchronous list and two for lists in flight.
pub(crate) const AHEAD: usize = 2;

const SHADER: &str = r#"
#define OUTPUT_ROOT "DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL)," \
                    "StaticSampler(s0, filter=FILTER_MIN_MAG_LINEAR_MIP_POINT," \
                    "addressU=TEXTURE_ADDRESS_CLAMP,addressV=TEXTURE_ADDRESS_CLAMP,addressW=TEXTURE_ADDRESS_CLAMP)"

Texture2D<float4> source : register(t0);
SamplerState linearClamp : register(s0);

struct Vertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[RootSignature(OUTPUT_ROOT)]
Vertex vertex_main(uint id : SV_VertexID) {
    Vertex v;
    float2 corner = float2((id << 1) & 2, id & 2);
    v.position = float4(corner.x * 2 - 1, 1 - corner.y * 2, 0, 1);
    v.uv = corner;
    return v;
}

[RootSignature(OUTPUT_ROOT)]
float4 pixel_main(Vertex v) : SV_Target {
    return source.SampleLevel(linearClamp, v.uv, 0);
}
"#;

fn parse_size(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.split_once(['x', 'X'])?;
    let w = w.trim().parse().ok()?;
    let h = h.trim().parse().ok()?;
    ((640..=7680).contains(&w) && (360..=4320).contains(&h)).then_some((w, h))
}

pub(crate) fn requested_size() -> Option<(u32, u32)> {
    static SIZE: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *SIZE.get_or_init(|| std::env::var("VICTORY_PRESENT_RES").ok().and_then(|v| parse_size(&v)))
}

pub(crate) fn view_format(source: &D3D12_RESOURCE_DESC, swap_format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    if source.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || source.DepthOrArraySize != 1
        || source.SampleDesc.Count != 1
        || source.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    match (source.Format, swap_format) {
        (DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM)
        | (DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8A8_UNORM) => Some(source.Format),
        (DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM)
        | (DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM)
        | (DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM)
        | (DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT) => Some(swap_format),
        (source_format, swap_format) if source_format == swap_format => Some(swap_format),
        _ => None,
    }
}

pub(crate) struct Blit {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    targets: ID3D12DescriptorHeap,
}

impl Blit {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let vs = compile(SHADER, s!("vertex_main"), s!("vs_5_1"))?;
        let ps = compile(SHADER, s!("pixel_main"), s!("ps_5_1"))?;
        let shader = |code: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        };
        // SAFETY: shader bytecode and the signature remain alive for PSO creation.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps)?;
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: shader(&vs),
                PS: shader(&ps),
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                SrcBlend: D3D12_BLEND_ONE,
                DestBlend: D3D12_BLEND_ZERO,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_ZERO,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                ..Default::default()
            };
            let pipeline = device.CreateGraphicsPipelineState(&desc)?;
            let views = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: (AHEAD + 1) as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let targets = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: (AHEAD + 1) as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })?;
            Ok(Self { root, pipeline, views, targets })
        }
    }

    /// The caller owns this descriptor slot until its direct-queue flight
    /// finishes. Source and target are in SRV and render-target states.
    pub(crate) fn record(
        &self, host: &Host, list: &ID3D12GraphicsCommandList, source: &ID3D12Resource,
        target: &ID3D12Resource, format: DXGI_FORMAT, output: (u32, u32), slot: usize,
    ) {
        debug_assert!(slot <= AHEAD);
        let (width, height) = output;
        // SAFETY: live resources, an open private command list, and a retired
        // descriptor slot belonging only to this list.
        unsafe {
            let view_step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let target_step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let mut cpu = self.views.GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += slot * view_step as usize;
            let mut gpu = self.views.GetGPUDescriptorHandleForHeapStart();
            gpu.ptr += slot as u64 * u64::from(view_step);
            let mut rtv = self.targets.GetCPUDescriptorHandleForHeapStart();
            rtv.ptr += slot * target_step as usize;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            host.device.CreateShaderResourceView(source, Some(&srv), cpu);
            let target_view = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            host.device.CreateRenderTargetView(target, Some(&target_view), rtv);
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetGraphicsRootDescriptorTable(0, gpu);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default()
            }]);
            list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(3, 1, 0, 0);
        }
    }
}

pub(crate) fn for_format(host: &Host, format: DXGI_FORMAT) -> Option<Arc<Blit>> {
    type ScaleCache = Vec<(DXGI_FORMAT, Option<Arc<Blit>>)>;
    static CACHE: Mutex<ScaleCache> = Mutex::new(Vec::new());
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, saved)) = cache.iter().find(|(f, _)| *f == format) {
        return saved.clone();
    }
    let blit = match Blit::new(&host.device, format) {
        Ok(blit) => Some(Arc::new(blit)),
        Err(error) => {
            tracing::warn!(%error, format = format.0, "output scaler unavailable, using the source dimensions");
            None
        }
    };
    cache.push((format, blit.clone()));
    blit
}

#[test]
fn parses_supported_output_sizes() {
    assert_eq!(parse_size("1600 x 900"), Some((1600, 900)));
    assert_eq!(parse_size("1920X1080"), Some((1920, 1080)));
    assert_eq!(parse_size("640x0"), None);
    assert_eq!(parse_size("9000x1800"), None);
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn test_render_target(host: &Host, width: u64, height: u32, format: DXGI_FORMAT) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width,
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: live description and out parameter.
    unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut out).unwrap();
    }
    out.unwrap()
}

#[cfg(all(test, feature = "diagnostics"))]
#[test]
#[ignore = "run with VICTORY_D3D12_WARP=1"]
fn warp_scales_the_entire_frame_without_cropping() {
    use crate::host::{host, transition};
    assert!(std::env::var_os("VICTORY_D3D12_WARP").is_some());
    let host = host().expect("WARP host");
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    for source_format in [format, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB] {
        let src = test_render_target(host, 64, 32, source_format);
        // Typeless storage lets the test use the same cast as the DXGI back buffer.
        let dst_format = if source_format == format { format } else { DXGI_FORMAT_R8G8B8A8_TYPELESS };
        let dst = test_render_target(host, 32, 16, dst_format);
        let view = view_format(&unsafe { src.GetDesc() }, format).unwrap();
        let blit = Blit::new(&host.device, view).unwrap();
        let copy = host.new_list().unwrap();
        let rtv = host.rtv(Some(&src), None);
        // SAFETY: live render targets and a private command list.
        unsafe {
            copy.list.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None);
            copy.list.ClearRenderTargetView(rtv, &[0.0, 0.0, 1.0, 1.0], Some(&[RECT {
                left: 32, top: 0, right: 64, bottom: 32,
            }]));
            copy.list.ResourceBarrier(&[transition(&src, D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
        }
        blit.record(host, &copy.list, &src, &dst, view, (32, 16), 1);
        // SAFETY: the blit left the destination as a render target.
        unsafe {
            copy.list.ResourceBarrier(&[transition(&dst, D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        let (read, footprint) = crate::capture::read_back(&host.device, &copy.list, &dst).unwrap();
        copy.close();
        host.execute(&[&copy]);
        let mut data = std::ptr::null_mut();
        // SAFETY: execution finished and both offsets lie in the readback footprint.
        unsafe {
            read.Map(0, None, Some(&mut data)).unwrap();
            let left = data.cast::<u8>().add(footprint.Offset as usize);
            assert_eq!(left.cast::<[u8; 4]>().read(), [255, 0, 0, 255]);
            assert_eq!(left.add(31 * 4).cast::<[u8; 4]>().read(), [0, 0, 255, 255]);
            read.Unmap(0, None);
        }
    }
}
