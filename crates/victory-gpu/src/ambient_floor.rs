//! Optional diffuse-light floor for the verified ScreenProbes resolve variant.
//! The packed RGB9E5 conversion and resolve hook are adapted from
//! fxceless/victory-fork at 368967f8 (VIctory-NVIDIA and Belobug-AMD contributors,
//! GPL-3.0-or-later). The donor's screen-space estimate is a separate mode.

use std::mem::ManuallyDrop;
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::HostList;

pub(crate) const RESOLVE: &str = "34fb51b8a0312e82";
pub(crate) const LIGHT_SLOT: u8 = 1;
pub(crate) const LIGHT_OFFSET: u32 = 176;

fn parse(value: &str) -> Option<f32> {
    let level = value.trim().strip_prefix("constant:")?.trim().parse::<f32>().ok()?;
    (level > 0.0 && level <= 1.0).then_some(level)
}

pub(crate) fn level() -> Option<f32> {
    static LEVEL: OnceLock<Option<f32>> = OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_AMBIENT").ok().as_deref().and_then(parse))
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=3,b0), DescriptorTable(UAV(u0))"
cbuffer Params : register(b0) { uint width; uint height; float floor_light; };
RWTexture2D<uint> light : register(u0);

float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}

uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float3 previous = unpack(light[at.xy]);
    if (dot(previous, float3(0.2126, 0.7152, 0.0722)) < floor_light) {
        light[at.xy] = pack(max(previous, floor_light * float3(1.0, 0.98, 0.94)));
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline states are immutable and free-threaded.
unsafe impl Send for Pass {}
// SAFETY: the pass only binds its immutable root signature and pipeline state.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let code = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1"))?;
    // SAFETY: the bytecode embeds the root signature, and both live through PSO creation.
    unsafe {
        let root = device.CreateRootSignature(0, &code)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        Ok(Pass { root, pso })
    }
}

/// Records the floor on a validated UAV after the title resolve. The caller
/// invalidates its cached compute pipeline and root signature on success.
pub(crate) fn after_resolve(
    list: &HostList,
    image: &ID3D12Resource,
    handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    [width, height]: [u32; 2],
    level: f32,
) -> bool {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        match make(crate::host::host()?.device()) {
            Ok(pass) => {
                tracing::info!(level, "interior diffuse-light floor enabled");
                Some(pass)
            }
            Err(error) => {
                tracing::warn!(%error, "interior diffuse-light floor could not create its pipeline");
                None
            }
        }
    }).as_ref() else {
        return false;
    };
    list.keep(image);
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: the barrier borrows the resource that the list keeps.
                pResource: unsafe { std::mem::transmute_copy(image) },
            }),
        },
    };
    let words = [width, height, level.to_bits()];
    // SAFETY: the title just wrote this matched UAV on the same open list.
    unsafe {
        let barriers = std::slice::from_ref(&barrier);
        list.list.ResourceBarrier(barriers);
        list.list.SetPipelineState(&pass.pso);
        list.list.SetComputeRootSignature(&pass.root);
        list.list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, handle);
        list.list.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
        list.list.ResourceBarrier(barriers);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_constant_floor_is_explicit() {
        assert_eq!(parse("constant:0.08"), Some(0.08));
        for value in ["", "0.8", "constant:0", "constant:NaN", "constant:1.1"] {
            assert_eq!(parse(value), None, "{value}");
        }
    }

    #[test]
    #[ignore = "run with VICTORY_D3D12_WARP=1"]
    fn warp_builds_the_light_floor_pipeline() {
        assert!(std::env::var_os("VICTORY_D3D12_WARP").is_some_and(|v| v == "1"));
        let host = crate::host::host().expect("WARP device");
        make(host.device()).expect("interior light floor compute pipeline");
    }
}
