// Pass 1b (spec section 4): horizontal separated Gaussian blur of the
// halation map.
//
// Input:  t0 = Resource("hal_a") (half resolution).
// Output: Resource("hal_b") (half resolution).
//
// sigma in texels of the half-resolution buffer:
//   halation_sigma * hal buffer width = hal_params.y * proc_width / 2.
// The Clamp sampler reproduces the CPU box blur's edge clamping.

#include "blur_common.hlsl"

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float sigma_texels = hal_params.y * dims_and_grain.x * 0.5;
    float3 c = gaussian_blur_1d(uv, float2(1.0, 0.0), sigma_texels, dims_and_grain.xy * 0.5);
    return float4(c, src.Sample(samp, uv).a);
}
