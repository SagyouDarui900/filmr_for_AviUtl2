// Pass 5b (spec section 4): vertical separated Gaussian scatter blur.
//
// Input:  t0 = Pass 5a output (full processing resolution).
// Output: cur (ping-pong, back to the Pass 3 buffer).
//
// sigma in texels of the processing-resolution buffer:
//   scatter_params.x = scatter_um * proc_width / 36000 (same value as
//   the CPU matrix_develop blur). Same 9-tap true Gaussian as the
//   halation blur (blur_common.hlsl); the CPU blur is 3 iterations of a
//   box blur. The GPU kernel's effective sigma is ~0.93 * sigma; the
//   CPU 3x box blur's is sqrt(3*((2r+1)^2-1)/12) (sigma 0.5 -> 1.414,
//   sigma 2.5 -> 2.449), so they agree within ~7% only for sigma >= ~2.
//   Not bit-identical; re-check the softness on Windows. Note no
//   current stock enables this pass at 1920 wide (scatter_um
//   0.039-0.780 um gives sigma_px 0.0021-0.0416, below the 0.3
//   threshold; measured over all 57 stocks).

#include "blur_common.hlsl"

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float sigma_texels = scatter_params.x;
    float3 c = gaussian_blur_1d(uv, float2(0.0, 1.0), sigma_texels, dims_and_grain.xy);
    return float4(c, src.Sample(samp, uv).a);
}
