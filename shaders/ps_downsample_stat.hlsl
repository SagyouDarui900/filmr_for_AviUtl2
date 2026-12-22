// Pass 4 / Pass 7 (spec section 4): downsample the current buffer to
// the 64x36 stat texture for Rust-side aggregation.
//
// Pass 4 input:  t0 = cur after Pass 3 (layer exposures after m_eff).
//                Output is read back for the WB gains.
// Pass 7 input:  t0 = cur after Pass 6 (developed Linear RGB output).
//                Output is read back for the auto-level lo/hi.
// Output: Resource("stat") (64x36).
//
// Sampling: approximate area average. Each stat texel covers
// (proc_width / 64) x (proc_height / 36) source texels; 16x16 bilinear
// taps spread over the footprint approximate the block mean. At 1920
// wide the footprint is 30x30 px, so the tap spacing is ~1.9 px and
// each tap bilinearly averages a 2x2 neighbourhood: neighbouring taps
// overlap and the block is covered, unlike the old 8x8 taps (spacing
// 3.75 px, most of the block unsampled). This is still an approximation
// of the exact box mean, not the box mean itself; the Rust test
// wb_gains_stat_downsample_matches_full_res models these 16x16 taps
// (plus the 8-bit intermediate quantization) instead of assuming an
// exact box average. Area averaging is chosen over point sampling
// because:
// - Auto mode needs the plain mean: the mean of block means is the
//   global mean (up to the 8-bit quantization of the intermediate
//   buffer).
// - Gray mode (trimmed mean) is stable under block averaging.
// - It is deterministic and does not alias with image structure.
// Caveat: White mode (top 5% mean) is damped: small bright highlights
// averaged with dark surroundings drop in value, so the top 5% of block
// means is lower than the top 5% of pixels. The gains stay clamped to
// 0.25..=4.0; re-check the White balance on Windows with high-contrast
// frames. The same narrowing applies to the Pass 7 percentiles: the
// 1%/99% percentiles of block means are narrower than the
// full-resolution percentiles, so lo/hi move inward.
//
// NOTE: the source is the 8-bit intermediate buffer, so stat values are
// 8-bit quantized Linear values (layer exposures above 1.0 clip in
// Pass 3). Reading them back as HF64 does not restore the precision.

#include "common.hlsl"

Texture2D<float4> src : register(t0);

#define STAT_W 64
#define STAT_H 36
#define TAPS 16

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float2 dims = dims_and_grain.xy;
    float2 texel = 1.0 / max(dims, 1.0);
    // Footprint of one stat texel in source texels.
    float2 footprint = float2(dims.x / (float)STAT_W, dims.y / (float)STAT_H);
    float3 acc = 0.0;
    [unroll]
    for (int j = 0; j < TAPS; j++)
    {
        [unroll]
        for (int i = 0; i < TAPS; i++)
        {
            float2 frac = (float2((float)i, (float)j) + 0.5) / (float)TAPS - 0.5;
            float2 suv = uv + frac * footprint * texel;
            acc += src.Sample(samp, suv).rgb;
        }
    }
    acc /= (float)(TAPS * TAPS);
    return float4(acc, 1.0);
}
