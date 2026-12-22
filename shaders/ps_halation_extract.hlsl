// Pass 1a (spec section 4): halation extract at 1/2 resolution.
//
// Input:  t0 = Resource("a") (linear RGB, output of Pass 0).
// Output: Resource("hal_a") at half the processing resolution.
//
// Direct port of HalationStage's threshold step (pipeline.rs): luminance
// threshold, channel-equal extraction. Pixels below the threshold are
// zeroed; above it each channel keeps (c - threshold), clamped at 0.
// The red emphasis of halation is NOT here: it comes from the tint at
// addition time in Pass 3 (hal_tint * halation_strength).
//
// The output resource is half resolution, so sampling t0 at uv point-
// samples the full-resolution image (bilinear single point, not an area
// average). The subsequent blur smooths the result, so the difference
// from a proper area downsample is small; re-check on Windows.

#include "common.hlsl"

Texture2D<float4> src : register(t0);

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float4 c = src.Sample(samp, uv);
    float lum = dot(c.rgb, float3(0.2126, 0.7152, 0.0722));
    float3 h = lum < hal_params.x ? 0.0 : max(c.rgb - hal_params.x, 0.0);
    return float4(h, c.a);
}
