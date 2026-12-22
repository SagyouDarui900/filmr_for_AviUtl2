// Shared separated-Gaussian blur helper for the halation passes
// (Pass 1b / 1c, spec section 4) and the scatter passes (Pass 5a / 5b,
// Phase 3). Included by ps_blur_h.hlsl, ps_blur_v.hlsl,
// ps_scatter_h.hlsl and ps_scatter_v.hlsl; never compiled on its own.
//
// The CPU blur (utils::apply_gaussian_blur) is 3 iterations of a box
// blur whose radius derives from sigma: w = sqrt(4*sigma^2 + 1),
// r = max(1, floor((w - 1) / 2)), box width 2r+1. Its effective sigma
// is sqrt(3 * ((2r+1)^2 - 1) / 12), NOT ~6% below the nominal sigma:
//   sigma 0.5 -> r = 1, effective sigma 1.414 (2.8x the nominal sigma)
//   sigma 1.0 -> r = 1, effective sigma 1.414
//   sigma 2.5 -> r = 2, effective sigma 2.449
//   sigma 5.0 -> r = 4, effective sigma 4.472
// (see box_blur_effective_sigma in src/lib.rs). The radius clamps to
// >= 1, so at small sigma the CPU blur is much wider than nominal.
// This shader uses a true 9-tap Gaussian instead: 9 taps at
// step = sigma_texels * 0.5 cover +/-2 sigma with weights
// exp(-0.5 * (i/2)^2), whose effective sigma is about 0.93 * sigma.
// The two approximations agree within ~7% only for sigma >= ~2; at
// small sigma the CPU blur is wider (halation sigmas are tens of
// texels, so halation is in the agreeing range; scatter sigmas are
// < 0.3 for every current stock, so Pass 5 never runs at 1920 wide).
// The blurs are not bit-identical; re-check the glow width (halation)
// and softness (scatter) on Windows.
//
// `dims` is the size of the buffer being blurred, in texels: the
// half-resolution halation buffer for Pass 1b/1c, the full
// processing-resolution buffer for Pass 5a/5b.

#include "common.hlsl"

Texture2D<float4> src : register(t0);

float3 gaussian_blur_1d(float2 uv, float2 dir, float sigma_texels, float2 dims)
{
    float2 texel = 1.0 / max(dims, 1.0);
    float step = sigma_texels * 0.5;
    float3 acc = src.Sample(samp, uv).rgb;
    float wsum = 1.0;
    [unroll]
    for (int i = 1; i <= 4; i++)
    {
        float w = exp(-0.125 * (float)(i * i));
        float2 off = dir * texel * (step * (float)i);
        acc += src.Sample(samp, uv + off).rgb * w;
        acc += src.Sample(samp, uv - off).rgb * w;
        wsum += 2.0 * w;
    }
    return acc / wsum;
}
