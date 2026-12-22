// Pass 8 (spec section 4): auto levels -> Linear-space grain ->
// Linear -> sRGB -> strength blend -> Object.
//
// Input:  t0 = cur (Linear RGB from Pass 6),
//         t1 = Resource("orig") (original Object, full resolution),
//         t2 = Random (256x256 R32_FLOAT, values 0..1).
// Output: Object (full resolution; at half-res processing this pass also
//         does the bilinear upscale of cur, since uv spans the target).
//
// Order matches the current CPU code: auto levels inside
// create_output_image, then apply_grain, then the strength blend in
// proc_video.
//
// Grain reproduces apply_grain's formula: base_strength = alpha * 1500,
// strength = base_strength * selwyn * max(lum, 0.05) with
// selwyn = sqrt(1 - lum), lum clamped to [0.01, 1.0]. The per-frame seed is
// a single u64 (proc_video); off / off+n/3 / off+2n/3 / off+n/6 are derived
// from it here, as in apply_grain (L569, L576-578). Grain is
// full-resolution (spec): the grain coordinates, the period and n/off
// all use the full frame size (grain_full_params.xy, grain_params.y/z),
// so the grain size does not change with the processing resolution.
// In full-resolution mode full == proc, so nothing changes.
//
// Approximation vs the CPU path: the CPU grain texture is Gaussian noise
// blurred with grain_sigma (std ~0.193 at 1920 wide, blur_radius 0.5;
// see grain_texture_std in src/lib.rs), while Random holds uniform
// [0,1] values, so two uniform samples are combined into an approximate
// Gaussian ((s1 + s2 - 1) * sqrt(6)) and the result is scaled by the
// blurred texture's std (grain_full_params.z). Without that scale the
// GPU grain is ~5x too strong. Spatial correlation is only partly
// reproduced: the samples are taken half a texel off the texel grid so
// the linear sampler averages a 2x2 neighbourhood (1-texel correlation),
// while the CPU blur (radius 1 box, 3 iterations) correlates over
// ~2-3 texels; a wider blur would need more taps per pixel. Coordinates
// are wrapped with frac() because the single shared sampler (s0) is
// Clamp, not Repeat. The Random texture tiles every 256 px, while the
// CPU texture is w x h without tiling; the channel offsets match the
// CPU flat offsets modulo the 256x256 tile, not over the full texture.
//
// NOTE (object format, unconfirmed): the strength blend below assumes the
// Object image is Premultiplied Alpha (orig.rgb is already premultiplied;
// the processed colour is multiplied by alpha before blending and the
// output alpha is passed through). See spec section 8.

#include "common.hlsl"

Texture2D<float4> src : register(t0);
Texture2D<float4> orig : register(t1);
Texture2D<float4> rnd : register(t2);

// Convert a flat grain-texture index offset (as in apply_grain: off,
// off+n/3, off+2n/3, off+n/6, modulo n) to a 2D offset in the 256x256
// Random texture, in uv units. The offset is taken modulo 65536 (the
// Random texture size) and split into (x, y) texel offsets. Reducing
// with mod 256 in one axis only (the old code) collapses to zero
// whenever the flat offsets are multiples of 256, which they are at
// 1920x1080, 1280x720, 3840x2160 and 640x360, making R/G/B sample the
// identical value and the grain monochrome. With the 2D split the four
// offsets are distinct at all representative resolutions (see the Rust
// test grain_random_offsets_distinct_at_representative_resolutions).
// The shader uses float fmod; it matches the Rust integer reference
// exactly when n is divisible by 3, which holds for all representative
// resolutions.
float2 flat_to_random_uv(float flat_off)
{
    float m = fmod(flat_off, 65536.0);
    return float2(fmod(m, 256.0), floor(m / 256.0)) / 256.0;
}

// Approximate one N(0,1) sample from two uniform Random samples.
// The samples are taken half a texel off the texel grid so the linear
// sampler averages a 2x2 neighbourhood: that gives the noise a 1-texel
// spatial correlation, closer to the CPU's blurred grain texture than
// white noise. A 2x2 average of independent uniforms has 1/4 the
// variance of a point sample, so the result is scaled by 2 to restore
// unit variance (the second sample's uneven bilinear weights leave the
// total std at ~1.005) before grain_full_params.z scales it to the
// CPU blurred texture's std.
float gauss2(float2 uv)
{
    float2 c = uv + float2(0.5 / 256.0, 0.5 / 256.0);
    float s1 = rnd.Sample(samp, c).r;
    float s2 = rnd.Sample(samp, frac(c + float2(0.371, 0.613))).r;
    return (s1 + s2 - 1.0) * 2.44949 * 2.0; // sqrt(6), x2 for the 2x2 average
}

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float4 c = src.Sample(samp, uv);
    float4 o = orig.Sample(samp, uv);
    float3 lin = c.rgb;

    // Auto levels (create_output_image percentile mapping, lo/hi supplied
    // by the Rust side). inv_range == 0 means auto levels is off.
    if (levels_params.z > 0.0)
    {
        lin = clamp((lin - levels_params.x) * levels_params.z, 0.0, 1.0);
    }

    // Grain in linear space, at full resolution.
    if (inh_row0.w > 0.5)
    {
        float2 dims = grain_full_params.xy;
        float2 g_uv = uv * dims / 256.0;
        float off = grain_params.y;
        float n = grain_params.z;
        float2 base = flat_to_random_uv(fmod(off, n));
        float2 off_r = flat_to_random_uv(fmod(off + n / 3.0, n));
        float2 off_g = flat_to_random_uv(fmod(off + 2.0 * n / 3.0, n));
        float2 off_b = flat_to_random_uv(fmod(off + n / 6.0, n));

        float g_shared = gauss2(frac(g_uv + base));
        float nr, ng, nb;
        if (dims_and_grain.z > 0.5)
        {
            nr = g_shared;
            ng = g_shared;
            nb = g_shared;
        }
        else
        {
            float corr = grain_params.x;
            float omc = 1.0 - corr;
            nr = corr * g_shared + omc * gauss2(frac(g_uv + off_r));
            ng = corr * g_shared + omc * gauss2(frac(g_uv + off_g));
            nb = corr * g_shared + omc * gauss2(frac(g_uv + off_b));
        }

        // The CPU grain texture is blurred white noise with std
        // grain_full_params.z (0.193 at 1920 wide, blur_radius 0.5);
        // gauss2 is unit variance, so scale to match. Without this the
        // GPU grain is ~5x too strong.
        float gstd = grain_full_params.z;
        float lum = clamp(dot(lin, float3(0.2126, 0.7152, 0.0722)), 0.01, 1.0);
        float selwyn = sqrt(1.0 - lum);
        float strength = inh_row1.w * selwyn * max(lum, 0.05);
        lin = clamp(lin + strength * float3(nr, ng, nb) * gstd, 0.0, 1.0);
    }

    float3 srgb = linear_to_srgb(lin);
    float a = o.a;
    float3 proc_premul = srgb * a;
    float s = d_range_and_strength.w;
    float3 out_rgb = o.rgb * (1.0 - s) + proc_premul * s;
    return float4(out_rgb, a);
}
