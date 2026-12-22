// Pass 3 (spec section 4): halation addition + chromatic aberration +
// m_eff 3x3 matrix + is_bw.
//
// Input:  t0 = cur (linear RGB; "a" or "b"),
//         t1 = Resource("hal_a") (half-resolution blurred halation map;
//              zeros when halation is off).
// Output: next ("a"/"b" whichever is not cur).
//
// Chromatic aberration reproduces pipeline.rs ChromaticAberrationStage:
// R sampled slightly inward (scale 1.0015), B slightly outward (0.9985),
// G unchanged, about the image centre. The matrix multiply reproduces
// matrix_develop's m_eff step (norm * exposure_time folded into m_eff on
// the Rust side), including the B&W merge (bw_w dot product) when is_bw.
//
// Halation addition reproduces HalationStage's final step: the blurred
// map (already thresholded in Pass 1a) is added with the tint and
// strength (hal_tint * halation_strength), gated by hal_params.w.
//
// NOTE (Phase 2 difference vs current process_fast, Phase 4 now
// implemented): in the current code halation addition (L796) runs BEFORE
// motion blur, rotational blur, MTF and chromatic aberration, so the
// halation component passes through those stages. Here it is added in
// Pass 3, after motion/rotational blur (Pass 2, Phase 4) and without
// passing through MTF (no pass in the spec) or chromatic aberration
// (the halation map is sampled once at uv, not with the CA offsets).
// The halation component therefore still does not pass through motion /
// rotational blur or CA, even though Pass 2 itself is implemented; see
// ps_motion_rot_blur.hlsl ("NOTE (Phase 2 difference, now closed)").
// The magnitude of the difference cannot be confirmed from code alone;
// re-check on Windows.

#include "common.hlsl"

Texture2D<float4> src : register(t0);
Texture2D<float4> hal : register(t1);

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float2 centre = float2(0.5, 0.5);
    float2 duv = uv - centre;
    float3 lin;
    lin.r = src.Sample(samp, centre + duv / 1.0015).r;
    lin.g = src.Sample(samp, uv).g;
    lin.b = src.Sample(samp, centre + duv / 0.9985).b;
    float a = src.Sample(samp, uv).a;

    // Halation addition (Phase 2). The map is sampled once at uv without
    // the CA offsets: per the spec it does not pass through CA here.
    if (hal_params.w > 0.5)
    {
        lin += hal.Sample(samp, uv).rgb * hal_tint.xyz * hal_params.z;
    }

    float3 e;
    e.x = dot(m_eff_row0.xyz, lin);
    e.y = dot(m_eff_row1.xyz, lin);
    e.z = dot(m_eff_row2.xyz, lin);
    if (bw_w_and_is_bw.w > 0.5)
    {
        float v = dot(bw_w_and_is_bw.xyz, e);
        e = float3(v, v, v);
    }
    // NOTE: e can exceed 1.0 for bright highlights; the intermediate
    // resource is 8-bit (create_image_resource takes width*height*4 bytes),
    // so values above 1.0 clip here. The H-D sigmoid saturates, so the
    // visible loss is limited to the top of the density range, but this
    // is a known Phase 1 precision limit vs the CPU f32 path.
    return float4(e, a);
}
