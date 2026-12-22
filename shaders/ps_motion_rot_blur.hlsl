// Pass 2 (spec section 4): hand shake (64-point trajectory) and/or
// rotational blur (32-sample radial sampling).
//
// Input:  t0 = cur ("a" or "b").
// Output: next ("b" or "a" whichever is not cur).
//
// The Rust side invokes this shader at most once per component per
// frame: a motion-only invocation, then (if both are on) a
// rotation-only invocation on the motion-blurred result. That matches
// the CPU's sequential stages (MicroMotionStage, then
// RotationalBlurStage in process_fast / process_image). Both flags are
// never set in a single invocation: a rotation sampled from the
// unblurred input would not equal the CPU's rotation of the
// motion-blurred image, and a nested 32x64 fetch per pixel is not
// affordable.
//
// Motion reproduces MicroMotionStage (pipeline.rs): the 64 trajectory
// points (tx, ty, weight) are generated on the Rust side with the same
// ShakeTrajectory::generate call (same seed, same amplitude), and each
// point is sampled with nearest neighbour (round to the texel), exactly
// as the CPU does. Out-of-bounds samples fall back to the destination
// pixel's own value, as the CPU does (weight * pixel).
//
// Rotation reproduces RotationalBlurStage (pipeline.rs): 32 samples,
// t = s/31 - 0.5, angle = max_angle * (dist / max(cx, cy)) * t, centre
// (w/2, h/2), nearest-neighbour sampling, out-of-bounds samples fall
// back to the destination pixel's own value. max_angle =
// rotational_blur_amount * 0.03 (amount 1.0 -> ~0.5 degrees).
//
// NOTE (Phase 2 difference, now closed): the halation component added
// in Pass 3 does not pass through this pass, while in the CPU path the
// halation addition (L796) runs BEFORE motion/rotational blur, so the
// halation component passes through these stages there. The magnitude
// of the difference cannot be confirmed from code alone; re-check on
// Windows.

#include "common.hlsl"

Texture2D<float4> src : register(t0);

float4 psmain(float4 pos : SV_Position) : SV_Target
{
    int2 px = int2(pos.xy);
    float4 centre = src.Load(int3(px, 0));
    float2 dims = dims_and_grain.xy;

    // Hand shake: 64-point trajectory weighted sum.
    if (motion_params.x > 0.5)
    {
        float3 acc = float3(0.0, 0.0, 0.0);
        for (int i = 0; i < 64; i++)
        {
            float4 t = motion_traj[i];
            int2 s = int2(round(float2(px) - t.xy));
            float3 v = centre.rgb;
            if (s.x >= 0 && s.x < (int)dims.x && s.y >= 0 && s.y < (int)dims.y)
            {
                v = src.Load(int3(s, 0)).rgb;
            }
            acc += t.z * v;
        }
        return float4(acc, centre.a);
    }

    // Rotational blur: 32-sample radial sampling.
    if (motion_params.y > 0.5)
    {
        float cx = dims.x * 0.5;
        float cy = dims.y * 0.5;
        float dx = (float)px.x - cx;
        float dy = (float)px.y - cy;
        float dist = length(float2(dx, dy));
        float angle_range = motion_params.z * (dist / max(cx, cy));
        float3 acc = float3(0.0, 0.0, 0.0);
        for (int s = 0; s < 32; s++)
        {
            float t = (float)s / 31.0 - 0.5;
            float a = angle_range * t;
            float cos_a = cos(a);
            float sin_a = sin(a);
            int2 sp = int2(round(float2(
                cx + dx * cos_a - dy * sin_a,
                cy + dx * sin_a + dy * cos_a)));
            float3 v = centre.rgb;
            if (sp.x >= 0 && sp.x < (int)dims.x && sp.y >= 0 && sp.y < (int)dims.y)
            {
                v = src.Load(int3(sp, 0)).rgb;
            }
            acc += v;
        }
        return float4(acc / 32.0, centre.a);
    }

    return centre;
}
