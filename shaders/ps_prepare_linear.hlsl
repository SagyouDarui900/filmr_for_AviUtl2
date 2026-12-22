// Pass 0 (spec section 4): Straight解除 + sRGB -> Linear + light leak
// (Phase 2).
//
// Input:  t0 = Object (full resolution, assumed sRGB-encoded).
// Output: Resource("a") at the processing resolution (full, or half when
//         ResolutionChoice::Half; the uv mapping downsamples with bilinear
//         filtering, unlike the current CPU 2x2 box average in sRGB u8).
//
// The light leak is a direct port of apply_filmic_light_leak in
// src/lib.rs (hash2 / value_noise / fbm2, 4 shapes, 3-stop color ramp),
// evaluated in uv space at the processing resolution. The CPU version runs
// on the same proc-resolution linear buffer, so the math is identical
// apart from float last-ulp differences (exp) and the uv-space pixel
// coordinates. Light leak is skipped entirely when leak_pos_radius.w
// (enabled) is 0. Shape ids: 0 Organic, 1 Linear, 2 Circle, 3 Plasma.
//
// NOTE (object format, unconfirmed): the un-premultiply below
// (rgb / max(a, 1e-6)) assumes the Object image is Premultiplied Alpha.
// Neither the current code nor filter2.h confirms this. If the format is
// in fact straight alpha, this division brightens semi-transparent pixels;
// re-check on Windows (see spec section 8).

#include "common.hlsl"

Texture2D<float4> src : register(t0);

// Integer hash, bit-exact with the Rust hash2 (uint arithmetic wraps
// modulo 2^32 in both languages; the mask and shifts are exact).
float hash2(int ix, int iy)
{
    uint n = (uint)ix * 374761393u + (uint)iy * 668265263u;
    n = (n ^ (n >> 13)) * 1274126177u;
    return (float)((n ^ (n >> 16)) & 0x00ffffffu) / 16777215.0;
}

float value_noise(float x, float y)
{
    int ix = (int)floor(x);
    int iy = (int)floor(y);
    float fx = x - (float)ix;
    float fy = y - (float)iy;
    float ux = fx * fx * (3.0 - 2.0 * fx);
    float uy = fy * fy * (3.0 - 2.0 * fy);
    float a = hash2(ix, iy);
    float b = hash2(ix + 1, iy);
    float c = hash2(ix, iy + 1);
    float d = hash2(ix + 1, iy + 1);
    float ab = a + (b - a) * ux;
    float cd = c + (d - c) * ux;
    return ab + (cd - ab) * uy;
}

float fbm2(float x, float y)
{
    return 0.55 * value_noise(x, y)
        + 0.30 * value_noise(x * 2.03 + 17.1, y * 2.03 + 31.7)
        + 0.15 * value_noise(x * 4.07 + 43.7, y * 4.07 + 11.3);
}

// Falloff for one leak, exactly as apply_filmic_light_leak. Returns 0
// outside the leak's reach. u/v are rotation-corrected coordinates
// divided by the leak radius in pixels.
float leak_falloff(float u, float v, float shape, float rough)
{
    if (shape < 0.5) // Organic
    {
        float n = fbm2(u * 2.2 + 3.1, v * 2.2 + 7.4) - 0.5;
        float n2 = fbm2(u * 4.5 - 5.2, v * 4.5 + 1.9) - 0.5;
        float du = u / 1.35 + n * rough * 0.55;
        float dv = v / 0.85 + n2 * rough * 0.55;
        float d2 = du * du + dv * dv;
        if (d2 > 4.8) return 0.0;
        float env = exp(-1.65 * d2) * (1.0 - smoothstep(1.6, 2.2, sqrt(d2)));
        float streak = 1.0 + (n + n2 * 0.5) * rough * 0.65;
        return max(env * streak, 0.0);
    }
    else if (shape < 1.5) // Linear
    {
        float n = fbm2(u * 1.8 + 2.0, v * 3.0 + 5.0) - 0.5;
        float du = u / 3.2;
        float dv = (v + n * rough * 0.35) / 0.45;
        float d2 = du * du * 0.35 + dv * dv;
        if (d2 > 5.0) return 0.0;
        float env = exp(-1.5 * d2) * (1.0 - smoothstep(1.7, 2.24, sqrt(d2)));
        return max(env * (1.0 + n * rough * 0.5), 0.0);
    }
    else if (shape < 2.5) // Circle
    {
        float n = fbm2(u * 2.0, v * 2.0) - 0.5;
        float d2 = u * u + v * v;
        if (d2 > 4.8) return 0.0;
        float env = exp(-1.8 * d2) * (1.0 - smoothstep(1.6, 2.2, sqrt(d2)));
        return max(env * (1.0 + n * rough * 0.25), 0.0);
    }
    else // Plasma
    {
        float warp = fbm2(u * 1.6 + 1.3, v * 1.6 + 4.7);
        float wave = fbm2(u * 3.0 + warp * 2.2, v * 3.0 - warp * 1.8);
        float d2 = (u * u + v * v) * 0.75;
        if (d2 > 4.8) return 0.0;
        float env = exp(-1.35 * d2) * (1.0 - smoothstep(1.6, 2.2, sqrt(d2)));
        float mod_w = (1.0 - rough * 0.7) + wave * rough * 1.1;
        return max(env * mod_w, 0.0);
    }
}

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float4 c = src.Sample(samp, uv);
    float a = c.a;
    float3 rgb = c.rgb / max(a, 1e-6);
    rgb = clamp(rgb, 0.0, 1.0);
    rgb = srgb_to_linear(rgb);

    if (leak_pos_radius.w > 0.5)
    {
        float2 dims = dims_and_grain.xy;
        float2 px = uv * dims;
        float dx = px.x - leak_pos_radius.x * dims.x;
        float dy = px.y - leak_pos_radius.y * dims.y;
        float sin_r = leak_rot_rough.x;
        float cos_r = leak_rot_rough.y;
        float rx = dx * cos_r + dy * sin_r;
        float ry = -dx * sin_r + dy * cos_r;
        float u = rx / leak_pos_radius.z;
        float v = ry / leak_pos_radius.z;
        float falloff = leak_falloff(u, v, leak_shape.x, leak_rot_rough.z);
        if (falloff > 1e-4)
        {
            float f = falloff * leak_rot_rough.w;
            // 3-stop color ramp: outer -> mid -> hot core.
            float t_mid = smoothstep(0.05, 0.45, falloff);
            float t_core = smoothstep(0.45, 0.95, falloff);
            float3 om = leak_outer.xyz + (leak_mid.xyz - leak_outer.xyz) * t_mid;
            float3 col = om + (leak_core.xyz - om) * t_core;
            rgb += col * f;
        }
    }

    return float4(rgb, a);
}
