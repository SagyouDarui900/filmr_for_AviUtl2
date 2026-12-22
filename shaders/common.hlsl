// Shared constant buffer and helpers for the filmr Phase 1 + Phase 2 +
// Phase 3 + Phase 4 HLSL passes.
//
// Constant buffer layout (register b0) MUST match the Rust `DevelopConstants`
// struct in src/lib.rs field-for-field (#[repr(C)], 93 x float4 = 1488 bytes).
//
// The first 12 fields are exactly spec v2.1 section 5.2. Fields 13-18 are
// Phase 1 additions (H-D curve + color matrix + dims/grain). Fields 19-26
// are Phase 2 additions (light leak + halation). Field 27 is the Phase 3
// addition (scatter blur). Fields 28-29 are the Phase 4 additions (motion /
// rotational blur: one flag field plus the 64-point shake trajectory).
// Field 30 is the grain full-resolution field (full dims + blurred grain
// texture std, Pass 8).
// The first 12 fields keep the spec order and meaning; the additions are
// appended after them.
//
// NOTE (object format, unconfirmed): the shaders assume the Object image is
// Premultiplied Alpha (Pass 0 un-premultiplies, Pass 8 re-premultiplies).
// Neither the current code nor filter2.h confirms this; see spec section 8.

cbuffer DevelopConstants : register(b0)
{
    float4 wb_gain_and_exposure;  // xyz: wb_gains (warmth already applied), w: unused (0.0)
    float4 d_min_and_sat;         // xyz: d_min, w: saturation
    float4 d_range_and_strength;  // xyz: (d_max - d_min) * 0.85, w: strength
    float4 m_eff_row0;            // xyz: m_eff[0][0..2], w: unused
    float4 m_eff_row1;            // xyz: m_eff[1][0..2], w: unused
    float4 m_eff_row2;            // xyz: m_eff[2][0..2], w: unused
    float4 bw_w_and_is_bw;        // xyz: bw_w, w: is_bw (0.0/1.0)
    float4 inh_row0;              // xyz: inhibition[0][0..2], w: grain_enabled (0.0/1.0)
    float4 inh_row1;              // xyz: inhibition[1][0..2], w: grain_alpha_1500
    float4 inh_row2;              // xyz: inhibition[2][0..2], w: unused
    float4 grain_params;          // x: color_corr, y: off, z: n, w: full width / 36 (pixels per mm at full resolution; n/off are full-resolution too)
    float4 levels_params;         // x: lo, y: hi, z: inv_range, w: lut_size (33)
    // Phase 1 additions (see header note):
    float4 hd_gamma;              // xyz: H-D gamma per channel (SegmentedCurve.gamma)
    float4 hd_log_e0;             // xyz: log10(exposure_offset) per channel
    float4 cm_row0;               // xyz: color_matrix[0][0..2], w: unused
    float4 cm_row1;               // xyz: color_matrix[1][0..2], w: unused
    float4 cm_row2;               // xyz: color_matrix[2][0..2], w: unused
    float4 dims_and_grain;        // x: proc width, y: proc height, z: grain_monochrome, w: unused
    // Phase 2 additions (light leak + halation; see header note):
    float4 leak_pos_radius;       // xy: leak centre (uv 0..1), z: radius in proc px, w: enabled (0.0/1.0)
    float4 leak_rot_rough;        // x: sin(rotation), y: cos(rotation), z: roughness, w: intensity
    float4 leak_shape;            // x: shape id (0 Organic, 1 Linear, 2 Circle, 3 Plasma)
    float4 leak_outer;            // xyz: outer ramp color (linear RGB), w: unused
    float4 leak_mid;              // xyz: mid ramp color (= base color), w: unused
    float4 leak_core;             // xyz: hot core color, w: unused
    float4 hal_params;            // x: threshold, y: sigma (fraction of width), z: strength, w: enabled (0.0/1.0)
    float4 hal_tint;              // xyz: halation tint, w: unused
    // Phase 3 addition (scatter blur; see header note):
    float4 scatter_params;        // x: sigma in proc texels, y: enabled (0.0/1.0), z/w: unused
    // Phase 4 additions (motion / rotational blur; see header note):
    float4 motion_params;         // x: motion enabled (0.0/1.0), y: rotational enabled (0.0/1.0), z: max_angle (radians), w: unused
    float4 motion_traj[64];       // xyz: (tx, ty, weight) of the 64-point shake trajectory, w: unused
    // Grain full-resolution field (Pass 8; appended after motion_traj so
    // all earlier field offsets are unchanged):
    float4 grain_full_params;     // x: full width, y: full height, z: blurred grain texture std, w: unused
};

SamplerState samp : register(s0);

float srgb_to_linear_c(float c)
{
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

float3 srgb_to_linear(float3 c)
{
    return float3(srgb_to_linear_c(c.x), srgb_to_linear_c(c.y), srgb_to_linear_c(c.z));
}

float linear_to_srgb_c(float c)
{
    return c <= 0.0031308 ? 12.92 * c : 1.055 * pow(max(c, 0.0), 1.0 / 2.4) - 0.055;
}

float3 linear_to_srgb(float3 c)
{
    return float3(linear_to_srgb_c(c.x), linear_to_srgb_c(c.y), linear_to_srgb_c(c.z));
}
