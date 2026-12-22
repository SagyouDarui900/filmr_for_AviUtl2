// Pass 6 (spec section 4): develop + output (WB -> log10 -> H-D curve ->
// inhibition -> output LUT -> saturation). Output is a middle buffer, NOT
// Object. Grain and auto levels are Pass 8, not here.
//
// Input:  t0 = cur (layer exposures after m_eff; linear),
//         t1 = Resource("lut") (HF64 3D LUT strip, 1089x33; see Rust
//              build_output_lut: density -> Linear RGB only, no WB gain,
//              vignette, auto levels or grain baked in).
// Output: next ("a"/"b" whichever is not cur).
//
// The H-D curve reproduces film.map_log_exposure's map_smooth logistic:
//   D = d_min + (d_max - d_min) / (1 + exp(-k * (logE - logE0))),
//   k = 4 * gamma / (d_max - d_min),
// followed by the color matrix on net densities and the inhibition step
// from matrix_develop. The LUT then reproduces create_output_image's
// density -> Linear RGB conversion (spectral path when dye spectra exist,
// otherwise the non-spectral map_densities Positive path).
//
// NOTE (Phase 1 difference vs current process_fast): vignette
// (film.vignette_strength, applied inside create_output_image) has no pass
// in spec section 4 and is NOT applied in Phase 1.

#include "common.hlsl"

Texture2D<float4> src : register(t0);
Texture2D<float4> lut : register(t1);

// Manual trilinear fetch from the 1089x33 strip LUT.
// Texel layout: x = r_idx + 33 * g_idx, y = b_idx (all 0..32).
// Load() is used (not Sample) so the packed r/g axis is never blended
// across a g-block boundary by hardware bilinear filtering.
float3 lut_fetch(int r, int g, int b)
{
    int x = r + 33 * g;
    return lut.Load(int3(x, b, 0)).rgb;
}

float3 sample_lut(float3 d)
{
    float3 dmin = d_min_and_sat.xyz;
    float3 dmax = dmin + d_range_and_strength.xyz / 0.85;
    float3 u = clamp((d - dmin) / max(dmax - dmin, 1e-6), 0.0, 1.0);
    float size = levels_params.w; // 33
    float3 g = u * (size - 1.0);
    float3 i0 = min(floor(g), size - 2.0);
    float3 f = clamp(g - i0, 0.0, 1.0);
    int3 c0 = int3((int)i0.x, (int)i0.y, (int)i0.z);
    int3 c1 = c0 + int3(1, 1, 1);

    float3 c000 = lut_fetch(c0.x, c0.y, c0.z);
    float3 c100 = lut_fetch(c1.x, c0.y, c0.z);
    float3 c010 = lut_fetch(c0.x, c1.y, c0.z);
    float3 c110 = lut_fetch(c1.x, c1.y, c0.z);
    float3 c001 = lut_fetch(c0.x, c0.y, c1.z);
    float3 c101 = lut_fetch(c1.x, c0.y, c1.z);
    float3 c011 = lut_fetch(c0.x, c1.y, c1.z);
    float3 c111 = lut_fetch(c1.x, c1.y, c1.z);

    float3 c00 = lerp(c000, c100, f.x);
    float3 c10 = lerp(c010, c110, f.x);
    float3 c01 = lerp(c001, c101, f.x);
    float3 c11 = lerp(c011, c111, f.x);
    float3 c0v = lerp(c00, c10, f.y);
    float3 c1v = lerp(c01, c11, f.y);
    return lerp(c0v, c1v, f.z);
}

float4 psmain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    float4 c = src.Sample(samp, uv);

    // White balance gains (warmth already applied on the Rust side).
    float3 e = c.rgb * wb_gain_and_exposure.xyz;
    float3 log_e = log10(max(e, 1e-6));

    // H-D curve (map_smooth logistic), per channel.
    float3 dmin = d_min_and_sat.xyz;
    float3 range = d_range_and_strength.xyz / 0.85; // full (d_max - d_min)
    float3 k = 4.0 * hd_gamma.xyz / max(range, 1e-6);
    float3 x = clamp((log_e - hd_log_e0.xyz) * k, -60.0, 60.0);
    float3 d = dmin + range / (1.0 + exp(-x));

    // Color matrix on net densities (map_log_exposure), then re-add d_min.
    float3 net = d - dmin;
    float3 dm;
    dm.x = dot(cm_row0.xyz, net);
    dm.y = dot(cm_row1.xyz, net);
    dm.z = dot(cm_row2.xyz, net);
    d = dm + dmin;

    // Inhibition (matrix_develop), clamped at zero like the CPU path.
    float d_mean = (d.x + d.y + d.z) / 3.0;
    float3 dd = d - d_mean;
    float3 d2;
    d2.x = max(d.x + dot(inh_row0.xyz, dd), 0.0);
    d2.y = max(d.y + dot(inh_row1.xyz, dd), 0.0);
    d2.z = max(d.z + dot(inh_row2.xyz, dd), 0.0);

    // Output LUT: density -> Linear RGB.
    float3 lin = sample_lut(d2);

    // Saturation (create_output_image order: after conversion).
    float lum = dot(lin, float3(0.2126, 0.7152, 0.0722));
    lin = lum + (lin - lum) * d_min_and_sat.w;

    // Clamp kept deliberately: the CPU clamps Linear values only at the
    // final sRGB u8 conversion, after auto levels and grain, so Pass 7
    // (auto-level stats) and Pass 8 (grain) would ideally see
    // unclamped values. But this pass writes into an 8-bit intermediate
    // buffer (width*height*4 bytes per create_image_resource), so any
    // value above 1.0 (or below 0.0) is lost at the buffer write whether
    // or not the clamp is here: removing the clamp would store the same
    // values, and Pass 7/8 would still see clamped values. The clamp
    // therefore changes nothing and is kept as documentation of what
    // the buffer holds. Consequence, spectral path included: LUT values
    // below 0 or above 1 (possible for some stocks, e.g. where the
    // spectral conversion yields out-of-range Linear RGB) are lost at
    // this buffer write, not by the clamp itself; that is the known
    // Phase 1 8-bit precision limit, not a clamp-order difference.
    // Re-check on Windows whether the intermediate resource is really
    // 8-bit (see the Phase 1 notes in src/lib.rs).
    return float4(clamp(lin, 0.0, 1.0), c.a);
}
