//! filmr film simulation as an AviUtl2 filter plugin (.auf2).
//!
//! Two pipelines, selected by the "計算" parameter:
//!
//! - 高速 (Fast): a custom pipeline built from filmr 0.13.2's public
//!   stages. filmr's `process_image` always runs `AccurateDevelopStage`
//!   (full-spectrum propagation, 81 wavelength bins per pixel) in 0.13.2,
//!   even in Fast mode. The fast pipeline keeps filmr's halation, MTF and
//!   chromatic aberration stages and its spectral output conversion, but
//!   replaces the develop stage with a calibrated 3x3 spectral matrix
//!   (`film.compute_spectral_matrix()`, ~15 FLOPS/pixel instead of ~600),
//!   with the same exposure calibration (binary search so 18% gray lands
//!   at sRGB ~118), BW merge, scatter blur, white balance and inhibition
//!   as the accurate stage. filmr's own `DevelopStage` cannot be used
//!   as-is: it has no exposure calibration, so its densities sit ~3.5
//!   stops low and the output comes out nearly black (verified).
//!   Grain uses one cached blurred noise texture instead of filmr's four
//!   per-frame textures. Measured on this VM (Linux, 4 cores, release,
//!   Portra 400, grain on): 640x360 ~0.10s, 1280x720 ~0.40s,
//!   1920x1080 ~1.0s per frame, against 0.37s / 1.19s / 2.92s for
//!   `process_image`. Mean pixel difference from Accurate is 8.1/255
//!   (max ~50, mostly grain) on a gradient test image.
//!   Still not real-time, but about 3x faster.
//! - 高精度 (Accurate): filmr's `process_image` unchanged, full-spectrum.
//!   1920x1080 ~2.7s/frame on this VM. For stills or export rendering.
//!
//! Stage costs at 1080p in fast mode (this VM, grain off, Portra 400):
//! linearize ~5ms, halation ~100ms, MTF 0ms (skipped: sigma too small),
//! chromatic aberration ~85ms, matrix develop ~260ms, spectral output
//! ~310ms. Halation can be turned off (saves ~100ms in both modes).
//! Half-resolution processing runs the whole pipeline at 960x540
//! (about 0.25s/frame including downscaling and upscaling) and upscales; grain is applied inside the pipeline at
//! half resolution, so after upscaling it looks slightly softer and
//! larger than at full resolution. (The GPU Fast path differs: Pass 8
//! applies grain at full resolution, so its grain size does not change
//! with the processing resolution.) Log level is WARN in release
//! builds: filmr logs one INFO line per stage per frame, which
//! floods AviUtl2's log. When strength is 0 the frame is returned
//! unchanged without running the pipeline at all.
//!
//! Video-specific choices, all deliberate:
//! - `motion_blur_amount` and `rotational_blur_amount` default to 0.
//!   They are still-photo effects; at 1.0 every video frame gets the
//!   same blur. `object_motion_amount` and `dof_amount` stay at 0:
//!   both need a depth map, which AviUtl2 cannot provide. Light leak
//!   is off by default; when on, a single leak is used (position,
//!   radius, intensity, color, shape), with rotation 0 and roughness
//!   0.5 (filmr's defaults).
//! - `output_mode` is not exposed. All 57 stocks have a layer stack,
//!   so filmr's output conversion always takes the spectral path,
//!   which ignores `output_mode`; switching it would change nothing.
//! - `use_gpu` is false. filmr's GPU path only offloads linearization,
//!   light leak, halation and MTF; the spectral develop stage still runs
//!   on CPU, so it would not fix the speed.
//! - Alpha is preserved: filmr works on RGB only, the input alpha is
//!   copied through unchanged.
//! - A panic inside filmr is caught and the frame is left unchanged,
//!   so one bad frame cannot crash AviUtl2.

use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};

use aviutl2::{
    AnyResult, AviUtl2Info,
    filter::{
        AnchorFlag, FilterConfigColorValue, FilterConfigItemSliceExt, FilterConfigItems,
        FilterConfigSelectItems, FilterPlugin, FilterPluginFlag, FilterPluginTable,
        FilterProcAnchor, FilterProcVideo, RgbaPixel,
    },
};
#[cfg(filmr_gpu_shaders)]
use aviutl2::filter::{
    BlendStateMode, ImageResource, InputImageResourcePixelFormat,
    OutputImageResourcePixelFormat, SamplerMode,
};
use filmr::{
    film::{FilmStock, FilmType},
    film_layer::FilmLayerStack,
    light_leak::{LightLeak, LightLeakConfig, LightLeakShape},
    physics,
    pipeline::{
        create_linear_image, create_output_image, ChromaticAberrationStage, HalationStage,
        MicroMotionStage, MtfStage, PipelineContext, PipelineStage, RotationalBlurStage,
    },
    presets::get_all_stocks,
    processor::{process_image, SimulationConfig, SimulationMode, WhiteBalanceMode},
    spectral::{CameraSensitivities, Spectrum, BINS},
    spectral_engine,
    utils::apply_gaussian_blur,
};
// Only used by the GPU-path LUT builder (and its tests).
#[cfg(any(filmr_gpu_shaders, test))]
use filmr::film_layer::{EmulsionChannel, LayerKind};
#[cfg(any(filmr_gpu_shaders, test))]
use filmr::filmic_curve::FilmicCurve;
// Only used by the GPU-path motion blur (Phase 4) trajectory.
#[cfg(any(filmr_gpu_shaders, test))]
use filmr::shake::ShakeTrajectory;
#[cfg(any(filmr_gpu_shaders, test))]
use filmr::spectral::LAMBDA_STEP;
use image::{Rgb, RgbImage};
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

/// All film stocks, built once and shared between frames.
/// `get_all_stocks()` constructs every preset (layer stacks included),
/// so rebuilding it per frame would add noticeable overhead.
/// Also normalizes filmr 0.13.2 preset quirks: clears `dye_spectrum`
/// on Lucky Color 200, whose spectral output path skips the calibrated
/// filmic tone curve and renders mid-gray near white.
fn all_stocks() -> &'static Vec<Arc<FilmStock>> {
    static STOCKS: OnceLock<Vec<Arc<FilmStock>>> = OnceLock::new();
    // get_all_stocks() returns Rc, which is neither Send nor Sync, so
    // convert each stock to Arc (FilmStock is Clone) for the shared cache.
    STOCKS.get_or_init(|| {
        get_all_stocks()
            .into_iter()
            .map(|s| {
                let mut stock = (*s).clone();
                if stock.manufacturer == "Lucky" && stock.name == "Color 200" {
                    if let Some(ref mut stack) = stock.layer_stack {
                        for layer in &mut stack.layers {
                            layer.dye_spectrum = None;
                        }
                    }
                }
                Arc::new(stock)
            })
            .collect()
    })
}

fn find_stock(manufacturer: &str, name: &str) -> Arc<FilmStock> {
    if let Some(stock) = all_stocks()
        .iter()
        .find(|s| s.manufacturer == manufacturer && s.name == name)
    {
        return stock.clone();
    }
    aviutl2::tracing::warn!(
        "Film stock not found: {} {}; falling back to {}",
        manufacturer,
        name,
        all_stocks()[0].full_name()
    );
    all_stocks()[0].clone()
}

/// One blurred noise texture, cached per size and grain sigma.
/// filmr generates four such textures per frame (each with its own
/// Gaussian blur); reusing one texture makes grain nearly free after
/// the first frame of a given size. The per-frame offset (`seed`)
/// moves the sampling window so grain changes between renders.
fn grain_texture(width: u32, height: u32, sigma: f32) -> Arc<Vec<f32>> {
    const MAX_CACHE_ENTRIES: usize = 8;
    type GrainEntry = (u32, u32, u32, Arc<Vec<f32>>);
    static CACHE: Mutex<Vec<GrainEntry>> = Mutex::new(Vec::new());
    let key = sigma.to_bits();
    {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = cache
            .iter()
            .position(|(w, h, k, _)| *w == width && *h == height && *k == key)
        {
            let entry = cache.remove(pos);
            let tex = entry.3.clone();
            cache.push(entry);
            return tex;
        }
    }
    let n = (width * height) as usize;
    let mut tex = vec![0.0f32; n];
    let dist = Normal::new(0.0f32, 1.0f32).unwrap();
    tex.par_chunks_mut(width as usize).for_each(|row| {
        let mut rng = rand::thread_rng();
        for p in row {
            *p = dist.sample(&mut rng);
        }
    });
    if sigma >= 0.5 {
        let mut img: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
            image::ImageBuffer::new(width, height);
        img.chunks_mut(3).enumerate().for_each(|(i, px)| {
            px[0] = tex[i];
            px[1] = tex[i];
            px[2] = tex[i];
        });
        apply_gaussian_blur(&mut img, sigma);
        img.chunks(3).enumerate().for_each(|(i, px)| {
            tex[i] = px[0];
        });
    }
    let tex = Arc::new(tex);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if !cache
        .iter()
        .any(|(w, h, k, _)| *w == width && *h == height && *k == key)
    {
        if cache.len() >= MAX_CACHE_ENTRIES {
            cache.remove(0);
        }
        cache.push((width, height, key, tex.clone()));
    }
    tex
}

/// Radius of one box-blur pass in `filmr::utils::apply_gaussian_blur`:
/// `w = sqrt(4*sigma^2 + 1)`, `r = floor((w - 1) / 2)`, clamped to >= 1.
#[cfg(any(filmr_gpu_shaders, test))]
fn box_blur_radius(sigma: f32) -> u32 {
    let w = (4.0 * sigma * sigma + 1.0).sqrt();
    (((w - 1.0) / 2.0).floor() as u32).max(1)
}

/// Effective sigma of the CPU 3-iteration box blur (one box per axis,
/// 3 iterations): `sqrt(3 * ((2r+1)^2 - 1) / 12)` with `r` from
/// `box_blur_radius`. This is NOT ~6% below the nominal sigma: at
/// sigma 0.5 and 1.0 the radius clamps to 1, so the effective sigma is
/// 1.414 in both cases; sigma 2.5 -> 2.449, sigma 5 -> 4.472.
#[cfg(test)]
fn box_blur_effective_sigma(sigma: f32) -> f32 {
    let m = 2 * box_blur_radius(sigma) + 1;
    (3.0 * ((m * m - 1) as f32) / 12.0).sqrt()
}

/// Grain sigma for a frame width, exactly as `apply_grain` computes it
/// (`blur_radius * 0.05 * pixels_per_mm`, floored at 0.8).
#[cfg(any(filmr_gpu_shaders, test))]
fn grain_sigma_for(film: &FilmStock, width: u32) -> f32 {
    (film.grain_model.blur_radius * 0.05 * (width as f32 / 36.0)).max(0.8)
}

/// Standard deviation of the CPU grain texture after its blur.
/// `grain_texture` fills the texture with N(0,1) white noise and then
/// applies `apply_gaussian_blur` (3 iterations of a box blur, separable
/// H+V). For a separable kernel the 2-D variance is the square of the
/// 1-D kernel's sum of squares, so the 2-D std equals the 1-D sum of
/// squares of the 3-fold box kernel. Representative values (width 1920,
/// blur_radius 0.5 -> grain_sigma 1.33, radius 1, box width 3):
/// kernel (1,3,6,7,6,3,1)/27, sum of squares 141/729 = 0.1934, so the
/// blurred texture has std ~0.193, not 1.0. The GPU shader multiplies
/// its unit-variance `gauss2` output by this value (passed in
/// `grain_full_params.z`) so the grain amplitude matches the CPU path
/// for every stock and width. When sigma < 0.5 the CPU skips the blur
/// and the texture stays unit variance.
#[cfg(any(filmr_gpu_shaders, test))]
fn grain_texture_std(sigma: f32) -> f32 {
    if sigma < 0.5 {
        return 1.0;
    }
    let m = (2 * box_blur_radius(sigma) + 1) as usize;
    let mut kernel = vec![1.0f64 / m as f64; m];
    for _ in 0..2 {
        let mut next = vec![0.0f64; kernel.len() + m - 1];
        for (i, v) in kernel.iter().enumerate() {
            for j in 0..m {
                next[i + j] += v / m as f64;
            }
        }
        kernel = next;
    }
    kernel.iter().map(|v| v * v).sum::<f64>() as f32
}

/// Per-channel grain sample offsets in the 256x256 Random texture,
/// mirroring `apply_grain`'s flat-index offsets (`off`, `off+n/3`,
/// `off+2n/3`, `off+n/6`, all modulo `n`) taken modulo the Random
/// texture size (65536 samples) and split into (x, y) texel offsets.
/// The old shader reduced the flat offsets with `mod 256` in UV space,
/// which collapses to (0, 0) whenever `n/3`, `2n/3` and `n/6` are all
/// multiples of 256 (1920x1080, 1280x720, 3840x2160, 640x360), making
/// R/G/B sample the identical value and the grain monochrome.
/// Returns [shared, R, G, B], each [u, v] in units of the texture size
/// (texel offsets divided by 256). The shader computes the same values
/// from `grain_params` (off, n) with float `fmod`; this helper is the
/// integer-exact reference used by the tests.
#[cfg(test)]
fn grain_random_offsets(off: u64, n: u64) -> [[f32; 2]; 4] {
    let n = n.max(1);
    [0, n / 3, 2 * n / 3, n / 6].map(|d| {
        let m = (off + d) % n % 65_536;
        [(m % 256) as f32 / 256.0, (m / 256) as f32 / 256.0]
    })
}

#[inline]
fn log_exposure(rgb: [f32; 3]) -> [f32; 3] {
    const EPS: f32 = 1e-6;
    [
        rgb[0].max(EPS).log10(),
        rgb[1].max(EPS).log10(),
        rgb[2].max(EPS).log10(),
    ]
}

/// Binary-search exposure calibration so 18% linear gray maps to 0.18
/// after H-D curves and the filmic tone curve, matching `AccurateDevelopStage`.
fn calibrate_exposure(film: &FilmStock, e_gray: [f32; 3], bw_w: [f32; 3], is_bw: bool) -> f32 {
    let curve = match film.film_type {
        FilmType::ColorSlide => filmr::filmic_curve::FilmicCurve::slide(),
        _ => filmr::filmic_curve::FilmicCurve::negative(),
    };
    let rs = 0.85f32;
    let rr = (film.r_curve.d_max - film.r_curve.d_min).max(0.01) * rs;
    let rg = (film.g_curve.d_max - film.g_curve.d_min).max(0.01) * rs;
    let rb = (film.b_curve.d_max - film.b_curve.d_min).max(0.01) * rs;

    let simulate_gray = |scale: f32| -> f32 {
        let mut exposure = [e_gray[0] * scale, e_gray[1] * scale, e_gray[2] * scale];
        if is_bw {
            let v = bw_w[0] * exposure[0] + bw_w[1] * exposure[1] + bw_w[2] * exposure[2];
            exposure = [v, v, v];
        }
        let d = film.map_log_exposure(log_exposure(exposure));
        let net_r = (d[0] - film.r_curve.d_min).max(0.0);
        let net_g = (d[1] - film.g_curve.d_min).max(0.0);
        let net_b = (d[2] - film.b_curve.d_min).max(0.0);
        let r = curve.map(net_r / rr);
        let g = curve.map(net_g / rg);
        let b = curve.map(net_b / rb);
        0.2126 * r + 0.7152 * g + 0.0722 * b
    };

    let target = 0.18f32;
    let (mut lo, mut hi) = (1e-8f32, 1e4f32);
    for _ in 0..40 {
        let mid = (lo * hi).sqrt();
        if simulate_gray(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo * hi).sqrt()
}

/// Compute the exact linear 3x3 matrix equivalent to `AccurateDevelopStage`'s
/// 81-bin spectral propagation (`uplift * D65 -> propagate(stack) -> integrate`).
/// Because uplift, Beer-Lambert propagation, and trapezoidal integration are
/// strictly linear, propagating the 3 sRGB basis vectors once yields a 3x3 matrix
/// mathematically identical to full-spectrum propagation for color films.
fn compute_layer_spectral_matrix(stack: &FilmLayerStack) -> [[f32; 3]; 3] {
    let camera = CameraSensitivities::srgb();
    let d65 = Spectrum::new_d65();
    let basis = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut cols = [[0.0f32; 3]; 3];
    for (col_idx, [r, g, b]) in basis.into_iter().enumerate() {
        let spec = camera.uplift(r, g, b);
        let mut incident = [0.0f32; BINS];
        for (dst, (&s, &d)) in incident.iter_mut().zip(spec.power.iter().zip(d65.power.iter())) {
            *dst = s * d;
        }
        let exp = spectral_engine::propagate(stack, &incident);
        cols[col_idx] = spectral_engine::integrate_exposure(&exp);
    }
    [
        [cols[0][0], cols[1][0], cols[2][0]],
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
    ]
}

/// Cached spectral matrix + exposure normalization per film stock.
/// `compute_layer_spectral_matrix()` / `compute_spectral_matrix()` and
/// `calibrate_exposure()` depend only on the film stock's curves (not on
/// halation or per-frame parameters), so caching them avoids repeating the
/// 81-bin propagation and 40-step binary search on every frame.
fn calibrated_matrix(film: &FilmStock) -> ([[f32; 3]; 3], [f32; 3], [f32; 3], bool) {
    type CalibEntry = (String, String, [[f32; 3]; 3], [f32; 3], [f32; 3], bool);
    static CACHE: Mutex<Vec<CalibEntry>> = Mutex::new(Vec::new());
    {
        let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, m, norm, bw_w, is_bw)) = cache
            .iter()
            .find(|(mfr, name, ..)| mfr == &film.manufacturer && name == &film.name)
        {
            return (*m, *norm, *bw_w, *is_bw);
        }
    }

    let is_bw = film.grain_model.monochrome;
    // For color films with a layer stack, propagate the 3 RGB basis spectra so
    // the 3x3 matrix matches `AccurateDevelopStage` (including yellow filter).
    // For B&W films (which only have a green emulsion layer in `layer_stack`),
    // keep `compute_spectral_matrix()` to preserve ortho/IR sensitivity and
    // avoid AccurateDevelopStage's 1/3 single-channel exposure bug.
    let m = if !is_bw {
        match &film.layer_stack {
            Some(stack) => compute_layer_spectral_matrix(stack),
            None => film.compute_spectral_matrix(),
        }
    } else {
        film.compute_spectral_matrix()
    };
    let bw_w = if is_bw { film.bw_weights() } else { [0.0; 3] };
    let gray_lin = 0.18f32;
    let e_gray = [
        m[0][0] * gray_lin + m[0][1] * gray_lin + m[0][2] * gray_lin,
        m[1][0] * gray_lin + m[1][1] * gray_lin + m[1][2] * gray_lin,
        m[2][0] * gray_lin + m[2][1] * gray_lin + m[2][2] * gray_lin,
    ];
    let e_avg = (e_gray[0] + e_gray[1] + e_gray[2]) / 3.0;
    let optimal = calibrate_exposure(film, e_gray, bw_w, is_bw);
    let norm = [
        if e_gray[0] > 1e-10 {
            optimal * e_avg / e_gray[0]
        } else {
            1.0
        },
        if e_gray[1] > 1e-10 {
            optimal * e_avg / e_gray[1]
        } else {
            1.0
        },
        if e_gray[2] > 1e-10 {
            optimal * e_avg / e_gray[2]
        } else {
            1.0
        },
    ];

    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if !cache
        .iter()
        .any(|(mfr, name, ..)| mfr == &film.manufacturer && name == &film.name)
    {
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push((
            film.manufacturer.clone(),
            film.name.clone(),
            m,
            norm,
            bw_w,
            is_bw,
        ));
    }
    (m, norm, bw_w, is_bw)
}

/// Effective 3x3 spectral matrix (`norm * exposure_time` folded in,
/// exactly as `matrix_develop` does), plus BW weights, the BW flag and the
/// layer stack (for inhibition / scatter). Shared by the CPU
/// `matrix_develop` and the Phase 1 GPU path so both use the same numbers.
fn effective_spectral_matrix(
    film: &FilmStock,
    exposure_time: f32,
) -> ([[f32; 3]; 3], [f32; 3], bool, Cow<'_, FilmLayerStack>) {
    let stack: Cow<'_, FilmLayerStack> = match &film.layer_stack {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(match film.film_type {
            FilmType::BwNegative => FilmLayerStack::default_bw_negative(),
            _ => FilmLayerStack::default_color_negative(),
        }),
    };
    let (m, norm, bw_w, is_bw) = calibrated_matrix(film);
    // Pre-multiply norm * t_eff into the 3x3 matrix to reduce per-pixel ops.
    let s0 = norm[0] * exposure_time;
    let s1 = norm[1] * exposure_time;
    let s2 = norm[2] * exposure_time;
    let m_eff = [
        [m[0][0] * s0, m[0][1] * s0, m[0][2] * s0],
        [m[1][0] * s1, m[1][1] * s1, m[1][2] * s1],
        [m[2][0] * s2, m[2][1] * s2, m[2][2] * s2],
    ];
    (m_eff, bw_w, is_bw, stack)
}

/// Apply the effective spectral matrix (with the B&W merge) to a linear
/// RGB image in place. This is the first half of `matrix_develop`.
fn apply_spectral_matrix(
    image: &mut image::ImageBuffer<Rgb<f32>, Vec<f32>>,
    m_eff: &[[f32; 3]; 3],
    bw_w: &[f32; 3],
    is_bw: bool,
) {
    if is_bw {
        let [wr, wg, wb] = *bw_w;
        image.par_chunks_mut(3).for_each(|pixel| {
            let (r, g, b) = (pixel[0], pixel[1], pixel[2]);
            let e0 = r * m_eff[0][0] + g * m_eff[0][1] + b * m_eff[0][2];
            let e1 = r * m_eff[1][0] + g * m_eff[1][1] + b * m_eff[1][2];
            let e2 = r * m_eff[2][0] + g * m_eff[2][1] + b * m_eff[2][2];
            let v = wr * e0 + wg * e1 + wb * e2;
            pixel[0] = v;
            pixel[1] = v;
            pixel[2] = v;
        });
    } else {
        image.par_chunks_mut(3).for_each(|pixel| {
            let (r, g, b) = (pixel[0], pixel[1], pixel[2]);
            pixel[0] = r * m_eff[0][0] + g * m_eff[0][1] + b * m_eff[0][2];
            pixel[1] = r * m_eff[1][0] + g * m_eff[1][1] + b * m_eff[1][2];
            pixel[2] = r * m_eff[2][0] + g * m_eff[2][1] + b * m_eff[2][2];
        });
    }
}

/// Scatter blur sigma in processing-resolution texels, from the film
/// layer stack. Mirrors the CPU `matrix_develop` condition exactly:
/// `Some(sigma)` only when the stack scatters (`scatter_um > 0`) and
/// `sigma_px > 0.3`. Shared by the CPU path and the GPU Pass 5 path
/// (Phase 3), so both paths enable scatter for the same stocks.
fn scatter_sigma_px(stack: &FilmLayerStack, proc_width: u32) -> Option<f32> {
    let scatter_um: f32 = stack
        .layers
        .iter()
        .map(|l| l.thickness_um * l.scattering)
        .sum();
    if scatter_um > 0.0 {
        let sigma_px = scatter_um * (proc_width as f32 / 36_000.0);
        if sigma_px > 0.3 {
            return Some(sigma_px);
        }
    }
    None
}

/// Matrix develop: filmr's `AccurateDevelopStage` with the 81-bin
/// spectral propagation replaced by `film.compute_spectral_matrix()`
/// (3x3, Linear RGB -> layer exposure). Exposure calibration, BW merge,
/// scatter blur, white balance and inhibition follow the accurate
/// stage's structure, so densities land on the same scale.
fn matrix_develop(
    image: &mut image::ImageBuffer<Rgb<f32>, Vec<f32>>,
    film: &FilmStock,
    config: &SimulationConfig,
) {
    let (m_eff, bw_w, is_bw, stack) = effective_spectral_matrix(film, config.exposure_time);
    let width = image.width();
    apply_spectral_matrix(image, &m_eff, &bw_w, is_bw);

    if let Some(sigma_px) = scatter_sigma_px(&stack, width) {
        apply_gaussian_blur(image, sigma_px);
    }
    let wb_gains = compute_wb_gains(image, config);
    let inhibition = stack.inhibition;
    image.par_chunks_mut(3).for_each(|pixel| {
        let e = [
            pixel[0] * wb_gains[0],
            pixel[1] * wb_gains[1],
            pixel[2] * wb_gains[2],
        ];
        let d = film.map_log_exposure(log_exposure(e));
        let d_mean = (d[0] + d[1] + d[2]) / 3.0;
        let dd = [d[0] - d_mean, d[1] - d_mean, d[2] - d_mean];
        pixel[0] = (d[0]
            + inhibition[0][0] * dd[0]
            + inhibition[0][1] * dd[1]
            + inhibition[0][2] * dd[2])
            .max(0.0);
        pixel[1] = (d[1]
            + inhibition[1][0] * dd[0]
            + inhibition[1][1] * dd[1]
            + inhibition[1][2] * dd[2])
            .max(0.0);
        pixel[2] = (d[2]
            + inhibition[2][0] * dd[0]
            + inhibition[2][1] * dd[1]
            + inhibition[2][2] * dd[2])
            .max(0.0);
    });
}

/// White-balance aggregation over a flat RGB f32 slice (3 floats per
/// pixel). Shared by the CPU path (`compute_wb_gains`, full-resolution
/// image data) and the GPU Pass 4 path (64x36 stat readback, Phase 3),
/// so both paths apply exactly the same mode logic and the same +/-2
/// stops clamp (0.25..=4.0). `warmth` is folded into the result here,
/// as before; no extra warmth factor is passed anywhere else.
fn wb_gains_from_rgb(
    raw: &[f32],
    mode: WhiteBalanceMode,
    strength: f32,
    warmth: f32,
) -> [f32; 3] {
    let w = warmth.clamp(-1.0, 1.0);
    let warmth_gains = [1.0 + w * 0.1, 1.0, 1.0 - w * 0.1];
    let s = strength.clamp(0.0, 1.0);

    let balance_from_rgb = |ar: f32, ag: f32, ab: f32| -> [f32; 3] {
        let lum = (ar + ag + ab) / 3.0;
        let eps = 1e-9;
        // Clamp per-channel WB ratio to +/-2 stops (0.25..=4.0) so near-zero
        // channels on monochromatic images do not produce extreme gains.
        let gr = (lum / ar.max(eps)).clamp(0.25, 4.0);
        let gg = (lum / ag.max(eps)).clamp(0.25, 4.0);
        let gb = (lum / ab.max(eps)).clamp(0.25, 4.0);
        [
            (1.0 + (gr - 1.0) * s) * warmth_gains[0],
            (1.0 + (gg - 1.0) * s) * warmth_gains[1],
            (1.0 + (gb - 1.0) * s) * warmth_gains[2],
        ]
    };

    let n_px = raw.len() / 3;
    if n_px == 0 || s <= 0.0 {
        return warmth_gains;
    }

    match mode {
        WhiteBalanceMode::Auto => {
            let step = (n_px / 1000).max(1);
            let (mut sr, mut sg, mut sb, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (i, px) in raw.chunks_exact(3).enumerate() {
                if i % step == 0 {
                    sr += px[0];
                    sg += px[1];
                    sb += px[2];
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                balance_from_rgb(sr / cnt, sg / cnt, sb / cnt)
            } else {
                warmth_gains
            }
        }
        WhiteBalanceMode::Gray => {
            // Trimmed-mean Gray-World: excludes darkest/brightest 10% by luminance
            // so shadows or clipped highlights do not skew neutral gray balance.
            let step = (n_px / 1500).max(1);
            let mut samples: Vec<(f32, [f32; 3])> = Vec::with_capacity(n_px / step + 1);
            for (i, px) in raw.chunks_exact(3).enumerate() {
                if i % step == 0 {
                    let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
                    samples.push((lum, [px[0], px[1], px[2]]));
                }
            }
            if samples.is_empty() {
                return warmth_gains;
            }
            samples.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let lo = (samples.len() / 10).min(samples.len().saturating_sub(1));
            let hi = (samples.len() * 9 / 10).max(lo + 1).min(samples.len());
            let slice = &samples[lo..hi];
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for (_, rgb) in slice {
                sr += rgb[0];
                sg += rgb[1];
                sb += rgb[2];
            }
            let cnt = slice.len() as f32;
            balance_from_rgb(sr / cnt, sg / cnt, sb / cnt)
        }
        WhiteBalanceMode::White => {
            // White-Patch: averages top 5% brightest pixels by luminance.
            let step = (n_px / 1500).max(1);
            let mut samples: Vec<(f32, [f32; 3])> = Vec::with_capacity(n_px / step + 1);
            for (i, px) in raw.chunks_exact(3).enumerate() {
                if i % step == 0 {
                    let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
                    samples.push((lum, [px[0], px[1], px[2]]));
                }
            }
            if samples.is_empty() {
                return warmth_gains;
            }
            samples.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let start = (samples.len() * 95 / 100).min(samples.len().saturating_sub(1));
            let slice = &samples[start..];
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for (_, rgb) in slice {
                sr += rgb[0];
                sg += rgb[1];
                sb += rgb[2];
            }
            let cnt = slice.len() as f32;
            balance_from_rgb(sr / cnt, sg / cnt, sb / cnt)
        }
        WhiteBalanceMode::Off => warmth_gains,
    }
}

/// CPU white balance: the same aggregation as the GPU Pass 4 path,
/// over the full-resolution image data.
fn compute_wb_gains(
    image: &image::ImageBuffer<Rgb<f32>, Vec<f32>>,
    config: &SimulationConfig,
) -> [f32; 3] {
    wb_gains_from_rgb(
        image.as_raw(),
        config.white_balance_mode,
        config.white_balance_strength,
        config.warmth,
    )
}

fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| physics::srgb_to_linear(i as f32 / 255.0)))
}

fn linear_to_srgb_lut() -> &'static [u8] {
    const N: usize = 16384;
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..N)
            .map(|i| {
                (physics::linear_to_srgb(i as f32 / (N - 1) as f32) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8
            })
            .collect()
    })
}

/// Grain in linear space, using the cached texture. Same strength
/// formula as filmr's output grain (Selwyn weighting, alpha * 1500),
/// applied after filmr's output conversion instead of inside it.
fn apply_grain(out: &mut RgbImage, film: &FilmStock, grain_seed: u64) {
    let (width, height) = (out.width(), out.height());
    let gm = &film.grain_model;
    let pixels_per_mm = width as f32 / 36.0;
    let grain_sigma = (gm.blur_radius * 0.05 * pixels_per_mm).max(0.8);
    let tex = grain_texture(width, height, grain_sigma);
    let n = tex.len();
    let off = (grain_seed % n as u64) as usize;
    let corr = gm.color_correlation;
    let one_minus_corr = 1.0 - corr;
    let base_strength = gm.alpha * 1500.0;
    let s2l = srgb_to_linear_lut();
    let l2s = linear_to_srgb_lut();
    let l2s_scale = (l2s.len() - 1) as f32;
    let off_r = (off + n / 3) % n;
    let off_g = (off + 2 * n / 3) % n;
    let off_b = (off + n / 6) % n;
    out.as_mut()
        .par_chunks_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            let lin0 = s2l[px[0] as usize];
            let lin1 = s2l[px[1] as usize];
            let lin2 = s2l[px[2] as usize];
            let shared = tex[(i + off) % n];
            let (nr, ng, nb) = if gm.monochrome {
                (shared, shared, shared)
            } else {
                (
                    corr * shared + one_minus_corr * tex[(i + off_r) % n],
                    corr * shared + one_minus_corr * tex[(i + off_g) % n],
                    corr * shared + one_minus_corr * tex[(i + off_b) % n],
                )
            };
            let lum = (0.2126 * lin0 + 0.7152 * lin1 + 0.0722 * lin2).clamp(0.01, 1.0);
            let selwyn = (1.0 - lum).sqrt();
            let strength = base_strength * selwyn * lum.max(0.05);
            let out0 = (lin0 + strength * nr).clamp(0.0, 1.0);
            let out1 = (lin1 + strength * ng).clamp(0.0, 1.0);
            let out2 = (lin2 + strength * nb).clamp(0.0, 1.0);
            px[0] = l2s[(out0 * l2s_scale).round() as usize];
            px[1] = l2s[(out1 * l2s_scale).round() as usize];
            px[2] = l2s[(out2 * l2s_scale).round() as usize];
        });
}

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn value_noise(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy);
    let b = hash2(ix + 1, iy);
    let c = hash2(ix, iy + 1);
    let d = hash2(ix + 1, iy + 1);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

#[inline]
fn fbm2(x: f32, y: f32) -> f32 {
    0.55 * value_noise(x, y)
        + 0.30 * value_noise(x * 2.03 + 17.1, y * 2.03 + 31.7)
        + 0.15 * value_noise(x * 4.07 + 43.7, y * 4.07 + 11.3)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 3-stop color ramp for a light leak, derived from the base linear RGB
/// color. Shared by the CPU `apply_filmic_light_leak` and the GPU
/// constant builder so both paths use the same ramp: saturated outer
/// edge -> rich midtone -> hot overexposed core. Returns
/// (outer, mid, core).
fn leak_color_ramp(base: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let outer = [
        (base[0] * 1.15).clamp(0.0, 1.2),
        base[1] * base[1] * 0.65,
        base[2] * base[2] * 0.45,
    ];
    let mid = base;
    let core = [
        (base[0] * 0.6 + 0.55).min(1.15),
        (base[1] * 0.65 + 0.45).min(1.10),
        (base[2] * 0.65 + 0.35).min(1.05),
    ];
    (outer, mid, core)
}

/// Filmic light leak in linear RGB. Replaces filmr's built-in `LightLeakStage`
/// in the fast pipeline with smooth multi-octave FBM noise, soft Gaussian-like
/// falloff (no hard circular cutoff), and a 3-stop color temperature ramp
/// (saturated outer edge -> rich midtone -> hot overexposed core).
fn apply_filmic_light_leak(
    buf: &mut image::ImageBuffer<Rgb<f32>, Vec<f32>>,
    config: &LightLeakConfig,
) {
    if !config.enabled || config.leaks.is_empty() {
        return;
    }
    let width = buf.width() as usize;
    let height = buf.height() as usize;
    if width == 0 || height == 0 {
        return;
    }
    let min_dim = (width.min(height) as f32).max(1.0);
    let wf = width as f32;
    let hf = height as f32;

    for leak in &config.leaks {
        if leak.intensity <= 0.0 || leak.radius <= 0.0 {
            continue;
        }
        let cx = leak.position.0 * wf;
        let cy = leak.position.1 * hf;
        let r_px = (leak.radius * min_dim).max(1.0);
        let (sin_r, cos_r) = leak.rotation.sin_cos();
        let rough = leak.roughness.clamp(0.0, 1.0);

        // Derive outer/mid/core color ramp from the base linear RGB color
        // (shared with the GPU constant builder).
        let (outer, mid, core) = leak_color_ramp(leak.color);

        buf.as_mut()
            .par_chunks_mut(width * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let dy = y as f32 - cy;
                for (x, px) in row.chunks_exact_mut(3).enumerate() {
                    let dx = x as f32 - cx;
                    let rx = dx * cos_r + dy * sin_r;
                    let ry = -dx * sin_r + dy * cos_r;

                    let u = rx / r_px;
                    let v = ry / r_px;

                    let falloff = match leak.shape {
                        LightLeakShape::Organic => {
                            let n = fbm2(u * 2.2 + 3.1, v * 2.2 + 7.4) - 0.5;
                            let n2 = fbm2(u * 4.5 - 5.2, v * 4.5 + 1.9) - 0.5;
                            let du = u / 1.35 + n * rough * 0.55;
                            let dv = v / 0.85 + n2 * rough * 0.55;
                            let d2 = du * du + dv * dv;
                            if d2 > 4.8 {
                                0.0
                            } else {
                                let env = (-1.65 * d2).exp() * (1.0 - smoothstep(1.6, 2.2, d2.sqrt()));
                                let streak = 1.0 + (n + n2 * 0.5) * rough * 0.65;
                                (env * streak).max(0.0)
                            }
                        }
                        LightLeakShape::Linear => {
                            let n = fbm2(u * 1.8 + 2.0, v * 3.0 + 5.0) - 0.5;
                            let du = u / 3.2;
                            let dv = (v + n * rough * 0.35) / 0.45;
                            let d2 = du * du * 0.35 + dv * dv;
                            if d2 > 5.0 {
                                0.0
                            } else {
                                let env = (-1.5 * d2).exp() * (1.0 - smoothstep(1.7, 2.24, d2.sqrt()));
                                (env * (1.0 + n * rough * 0.5)).max(0.0)
                            }
                        }
                        LightLeakShape::Circle => {
                            let n = fbm2(u * 2.0, v * 2.0) - 0.5;
                            let d2 = u * u + v * v;
                            if d2 > 4.8 {
                                0.0
                            } else {
                                let env = (-1.8 * d2).exp() * (1.0 - smoothstep(1.6, 2.2, d2.sqrt()));
                                (env * (1.0 + n * rough * 0.25)).max(0.0)
                            }
                        }
                        LightLeakShape::Plasma => {
                            let warp = fbm2(u * 1.6 + 1.3, v * 1.6 + 4.7);
                            let wave = fbm2(u * 3.0 + warp * 2.2, v * 3.0 - warp * 1.8);
                            let d2 = (u * u + v * v) * 0.75;
                            if d2 > 4.8 {
                                0.0
                            } else {
                                let env = (-1.35 * d2).exp() * (1.0 - smoothstep(1.6, 2.2, d2.sqrt()));
                                let mod_w = (1.0 - rough * 0.7) + wave * rough * 1.1;
                                (env * mod_w).max(0.0)
                            }
                        }
                    };

                    if falloff > 1e-4 {
                        let f = falloff * leak.intensity;
                        // 3-stop color ramp: outer -> mid -> hot core
                        let t_mid = smoothstep(0.05, 0.45, falloff);
                        let t_core = smoothstep(0.45, 0.95, falloff);
                        for c in 0..3 {
                            let om = outer[c] + (mid[c] - outer[c]) * t_mid;
                            let col = om + (core[c] - om) * t_core;
                            px[c] += col * f;
                        }
                    }
                }
            });
    }
}

/// Fast pipeline: linearize -> halation -> MTF -> chromatic aberration
/// -> calibrated matrix develop -> filmr spectral output (grain off)
/// -> cached-texture grain. Same stages as `process_image` except the
/// motion/DOF/rotation stages (no-ops at amount 0) and the accurate
/// develop stage, which is replaced by `matrix_develop`.
fn process_fast(
    input: &RgbImage,
    film: &FilmStock,
    config: &SimulationConfig,
    grain_seed: u64,
) -> RgbImage {
    let context = PipelineContext {
        film,
        config,
        depth_map: None,
    };
    let mut buf = create_linear_image(input);
    // Same stage order as filmr's process_image: light leak and
    // halation first, then micro motion and rotational blur, then MTF
    // and chromatic aberration, then develop. Object motion and depth
    // of field are not called: both need a depth map, which AviUtl2
    // cannot provide, so they would return immediately.
    apply_filmic_light_leak(&mut buf, &config.light_leak);
    // Halation off is handled by the caller cloning the stock with
    // halation_strength 0; the stage early-returns at 0.
    HalationStage.process(&mut buf, &context);
    MicroMotionStage.process(&mut buf, &context);
    RotationalBlurStage.process(&mut buf, &context);
    MtfStage.process(&mut buf, &context);
    ChromaticAberrationStage.process(&mut buf, &context);
    matrix_develop(&mut buf, film, config);
    let mut out_config = config.clone();
    out_config.enable_grain = false;
    let out_context = PipelineContext {
        film,
        config: &out_config,
        depth_map: None,
    };
    let mut out = create_output_image(&buf, &out_context);
    if config.enable_grain {
        apply_grain(&mut out, film, grain_seed);
    }
    out
}

// ===========================================================================
// Phase 1 + Phase 2 + Phase 3 GPU Fast path (spec v2.1 sections 4, 5.2,
// 5.3, 7.2).
//
// Passes: ps_prepare_linear (Pass 0, + light leak) -> ps_halation_extract
// (Pass 1a, halation only) -> ps_blur_h (Pass 1b, halation only) ->
// ps_blur_v (Pass 1c, halation only) -> ps_motion_rot_blur (Pass 2,
// motion and/or rotational blur; two invocations when both are on) ->
// ps_optics_matrix (Pass 3, + halation addition) -> ps_downsample_stat
// (Pass 4, WB statistics, WB not Off only) -> ps_scatter_h /
// ps_scatter_v (Pass 5a/5b, scatter sigma > 0.3 only) ->
// ps_develop_output (Pass 6) -> ps_downsample_stat (Pass 7, auto-level
// statistics, auto levels only) -> ps_apply_levels (Pass 8, Object
// output). Strict ping-pong: no pass reads and writes the same
// resource. The current buffer is tracked with cur/next from Pass 2
// on (Pass 0 wrote "a"); each pass writes to `next` and swaps. The
// original frame is copied to Resource("orig") before Pass 0; Object
// is never used as both input and output of one pass.
//
// The GPU path is compiled only when build.rs produced valid ps_5_0 DXBC
// for all eleven shaders (`filmr_gpu_shaders` cfg). Otherwise proc_video
// uses the CPU path below unchanged.
//
// Phase 2 items (NOT GPU-accelerated here; see the report):
// - MTF and vignette are skipped in the GPU path. Vignette has no
//   pass in spec section 4 and is not applied either. There is no MTF
//   pass in the spec at all.
// - Halation order differs from the current CPU path: the CPU runs
//   halation addition (L796) BEFORE motion blur, rotational blur, MTF
//   and chromatic aberration, so the halation component passes through
//   those stages. Here it is added in Pass 3, after motion/rotational
//   blur (Phase 4, now implemented) and without passing through MTF or
//   chromatic aberration (the halation map is sampled once at uv). The
//   magnitude of the difference cannot be confirmed from code alone;
//   re-check on Windows.
// - The halation blur is a 9-tap true Gaussian (step = sigma/2, covering
//   +/-2 sigma), while the CPU blur is 3 iterations of a box blur. Both
//   are approximations of the nominal sigma and are in the same
//   ballpark, but they are not bit-identical; re-check the glow width
//   on Windows.
//
// Phase 3 items (WB reduction statistics + scatter blur):
// - WB gains come from the Pass 4 GPU reduction (64x36 stat texture,
//   area-averaged) aggregated with the same wb_gains_from_rgb core as
//   the CPU path; auto-level lo/hi come from the Pass 7 GPU reduction
//   of the Pass 6 output, with the same auto_levels_from_linear
//   percentile code. Both are approximations: the stat values are
//   8-bit quantized Linear values (see below), the 64x36 area average
//   narrows the distribution (Gray trimmed mean and White top-5% mean
//   move toward the global mean; small bright highlights are damped
//   for White), and the WB stats are taken before Pass 5 while the CPU
//   computes WB after the scatter blur (a blur preserves means, so
//   that difference is small). The gains stay clamped to 0.25..=4.0.
//   Re-check the White balance and auto levels on Windows.
// - The scatter blur is the same 9-tap true Gaussian as the halation
//   blur, reusing its helper; the CPU blur is 3 iterations of a box
//   blur. The two do NOT both sit ~6-7% from the nominal sigma: the
//   GPU 9-tap kernel has effective sigma ~0.93 * sigma, while the CPU
//   3x box blur has effective sigma sqrt(3*((2r+1)^2-1)/12) with
//   r = max(1, floor((sqrt(4*sigma^2+1)-1)/2)) (sigma 0.5 -> 1.414,
//   sigma 1 -> 1.414, sigma 2.5 -> 2.449, sigma 5 -> 4.472; see
//   box_blur_effective_sigma). They agree within ~7% only for
//   sigma >= ~2; at small sigma the CPU blur is much wider. Not
//   bit-identical; re-check the softness on Windows if a stock ever
//   enables scatter (no current stock does at 1920 wide).
// - Intermediate resources are 8-bit: create_image_resource takes
//   width*height*4 bytes, so linear values are quantized to 8 bit and
//   layer exposures above 1.0 clip in Pass 3. The LUT itself is HF64,
//   but whether set_image_resource_data(Hf64) preserves float precision
//   in the underlying resource is SDK behaviour that still needs a
//   Windows check.
// - The Object image format is unconfirmed (spec section 8). Pass 0
//   un-premultiplies and Pass 8 re-premultiplies, assuming Premultiplied
//   Alpha; if the format is straight alpha both steps are wrong.
//
// Phase 4 items (motion / rotational blur, Pass 2):
// - The 64-point shake trajectory is generated on the Rust side with
//   the same ShakeTrajectory::generate call the CPU MicroMotionStage
//   uses (same seed 42, same amplitude), so the GPU samples exactly
//   the CPU's points. Both stages sample with nearest neighbour
//   (round to the texel) and fall back to the destination pixel's own
//   value out of bounds, as the CPU does.
// - Motion and rotation run as separate invocations of the same
//   shader (motion-only, then rotation-only on the motion-blurred
//   result), matching the CPU's sequential stages. A single invocation
//   with both flags would rotate the unblurred input.
// - The two components share the Pass 2 slot with cur/next tracking:
//   when both are on, the two invocations return cur to "a" and the
//   downstream passes behave exactly as when Pass 2 is skipped.
// - MTF and vignette remain skipped in the GPU path (no pass in the
//   spec for either).
// ===========================================================================

#[cfg(any(filmr_gpu_shaders, test))]
/// Output LUT resolution (spec section 5.3: size 33 strip LUT).
const LUT_SIZE: usize = 33;
#[cfg(any(filmr_gpu_shaders, test))]
/// Strip LUT width: 33 (R) * 33 (G); height is 33 (B).
const LUT_WIDTH: u32 = (LUT_SIZE * LUT_SIZE) as u32;
#[cfg(any(filmr_gpu_shaders, test))]
const LUT_HEIGHT: u32 = LUT_SIZE as u32;
#[cfg(any(filmr_gpu_shaders, test))]
/// WB / auto-level reduction statistics texture (spec section 4:
/// Pass 4 and Pass 7 read `resource:stat` back as HF64).
const STAT_WIDTH: u32 = 64;
#[cfg(any(filmr_gpu_shaders, test))]
const STAT_HEIGHT: u32 = 36;

/// Density -> Linear RGB conversion, mirroring the conversion core of
/// filmr's `create_output_image` (pipeline.rs) WITHOUT saturation,
/// vignette, auto levels or grain. Spec section 5.3: the LUT holds the
/// density -> Linear RGB conversion only; WB gain, vignette, auto levels
/// and grain must not be baked in.
#[cfg(any(filmr_gpu_shaders, test))]
fn density_to_linear_rgb(film: &FilmStock, densities: [f32; 3]) -> [f32; 3] {
    let net = [
        (densities[0] - film.r_curve.d_min).max(0.0),
        (densities[1] - film.g_curve.d_min).max(0.0),
        (densities[2] - film.b_curve.d_min).max(0.0),
    ];
    // Same dye-spectra extraction as create_output_image.
    let dye_spectra = film.layer_stack.as_ref().and_then(|stack| {
        let mut yellow = None;
        let mut magenta = None;
        let mut cyan = None;
        for layer in &stack.layers {
            if let LayerKind::Emulsion { channel } = layer.kind {
                if let Some(ref dye) = layer.dye_spectrum {
                    match channel {
                        EmulsionChannel::Blue => yellow = Some(*dye),
                        EmulsionChannel::Green => magenta = Some(*dye),
                        EmulsionChannel::Red => cyan = Some(*dye),
                    }
                }
            }
        }
        match (yellow, magenta, cyan) {
            (Some(y), Some(m), Some(c)) => Some((y, m, c)),
            _ => None,
        }
    });

    if let Some((y_dye, m_dye, c_dye)) = dye_spectra {
        use filmr::cie_data::{CIE_X, CIE_Y, CIE_Z, D65_SPD, XYZ_TO_SRGB};
        let mut d65_x = [0.0f32; BINS];
        let mut d65_y = [0.0f32; BINS];
        let mut d65_z = [0.0f32; BINS];
        for i in 0..BINS {
            d65_x[i] = D65_SPD[i] * CIE_X[i] * LAMBDA_STEP as f32;
            d65_y[i] = D65_SPD[i] * CIE_Y[i] * LAMBDA_STEP as f32;
            d65_z[i] = D65_SPD[i] * CIE_Z[i] * LAMBDA_STEP as f32;
        }
        let y_sum: f32 = d65_y.iter().sum();
        let y_norm = if y_sum > 0.0 { 1.0 / y_sum } else { 1.0 };
        let mut xyz = [0.0f32; 3];
        for i in 0..BINS {
            let od = net[0] * c_dye[i] + net[1] * m_dye[i] + net[2] * y_dye[i];
            let t = 10.0f32.powf(-od);
            xyz[0] += t * d65_x[i];
            xyz[1] += t * d65_y[i];
            xyz[2] += t * d65_z[i];
        }
        xyz[0] *= y_norm;
        xyz[1] *= y_norm;
        xyz[2] *= y_norm;
        let mut r = XYZ_TO_SRGB[0][0] * xyz[0]
            + XYZ_TO_SRGB[0][1] * xyz[1]
            + XYZ_TO_SRGB[0][2] * xyz[2];
        let mut g = XYZ_TO_SRGB[1][0] * xyz[0]
            + XYZ_TO_SRGB[1][1] * xyz[1]
            + XYZ_TO_SRGB[1][2] * xyz[2];
        let mut b = XYZ_TO_SRGB[2][0] * xyz[0]
            + XYZ_TO_SRGB[2][1] * xyz[1]
            + XYZ_TO_SRGB[2][2] * xyz[2];
        if film.film_type == FilmType::ColorNegative || film.film_type == FilmType::BwNegative {
            r = 1.0 - r;
            g = 1.0 - g;
            b = 1.0 - b;
        }
        [r, g, b]
    } else {
        // Non-spectral path (map_densities, OutputMode::Positive, which is
        // the mode this filter always uses). The 0.85 range scale is the
        // same one calibrate_exposure uses (rs = 0.85).
        let range_scale = 0.85;
        let range_r = (film.r_curve.d_max - film.r_curve.d_min).max(0.01) * range_scale;
        let range_g = (film.g_curve.d_max - film.g_curve.d_min).max(0.01) * range_scale;
        let range_b = (film.b_curve.d_max - film.b_curve.d_min).max(0.01) * range_scale;
        let curve = match film.film_type {
            FilmType::ColorSlide => FilmicCurve::slide(),
            _ => FilmicCurve::negative(),
        };
        [
            curve.map(net[0] / range_r),
            curve.map(net[1] / range_g),
            curve.map(net[2] / range_b),
        ]
    }
}

/// Build the HF64 output LUT for one film stock (cached per stock).
/// LUT axes are the per-channel density ranges [d_min, d_max] (the 0.85
/// range scale lives inside the filmic-curve mapping baked into the LUT
/// values, as in create_output_image's non-spectral path).
/// Byte layout: row-major, y = B index, x = R index + 33 * G index,
/// 4x f16 (RGBA) per texel, 1089 * 33 * 8 = 287,496 bytes.
/// This matches the HLSL `Load()` indexing in ps_develop_output.
#[cfg(any(filmr_gpu_shaders, test))]
fn build_output_lut(film: &FilmStock) -> Arc<Vec<u8>> {
    type LutEntry = (String, String, Arc<Vec<u8>>);
    static CACHE: Mutex<Vec<LutEntry>> = Mutex::new(Vec::new());
    {
        let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, lut)) = cache
            .iter()
            .find(|(mfr, name, _)| mfr == &film.manufacturer && name == &film.name)
        {
            return lut.clone();
        }
    }
    let d_min = [film.r_curve.d_min, film.g_curve.d_min, film.b_curve.d_min];
    let d_max = [film.r_curve.d_max, film.g_curve.d_max, film.b_curve.d_max];
    let mut bytes = vec![0u8; (LUT_WIDTH * LUT_HEIGHT * 8) as usize];
    for b in 0..LUT_SIZE {
        for g in 0..LUT_SIZE {
            for r in 0..LUT_SIZE {
                let d = [
                    d_min[0] + (r as f32 / 32.0) * (d_max[0] - d_min[0]),
                    d_min[1] + (g as f32 / 32.0) * (d_max[1] - d_min[1]),
                    d_min[2] + (b as f32 / 32.0) * (d_max[2] - d_min[2]),
                ];
                let rgb = density_to_linear_rgb(film, d);
                let offset = ((b * LUT_WIDTH as usize + g * LUT_SIZE + r) * 8) as usize;
                for (i, v) in [rgb[0], rgb[1], rgb[2], 1.0f32].iter().enumerate() {
                    let bits = half::f16::from_f32(*v).to_bits().to_le_bytes();
                    bytes[offset + i * 2] = bits[0];
                    bytes[offset + i * 2 + 1] = bits[1];
                }
            }
        }
    }
    let lut = Arc::new(bytes);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if !cache
        .iter()
        .any(|(mfr, name, _)| mfr == &film.manufacturer && name == &film.name)
    {
        if cache.len() >= 8 {
            cache.remove(0);
        }
        cache.push((film.manufacturer.clone(), film.name.clone(), lut.clone()));
    }
    lut
}

/// Constant buffer shared by all Phase 1 + Phase 2 + Phase 3 + Phase 4 shaders.
/// Layout MUST match `shaders/common.hlsl` field-for-field (#[repr(C)],
/// 93 x float4 = 1488 bytes).
/// The first 12 fields are spec v2.1 section 5.2 exactly. Fields 13-18
/// are Phase 1 additions (H-D curve + color matrix + dims/grain); fields
/// 19-26 are Phase 2 additions (light leak + halation); field 27 is the
/// Phase 3 addition (scatter blur); fields 28-29 are the Phase 4 additions
/// (motion params + 64-point motion trajectory); field 30 is the grain
/// full-resolution field (full dims + blurred grain texture std).
/// Spec 5.2 itself is still 12 fields; the spec needs updating to the
/// full layout.
/// `exposure_time` is NOT a separate field: it is already folded into
/// `m_eff` (matrix_develop L364-369). `wb_gains` are warmth-applied
/// already (compute_wb_gains applies warmth internally); no extra warmth
/// factor is passed.
#[cfg(any(filmr_gpu_shaders, test))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DevelopConstants {
    wb_gain_and_exposure: [f32; 4],
    d_min_and_sat: [f32; 4],
    d_range_and_strength: [f32; 4],
    m_eff_row0: [f32; 4],
    m_eff_row1: [f32; 4],
    m_eff_row2: [f32; 4],
    bw_w_and_is_bw: [f32; 4],
    inh_row0: [f32; 4],
    inh_row1: [f32; 4],
    inh_row2: [f32; 4],
    grain_params: [f32; 4],
    levels_params: [f32; 4],
    // Phase 1 additions (see the struct doc comment).
    hd_gamma: [f32; 4],
    hd_log_e0: [f32; 4],
    cm_row0: [f32; 4],
    cm_row1: [f32; 4],
    cm_row2: [f32; 4],
    dims_and_grain: [f32; 4],
    // Phase 2 additions (light leak + halation).
    leak_pos_radius: [f32; 4],
    leak_rot_rough: [f32; 4],
    leak_shape: [f32; 4],
    leak_outer: [f32; 4],
    leak_mid: [f32; 4],
    leak_core: [f32; 4],
    hal_params: [f32; 4],
    hal_tint: [f32; 4],
    // Phase 3 addition (scatter blur).
    scatter_params: [f32; 4],
    // Phase 4 additions (motion / rotational blur).
    motion_params: [f32; 4],
    motion_traj: [[f32; 4]; 64],
    // Full-resolution grain field (Pass 8): full width/height in texels
    // and the blurred grain texture's standard deviation (see
    // grain_texture_std). Appended after motion_traj so all earlier
    // field offsets are unchanged.
    grain_full_params: [f32; 4],
}

/// Halation parameters for the GPU passes (Phase 2). `enabled` is the
/// constant flag that replaces the halation-off `FilmStock` clone: the
/// GPU path reads the preset values as-is and gates Passes 1a-1c and the
/// Pass 3 addition on this flag, so a successful GPU frame performs no
/// clone. The CPU fallback still needs the strength-0 clone (see
/// proc_video).
#[cfg(any(filmr_gpu_shaders, test))]
#[derive(Clone, Copy, Debug)]
struct HalationParams {
    threshold: f32,
    sigma: f32,
    strength: f32,
    tint: [f32; 3],
    enabled: bool,
}

/// HLSL shape id for a light leak (must match ps_prepare_linear.hlsl):
/// 0 Organic, 1 Linear, 2 Circle, 3 Plasma.
#[cfg(any(filmr_gpu_shaders, test))]
fn leak_shape_id(shape: LightLeakShape) -> f32 {
    match shape {
        LightLeakShape::Organic => 0.0,
        LightLeakShape::Linear => 1.0,
        LightLeakShape::Circle => 2.0,
        LightLeakShape::Plasma => 3.0,
    }
}

/// Motion / rotational blur parameters for the GPU Pass 2 (Phase 4).
/// The trajectory is generated on the Rust side with the same
/// ShakeTrajectory::generate call the CPU MicroMotionStage uses (same
/// seed, same amplitude), so the GPU samples exactly the CPU's 64
/// points. `motion_enabled` follows the CPU stage's early return
/// (amplitude < 0.3 px means no blur); `rot_enabled` follows the CPU
/// stage's early return (amount <= 0 means no blur).
#[cfg(any(filmr_gpu_shaders, test))]
#[derive(Clone, Copy, Debug)]
struct MotionBlurParams {
    /// 64 trajectory points (tx, ty, weight); meaningful when motion_enabled.
    traj: [(f32, f32, f32); 64],
    /// Max rotation angle in radians (rotational_blur_amount * 0.03).
    max_angle: f32,
    motion_enabled: bool,
    rot_enabled: bool,
}

/// Build the Pass 2 parameters from the SimulationConfig and the
/// processing width. The amplitude formula and the 0.3 px threshold
/// are the same as MicroMotionStage (pipeline.rs); the max angle is
/// the same as RotationalBlurStage (amount * 0.03).
#[cfg(any(filmr_gpu_shaders, test))]
fn motion_blur_params(config: &SimulationConfig, proc_width: u32) -> MotionBlurParams {
    let amplitude = (proc_width as f32 / 4000.0) * 15.0 * config.motion_blur_amount;
    let motion_enabled = amplitude >= 0.3;
    let rot_enabled = config.rotational_blur_amount > 0.0;
    let max_angle = config.rotational_blur_amount * 0.03;
    let mut traj = [(0.0f32, 0.0f32, 0.0f32); 64];
    if motion_enabled {
        let points =
            ShakeTrajectory::generate(amplitude, 64, config.motion_blur_seed).points;
        for (i, p) in points.iter().take(64).enumerate() {
            traj[i] = *p;
        }
    }
    MotionBlurParams {
        traj,
        max_angle,
        motion_enabled,
        rot_enabled,
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(any(filmr_gpu_shaders, test))]
fn build_develop_constants(
    film: &FilmStock,
    config: &SimulationConfig,
    wb_gains: [f32; 3],
    m_eff: [[f32; 3]; 3],
    bw_w: [f32; 3],
    is_bw: bool,
    inhibition: [[f32; 3]; 3],
    strength: f32,
    grain_seed: u64,
    proc_width: u32,
    proc_height: u32,
    full_width: u32,
    full_height: u32,
    levels: Option<(f32, f32)>,
    leak: Option<&LightLeak>,
    halation: HalationParams,
    scatter: Option<f32>,
    motion: MotionBlurParams,
) -> DevelopConstants {
    let gm = &film.grain_model;
    // Grain is full-resolution (spec: "full-resolution grain"): n and
    // off are computed from the full frame size, not the processing
    // size, so half-resolution processing still places grain at full
    // density. In full-resolution mode full == proc, so nothing changes.
    let n_px = (full_width as u64) * (full_height as u64);
    let n = n_px.max(1);
    // Single u64 seed (proc_video): off, off+n/3, off+2n/3, off+n/6 are
    // derived from it in the shader, as apply_grain does on the CPU.
    let off = grain_seed % n;
    // Blurred grain texture std for this stock at full width (see
    // grain_texture_std); the shader scales its unit-variance gauss2
    // output by this so the amplitude matches the CPU path.
    let grain_std = grain_texture_std(grain_sigma_for(film, full_width));
    let (lo, hi, inv_range) = match levels {
        Some((lo, hi)) => (lo, hi, 1.0 / (hi - lo).max(1e-6)),
        None => (0.0, 1.0, 0.0),
    };
    // Phase 2: light leak parameters. The radius is converted to proc
    // pixels exactly as apply_filmic_light_leak does (radius * min dim,
    // min 1px); leaks with intensity/radius <= 0 are skipped there and
    // disabled here too. The color ramp is shared with the CPU path.
    let (leak_pos_radius, leak_rot_rough, leak_shape, leak_outer, leak_mid, leak_core) =
        match leak {
            Some(l) if l.intensity > 0.0 && l.radius > 0.0 => {
                let (outer, mid, core) = leak_color_ramp(l.color);
                let min_dim = (proc_width.min(proc_height) as f32).max(1.0);
                let r_px = (l.radius * min_dim).max(1.0);
                let (sin_r, cos_r) = l.rotation.sin_cos();
                (
                    [l.position.0, l.position.1, r_px, 1.0],
                    [sin_r, cos_r, l.roughness.clamp(0.0, 1.0), l.intensity],
                    [leak_shape_id(l.shape), 0.0, 0.0, 0.0],
                    [outer[0], outer[1], outer[2], 0.0],
                    [mid[0], mid[1], mid[2], 0.0],
                    [core[0], core[1], core[2], 0.0],
                )
            }
            _ => (
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ),
        };
    DevelopConstants {
        wb_gain_and_exposure: [wb_gains[0], wb_gains[1], wb_gains[2], 0.0],
        d_min_and_sat: [
            film.r_curve.d_min,
            film.g_curve.d_min,
            film.b_curve.d_min,
            config.saturation,
        ],
        d_range_and_strength: [
            (film.r_curve.d_max - film.r_curve.d_min) * 0.85,
            (film.g_curve.d_max - film.g_curve.d_min) * 0.85,
            (film.b_curve.d_max - film.b_curve.d_min) * 0.85,
            strength,
        ],
        m_eff_row0: [m_eff[0][0], m_eff[0][1], m_eff[0][2], 0.0],
        m_eff_row1: [m_eff[1][0], m_eff[1][1], m_eff[1][2], 0.0],
        m_eff_row2: [m_eff[2][0], m_eff[2][1], m_eff[2][2], 0.0],
        bw_w_and_is_bw: [bw_w[0], bw_w[1], bw_w[2], if is_bw { 1.0 } else { 0.0 }],
        inh_row0: [
            inhibition[0][0],
            inhibition[0][1],
            inhibition[0][2],
            if config.enable_grain { 1.0 } else { 0.0 },
        ],
        // grain_alpha_1500 is apply_grain L572 (base_strength = alpha*1500).
        // Per-pixel strength also needs the Selwyn and luminance terms,
        // which the shader recomputes (spec section 5.2).
        inh_row1: [
            inhibition[1][0],
            inhibition[1][1],
            inhibition[1][2],
            gm.alpha * 1500.0,
        ],
        inh_row2: [inhibition[2][0], inhibition[2][1], inhibition[2][2], 0.0],
        grain_params: [
            gm.color_correlation,
            off as f32,
            n as f32,
            full_width as f32 / 36.0,
        ],
        levels_params: [lo, hi, inv_range, LUT_SIZE as f32],
        hd_gamma: [
            film.r_curve.gamma,
            film.g_curve.gamma,
            film.b_curve.gamma,
            0.0,
        ],
        hd_log_e0: [
            film.r_curve.exposure_offset.max(1e-6).log10(),
            film.g_curve.exposure_offset.max(1e-6).log10(),
            film.b_curve.exposure_offset.max(1e-6).log10(),
            0.0,
        ],
        cm_row0: [film.color_matrix[0][0], film.color_matrix[0][1], film.color_matrix[0][2], 0.0],
        cm_row1: [film.color_matrix[1][0], film.color_matrix[1][1], film.color_matrix[1][2], 0.0],
        cm_row2: [film.color_matrix[2][0], film.color_matrix[2][1], film.color_matrix[2][2], 0.0],
        dims_and_grain: [
            proc_width as f32,
            proc_height as f32,
            if gm.monochrome { 1.0 } else { 0.0 },
            0.0,
        ],
        leak_pos_radius,
        leak_rot_rough,
        leak_shape,
        leak_outer,
        leak_mid,
        leak_core,
        hal_params: [
            halation.threshold,
            halation.sigma,
            halation.strength,
            if halation.enabled { 1.0 } else { 0.0 },
        ],
        hal_tint: [halation.tint[0], halation.tint[1], halation.tint[2], 0.0],
        // Phase 3: scatter blur sigma in processing-resolution texels
        // (None disables Pass 5). Same value as the CPU matrix_develop
        // blur; see scatter_sigma_px.
        scatter_params: match scatter {
            Some(sigma) => [sigma, 1.0, 0.0, 0.0],
            None => [0.0, 0.0, 0.0, 0.0],
        },
        // Phase 4: motion / rotational blur. Only Pass 2 reads these;
        // the other passes carry them unused. The trajectory is the
        // CPU MicroMotionStage's 64 points (same seed, same amplitude);
        // max_angle is the CPU RotationalBlurStage's amount * 0.03.
        motion_params: [
            if motion.motion_enabled { 1.0 } else { 0.0 },
            if motion.rot_enabled { 1.0 } else { 0.0 },
            motion.max_angle,
            0.0,
        ],
        motion_traj: {
            let mut traj = [[0.0f32; 4]; 64];
            for (i, p) in motion.traj.iter().enumerate() {
                traj[i] = [p.0, p.1, p.2, 0.0];
            }
            traj
        },
        grain_full_params: [full_width as f32, full_height as f32, grain_std, 0.0],
    }
}

/// Auto-level percentile mapping from `create_output_image`, reused
/// verbatim on a Linear RGB buffer (here: the Pass 6 readback).
/// Returns (lo, hi) with the same 0.6 strength as the CPU path.
#[cfg(any(filmr_gpu_shaders, test))]
fn auto_levels_from_linear(linear_buf: &[f32]) -> (f32, f32) {
    let n = linear_buf.len() / 3;
    if n == 0 {
        return (0.0, 1.0);
    }
    let step = (n / 50_000).max(1);
    let mut lums: Vec<f32> = Vec::with_capacity(n / step + 1);
    for i in (0..n).step_by(step) {
        let idx = i * 3;
        lums.push(
            0.2126 * linear_buf[idx] + 0.7152 * linear_buf[idx + 1] + 0.0722 * linear_buf[idx + 2],
        );
    }
    lums.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p_lo = lums[(lums.len() as f32 * 0.01) as usize];
    let p_hi = lums[((lums.len() as f32 * 0.99) as usize).min(lums.len() - 1)];
    let strength = 0.6;
    let lo = p_lo * (1.0 - strength);
    let hi = p_hi + (1.0 - p_hi) * strength;
    (lo, hi)
}

#[cfg(filmr_gpu_shaders)]
static PS_PREPARE_LINEAR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_prepare_linear.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_OPTICS_MATRIX: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_optics_matrix.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_DEVELOP_OUTPUT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_develop_output.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_APPLY_LEVELS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_apply_levels.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_HALATION_EXTRACT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_halation_extract.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_BLUR_H: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_blur_h.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_BLUR_V: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_blur_v.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_DOWNSAMPLE_STAT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_downsample_stat.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_SCATTER_H: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_scatter_h.cso"));
#[cfg(filmr_gpu_shaders)]
static PS_SCATTER_V: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_scatter_v.cso"));

#[cfg(filmr_gpu_shaders)]
static PS_MOTION_ROT_BLUR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ps_motion_rot_blur.cso"));

/// Read the 64x36 `resource:stat` reduction texture back as HF64 and
/// return the flat RGB f32 samples (3 floats per texel, alpha dropped).
/// Used by Pass 4 (WB statistics) and Pass 7 (auto-level statistics).
/// NOTE: the stat texture is written by a shader into an 8-bit
/// intermediate resource, so the values are 8-bit quantized Linear
/// values (layer exposures above 1.0 clip in Pass 3); reading them back
/// as HF64 does not restore the lost precision.
#[cfg(filmr_gpu_shaders)]
fn read_stat_resource(
    video: &mut FilterProcVideo<()>,
    resource: &ImageResource,
) -> AnyResult<Vec<f32>> {
    let mut buf = vec![0u8; (STAT_WIDTH * STAT_HEIGHT * 8) as usize];
    video.get_image_resource_data(
        resource,
        &mut buf,
        STAT_WIDTH,
        STAT_HEIGHT,
        STAT_WIDTH * 8,
        OutputImageResourcePixelFormat::Hf64,
    )?;
    let mut out = Vec::with_capacity((STAT_WIDTH * STAT_HEIGHT * 3) as usize);
    for px in buf.chunks_exact(8) {
        for c in 0..3 {
            let bits = u16::from_le_bytes([px[c * 2], px[c * 2 + 1]]);
            out.push(half::f16::from_bits(bits).to_f32());
        }
    }
    Ok(out)
}

/// Phase 1 GPU Fast path. Returns Err on any GPU API failure; the caller
/// falls back to the CPU path, so Object is left for the CPU fallback
/// (Pass 8 is the only pass that writes Object, and the fallback
/// overwrites the whole frame via set_image_data anyway).
///
/// Empty intermediate buffers are allocated with zero-filled
/// width*height*4 bytes: create_image_resource requires data of exactly
/// that length (it asserts), and the contents are overwritten by the
/// passes (or, for "orig", by copy_image_resource from Object).
#[cfg(filmr_gpu_shaders)]
#[allow(clippy::too_many_arguments)]
fn run_gpu_pipeline(
    video: &mut FilterProcVideo<()>,
    config: &FilterConfig,
    stock: &Arc<FilmStock>,
    sim: &SimulationConfig,
    grain_seed: u64,
    proc_input: &RgbImage,
    full_width: usize,
    full_height: usize,
) -> AnyResult<()> {
    let proc_w = proc_input.width();
    let proc_h = proc_input.height();

    // Phase 3: WB gains come from the Pass 4 GPU reduction statistics
    // (64x36 stat texture read back and aggregated with the same
    // wb_gains_from_rgb core as the CPU path). The full-resolution CPU
    // prefix image (linear -> m_eff) that Phase 1 computed here for
    // compute_wb_gains is gone. Until Pass 4 runs, the constants carry
    // the warmth-only gains; Pass 0/1/3 do not consume wb_gains (only
    // Pass 6 does), so the placeholder is never rendered with.
    // Scatter sigma is computed once up front and passed to every
    // constants build; Pass 5 uses it, Pass 6 does not.
    let (m_eff, bw_w, is_bw, stack) = effective_spectral_matrix(stock, sim.exposure_time);
    let inhibition = stack.inhibition;
    let scatter = scatter_sigma_px(&stack, proc_w);
    // Phase 4: motion / rotational blur parameters (trajectory generated
    // once up front and passed to every constants build; only Pass 2
    // reads them). The amplitude threshold and max angle match the CPU
    // stages; see motion_blur_params.
    let motion = motion_blur_params(sim, proc_w);
    let warmth = sim.warmth.clamp(-1.0, 1.0);
    let warmth_gains = [1.0 + warmth * 0.1, 1.0, 1.0 - warmth * 0.1];
    let mut wb_gains = warmth_gains;

    // Phase 2 parameters. Halation is gated by a constant flag (no
    // FilmStock clone: the preset values are read as-is; see proc_video).
    // The light leak comes from the SimulationConfig built in proc_video
    // (a single leak from the FilterConfig); disabled when the config
    // has light leak off or no leaks.
    let halation = HalationParams {
        threshold: stock.halation_threshold,
        sigma: stock.halation_sigma,
        strength: stock.halation_strength,
        tint: stock.halation_tint,
        enabled: config.halation,
    };
    let leak = if sim.light_leak.enabled {
        sim.light_leak.leaks.first()
    } else {
        None
    };

    let res_a = ImageResource::Resource("a".to_string());
    let res_b = ImageResource::Resource("b".to_string());
    let res_orig = ImageResource::Resource("orig".to_string());
    let res_lut = ImageResource::Resource("lut".to_string());
    let res_hal_a = ImageResource::Resource("hal_a".to_string());
    let res_hal_b = ImageResource::Resource("hal_b".to_string());
    let res_stat = ImageResource::Resource("stat".to_string());

    let zeros_ab = vec![0u8; (proc_w * proc_h * 4) as usize];
    video.create_image_resource(&res_a, &zeros_ab, proc_w, proc_h)?;
    video.create_image_resource(&res_b, &zeros_ab, proc_w, proc_h)?;
    let zeros_full = vec![0u8; full_width * full_height * 4];
    video.create_image_resource(&res_orig, &zeros_full, full_width as u32, full_height as u32)?;
    video.copy_image_resource(&ImageResource::Object, &res_orig)?;
    // Halation buffers at half the processing resolution. They are
    // always allocated (zeroed) so Pass 3 can bind hal_a unconditionally;
    // when halation is off the passes are skipped and hal_a stays zero,
    // and the Pass 3 addition is gated off by hal_params.w.
    let hal_w = (proc_w / 2).max(1);
    let hal_h = (proc_h / 2).max(1);
    let zeros_hal = vec![0u8; (hal_w * hal_h * 4) as usize];
    video.create_image_resource(&res_hal_a, &zeros_hal, hal_w, hal_h)?;
    video.create_image_resource(&res_hal_b, &zeros_hal, hal_w, hal_h)?;
    // Statistics texture (64x36), shared by Pass 4 (WB) and Pass 7
    // (auto levels). Always allocated (zeroed); the passes that use it
    // are conditional, and the readback only happens after the pass ran.
    let zeros_stat = vec![0u8; (STAT_WIDTH * STAT_HEIGHT * 4) as usize];
    video.create_image_resource(&res_stat, &zeros_stat, STAT_WIDTH, STAT_HEIGHT)?;
    let lut_bytes = build_output_lut(stock);
    let zeros_lut = vec![0u8; (LUT_WIDTH * LUT_HEIGHT * 4) as usize];
    video.create_image_resource(&res_lut, &zeros_lut, LUT_WIDTH, LUT_HEIGHT)?;
    video.set_image_resource_data(
        &res_lut,
        lut_bytes.as_slice(),
        LUT_WIDTH,
        LUT_HEIGHT,
        LUT_WIDTH * 8,
        InputImageResourcePixelFormat::Hf64,
    )?;

    let blend = video.get_blend_state(BlendStateMode::Copy);
    let sampler = video.get_sampler_state(SamplerMode::Clamp);
    let strength = (config.strength as f32).clamp(0.0, 1.0);
    let mut consts = build_develop_constants(
        stock,
        sim,
        wb_gains,
        m_eff,
        bw_w,
        is_bw,
        inhibition,
        strength,
        grain_seed,
        proc_w,
        proc_h,
        full_width as u32,
        full_height as u32,
        None,
        leak,
        halation,
        scatter,
        motion,
    );

    // Pass 0: Object -> a (Straight解除 + sRGB->Linear + light leak).
    video.exec_pixelshader_data(
        PS_PREPARE_LINEAR,
        &res_a,
        &[ImageResource::Object],
        consts,
        blend,
        sampler,
    )?;
    // Pass 1a-1c: halation extract + separated Gaussian blur (H/V) at
    // half resolution. Skipped entirely when halation is off (no
    // FilmStock clone; the flag in hal_params gates Pass 3 instead).
    if config.halation {
        // Pass 1a: a -> hal_a (highlights above the threshold).
        video.exec_pixelshader_data(
            PS_HALATION_EXTRACT,
            &res_hal_a,
            &[ImageResource::Resource("a".to_string())],
            consts,
            blend,
            sampler,
        )?;
        // Pass 1b: hal_a -> hal_b (horizontal blur).
        video.exec_pixelshader_data(
            PS_BLUR_H,
            &res_hal_b,
            &[ImageResource::Resource("hal_a".to_string())],
            consts,
            blend,
            sampler,
        )?;
        // Pass 1c: hal_b -> hal_a (vertical blur).
        video.exec_pixelshader_data(
            PS_BLUR_V,
            &res_hal_a,
            &[ImageResource::Resource("hal_b".to_string())],
            consts,
            blend,
            sampler,
        )?;
    }
    // Pass 2: motion / rotational blur (Phase 4). The current buffer
    // is tracked with cur/next from here on: Pass 0 wrote "a", so cur
    // starts as "a". Each pass writes to `next` and then swaps, so the
    // downstream passes (3-8) read whichever buffer holds the latest
    // result. When Pass 2 is skipped entirely (both amounts off), cur
    // stays "a" and the later passes behave exactly as before.
    // The two components run as separate invocations: a motion-only
    // pass, then (if both are on) a rotation-only pass on the
    // motion-blurred result, matching the CPU's sequential stages
    // (MicroMotionStage, then RotationalBlurStage). A single invocation
    // with both flags would rotate the unblurred input, which is not
    // what the CPU does. The per-invocation constants are copies of
    // `consts` with only the motion flags changed.
    let mut cur = res_a.clone();
    let mut next = res_b.clone();
    if motion.motion_enabled {
        let mut consts_motion = consts;
        consts_motion.motion_params = [1.0, 0.0, motion.max_angle, 0.0];
        video.exec_pixelshader_data(
            PS_MOTION_ROT_BLUR,
            &next,
            &[cur.clone()],
            consts_motion,
            blend,
            sampler,
        )?;
        std::mem::swap(&mut cur, &mut next);
    }
    if motion.rot_enabled {
        let mut consts_rot = consts;
        consts_rot.motion_params = [0.0, 1.0, motion.max_angle, 0.0];
        video.exec_pixelshader_data(
            PS_MOTION_ROT_BLUR,
            &next,
            &[cur.clone()],
            consts_rot,
            blend,
            sampler,
        )?;
        std::mem::swap(&mut cur, &mut next);
    }
    // Pass 3: cur + hal_a -> next (halation addition + CA + m_eff + is_bw).
    video.exec_pixelshader_data(
        PS_OPTICS_MATRIX,
        &next,
        &[cur.clone(), ImageResource::Resource("hal_a".to_string())],
        consts,
        blend,
        sampler,
    )?;
    std::mem::swap(&mut cur, &mut next);
    // Pass 4: cur -> stat (WB reduction statistics, 64x36). Runs only
    // when white balance is not Off and its strength is above 0 (the
    // same early return as compute_wb_gains). The gains are aggregated
    // on the Rust side with the same wb_gains_from_rgb core as the CPU
    // path, and the constants are rebuilt before Pass 6 consumes them.
    // NOTE (approximation): the stat texture is an area average of the
    // 8-bit Pass 3 output. The CPU path computes WB on the full-res
    // float image after the scatter blur (matrix_develop); here the
    // stats are taken before Pass 5, and a blur preserves means, so the
    // scatter difference is small. The 8-bit quantization and the 1.0
    // clip of layer exposures remain (see the Phase 1 notes). Gray
    // (trimmed mean) and White (top 5% mean) need a distribution:
    // 2304 area-averaged samples narrow it, damping small bright
    // highlights for White; the gains stay clamped to 0.25..=4.0.
    if sim.white_balance_mode != WhiteBalanceMode::Off && sim.white_balance_strength > 0.0 {
        video.exec_pixelshader_data(
            PS_DOWNSAMPLE_STAT,
            &res_stat,
            &[cur.clone()],
            consts,
            blend,
            sampler,
        )?;
        let stat_rgb = read_stat_resource(video, &res_stat)?;
        wb_gains = wb_gains_from_rgb(
            &stat_rgb,
            sim.white_balance_mode,
            sim.white_balance_strength,
            sim.warmth,
        );
        consts = build_develop_constants(
            stock,
            sim,
            wb_gains,
            m_eff,
            bw_w,
            is_bw,
            inhibition,
            strength,
            grain_seed,
            proc_w,
            proc_h,
            full_width as u32,
            full_height as u32,
            None,
            leak,
            halation,
            scatter,
            motion,
        );
    }
    // Pass 5a/5b: cur -> next -> cur (separated Gaussian scatter blur, H/V).
    // Runs only for stocks whose scatter sigma exceeds 0.3 texels
    // (same condition as the CPU matrix_develop). The 9-tap true
    // Gaussian reuses the halation blur helper; the CPU blur is 3
    // iterations of a box blur. The GPU kernel's effective sigma is
    // ~0.93 * sigma; the CPU 3x box blur's is
    // sqrt(3*((2r+1)^2-1)/12) (sigma 0.5 -> 1.414, sigma 2.5 -> 2.449),
    // so they agree within ~7% only for sigma >= ~2. Not bit-identical;
    // re-check on Windows.
    if scatter.is_some() {
        // Pass 5a: cur -> next (horizontal scatter blur).
        video.exec_pixelshader_data(
            PS_SCATTER_H,
            &next,
            &[cur.clone()],
            consts,
            blend,
            sampler,
        )?;
        std::mem::swap(&mut cur, &mut next);
        // Pass 5b: cur -> next (vertical scatter blur).
        video.exec_pixelshader_data(
            PS_SCATTER_V,
            &next,
            &[cur.clone()],
            consts,
            blend,
            sampler,
        )?;
        std::mem::swap(&mut cur, &mut next);
    }
    // Pass 6: cur + lut -> next (develop + output LUT + saturation).
    video.exec_pixelshader_data(
        PS_DEVELOP_OUTPUT,
        &next,
        &[cur.clone(), ImageResource::Resource("lut".to_string())],
        consts,
        blend,
        sampler,
    )?;
    std::mem::swap(&mut cur, &mut next);

    // Pass 7: cur -> stat (auto-level reduction statistics, 64x36).
    // Replaces the Phase 1 full-resolution readback of the Pass 6
    // output: the same auto_levels_from_linear percentile calculation,
    // now on 2304 area-averaged samples. NOTE (approximation): the
    // 1%/99% percentiles of block means are narrower than the
    // full-resolution percentiles, so lo/hi move inward; the 0.6
    // strength softens the effect. Re-check on Windows.
    if config.auto_levels {
        video.exec_pixelshader_data(
            PS_DOWNSAMPLE_STAT,
            &res_stat,
            &[cur.clone()],
            consts,
            blend,
            sampler,
        )?;
        let stat_rgb = read_stat_resource(video, &res_stat)?;
        let (lo, hi) = auto_levels_from_linear(&stat_rgb);
        consts = build_develop_constants(
            stock,
            sim,
            wb_gains,
            m_eff,
            bw_w,
            is_bw,
            inhibition,
            strength,
            grain_seed,
            proc_w,
            proc_h,
            full_width as u32,
            full_height as u32,
            Some((lo, hi)),
            leak,
            halation,
            scatter,
            motion,
        );
    }

    // Pass 8: cur + orig + Random -> Object (levels -> grain -> sRGB ->
    // strength blend). At half resolution this also upscales `cur` to the
    // full-resolution Object with bilinear filtering.
    video.exec_pixelshader_data(
        PS_APPLY_LEVELS,
        &ImageResource::Object,
        &[
            cur.clone(),
            ImageResource::Resource("orig".to_string()),
            ImageResource::Random,
        ],
        consts,
        blend,
        sampler,
    )?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, FilterConfigSelectItems)]
pub enum FilmStockChoice {
    #[item(name = "Kodak Portra 400")]
    Portra400,
    #[item(name = "Kodak Portra 400 Artistic")]
    Portra400Artistic,
    #[item(name = "Kodak Portra 160")]
    Portra160,
    #[item(name = "Kodak Portra 800")]
    Portra800,
    #[item(name = "Kodak Tri-X 400")]
    TriX400,
    #[item(name = "Kodak Tri-X 400 Artistic")]
    TriX400Artistic,
    #[item(name = "Kodak Plus-X 125")]
    PlusX125,
    #[item(name = "Kodak Ektar 100")]
    Ektar100,
    #[item(name = "Kodak Gold 200")]
    Gold200,
    #[item(name = "Kodak Kodachrome 64")]
    Kodachrome64,
    #[item(name = "Kodak Kodachrome 25")]
    Kodachrome25,
    #[item(name = "Kodak Ektachrome 100")]
    Ektachrome100,
    #[item(name = "Kodak Ektachrome 100 VS")]
    Ektachrome100Vs,
    #[item(name = "Fujifilm Velvia 50")]
    Velvia50,
    #[item(name = "Fujifilm Velvia 50 Artistic")]
    Velvia50Artistic,
    #[item(name = "Fujifilm Provia 100F")]
    Provia100F,
    #[item(name = "Fujifilm Astia 100F")]
    Astia100F,
    #[item(name = "Fujifilm Superia 400")]
    Superia400,
    #[item(name = "Fujifilm Superia 200")]
    Superia200,
    #[item(name = "Fujifilm Superia 100")]
    Superia100,
    #[item(name = "Fujifilm Neopan 400")]
    Neopan400,
    #[item(name = "Fujifilm Neopan 100")]
    Neopan100,
    #[item(name = "Ilford HP5 Plus 400")]
    Hp5Plus400,
    #[item(name = "Ilford HP5 Plus 400 Artistic")]
    Hp5Plus400Artistic,
    #[item(name = "Ilford FP4 Plus 125")]
    Fp4Plus125,
    #[item(name = "Ilford Delta 400")]
    Delta400,
    #[item(name = "Ilford Delta 100")]
    Delta100,
    #[item(name = "Ilford Pan F Plus 50")]
    PanFPlus50,
    #[item(name = "Ilford Ortho Plus 80")]
    OrthoPlus80,
    #[item(name = "Ilford XP2 Super 400")]
    Xp2Super400,
    #[item(name = "Ilford SFX 200")]
    Sfx200,
    #[item(name = "Agfa Vista 400")]
    Vista400,
    #[item(name = "Agfa Vista 200")]
    Vista200,
    #[item(name = "Agfa Vista 100")]
    Vista100,
    #[item(name = "Agfa APX 400")]
    Apx400,
    #[item(name = "Agfa APX 100")]
    Apx100,
    #[item(name = "Agfa Precisa 100")]
    Precisa100,
    #[item(name = "Agfa Scala 200")]
    Scala200,
    #[item(name = "Agfa Optima 200")]
    Optima200,
    #[item(name = "Polaroid 600 Color")]
    Polaroid600,
    #[item(name = "Polaroid SX-70 Color")]
    PolaroidSx70,
    #[item(name = "Polaroid i-Type Color")]
    PolaroidIType,
    #[item(name = "Polaroid B&W 667")]
    PolaroidBw667,
    #[item(name = "Polaroid Spectra Color")]
    PolaroidSpectra,
    #[item(name = "Polaroid 100 Color")]
    Polaroid100,
    #[item(name = "Polaroid 55 B&W")]
    Polaroid55Bw,
    #[item(name = "CineStill 800T")]
    CineStill800T,
    #[item(name = "CineStill 50D")]
    CineStill50D,
    #[item(name = "Standard Daylight")]
    StandardDaylight,
    #[item(name = "Lomography Color Chrome")]
    LomoColorChrome,
    #[item(name = "Lomography Lomochrome Purple")]
    LomoChromePurple,
    #[item(name = "Ricoh GR Street Night")]
    GrStreetNight,
    #[item(name = "Lucky Color 200")]
    LuckyColor200,
    #[item(name = "Ferrania Solaris 400")]
    Solaris400,
    #[item(name = "Ferrania Solaris 100")]
    Solaris100,
    #[item(name = "Orwo UN54")]
    OrwoUn54,
    #[item(name = "Orwo UN64")]
    OrwoUn64,
}

impl FilmStockChoice {
    fn stock(self) -> Arc<FilmStock> {
        match self {
            Self::Portra400 => find_stock("Kodak", "Portra 400"),
            Self::Portra400Artistic => find_stock("Kodak", "Portra 400 Artistic"),
            Self::Portra160 => find_stock("Kodak", "Portra 160"),
            Self::Portra800 => find_stock("Kodak", "Portra 800"),
            Self::TriX400 => find_stock("Kodak", "Tri-X 400"),
            Self::TriX400Artistic => find_stock("Kodak", "Tri-X 400 Artistic"),
            Self::PlusX125 => find_stock("Kodak", "Plus-X 125"),
            Self::Ektar100 => find_stock("Kodak", "Ektar 100"),
            Self::Gold200 => find_stock("Kodak", "Gold 200"),
            Self::Kodachrome64 => find_stock("Kodak", "Kodachrome 64"),
            Self::Kodachrome25 => find_stock("Kodak", "Kodachrome 25"),
            Self::Ektachrome100 => find_stock("Kodak", "Ektachrome 100"),
            Self::Ektachrome100Vs => find_stock("Kodak", "Ektachrome 100 VS"),
            Self::Velvia50 => find_stock("Fujifilm", "Velvia 50"),
            Self::Velvia50Artistic => find_stock("Fujifilm", "Velvia 50 Artistic"),
            Self::Provia100F => find_stock("Fujifilm", "Provia 100F"),
            Self::Astia100F => find_stock("Fujifilm", "Astia 100F"),
            Self::Superia400 => find_stock("Fujifilm", "Superia 400"),
            Self::Superia200 => find_stock("Fujifilm", "Superia 200"),
            Self::Superia100 => find_stock("Fujifilm", "Superia 100"),
            Self::Neopan400 => find_stock("Fujifilm", "Neopan 400"),
            Self::Neopan100 => find_stock("Fujifilm", "Neopan 100"),
            Self::Hp5Plus400 => find_stock("Ilford", "HP5 Plus 400"),
            Self::Hp5Plus400Artistic => find_stock("Ilford", "HP5 Plus 400 Artistic"),
            Self::Fp4Plus125 => find_stock("Ilford", "FP4 Plus 125"),
            Self::Delta400 => find_stock("Ilford", "Delta 400 Professional"),
            Self::Delta100 => find_stock("Ilford", "Delta 100 Professional"),
            Self::PanFPlus50 => find_stock("Ilford", "Pan F Plus 50"),
            Self::OrthoPlus80 => find_stock("Ilford", "Ortho Plus 80"),
            Self::Xp2Super400 => find_stock("Ilford", "XP2 Super 400"),
            Self::Sfx200 => find_stock("Ilford", "SFX 200"),
            Self::Vista400 => find_stock("Agfa", "Vista 400"),
            Self::Vista200 => find_stock("Agfa", "Vista 200"),
            Self::Vista100 => find_stock("Agfa", "Vista 100"),
            Self::Apx400 => find_stock("Agfa", "APX 400"),
            Self::Apx100 => find_stock("Agfa", "APX 100"),
            Self::Precisa100 => find_stock("Agfa", "Precisa 100"),
            Self::Scala200 => find_stock("Agfa", "Scala 200"),
            Self::Optima200 => find_stock("Agfa", "Optima 200"),
            Self::Polaroid600 => find_stock("Polaroid", "Polaroid 600 Color"),
            Self::PolaroidSx70 => find_stock("Polaroid", "Polaroid SX-70 Color"),
            Self::PolaroidIType => find_stock("Polaroid", "Polaroid i-Type Color"),
            Self::PolaroidBw667 => find_stock("Polaroid", "Polaroid B&W 667"),
            Self::PolaroidSpectra => find_stock("Polaroid", "Polaroid Spectra Color"),
            Self::Polaroid100 => find_stock("Polaroid", "Polaroid 100 Color"),
            Self::Polaroid55Bw => find_stock("Polaroid", "Polaroid 55 B&W"),
            Self::CineStill800T => find_stock("CineStill", "CineStill 800T"),
            Self::CineStill50D => find_stock("CineStill", "CineStill 50D"),
            Self::StandardDaylight => find_stock("Generic", "Standard Daylight"),
            Self::LomoColorChrome => find_stock("Lomography", "Lomography Color Chrome"),
            Self::LomoChromePurple => find_stock("Lomography", "Lomography Lomochrome Purple"),
            Self::GrStreetNight => find_stock("Ricoh", "GR Street Night"),
            Self::LuckyColor200 => find_stock("Lucky", "Color 200"),
            Self::Solaris400 => find_stock("Ferrania", "Ferrania Solaris 400"),
            Self::Solaris100 => find_stock("Ferrania", "Ferrania Solaris 100"),
            Self::OrwoUn54 => find_stock("Orwo", "Orwo UN54"),
            Self::OrwoUn64 => find_stock("Orwo", "Orwo UN64"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, FilterConfigSelectItems)]
pub enum SimModeChoice {
    #[item(name = "高速")]
    Fast,
    #[item(name = "高精度")]
    Accurate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, FilterConfigSelectItems)]
pub enum ResolutionChoice {
    #[item(name = "フル")]
    Full,
    #[item(name = "1/2")]
    Half,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, FilterConfigSelectItems)]
pub enum LeakShapeChoice {
    #[item(name = "円")]
    Circle,
    #[item(name = "直線")]
    Linear,
    #[item(name = "有機")]
    Organic,
    #[item(name = "プラズマ")]
    Plasma,
}

impl LeakShapeChoice {
    fn shape(self) -> LightLeakShape {
        match self {
            Self::Circle => LightLeakShape::Circle,
            Self::Linear => LightLeakShape::Linear,
            Self::Organic => LightLeakShape::Organic,
            Self::Plasma => LightLeakShape::Plasma,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, FilterConfigSelectItems)]
pub enum WbChoice {
    #[item(name = "自動")]
    Auto,
    #[item(name = "グレー")]
    Gray,
    #[item(name = "白")]
    White,
    #[item(name = "なし")]
    Off,
}

#[aviutl2::filter::filter_config_items]
#[derive(Debug, Clone, PartialEq)]
pub struct FilterConfig {
    #[select(name = "フィルム", items = FilmStockChoice, default = FilmStockChoice::Portra400)]
    pub stock: FilmStockChoice,
    #[select(name = "計算", items = SimModeChoice, default = SimModeChoice::Fast)]
    pub mode: SimModeChoice,
    #[select(name = "解像度", items = ResolutionChoice, default = ResolutionChoice::Full)]
    pub resolution: ResolutionChoice,
    #[track(name = "強さ", range = 0.0..=1.0, step = 0.01, default = 1.0, zero_display = "無効")]
    pub strength: f64,

    #[group(name = "色・トーン", opened = true)]
    pub color_group: group! {
        #[track(name = "露出時間", range = 0.25..=4.0, step = 0.01, default = 1.0)]
        pub exposure: f64,
        #[track(name = "彩度", range = 0.0..=2.0, step = 0.01, default = 1.0)]
        pub saturation: f64,
        #[track(name = "暖かさ", range = -1.0..=1.0, step = 0.01, default = 0.0)]
        pub warmth: f64,
        #[select(name = "ホワイトバランス", items = WbChoice, default = WbChoice::Auto)]
        pub white_balance: WbChoice,
        #[track(name = "WB強さ", range = 0.0..=1.0, step = 0.01, default = 1.0)]
        #[hide(white_balance == WbChoice::Off)]
        pub wb_strength: f64,
        #[check(name = "自動レベル", default = false)]
        pub auto_levels: bool,
    },

    #[group(name = "質感・光学", opened = false)]
    pub optics_group: group! {
        #[check(name = "グレイン", default = true)]
        pub grain: bool,
        #[check(name = "ハレーション", default = true)]
        pub halation: bool,
        #[track(name = "手ぶれ", range = 0.0..=1.0, step = 0.01, default = 0.0, zero_display = "オフ")]
        pub motion_blur: f64,
        #[track(name = "回転ぶれ", range = 0.0..=1.0, step = 0.01, default = 0.0, zero_display = "オフ")]
        pub rotational_blur: f64,
    },

    #[check(name = "ライトリーク", default = false)]
    pub light_leak: bool,
    #[group(name = "ライトリーク設定", opened = true)]
    #[hide(!light_leak)]
    pub light_leak_group: group! {
        #[track(name = "リーク位置X", range = 0.0..=1.0, step = 0.01, default = 0.85, group = "リーク位置")]
        pub leak_x: f64,
        #[track(name = "リーク位置Y", range = 0.0..=1.0, step = 0.01, default = 0.15, group = "リーク位置")]
        pub leak_y: f64,
        #[track(name = "リーク半径", range = 0.05..=1.0, step = 0.01, default = 0.3)]
        pub leak_radius: f64,
        #[track(name = "リーク強さ", range = 0.0..=2.0, step = 0.01, default = 1.0)]
        pub leak_intensity: f64,
        #[color(name = "リーク色", default = 0xffa750)]
        pub leak_color: FilterConfigColorValue,
        #[select(name = "リーク形状", items = LeakShapeChoice, default = LeakShapeChoice::Organic)]
        pub leak_shape: LeakShapeChoice,
        #[track(name = "リーク回転", range = 0.0..=360.0, step = 1.0, default = 25.0)]
        pub leak_rotation: f64,
        #[track(name = "リーク粗さ", range = 0.0..=1.0, step = 0.01, default = 0.55)]
        pub leak_roughness: f64,
    },
}

fn nearest_keyframe_index(
    section_frames: &[usize],
    end_frame: usize,
    current_scene_frame: usize,
    param_len: usize,
) -> usize {
    if param_len <= 1 {
        return 0;
    }
    let mut keyframes = Vec::with_capacity(section_frames.len() + 1);
    keyframes.extend_from_slice(section_frames);
    if keyframes.last().copied() != Some(end_frame) {
        keyframes.push(end_frame);
    }
    keyframes.truncate(param_len);
    keyframes
        .iter()
        .enumerate()
        .min_by_key(|(_, f)| f.abs_diff(current_scene_frame))
        .map(|(i, _)| i)
        .unwrap_or(0)
        .min(param_len - 1)
}

fn set_track_at_frame(
    anchor: &mut FilterProcAnchor<()>,
    name: &str,
    value: f32,
    scene_frame: usize,
    end_frame: usize,
) {
    let effect = anchor.effect;
    let object = anchor.object;
    let idx = {
        let read = anchor.read_section();
        match read.get_effect_track_info(effect, name) {
            Ok(info) if info.params.len() >= 2 => {
                let section_frames = read
                    .get_object_section_frames(object)
                    .unwrap_or_default();
                if section_frames.is_empty() {
                    if scene_frame >= end_frame {
                        info.params.len() - 1
                    } else {
                        0
                    }
                } else {
                    nearest_keyframe_index(
                        &section_frames,
                        end_frame,
                        scene_frame,
                        info.params.len(),
                    )
                }
            }
            _ => 0,
        }
    };
    anchor.set_filter_item_track_value(name, idx, value);
}

fn register_light_leak_anchors(
    video: &mut FilterProcVideo<()>,
    config: &FilterConfig,
    width: usize,
    height: usize,
) {
    if !config.light_leak {
        return;
    }
    let w_f = width as f32;
    let h_f = height as f32;
    let min_dim = w_f.min(h_f).max(1.0);
    let ax = (config.leak_x as f32 - 0.5) * w_f;
    let ay = (config.leak_y as f32 - 0.5) * h_f;
    let r_px = (config.leak_radius as f32 * min_dim).max(1.0);
    let rot_rad = (config.leak_rotation as f32).to_radians();
    let hx = ax + r_px * rot_rad.cos();
    let hy = ay + r_px * rot_rad.sin();
    let scene_frame = (video.object.frame_s + video.object.frame) as usize;
    let end_frame = video.object.frame_e as usize;
    let (lr, lg, lb) = config.leak_color.to_rgb();

    let Some(mut anchor) = video.anchor() else {
        return;
    };

    anchor.set_anchor_line(
        [ax, ay, 0.0],
        [hx, hy, 0.0],
        AnchorFlag::default(),
        Some(RgbaPixel {
            r: lr,
            g: lg,
            b: lb,
            a: 220,
        }),
    );

    // Anchor 0: light leak center position (leak_x, leak_y)
    anchor.set_anchor_move_point(
        0,
        [ax, ay, 0.0],
        AnchorFlag::default(),
        move |_, anchor| {
            let nx = (anchor.x / w_f + 0.5).clamp(0.0, 1.0);
            let ny = (anchor.y / h_f + 0.5).clamp(0.0, 1.0);
            set_track_at_frame(anchor, "リーク位置X", nx, scene_frame, end_frame);
            set_track_at_frame(anchor, "リーク位置Y", ny, scene_frame, end_frame);
            Ok(())
        },
    );

    // Anchor 1: radius and rotation handle
    anchor.set_anchor_move_point(
        1,
        [hx, hy, 0.0],
        aviutl2::bitflag!(AnchorFlag {
            small_point: true,
        }),
        move |_, anchor| {
            let dx = anchor.x - ax;
            let dy = anchor.y - ay;
            let dist = (dx * dx + dy * dy).sqrt();
            let new_radius = (dist / min_dim).clamp(0.05, 1.0);
            let new_rot = dy.atan2(dx).to_degrees().rem_euclid(360.0);
            set_track_at_frame(anchor, "リーク半径", new_radius, scene_frame, end_frame);
            set_track_at_frame(anchor, "リーク回転", new_rot, scene_frame, end_frame);
            Ok(())
        },
    );
}

fn downsample_rgba_half(pixels: &[RgbaPixel], width: usize, height: usize) -> RgbImage {
    let hw = width.div_ceil(2);
    let hh = height.div_ceil(2);
    let mut out = RgbImage::new(hw as u32, hh as u32);
    out.as_mut()
        .par_chunks_exact_mut(hw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let sy0 = (y * 2).min(height - 1);
            let sy1 = (sy0 + 1).min(height - 1);
            let row0 = &pixels[sy0 * width..];
            let row1 = &pixels[sy1 * width..];
            for (x, dst) in row.chunks_exact_mut(3).enumerate() {
                let sx0 = (x * 2).min(width - 1);
                let sx1 = (sx0 + 1).min(width - 1);
                let p00 = row0[sx0];
                let p10 = row0[sx1];
                let p01 = row1[sx0];
                let p11 = row1[sx1];
                dst[0] = ((p00.r as u16 + p10.r as u16 + p01.r as u16 + p11.r as u16 + 2) >> 2)
                    as u8;
                dst[1] = ((p00.g as u16 + p10.g as u16 + p01.g as u16 + p11.g as u16 + 2) >> 2)
                    as u8;
                dst[2] = ((p00.b as u16 + p10.b as u16 + p01.b as u16 + p11.b as u16 + 2) >> 2)
                    as u8;
            }
        });
    out
}

#[aviutl2::plugin(FilterPlugin)]
struct FilmrFilter;

impl FilterPlugin for FilmrFilter {
    type Userdata = ();

    fn new(_info: AviUtl2Info) -> AnyResult<Self> {
        // filmr logs one INFO line per stage per frame; at INFO level
        // that floods AviUtl2's log. WARN in release builds, DEBUG
        // only in debug builds.
        let _ = aviutl2::tracing_subscriber::fmt()
            .with_max_level(if cfg!(debug_assertions) {
                aviutl2::tracing::Level::DEBUG
            } else {
                aviutl2::tracing::Level::WARN
            })
            .event_format(aviutl2::logger::AviUtl2Formatter)
            .with_writer(aviutl2::logger::AviUtl2LogWriter)
            .try_init();
        Ok(Self)
    }

    fn plugin_info(&self) -> FilterPluginTable {
        FilterPluginTable {
            name: "Filmr".to_string(),
            label: None,
            information: format!(
                "filmr {} (MIT) film simulation / v{} / aviutl2-rs / Fast: 1080p about 1.0s per frame (1/2 res about 0.25s), Accurate: about 2.9s",
                "0.13.2",
                env!("CARGO_PKG_VERSION"),
            ),
            flag: aviutl2::bitflag!(FilterPluginFlag {
                video: true,
                filter: true,
            }),
            config_items: FilterConfig::to_config_items(),
        }
    }

    fn proc_video(
        &self,
        config: &[aviutl2::filter::FilterConfigItem],
        video: &mut FilterProcVideo<Self::Userdata>,
    ) -> AnyResult<()> {
        let config: FilterConfig = config.to_struct();
        let width = video.video_object.width as usize;
        let height = video.video_object.height as usize;
        if width == 0 || height == 0 {
            return Ok(());
        }
        register_light_leak_anchors(video, &config, width, height);

        let strength = (config.strength as f32).clamp(0.0, 1.0);
        // Strength 0 means the output is the original frame, so skip
        // allocating buffers, copying pixels, and running the pipeline.
        if strength <= 0.0 {
            return Ok(());
        }

        let mut pixels: Vec<RgbaPixel> = vec![RgbaPixel::default(); width * height];
        video.get_image_data(&mut pixels);

        // No clone here: the GPU Fast path gates halation with a constant
        // flag (hal_params.w in run_gpu_pipeline), so a successful GPU
        // frame performs no FilmStock clone. The CPU path still needs the
        // strength-0 clone so HalationStage early-returns; it is built
        // lazily below, only when the CPU path is actually taken.
        let stock = config.stock.stock();
        let mut sim = SimulationConfig::default();
        sim.simulation_mode = match config.mode {
            SimModeChoice::Fast => SimulationMode::Fast,
            SimModeChoice::Accurate => SimulationMode::Accurate,
        };
        sim.saturation = config.saturation as f32;
        sim.warmth = config.warmth as f32;
        sim.enable_grain = config.grain;
        sim.auto_levels = config.auto_levels;
        sim.white_balance_mode = match config.white_balance {
            WbChoice::Auto => WhiteBalanceMode::Auto,
            WbChoice::Gray => WhiteBalanceMode::Gray,
            WbChoice::White => WhiteBalanceMode::White,
            WbChoice::Off => WhiteBalanceMode::Off,
        };
        sim.exposure_time = config.exposure as f32;
        sim.white_balance_strength = config.wb_strength as f32;
        // Hand shake and rotational blur default to 0 (off). They are
        // still-photo effects; at 1.0 every video frame gets the same
        // blur. Object motion and depth of field stay at 0: both need
        // a depth map, which AviUtl2 cannot provide.
        sim.motion_blur_amount = config.motion_blur as f32;
        sim.motion_blur_seed = 42;
        sim.object_motion_amount = 0.0;
        sim.dof_amount = 0.0;
        sim.rotational_blur_amount = config.rotational_blur as f32;
        sim.use_gpu = false;
        sim.light_leak = if config.light_leak {
            let (lr, lg, lb) = config.leak_color.to_rgb();
            let s2l = srgb_to_linear_lut();
            LightLeakConfig {
                enabled: true,
                leaks: vec![LightLeak {
                    position: (config.leak_x as f32, config.leak_y as f32),
                    color: [s2l[lr as usize], s2l[lg as usize], s2l[lb as usize]],
                    radius: config.leak_radius as f32,
                    intensity: config.leak_intensity as f32,
                    shape: config.leak_shape.shape(),
                    rotation: (config.leak_rotation as f32).to_radians(),
                    roughness: config.leak_roughness as f32,
                }],
            }
        } else {
            LightLeakConfig::default()
        };

        // Deterministic per-frame seed tied to object ID and frame number so
        // grain varies naturally frame-by-frame without flickering on redraws.
        let grain_seed = (video.object.frame as u64)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(video.object.id as u64);

        // Half resolution: downsample directly from RGBA to half-size RGB in
        // parallel, avoiding a full-resolution intermediate RgbImage allocation.
        let half_res = matches!(config.resolution, ResolutionChoice::Half);
        let proc_input = if half_res {
            downsample_rgba_half(&pixels, width, height)
        } else {
            let mut input = RgbImage::new(width as u32, height as u32);
            input
                .as_mut()
                .par_chunks_exact_mut(3)
                .zip(pixels.par_iter())
                .for_each(|(dst, p)| {
                    dst[0] = p.r;
                    dst[1] = p.g;
                    dst[2] = p.b;
                });
            input
        };

        let is_fast = matches!(config.mode, SimModeChoice::Fast);
        // Phase 2 GPU Fast path (compiled only when build.rs produced
        // valid ps_5_0 DXBC for all eleven shaders). On any GPU error, fall
        // back to the CPU path below; a failed GPU frame never breaks the
        // output. MTF and vignette are skipped in the GPU path (see the
        // Phase 2 notes above run_gpu_pipeline); Accurate mode always
        // uses CPU.
        #[cfg(filmr_gpu_shaders)]
        if is_fast {
            match run_gpu_pipeline(
                video, &config, &stock, &sim, grain_seed, &proc_input, width, height,
            ) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    aviutl2::tracing::warn!(
                        "filmr GPU Fast path failed ({e}); falling back to CPU path"
                    );
                }
            }
        }
        // CPU path stock (fallback or Accurate mode): halation off needs
        // the strength-0 clone so HalationStage early-returns. Built here
        // so the GPU Fast path above never clones.
        let cpu_stock: Arc<FilmStock> = if config.halation {
            Arc::clone(&stock)
        } else {
            let mut s = (*stock).clone();
            s.halation_strength = 0.0;
            Arc::new(s)
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if is_fast {
                process_fast(&proc_input, &cpu_stock, &sim, grain_seed)
            } else {
                // Compensate for filmr 0.13.2 AccurateDevelopStage bugs:
                // 1. B&W layer stacks only expose Green, making `acc_gray_avg = G/3`
                //    and underexposing B&W films by 3x.
                // 2. AccurateDevelopStage ignores `Gray`; map it to `Auto` (Gray-World).
                let mut acc_sim = sim.clone();
                if cpu_stock.grain_model.monochrome {
                    acc_sim.exposure_time *= 3.0;
                }
                if acc_sim.white_balance_mode == WhiteBalanceMode::Gray {
                    acc_sim.white_balance_mode = WhiteBalanceMode::Auto;
                } else if acc_sim.white_balance_mode == WhiteBalanceMode::White {
                    acc_sim.white_balance_mode = WhiteBalanceMode::Off;
                }
                process_image(&proc_input, &cpu_stock, &acc_sim)
            }
        }));
        let output = match result {
            Ok(out) => out,
            Err(_) => return Ok(()), // leave the frame unchanged
        };
        // Upscale back to full resolution when half-res was used.
        let output = if half_res {
            image::imageops::resize(
                &output,
                width as u32,
                height as u32,
                image::imageops::FilterType::Triangle,
            )
        } else {
            output
        };

        let out_raw = output.as_raw();
        if strength >= 1.0 {
            pixels
                .par_iter_mut()
                .zip(out_raw.par_chunks_exact(3))
                .for_each(|(p, src)| {
                    p.r = src[0];
                    p.g = src[1];
                    p.b = src[2];
                });
        } else {
            let inv = 1.0 - strength;
            pixels
                .par_iter_mut()
                .zip(out_raw.par_chunks_exact(3))
                .for_each(|(p, src)| {
                    p.r = (p.r as f32 * inv + src[0] as f32 * strength)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    p.g = (p.g as f32 * inv + src[1] as f32 * strength)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    p.b = (p.b as f32 * inv + src[2] as f32 * strength)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                });
        }
        video.set_image_data(&pixels, video.video_object.width, video.video_object.height);
        Ok(())
    }
}

aviutl2::register_filter_plugin!(FilmrFilter, unwind);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_texture_reuses_cached_allocation() {
        let a = grain_texture(32, 32, 1.0);
        let b = grain_texture(32, 32, 1.0);
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn log_exposure_clamps_non_positive_values() {
        let out = log_exposure([0.0, -1.0, 1.0]);
        assert_eq!(out, [-6.0, -6.0, 0.0]);
    }

    #[test]
    fn develop_constants_layout_matches_hlsl() {
        // 93 x float4 (28 single fields + 64 motion_traj + 1 grain field);
        // must match shaders/common.hlsl field-for-field.
        assert_eq!(std::mem::size_of::<DevelopConstants>(), 93 * 16);
        let film = find_stock("Kodak", "Portra 400");
        let mut sim = SimulationConfig::default();
        sim.exposure_time = 1.0;
        sim.saturation = 1.0;
        sim.enable_grain = true;
        // Phase 4: motion on, rotation on (amplitude 7.2 px at width 1920).
        sim.motion_blur_amount = 1.0;
        sim.motion_blur_seed = 42;
        sim.rotational_blur_amount = 0.5;
        let motion = motion_blur_params(&sim, 1920);
        let (m_eff, bw_w, is_bw, stack) = effective_spectral_matrix(&film, 1.0);
        let halation = HalationParams {
            threshold: 0.85,
            sigma: 0.015,
            strength: 0.17,
            tint: [1.0, 0.68, 0.48],
            enabled: true,
        };
        let c = build_develop_constants(
            &film,
            &sim,
            [1.0, 1.0, 1.0],
            m_eff,
            bw_w,
            is_bw,
            stack.inhibition,
            0.75,
            12345,
            64,
            48,
            64,
            48,
            Some((0.1, 0.9)),
            None,
            halation,
            Some(2.5),
            motion,
        );
        assert_eq!(c.levels_params[3], LUT_SIZE as f32);
        assert_eq!(c.d_range_and_strength[3], 0.75);
        assert!((c.levels_params[2] - 1.0 / 0.8).abs() < 1e-6);
        assert_eq!(c.inh_row0[3], 1.0); // grain enabled
        assert!(c.inh_row1[3] > 0.0); // grain_alpha_1500
        assert_eq!(c.dims_and_grain[0], 64.0);
        assert_eq!(c.dims_and_grain[1], 48.0);
        assert_eq!(c.grain_params[2], (64 * 48) as f32);
        assert_eq!(c.grain_params[1], (12345 % (64 * 48)) as f32);
        assert!(c.m_eff_row0[0].is_finite() && c.m_eff_row1[1].is_finite());
        assert!(c.hd_gamma[0] > 0.0 && c.hd_log_e0.iter().all(|v| v.is_finite()));
        // Phase 2: no leak -> disabled; halation params pass through.
        assert_eq!(c.leak_pos_radius[3], 0.0);
        assert_eq!(c.hal_params, [0.85, 0.015, 0.17, 1.0]);
        assert_eq!(c.hal_tint, [1.0, 0.68, 0.48, 0.0]);
        // Phase 3: scatter sigma passes through with the enabled flag.
        assert_eq!(c.scatter_params, [2.5, 1.0, 0.0, 0.0]);
        // Phase 4: motion flags and max angle pass through; the
        // trajectory is the CPU stage's 64 points (same seed, same
        // amplitude), with weights summing to 1.
        assert_eq!(c.motion_params, [1.0, 1.0, 0.015, 0.0]);
        let amplitude = (1920.0f32 / 4000.0) * 15.0 * 1.0;
        let expected_traj = ShakeTrajectory::generate(amplitude, 64, 42).points;
        assert_eq!(
            [
                c.motion_traj[0][0],
                c.motion_traj[0][1],
                c.motion_traj[0][2]
            ],
            [expected_traj[0].0, expected_traj[0].1, expected_traj[0].2]
        );
        let wsum: f32 = c.motion_traj.iter().map(|p| p[2]).sum();
        assert!((wsum - 1.0).abs() < 1e-5, "trajectory weights sum to {wsum}");
        // Item 5: grain is full-resolution (here full == proc, 64x48).
        assert_eq!(c.grain_full_params[0], 64.0);
        assert_eq!(c.grain_full_params[1], 48.0);
        assert!(
            (c.grain_full_params[2]
                - grain_texture_std(grain_sigma_for(&film, 64)))
            .abs()
                < 1e-6
        );
        // Item 9: every field's byte offset, so a Rust/HLSL field-order
        // swap is caught even when the total size still matches.
        assert_eq!(std::mem::offset_of!(DevelopConstants, wb_gain_and_exposure), 0);
        assert_eq!(std::mem::offset_of!(DevelopConstants, d_min_and_sat), 16);
        assert_eq!(std::mem::offset_of!(DevelopConstants, d_range_and_strength), 32);
        assert_eq!(std::mem::offset_of!(DevelopConstants, m_eff_row0), 48);
        assert_eq!(std::mem::offset_of!(DevelopConstants, m_eff_row1), 64);
        assert_eq!(std::mem::offset_of!(DevelopConstants, m_eff_row2), 80);
        assert_eq!(std::mem::offset_of!(DevelopConstants, bw_w_and_is_bw), 96);
        assert_eq!(std::mem::offset_of!(DevelopConstants, inh_row0), 112);
        assert_eq!(std::mem::offset_of!(DevelopConstants, inh_row1), 128);
        assert_eq!(std::mem::offset_of!(DevelopConstants, inh_row2), 144);
        assert_eq!(std::mem::offset_of!(DevelopConstants, grain_params), 160);
        assert_eq!(std::mem::offset_of!(DevelopConstants, levels_params), 176);
        assert_eq!(std::mem::offset_of!(DevelopConstants, hd_gamma), 192);
        assert_eq!(std::mem::offset_of!(DevelopConstants, hd_log_e0), 208);
        assert_eq!(std::mem::offset_of!(DevelopConstants, cm_row0), 224);
        assert_eq!(std::mem::offset_of!(DevelopConstants, cm_row1), 240);
        assert_eq!(std::mem::offset_of!(DevelopConstants, cm_row2), 256);
        assert_eq!(std::mem::offset_of!(DevelopConstants, dims_and_grain), 272);
        assert_eq!(std::mem::offset_of!(DevelopConstants, leak_pos_radius), 288);
        assert_eq!(std::mem::offset_of!(DevelopConstants, leak_rot_rough), 304);
        assert_eq!(std::mem::offset_of!(DevelopConstants, leak_shape), 320);
        assert_eq!(std::mem::offset_of!(DevelopConstants, leak_outer), 336);
        assert_eq!(std::mem::offset_of!(DevelopConstants, leak_mid), 352);
        assert_eq!(std::mem::offset_of!(DevelopConstants, leak_core), 368);
        assert_eq!(std::mem::offset_of!(DevelopConstants, hal_params), 384);
        assert_eq!(std::mem::offset_of!(DevelopConstants, hal_tint), 400);
        assert_eq!(std::mem::offset_of!(DevelopConstants, scatter_params), 416);
        assert_eq!(std::mem::offset_of!(DevelopConstants, motion_params), 432);
        assert_eq!(std::mem::offset_of!(DevelopConstants, motion_traj), 448);
        assert_eq!(std::mem::offset_of!(DevelopConstants, grain_full_params), 1472);
        // Item 9: the HLSL cbuffer field order must match the Rust
        // struct field order, read from the shader source itself.
        let hlsl = include_str!("../shaders/common.hlsl");
        let mut hlsl_fields: Vec<String> = Vec::new();
        let mut in_cbuffer = false;
        for line in hlsl.lines() {
            let t = line.trim();
            if t.starts_with("cbuffer") {
                in_cbuffer = true;
                continue;
            }
            if in_cbuffer {
                if t.starts_with("};") {
                    break;
                }
                if let Some(rest) = t.strip_prefix("float4 ") {
                    let name = rest
                        .split(|ch: char| ch == '[' || ch == ';' || ch == ' ')
                        .next()
                        .unwrap();
                    hlsl_fields.push(name.to_string());
                }
            }
        }
        let rust_fields = [
            "wb_gain_and_exposure",
            "d_min_and_sat",
            "d_range_and_strength",
            "m_eff_row0",
            "m_eff_row1",
            "m_eff_row2",
            "bw_w_and_is_bw",
            "inh_row0",
            "inh_row1",
            "inh_row2",
            "grain_params",
            "levels_params",
            "hd_gamma",
            "hd_log_e0",
            "cm_row0",
            "cm_row1",
            "cm_row2",
            "dims_and_grain",
            "leak_pos_radius",
            "leak_rot_rough",
            "leak_shape",
            "leak_outer",
            "leak_mid",
            "leak_core",
            "hal_params",
            "hal_tint",
            "scatter_params",
            "motion_params",
            "motion_traj",
            "grain_full_params",
        ];
        assert_eq!(hlsl_fields, rust_fields, "HLSL cbuffer order != Rust struct order");
    }

    #[test]
    fn leak_color_ramp_matches_cpu_formula() {
        // Base [1.0, 0.5, 0.25]: outer/mid/core from the formulas shared
        // with apply_filmic_light_leak.
        let (outer, mid, core) = leak_color_ramp([1.0, 0.5, 0.25]);
        assert_eq!(outer, [1.15, 0.1625, 0.028125]);
        assert_eq!(mid, [1.0, 0.5, 0.25]);
        assert_eq!(core, [1.15, 0.775, 0.5125]);
    }

    #[test]
    fn develop_constants_leak_and_halation_flags() {
        let film = find_stock("Kodak", "Portra 400");
        let sim = SimulationConfig::default();
        let (m_eff, bw_w, is_bw, stack) = effective_spectral_matrix(&film, 1.0);
        let leak = LightLeak {
            position: (0.85, 0.15),
            color: [1.0, 0.4, 0.1],
            radius: 0.3,
            intensity: 1.0,
            shape: LightLeakShape::Plasma,
            rotation: 25.0f32.to_radians(),
            roughness: 0.55,
        };
        let halation = HalationParams {
            threshold: 0.85,
            sigma: 0.015,
            strength: 0.0,
            tint: [1.0, 0.68, 0.48],
            enabled: false,
        };
        let c = build_develop_constants(
            &film,
            &sim,
            [1.0, 1.0, 1.0],
            m_eff,
            bw_w,
            is_bw,
            stack.inhibition,
            1.0,
            0,
            64,
            48,
            64,
            48,
            None,
            Some(&leak),
            halation,
            None,
            motion_blur_params(&sim, 64),
        );
        // Radius in proc pixels: 0.3 * min(64, 48) = 14.4. The f32 product
        // 0.3 * 48.0 is 14.400001, one ulp from the 14.4 literal, so
        // compare with a tolerance instead of exact equality.
        assert!((c.leak_pos_radius[0] - 0.85).abs() < 1e-6);
        assert!((c.leak_pos_radius[1] - 0.15).abs() < 1e-6);
        assert!((c.leak_pos_radius[2] - 14.4).abs() < 1e-4);
        assert_eq!(c.leak_pos_radius[3], 1.0);
        assert_eq!(c.leak_shape[0], 3.0); // Plasma
        assert!((c.leak_rot_rough[0] - 25.0f32.to_radians().sin()).abs() < 1e-6);
        assert!((c.leak_rot_rough[1] - 25.0f32.to_radians().cos()).abs() < 1e-6);
        assert_eq!(c.leak_rot_rough[2], 0.55);
        assert_eq!(c.leak_rot_rough[3], 1.0);
        assert_eq!(c.leak_mid, [1.0, 0.4, 0.1, 0.0]);
        // Halation disabled: passes are skipped, flag is 0.
        assert_eq!(c.hal_params[3], 0.0);
        assert_eq!(c.hal_params[0], 0.85);
        // Phase 3: no scatter -> disabled.
        assert_eq!(c.scatter_params, [0.0, 0.0, 0.0, 0.0]);
        // Phase 4: default sim has both motion amounts at 0 -> disabled.
        assert_eq!(c.motion_params, [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn motion_blur_params_match_cpu_thresholds() {
        // Amplitude = (width / 4000) * 15 * amount; the CPU stage
        // returns early below 0.3 px, so the GPU pass must skip too.
        let mut sim = SimulationConfig::default();
        sim.motion_blur_seed = 42;
        // Width 1920, amount 1.0 -> amplitude 7.2 px: motion on.
        sim.motion_blur_amount = 1.0;
        sim.rotational_blur_amount = 0.0;
        let m = motion_blur_params(&sim, 1920);
        assert!(m.motion_enabled);
        assert!(!m.rot_enabled);
        assert!((m.max_angle - 0.0).abs() < 1e-9);
        // Width 1920, amount 0.01 -> amplitude 0.072 px: motion off.
        sim.motion_blur_amount = 0.01;
        let m = motion_blur_params(&sim, 1920);
        assert!(!m.motion_enabled);
        // Width 64, amount 1.0 -> amplitude 0.24 px: motion off.
        sim.motion_blur_amount = 1.0;
        let m = motion_blur_params(&sim, 64);
        assert!(!m.motion_enabled);
        // Rotation: amount 0.5 -> max angle 0.015 rad, motion off.
        sim.motion_blur_amount = 0.0;
        sim.rotational_blur_amount = 0.5;
        let m = motion_blur_params(&sim, 1920);
        assert!(!m.motion_enabled);
        assert!(m.rot_enabled);
        assert!((m.max_angle - 0.015).abs() < 1e-9);
        // Both off.
        sim.rotational_blur_amount = 0.0;
        let m = motion_blur_params(&sim, 1920);
        assert!(!m.motion_enabled && !m.rot_enabled);
    }

    #[test]
    fn motion_trajectory_matches_cpu_generation() {
        // The GPU trajectory must be exactly the CPU stage's points:
        // same generator, same amplitude, same seed. Any divergence
        // here would make the GPU hand shake differ from the CPU one.
        let mut sim = SimulationConfig::default();
        sim.motion_blur_amount = 1.0;
        sim.motion_blur_seed = 42;
        let m = motion_blur_params(&sim, 1920);
        let amplitude = (1920.0f32 / 4000.0) * 15.0 * 1.0;
        let expected = ShakeTrajectory::generate(amplitude, 64, 42).points;
        assert_eq!(m.traj.len(), 64);
        for (i, (got, exp)) in m.traj.iter().zip(expected.iter()).enumerate() {
            assert_eq!(*got, *exp, "trajectory point {i} differs");
        }
        let wsum: f32 = m.traj.iter().map(|p| p.2).sum();
        assert!((wsum - 1.0).abs() < 1e-5, "weights sum to {wsum}");
    }

    #[test]
    fn output_lut_all_stocks_finite() {
        for stock in all_stocks().iter() {
            let lut = build_output_lut(stock);
            assert_eq!(lut.len(), LUT_SIZE * LUT_SIZE * LUT_SIZE * 8);
            for chunk in lut.chunks_exact(2) {
                let v =
                    half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                assert!(
                    v.is_finite(),
                    "{} {} non-finite LUT value: {v}",
                    stock.manufacturer,
                    stock.name
                );
            }
        }
    }

    #[test]
    fn lut_density_conversion_matches_create_output_image() {
        // Spot-check density_to_linear_rgb against the CPU path it replaces:
        // a uniform density image through create_output_image (saturation 1,
        // vignette 0, no auto levels, no grain) must agree with the LUT
        // conversion within u8 quantization.
        let stock = find_stock("Kodak", "Portra 400");
        let mut stock_nv = (*stock).clone();
        stock_nv.vignette_strength = 0.0;
        let mut sim = SimulationConfig::default();
        sim.enable_grain = false;
        sim.auto_levels = false;
        sim.saturation = 1.0;
        let ctx = PipelineContext {
            film: &stock_nv,
            config: &sim,
            depth_map: None,
        };
        for d in [[0.2, 0.5, 0.9], [0.8, 0.4, 0.3], [1.2, 1.0, 0.6]] {
            let mut img: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
                image::ImageBuffer::new(4, 4);
            for p in img.pixels_mut() {
                *p = Rgb(d);
            }
            let out = create_output_image(&img, &ctx);
            let px = out.get_pixel(0, 0).0;
            let got = [
                physics::srgb_to_linear(px[0] as f32 / 255.0),
                physics::srgb_to_linear(px[1] as f32 / 255.0),
                physics::srgb_to_linear(px[2] as f32 / 255.0),
            ];
            let expected = density_to_linear_rgb(&stock_nv, d);
            for c in 0..3 {
                assert!(
                    (got[c] - expected[c]).abs() < 0.02,
                    "density {d:?} channel {c}: CPU {got:?} vs LUT fn {expected:?}"
                );
            }
        }
    }

    #[test]
    fn auto_levels_percentiles_match_cpu_formula() {
        // 1000 samples, luminances 0..1: p1 ~ 0.01, p99 ~ 0.99.
        let mut buf = Vec::with_capacity(3000);
        for i in 0..1000 {
            let v = i as f32 / 999.0;
            buf.extend_from_slice(&[v, v, v]);
        }
        let (lo, hi) = auto_levels_from_linear(&buf);
        assert!((lo - 0.01 * 0.4).abs() < 0.01, "lo={lo}");
        assert!((hi - (0.99 + 0.6 * 0.01)).abs() < 0.01, "hi={hi}");
    }

    #[test]
    fn all_stocks_loads_presets() {
        assert!(all_stocks().len() >= 57);
    }

    #[test]
    fn filter_config_round_trip() {
        let items = FilterConfig::to_config_items();
        let cfg = FilterConfig::from_config_items(&items);
        assert_eq!(cfg.stock, FilmStockChoice::Portra400);
        assert!(!cfg.light_leak);
    }

    #[test]
    fn all_stocks_mid_gray_consistency() {
        let mut img = RgbImage::new(8, 8);
        for p in img.pixels_mut() {
            // 18% linear gray corresponds to sRGB ~118.
            *p = Rgb([118, 118, 118]);
        }
        let mut sim = SimulationConfig::default();
        sim.enable_grain = false;
        sim.motion_blur_amount = 0.0;
        sim.white_balance_mode = WhiteBalanceMode::Off;
        for stock in all_stocks().iter() {
            let fast = process_fast(&img, stock, &sim, 0);
            let fg = fast.get_pixel(4, 4).0;
            assert!(
                (85..=135).contains(&fg[0])
                    && (85..=135).contains(&fg[1])
                    && (85..=135).contains(&fg[2]),
                "{} {} fast mid-gray out of range: {:?}",
                stock.manufacturer,
                stock.name,
                fg
            );
            let mut acc_sim = sim.clone();
            if stock.grain_model.monochrome {
                acc_sim.exposure_time *= 3.0;
            }
            let acc = process_image(&img, stock, &acc_sim);
            let ag = acc.get_pixel(4, 4).0;
            assert!(
                (85..=135).contains(&ag[0])
                    && (85..=135).contains(&ag[1])
                    && (85..=135).contains(&ag[2]),
                "{} {} accurate mid-gray out of range: {:?}",
                stock.manufacturer,
                stock.name,
                ag
            );
            let diff = fg[0].abs_diff(ag[0]).max(fg[1].abs_diff(ag[1])).max(fg[2].abs_diff(ag[2]));
            assert!(
                diff <= 15,
                "{} {} fast/accurate divergence too large: fast={:?} acc={:?}",
                stock.manufacturer,
                stock.name,
                fg,
                ag
            );
        }
    }

    #[test]
    fn downsample_rgba_half_averages_pixels() {
        let pixels = vec![
            RgbaPixel { r: 100, g: 0, b: 0, a: 255 },
            RgbaPixel { r: 200, g: 0, b: 0, a: 255 },
            RgbaPixel { r: 100, g: 0, b: 0, a: 255 },
            RgbaPixel { r: 200, g: 0, b: 0, a: 255 },
        ];
        let half = downsample_rgba_half(&pixels, 2, 2);
        assert_eq!(half.width(), 1);
        assert_eq!(half.height(), 1);
        assert_eq!(half.get_pixel(0, 0).0, [150, 0, 0]);
    }

    #[test]
    fn downsample_rgba_half_includes_odd_edge() {
        // 5x3 image where only the last column/row is bright.
        let mut pixels = vec![RgbaPixel { r: 0, g: 0, b: 0, a: 255 }; 5 * 3];
        pixels[4] = RgbaPixel { r: 200, g: 0, b: 0, a: 255 };
        pixels[2 * 5 + 4] = RgbaPixel { r: 0, g: 200, b: 0, a: 255 };
        let half = downsample_rgba_half(&pixels, 5, 3);
        assert_eq!(half.width(), 3);
        assert_eq!(half.height(), 2);
        assert!(half.get_pixel(2, 0).0[0] > 0);
        assert!(half.get_pixel(2, 1).0[1] > 0);
    }

    #[test]
    fn all_57_stock_choices_map_to_distinct_stocks() {
        let mut items = FilterConfig::to_config_items();
        let count = match &items[0] {
            aviutl2::filter::FilterConfigItem::Select(s) => s.items.len(),
            _ => panic!("expected stock select at index 0"),
        };
        assert_eq!(count, 57);
        let mut seen = std::collections::HashSet::new();
        for idx in 0..count {
            let val = match &items[0] {
                aviutl2::filter::FilterConfigItem::Select(s) => s.items[idx].value,
                _ => unreachable!(),
            };
            if let aviutl2::filter::FilterConfigItem::Select(s) = &mut items[0] {
                s.value = val;
            }
            let cfg = FilterConfig::from_config_items(&items);
            let stock = cfg.stock.stock();
            assert!(
                seen.insert((stock.manufacturer.clone(), stock.name.clone())),
                "duplicate or fallback stock for choice index {}: {} {}",
                idx,
                stock.manufacturer,
                stock.name
            );
        }
        assert_eq!(seen.len(), 57);
    }

    #[test]
    fn nearest_keyframe_index_selects_closest_section() {
        // 2 sections (start=10, mid=50, end=100) -> 3 keyframe points: [10, 50, 100]
        assert_eq!(nearest_keyframe_index(&[10, 50], 100, 10, 3), 0);
        assert_eq!(nearest_keyframe_index(&[10, 50], 100, 29, 3), 0);
        assert_eq!(nearest_keyframe_index(&[10, 50], 100, 35, 3), 1);
        assert_eq!(nearest_keyframe_index(&[10, 50], 100, 50, 3), 1);
        assert_eq!(nearest_keyframe_index(&[10, 50], 100, 80, 3), 2);
        assert_eq!(nearest_keyframe_index(&[10, 50], 100, 100, 3), 2);
        assert_eq!(nearest_keyframe_index(&[10], 100, 50, 1), 0);
    }

    #[test]
    fn wb_gains_clamped_on_monochromatic_image() {
        let mut img: image::ImageBuffer<Rgb<f32>, Vec<f32>> = image::ImageBuffer::new(4, 4);
        for p in img.pixels_mut() {
            *p = Rgb([1.0, 0.0, 0.0]);
        }
        let mut sim = SimulationConfig::default();
        sim.white_balance_strength = 1.0;
        sim.warmth = 0.0;
        for mode in [
            WhiteBalanceMode::Auto,
            WhiteBalanceMode::Gray,
            WhiteBalanceMode::White,
        ] {
            sim.white_balance_mode = mode;
            let gains = compute_wb_gains(&img, &sim);
            for g in gains {
                assert!(g.is_finite() && (0.25..=4.0).contains(&g), "unclamped gain: {g}");
            }
        }
    }

    /// Exact box-average downsample of a float RGB image to the 64x36
    /// stat texture, mirroring what the Pass 4/7 shader approximates
    /// with 16x16 taps per stat texel.
    fn box_downsample_stat(img: &image::ImageBuffer<Rgb<f32>, Vec<f32>>) -> Vec<f32> {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut out = Vec::with_capacity(STAT_WIDTH as usize * STAT_HEIGHT as usize * 3);
        for sy in 0..STAT_HEIGHT as usize {
            for sx in 0..STAT_WIDTH as usize {
                let x0 = sx * w / STAT_WIDTH as usize;
                let x1 = ((sx + 1) * w / STAT_WIDTH as usize).max(x0 + 1);
                let y0 = sy * h / STAT_HEIGHT as usize;
                let y1 = ((sy + 1) * h / STAT_HEIGHT as usize).max(y0 + 1);
                let mut acc = [0.0f32; 3];
                let mut n = 0.0f32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = img.get_pixel(x as u32, y as u32).0;
                        acc[0] += p[0];
                        acc[1] += p[1];
                        acc[2] += p[2];
                        n += 1.0;
                    }
                }
                out.push(acc[0] / n);
                out.push(acc[1] / n);
                out.push(acc[2] / n);
            }
        }
        out
    }

    /// Bilinear sample of a float RGB image at continuous pixel
    /// coordinates (DirectX convention: texel centres at integer+0.5),
    /// with edge clamping like the shader's Clamp sampler.
    fn bilinear_sample(img: &image::ImageBuffer<Rgb<f32>, Vec<f32>>, x: f32, y: f32) -> [f32; 3] {
        let (w, h) = (img.width() as f32, img.height() as f32);
        let x = x.clamp(0.0, w - 1.0);
        let y = y.clamp(0.0, h - 1.0);
        let (x0, y0) = (x.floor(), y.floor());
        let (x1, y1) = ((x0 + 1.0).min(w - 1.0), (y0 + 1.0).min(h - 1.0));
        let (fx, fy) = (x - x0, y - y0);
        let mut out = [0.0f32; 3];
        for (sx, sy, wgt) in [
            (x0, y0, (1.0 - fx) * (1.0 - fy)),
            (x1, y0, fx * (1.0 - fy)),
            (x0, y1, (1.0 - fx) * fy),
            (x1, y1, fx * fy),
        ] {
            let p = img.get_pixel(sx as u32, sy as u32).0;
            for c in 0..3 {
                out[c] += p[c] * wgt;
            }
        }
        out
    }

    /// Rust model of `ps_downsample_stat.hlsl` (TAPS 16): for each stat
    /// texel, 16x16 bilinear taps spread over the block footprint, on
    /// the 8-bit-quantized source the shader actually sees (the
    /// intermediate buffer stores Linear values as u8, clipping above
    /// 1.0). This models the shader; `box_downsample_stat` is the exact
    /// box average it approximates.
    fn shader_stat_downsample(img: &image::ImageBuffer<Rgb<f32>, Vec<f32>>) -> Vec<f32> {
        const TAPS: usize = 16;
        let (w, h) = (img.width() as f32, img.height() as f32);
        let mut q: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
            image::ImageBuffer::new(img.width(), img.height());
        for (dst, src) in q.pixels_mut().zip(img.pixels()) {
            *dst = Rgb([
                (src[0].clamp(0.0, 1.0) * 255.0).round() / 255.0,
                (src[1].clamp(0.0, 1.0) * 255.0).round() / 255.0,
                (src[2].clamp(0.0, 1.0) * 255.0).round() / 255.0,
            ]);
        }
        let mut out = Vec::with_capacity(STAT_WIDTH as usize * STAT_HEIGHT as usize * 3);
        for sy in 0..STAT_HEIGHT as usize {
            for sx in 0..STAT_WIDTH as usize {
                let mut acc = [0.0f32; 3];
                for j in 0..TAPS {
                    for i in 0..TAPS {
                        // Shader: suv = uv + frac * footprint * texel,
                        // uv = stat texel centre, frac = (i+0.5)/TAPS - 0.5.
                        let fx = (i as f32 + 0.5) / TAPS as f32 - 0.5;
                        let fy = (j as f32 + 0.5) / TAPS as f32 - 0.5;
                        let px = (sx as f32 + 0.5 + fx) * (w / STAT_WIDTH as f32) - 0.5;
                        let py = (sy as f32 + 0.5 + fy) * (h / STAT_HEIGHT as f32) - 0.5;
                        let smp = bilinear_sample(&q, px, py);
                        for c in 0..3 {
                            acc[c] += smp[c];
                        }
                    }
                }
                for c in 0..3 {
                    out.push(acc[c] / (TAPS * TAPS) as f32);
                }
            }
        }
        out
    }

    #[test]
    fn wb_gains_stat_downsample_matches_full_res() {
        // Smooth analytic image: R varies with x, G with y, B constant,
        // plus a large bright quadrant so the White top-5% is interior
        // blocks, not boundary mixes. The gains from the shader model
        // (16x16 taps + 8-bit quantization) must track the
        // full-resolution gains; the tolerances are per mode (Auto is a
        // plain mean, Gray a trimmed mean, White a top-5% mean). The
        // Measured max deviations on this image (same helper code run
        // standalone): Auto 0.0004, Gray 0.0002 (relative), White 0.0 --
        // the old tolerances (Auto 0.05, Gray 10%, White 25%) were
        // 100x looser than the measured error, so they are tightened
        // here to Auto 0.01, Gray 2%, White 5%, still ~25x headroom.
        let (w, h) = (192, 108);
        let mut img: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
            image::ImageBuffer::new(w, h);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let (mut r, mut g, mut b) = (
                0.2 + 0.6 * (x as f32 / w as f32),
                0.2 + 0.6 * (y as f32 / h as f32),
                0.4,
            );
            if x >= w / 2 && y < h / 2 {
                r = 1.0;
                g = 1.0;
                b = 1.0;
            }
            *p = Rgb([r, g, b]);
        }
        // The 16x16-tap model must stay close to the exact box average.
        let stat = shader_stat_downsample(&img);
        let stat_box = box_downsample_stat(&img);
        let mut worst_model = 0.0f32;
        for (a, b) in stat.iter().zip(stat_box.iter()) {
            worst_model = worst_model.max((a - b).abs());
        }
        eprintln!("stat model vs exact box average: worst {worst_model}");
        // Measured worst deviation on this image is 0.048, from the
        // bilinear taps spilling ~0.4 px past the block edge at the sharp
        // bright-quadrant boundary (the shader has the same spill); the
        // bound below keeps headroom over the measured value.
        assert!(worst_model < 0.06, "16x16-tap model deviates {worst_model} from box average");
        let mut sim = SimulationConfig::default();
        sim.white_balance_strength = 1.0;
        sim.warmth = 0.0;
        for (mode, mode_name) in [
            (WhiteBalanceMode::Auto, "Auto"),
            (WhiteBalanceMode::Gray, "Gray"),
            (WhiteBalanceMode::White, "White"),
        ] {
            sim.white_balance_mode = mode;
            let full = compute_wb_gains(&img, &sim);
            let from_stat = wb_gains_from_rgb(&stat, mode, 1.0, 0.0);
            let mut worst = 0.0f32;
            for (i, (f, s)) in full.iter().zip(from_stat.iter()).enumerate() {
                let tol = match mode {
                    WhiteBalanceMode::Auto => 0.01,
                    WhiteBalanceMode::Gray => 0.02 * f.max(0.25),
                    WhiteBalanceMode::White => 0.05 * f.max(0.25),
                    WhiteBalanceMode::Off => 0.0,
                };
                worst = worst.max((f - s).abs());
                assert!(
                    (f - s).abs() <= tol,
                    "{mode_name} channel {i}: full-res gain {f} vs stat gain {s} (tol {tol})"
                );
            }
            eprintln!("{mode_name} full-vs-stat worst gain deviation: {worst}");
        }
    }

    #[test]
    fn scatter_sigma_px_matches_cpu_condition() {
        // Every stock at 1920 wide: the helper's enable decision and
        // value must match the condition matrix_develop applies inline,
        // computed here from the same layer stack. All 57 stocks are
        // None here: their scatter_um is 0.039-0.780 um (measured over
        // all 57 stocks; max is Polaroid 600 Color), so sigma_px is
        // 0.0021-0.0416 at 1920 wide, far below the 0.3 threshold and
        // Pass 5 never
        // runs at this width. The Some branch is covered by
        // scatter_sigma_px_some_branch_matches_cpu_condition below.
        for stock in all_stocks().iter() {
            let (_, _, _, stack) = effective_spectral_matrix(stock, 1.0);
            let scatter_um: f32 = stack
                .layers
                .iter()
                .map(|l| l.thickness_um * l.scattering)
                .sum();
            let expected = if scatter_um > 0.0 {
                let sigma = scatter_um * (1920.0 / 36_000.0);
                if sigma > 0.3 {
                    Some(sigma)
                } else {
                    None
                }
            } else {
                None
            };
            assert_eq!(
                scatter_sigma_px(&stack, 1920),
                expected,
                "{} {}",
                stock.manufacturer,
                stock.name
            );
        }
    }

    #[test]
    fn scatter_sigma_px_some_branch_matches_cpu_condition() {
        // (a) Wide frame: at width 40000 the largest-scatter stocks
        // cross the 0.3 threshold, so the Some branch is exercised with
        // the same inline condition as the CPU path.
        let mut any_some = false;
        for stock in all_stocks().iter() {
            let (_, _, _, stack) = effective_spectral_matrix(stock, 1.0);
            let scatter_um: f32 = stack
                .layers
                .iter()
                .map(|l| l.thickness_um * l.scattering)
                .sum();
            let expected = if scatter_um > 0.0 {
                let sigma = scatter_um * (40_000.0 / 36_000.0);
                if sigma > 0.3 {
                    Some(sigma)
                } else {
                    None
                }
            } else {
                None
            };
            let got = scatter_sigma_px(&stack, 40_000);
            assert_eq!(got, expected, "{} {}", stock.manufacturer, stock.name);
            if got.is_some() {
                any_some = true;
            }
        }
        assert!(any_some, "no stock enables scatter even at width 40000");
        // (b) Synthetic stack: raise one layer's scattering so the
        // threshold is crossed at 1920 wide, and check the boundary.
        // Base stack scatter_um is ~0.5 um; adding a 20 um x 0.5 layer
        // gives ~10.5 um -> sigma_px ~0.56 (Some), while a 1 um x 0.1
        // layer adds ~0.1 um -> sigma_px ~0.03 (None). The CPU
        // threshold condition itself is unchanged.
        let portra = find_stock("Kodak", "Portra 400");
        let (_, _, _, base) = effective_spectral_matrix(&portra, 1.0);
        let mut stack: FilmLayerStack = base.into_owned();
        stack.layers[0].thickness_um = 20.0;
        stack.layers[0].scattering = 0.5;
        let scatter_um: f32 = stack
            .layers
            .iter()
            .map(|l| l.thickness_um * l.scattering)
            .sum();
        let expected_sigma = scatter_um * (1920.0 / 36_000.0);
        assert!(expected_sigma > 0.3, "synthetic sigma {expected_sigma} did not cross 0.3");
        assert_eq!(scatter_sigma_px(&stack, 1920), Some(expected_sigma));
        stack.layers[0].thickness_um = 1.0;
        stack.layers[0].scattering = 0.1;
        let scatter_um: f32 = stack
            .layers
            .iter()
            .map(|l| l.thickness_um * l.scattering)
            .sum();
        assert!(scatter_um * (1920.0 / 36_000.0) <= 0.3);
        assert_eq!(scatter_sigma_px(&stack, 1920), None);
    }

    #[test]
    fn blur_kernel_effective_sigmas_match_formulas() {
        // CPU 3x box blur effective sigma (see blur_common.hlsl and
        // box_blur_effective_sigma): the radius clamps to >= 1, so
        // sigma 0.5 and 1.0 both give 1.414, not ~0.94 * sigma.
        for (sigma, expected) in [
            (0.5, 1.4142135),
            (1.0, 1.4142135),
            (2.5, 2.4494897),
            (5.0, 4.472136),
        ] {
            assert!(
                (box_blur_effective_sigma(sigma) - expected).abs() < 1e-4,
                "sigma {sigma}: cpu effective {}",
                box_blur_effective_sigma(sigma)
            );
        }
        // GPU 9-tap Gaussian kernel (blur_common.hlsl): weights
        // exp(-0.125 i^2) at step sigma/2; its effective sigma (second
        // moment of the discrete kernel) is ~0.926 * sigma.
        for sigma in [0.5f32, 1.0, 2.5, 5.0, 28.8] {
            let step = sigma * 0.5;
            let mut wsum = 1.0f64;
            let mut m2 = 0.0f64;
            for i in 1..=4 {
                let w = (-0.125 * (i * i) as f64).exp();
                wsum += 2.0 * w;
                m2 += 2.0 * w * (step as f64 * i as f64).powi(2);
            }
            let eff = (m2 / wsum).sqrt() as f32;
            assert!(
                (eff / sigma - 0.9258).abs() < 0.002,
                "sigma {sigma}: gpu effective sigma {eff}"
            );
        }
    }

    #[test]
    fn filmic_light_leak_modifies_buffer_only_when_enabled() {
        let mut buf: image::ImageBuffer<Rgb<f32>, Vec<f32>> = image::ImageBuffer::new(16, 16);
        let mut cfg = LightLeakConfig {
            enabled: false,
            leaks: vec![LightLeak {
                position: (0.5, 0.5),
                color: [1.0, 0.4, 0.1],
                radius: 0.4,
                intensity: 1.0,
                shape: LightLeakShape::Organic,
                rotation: 0.3,
                roughness: 0.5,
            }],
        };
        apply_filmic_light_leak(&mut buf, &cfg);
        assert!(buf.as_raw().iter().all(|&v| v == 0.0));

        cfg.enabled = true;
        apply_filmic_light_leak(&mut buf, &cfg);
        assert!(buf.get_pixel(8, 8).0[0] > 0.1);
    }

    #[test]
    fn grain_random_offsets_distinct_at_representative_resolutions() {
        // The old shader reduced the flat offsets with mod 256 in UV
        // space, which is 0 for R/G/B at 1920x1080, 1280x720, 3840x2160
        // and 640x360 (n/3, 2n/3, n/6 all multiples of 256 there).
        for (w, h) in [(1920, 1080), (1280, 720), (3840, 2160), (640, 360)] {
            let n = (w * h) as u64;
            assert_eq!((n / 3) % 256, 0, "{w}x{h}: old shader would collapse R");
            assert_eq!((2 * n / 3) % 256, 0, "{w}x{h}: old shader would collapse G");
            assert_eq!((n / 6) % 256, 0, "{w}x{h}: old shader would collapse B");
        }
        // The 2D split (mod 65536, then x/y texel offsets) keeps the
        // shared/R/G/B offsets distinct at every representative
        // resolution, for several per-frame seeds.
        for (w, h) in [
            (1920, 1080),
            (1280, 720),
            (3840, 2160),
            (640, 360),
            (960, 540),
            (854, 480),
        ] {
            let n = (w * h) as u64;
            for off in [0u64, 1, 12345, n / 2, n - 1] {
                let offs = grain_random_offsets(off % n, n);
                let mut seen: Vec<[f32; 2]> = Vec::new();
                for o in offs {
                    assert!(
                        !seen.contains(&o),
                        "{w}x{h} off {off}: offsets collide: {offs:?}"
                    );
                    seen.push(o);
                }
            }
        }
        // Exact values at 1920x1080, seed 0 (flat deltas mod 65536:
        // R 35840 -> (0, 140), G 6144 -> (0, 24), B 17920 -> (0, 70)).
        assert_eq!(
            grain_random_offsets(0, 1920 * 1080),
            [
                [0.0, 0.0],
                [0.0, 140.0 / 256.0],
                [0.0, 24.0 / 256.0],
                [0.0, 70.0 / 256.0],
            ]
        );
    }

    #[test]
    fn grain_texture_std_matches_blurred_texture() {
        // Representative value from the task: blur_radius 0.5 at width
        // 1920 -> grain_sigma 1.33, radius 1, box width 3, kernel
        // (1,3,6,7,6,3,1)/27, sum of squares 141/729 = 0.1934.
        assert!((grain_texture_std(4.0 / 3.0) - 0.1934156).abs() < 1e-4);
        // Wider blur spreads the noise further, so the std drops.
        assert!((grain_texture_std(8.0 / 3.0) - 0.112064).abs() < 1e-4);
        // Below sigma 0.5 the CPU skips the blur: unit variance.
        assert_eq!(grain_texture_std(0.4), 1.0);
        // Every stock at 1920 wide: the GPU scale stays in a sane range.
        for stock in all_stocks().iter() {
            let std = grain_texture_std(grain_sigma_for(stock, 1920));
            assert!(
                (0.05..0.25).contains(&std),
                "{} {} grain std {std}",
                stock.manufacturer,
                stock.name
            );
        }
        // Portra 400 at 1920: blur_radius 0.5 -> sigma 1.333 -> 0.1934.
        let portra = find_stock("Kodak", "Portra 400");
        assert!((grain_texture_std(grain_sigma_for(&portra, 1920)) - 0.1934156).abs() < 1e-4);
    }

    #[test]
    fn develop_constants_grain_uses_full_resolution() {
        // Half-res processing (proc 960x540, full 1920x1080): n/off and
        // the grain dims must be full-resolution, while dims_and_grain
        // stays at the processing resolution. Full-res mode must give
        // the same grain constants as before the change.
        let film = find_stock("Kodak", "Portra 400");
        let sim = SimulationConfig::default();
        let (m_eff, bw_w, is_bw, stack) = effective_spectral_matrix(&film, 1.0);
        let halation = HalationParams {
            threshold: 0.85,
            sigma: 0.015,
            strength: 0.17,
            tint: [1.0, 0.68, 0.48],
            enabled: true,
        };
        let build = |proc_w: u32, proc_h: u32, full_w: u32, full_h: u32| {
            build_develop_constants(
                &film,
                &sim,
                [1.0, 1.0, 1.0],
                m_eff,
                bw_w,
                is_bw,
                stack.inhibition,
                1.0,
                12345,
                proc_w,
                proc_h,
                full_w,
                full_h,
                None,
                None,
                halation,
                None,
                motion_blur_params(&sim, proc_w),
            )
        };
        let half = build(960, 540, 1920, 1080);
        let full = build(1920, 1080, 1920, 1080);
        assert_eq!(half.grain_params[2], (1920 * 1080) as f32);
        assert_eq!(half.grain_params[1], (12345 % (1920 * 1080)) as f32);
        assert_eq!(half.grain_full_params[0], 1920.0);
        assert_eq!(half.grain_full_params[1], 1080.0);
        assert_eq!(half.dims_and_grain[0], 960.0);
        assert_eq!(half.dims_and_grain[1], 540.0);
        assert_eq!(half.grain_params, full.grain_params);
        assert_eq!(half.grain_full_params, full.grain_full_params);
    }

    /// Rust model of `ps_develop_output.hlsl`'s `sample_lut`: trilinear
    /// fetch from the f16-quantized strip LUT built by
    /// `build_output_lut`. Compares against `density_to_linear_rgb`
    /// (unquantized) and `create_output_image` to bound the f16
    /// quantization + trilinear interpolation error the GPU path
    /// introduces (item 8a).
    fn sample_lut_model(film: &FilmStock, d: [f32; 3]) -> [f32; 3] {
        let lut = build_output_lut(film);
        let fetch = |r: usize, g: usize, b: usize| -> [f32; 3] {
            let off = (b * LUT_WIDTH as usize + g * LUT_SIZE + r) * 8;
            [0, 1, 2].map(|c| {
                half::f16::from_bits(u16::from_le_bytes([lut[off + c * 2], lut[off + c * 2 + 1]]))
                    .to_f32()
            })
        };
        let d_min = [film.r_curve.d_min, film.g_curve.d_min, film.b_curve.d_min];
        let d_max = [film.r_curve.d_max, film.g_curve.d_max, film.b_curve.d_max];
        let g: [f32; 3] = std::array::from_fn(|c| {
            let u = ((d[c] - d_min[c]) / (d_max[c] - d_min[c]).max(1e-6)).clamp(0.0, 1.0);
            u * 32.0
        });
        let i0: [usize; 3] =
            std::array::from_fn(|c| (g[c].floor().min(30.0)) as usize);
        let f: [f32; 3] = std::array::from_fn(|c| (g[c] - i0[c] as f32).clamp(0.0, 1.0));
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let c000 = fetch(i0[0], i0[1], i0[2])[c];
            let c100 = fetch(i0[0] + 1, i0[1], i0[2])[c];
            let c010 = fetch(i0[0], i0[1] + 1, i0[2])[c];
            let c110 = fetch(i0[0] + 1, i0[1] + 1, i0[2])[c];
            let c001 = fetch(i0[0], i0[1], i0[2] + 1)[c];
            let c101 = fetch(i0[0] + 1, i0[1], i0[2] + 1)[c];
            let c011 = fetch(i0[0], i0[1] + 1, i0[2] + 1)[c];
            let c111 = fetch(i0[0] + 1, i0[1] + 1, i0[2] + 1)[c];
            let c00 = lerp(c000, c100, f[0]);
            let c10 = lerp(c010, c110, f[0]);
            let c01 = lerp(c001, c101, f[0]);
            let c11 = lerp(c011, c111, f[0]);
            let c0v = lerp(c00, c10, f[1]);
            let c1v = lerp(c01, c11, f[1]);
            out[c] = lerp(c0v, c1v, f[2]);
        }
        out
    }

    #[test]
    fn lut_trilinear_f16_model_matches_create_output_image() {
        // Portra 400 (spectral path): the HLSL trilinear fetch over the
        // f16 LUT must track create_output_image; the worst error over
        // the probe densities is printed by the test.
        let stock = find_stock("Kodak", "Portra 400");
        let mut stock_nv = (*stock).clone();
        stock_nv.vignette_strength = 0.0;
        let mut sim = SimulationConfig::default();
        sim.enable_grain = false;
        sim.auto_levels = false;
        sim.saturation = 1.0;
        let ctx = PipelineContext {
            film: &stock_nv,
            config: &sim,
            depth_map: None,
        };
        let mut worst = 0.0f32;
        let mut worst_vs_direct = 0.0f32;
        for d in [
            [0.2, 0.5, 0.9],
            [0.8, 0.4, 0.3],
            [1.2, 1.0, 0.6],
            [0.05, 0.05, 0.05],
            [1.6, 1.4, 1.8],
        ] {
            let mut img: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
                image::ImageBuffer::new(4, 4);
            for p in img.pixels_mut() {
                *p = Rgb(d);
            }
            let out = create_output_image(&img, &ctx);
            let px = out.get_pixel(0, 0).0;
            let cpu = [
                physics::srgb_to_linear(px[0] as f32 / 255.0),
                physics::srgb_to_linear(px[1] as f32 / 255.0),
                physics::srgb_to_linear(px[2] as f32 / 255.0),
            ];
            let model = sample_lut_model(&stock_nv, d);
            let direct = density_to_linear_rgb(&stock_nv, d);
            for c in 0..3 {
                worst = worst.max((model[c] - cpu[c]).abs());
                worst_vs_direct = worst_vs_direct.max((model[c] - direct[c]).abs());
            }
        }
        eprintln!("LUT trilinear+f16 worst error vs create_output_image: {worst}");
        eprintln!("LUT trilinear+f16 worst error vs density_to_linear_rgb: {worst_vs_direct}");
        assert!(worst < 0.02, "LUT model error vs CPU {worst}");
        assert!(worst_vs_direct < 0.02, "LUT model error vs direct {worst_vs_direct}");
    }

    #[test]
    fn auto_levels_percentile_narrowing_from_block_means() {
        // Deterministic pseudo-random image: full-resolution luminances
        // spread over [0,1]; block means (the Pass 7 stat texture)
        // concentrate toward the mean, so the 1%/99% percentiles narrow:
        // lo moves up and hi moves down relative to the full-resolution
        // percentiles. The narrowing is bounded on this image.
        let (w, h) = (192, 108);
        let mut buf = Vec::with_capacity((w * h * 3) as usize);
        for i in 0..(w * h) {
            let mut x = (i as u32).wrapping_mul(2_654_435_761);
            x ^= x >> 13;
            x = x.wrapping_mul(1_274_126_177);
            x ^= x >> 16;
            let v = ((x & 0x00ff_ffff) as f32) / 16_777_215.0;
            buf.extend_from_slice(&[v, v, v]);
        }
        let (lo_full, hi_full) = auto_levels_from_linear(&buf);
        let img: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
            image::ImageBuffer::from_raw(w as u32, h as u32, buf).unwrap();
        let stat = shader_stat_downsample(&img);
        let (lo_stat, hi_stat) = auto_levels_from_linear(&stat);
        eprintln!("auto levels full lo={lo_full} hi={hi_full} stat lo={lo_stat} hi={hi_stat}");
        assert!(lo_stat > lo_full, "stat lo {lo_stat} did not move up from full lo {lo_full}");
        assert!(hi_stat < hi_full, "stat hi {hi_stat} did not move down from full hi {hi_full}");
        assert!(
            hi_stat - lo_stat < hi_full - lo_full,
            "stat range did not narrow"
        );
        // Measured on this image (same helper code run standalone):
        // lo +0.1204, hi -0.1189.
        assert!(
            (lo_stat - lo_full) < 0.15 && (hi_full - hi_stat) < 0.15,
            "narrowing too large: lo +{:.3}, hi -{:.3}",
            lo_stat - lo_full,
            hi_full - hi_stat
        );
    }

    #[test]
    fn lucky_color_200_nonspectral_lut_matches_create_output_image() {
        // Lucky Color 200 is the non-spectral-path stock: all_stocks()
        // clears its dye_spectrum, so density_to_linear_rgb takes the
        // FilmicCurve::negative() + 0.85 range-scale branch. Verify both
        // the direct conversion and the f16 trilinear LUT model against
        // create_output_image, as lut_density_conversion_... does for
        // the spectral Portra 400 path.
        let stock = find_stock("Lucky", "Color 200");
        assert!(
            stock.layer_stack.as_ref().map_or(true, |st| st
                .layers
                .iter()
                .all(|l| l.dye_spectrum.is_none())),
            "Lucky Color 200 still has a dye spectrum; it would take the spectral path"
        );
        let mut stock_nv = (*stock).clone();
        stock_nv.vignette_strength = 0.0;
        let mut sim = SimulationConfig::default();
        sim.enable_grain = false;
        sim.auto_levels = false;
        sim.saturation = 1.0;
        let ctx = PipelineContext {
            film: &stock_nv,
            config: &sim,
            depth_map: None,
        };
        for d in [[0.2, 0.5, 0.9], [0.8, 0.4, 0.3], [1.2, 1.0, 0.6]] {
            let mut img: image::ImageBuffer<Rgb<f32>, Vec<f32>> =
                image::ImageBuffer::new(4, 4);
            for p in img.pixels_mut() {
                *p = Rgb(d);
            }
            let out = create_output_image(&img, &ctx);
            let px = out.get_pixel(0, 0).0;
            let cpu = [
                physics::srgb_to_linear(px[0] as f32 / 255.0),
                physics::srgb_to_linear(px[1] as f32 / 255.0),
                physics::srgb_to_linear(px[2] as f32 / 255.0),
            ];
            let direct = density_to_linear_rgb(&stock_nv, d);
            let model = sample_lut_model(&stock_nv, d);
            for c in 0..3 {
                assert!(
                    (cpu[c] - direct[c]).abs() < 0.02,
                    "Lucky density {d:?} channel {c}: CPU {cpu:?} vs LUT fn {direct:?}"
                );
                assert!(
                    (model[c] - cpu[c]).abs() < 0.02,
                    "Lucky density {d:?} channel {c}: LUT model {model:?} vs CPU {cpu:?}"
                );
            }
        }
    }

    #[test]
    fn lut_out_of_range_values_are_bounded() {
        // Pass 6 clamps, but the 8-bit intermediate buffer would clip
        // anyway; count how much of each stock's LUT lies outside [0,1]
        // (the spectral path can produce negatives / >1). Measured over
        // all 57 stocks with the same helper code: 0 out-of-range texels
        // in every LUT, so the bound below (0.1%) is a regression guard,
        // not a measured tolerance. The worst stock's fraction is
        // printed by the test.
        let mut worst = (String::new(), 0.0f32);
        for stock in all_stocks().iter() {
            let lut = build_output_lut(stock);
            let total = lut.len() / 2;
            let mut oor = 0usize;
            for chunk in lut.chunks_exact(2) {
                let v =
                    half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                if !(0.0..=1.0).contains(&v) {
                    oor += 1;
                }
            }
            let frac = oor as f32 / total as f32;
            if frac > worst.1 {
                worst = (format!("{} {}", stock.manufacturer, stock.name), frac);
            }
            eprintln!(
                "LUT out-of-range {} {}: {oor}/{total} ({:.4}%)",
                stock.manufacturer,
                stock.name,
                frac * 100.0
            );
        }
        eprintln!("worst LUT out-of-range: {} {:.4}%", worst.0, worst.1 * 100.0);
        assert!(worst.1 < 0.001, "worst LUT out-of-range fraction {}", worst.1);
    }

}
