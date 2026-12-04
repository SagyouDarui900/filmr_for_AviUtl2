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
//! larger than at full resolution. Log level is WARN in release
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
    let stack: Cow<'_, FilmLayerStack> = match &film.layer_stack {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(match film.film_type {
            FilmType::BwNegative => FilmLayerStack::default_bw_negative(),
            _ => FilmLayerStack::default_color_negative(),
        }),
    };
    let (m, norm, bw_w, is_bw) = calibrated_matrix(film);
    let t_eff = config.exposure_time;
    let width = image.width();

    // Pre-multiply norm * t_eff into the 3x3 matrix to reduce per-pixel ops.
    let s0 = norm[0] * t_eff;
    let s1 = norm[1] * t_eff;
    let s2 = norm[2] * t_eff;
    let m_eff = [
        [m[0][0] * s0, m[0][1] * s0, m[0][2] * s0],
        [m[1][0] * s1, m[1][1] * s1, m[1][2] * s1],
        [m[2][0] * s2, m[2][1] * s2, m[2][2] * s2],
    ];

    if is_bw {
        let [wr, wg, wb] = bw_w;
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

    let scatter_um: f32 = stack
        .layers
        .iter()
        .map(|l| l.thickness_um * l.scattering)
        .sum();
    if scatter_um > 0.0 {
        let sigma_px = scatter_um * (width as f32 / 36_000.0);
        if sigma_px > 0.3 {
            apply_gaussian_blur(image, sigma_px);
        }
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

fn compute_wb_gains(
    image: &image::ImageBuffer<Rgb<f32>, Vec<f32>>,
    config: &SimulationConfig,
) -> [f32; 3] {
    let w = config.warmth.clamp(-1.0, 1.0);
    let warmth_gains = [1.0 + w * 0.1, 1.0, 1.0 - w * 0.1];
    let s = config.white_balance_strength.clamp(0.0, 1.0);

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

    let n_px = image.width() as usize * image.height() as usize;
    if n_px == 0 || s <= 0.0 {
        return warmth_gains;
    }

    match config.white_balance_mode {
        WhiteBalanceMode::Auto => {
            let step = (n_px / 1000).max(1);
            let (mut sr, mut sg, mut sb, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (i, px) in image.chunks_exact(3).enumerate() {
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
            for (i, px) in image.chunks_exact(3).enumerate() {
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
            for (i, px) in image.chunks_exact(3).enumerate() {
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

        // Derive outer/mid/core color ramp from the base linear RGB color.
        let base = leak.color;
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

        // Halation off: clone the stock with strength 0. HalationStage
        // early-returns at 0, so this works for both pipelines.
        let stock = if config.halation {
            config.stock.stock()
        } else {
            let mut s = (*config.stock.stock()).clone();
            s.halation_strength = 0.0;
            Arc::new(s)
        };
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
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if is_fast {
                process_fast(&proc_input, &stock, &sim, grain_seed)
            } else {
                // Compensate for filmr 0.13.2 AccurateDevelopStage bugs:
                // 1. B&W layer stacks only expose Green, making `acc_gray_avg = G/3`
                //    and underexposing B&W films by 3x.
                // 2. AccurateDevelopStage ignores `Gray`; map it to `Auto` (Gray-World).
                let mut acc_sim = sim.clone();
                if stock.grain_model.monochrome {
                    acc_sim.exposure_time *= 3.0;
                }
                if acc_sim.white_balance_mode == WhiteBalanceMode::Gray {
                    acc_sim.white_balance_mode = WhiteBalanceMode::Auto;
                } else if acc_sim.white_balance_mode == WhiteBalanceMode::White {
                    acc_sim.white_balance_mode = WhiteBalanceMode::Off;
                }
                process_image(&proc_input, &stock, &acc_sim)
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
}
