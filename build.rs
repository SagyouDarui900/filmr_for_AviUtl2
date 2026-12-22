//! Build script: compile the Phase 1 + Phase 2 + Phase 3 + Phase 4 HLSL shaders to ps_5_0 DXBC `.cso` files.
//!
//! The `.cso` files are produced in `OUT_DIR/shaders/` and embedded with
//! `include_bytes!`. The Rust side only enables the GPU Fast path
//! (`cargo:rustc-cfg=filmr_gpu_shaders`) when all eleven shaders compiled to
//! valid DXBC.
//!
//! Compiler search order per shader:
//! 1. `fxc.exe` (Windows SDK) — env `FXC`, `PATH`, or the default
//!    `C:\Program Files (x86)\Windows Kits\10\bin\<version>\x64\fxc.exe`.
//! 2. `dxc` — env `DXC` or `PATH`. Its output is validated as real DXBC
//!    (DXBC magic, a SHEX part, no DXIL part). dxc 1.10 only emits DXIL
//!    (it promotes ps_5_0 to 6.0), so on this Linux VM this step rejects
//!    the output and falls through; the DXIL bytes are never shipped.
//! 3. A prebuilt `shaders/<name>.cso` next to the `.hlsl` source, if it is
//!    valid DXBC.
//!
//! If none of the above works, the build still succeeds but the GPU Fast
//! path is compiled out and the CPU path is used (with a cargo warning).
//! `.cso` files are never fabricated: no placeholder bytes are written.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: [&str; 11] = [
    "ps_prepare_linear",
    "ps_optics_matrix",
    "ps_develop_output",
    "ps_apply_levels",
    "ps_halation_extract",
    "ps_blur_h",
    "ps_blur_v",
    "ps_downsample_stat",
    "ps_scatter_h",
    "ps_scatter_v",
    "ps_motion_rot_blur",
];

/// True DXBC (Shader Model 5.0 bytecode), verified by parsing the DXBC
/// container header and part table -- not by scanning the bytes for a
/// FourCC, which a truncated or trailing-garbage file could still pass.
/// DXBC header: magic "DXBC" (0..4), checksum (4..20), version (20..24,
/// must be 1), total size (24..28, must equal the file length, so a
/// truncated .cso is rejected), part count (28..32), then one u32
/// offset per part (32..). Each part starts with its FourCC followed by
/// its u32 size; offsets must be strictly increasing and each part must
/// lie inside the file. A valid ps_5_0 blob has a SHEX part and no DXIL
/// part (DXIL blobs also live in a DXBC container, so the magic alone
/// is not enough).
fn is_valid_dxbc(bytes: &[u8]) -> bool {
    if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
        return false;
    }
    let u32le = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    if u32le(20) != 1 {
        return false;
    }
    // Total size must match the file length: a truncated .cso fails here.
    if u32le(24) as usize != bytes.len() {
        return false;
    }
    let count = u32le(28) as usize;
    if count == 0 || count > 64 || bytes.len() < 32 + 4 * count {
        return false;
    }
    let mut offsets = Vec::with_capacity(count);
    for i in 0..count {
        let off = u32le(32 + 4 * i) as usize;
        if off < 32 + 4 * count || off + 8 > bytes.len() {
            return false;
        }
        offsets.push(off);
    }
    if offsets[0] != 32 + 4 * count {
        return false;
    }
    for w in offsets.windows(2) {
        if w[0] >= w[1] {
            return false;
        }
    }
    let mut has_shex = false;
    let mut has_dxil = false;
    for off in offsets {
        match &bytes[off..off + 4] {
            b"SHEX" => has_shex = true,
            b"DXIL" => has_dxil = true,
            _ => {}
        }
        // The part's declared size must stay inside the file.
        let chunk_size = u32le(off + 4) as usize;
        if off + 8 + chunk_size > bytes.len() {
            return false;
        }
    }
    has_shex && !has_dxil
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        for candidate in [dir.join(name), dir.join(format!("{name}.exe"))] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Numeric sort key for a Windows SDK version directory name such as
/// "10.0.19041.0": each dot-separated component as a number, so
/// 10.0.19041.0 sorts above 10.0.18362.0 (and above 10.0.9.0, which a
/// lexicographic sort would place above 10.0.10.0).
fn sdk_version_key(p: &Path) -> Vec<u64> {
    p.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .split('.')
        .map(|c| c.parse::<u64>().unwrap_or(0))
        .collect()
}

fn find_fxc() -> Option<PathBuf> {
    if let Ok(p) = env::var("FXC") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(p) = find_on_path("fxc") {
        return Some(p);
    }
    // Default Windows SDK location: pick the newest installed version.
    // Version directories are compared numerically per component
    // ("10.0.19041.0" > "10.0.18362.0"): a plain lexicographic sort
    // would order "10.0.9..." after "10.0.10..." and pick the wrong one.
    let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut versions: Vec<PathBuf> = fs::read_dir(kits)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("x64").join("fxc.exe").is_file())
        .collect();
    versions.sort_by_key(|p| sdk_version_key(p));
    versions
        .pop()
        .map(|p| p.join("x64").join("fxc.exe"))
}

fn find_dxc() -> Option<PathBuf> {
    if let Ok(p) = env::var("DXC") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    find_on_path("dxc")
}

fn compile_with_fxc(fxc: &Path, hlsl: &Path, include_dir: &Path, out: &Path) -> bool {
    let status = Command::new(fxc)
        .arg("/T")
        .arg("ps_5_0")
        .arg("/E")
        .arg("psmain")
        .arg("/O3")
        .arg("/I")
        .arg(include_dir)
        .arg("/Fo")
        .arg(out)
        .arg(hlsl)
        .status();
    match status {
        Ok(s) if s.success() => match fs::read(out) {
            Ok(bytes) if is_valid_dxbc(&bytes) => true,
            _ => {
                let _ = fs::remove_file(out);
                println!("cargo:warning=filmr: fxc output for {} is not valid ps_5_0 DXBC", out.display());
                false
            }
        },
        _ => false,
    }
}

fn compile_with_dxc(dxc: &Path, hlsl: &Path, include_dir: &Path, out: &Path) -> bool {
    let status = Command::new(dxc)
        .arg("-HV")
        .arg("2016")
        .arg("-T")
        .arg("ps_5_0")
        .arg("-E")
        .arg("psmain")
        .arg("-O3")
        .arg("-I")
        .arg(include_dir)
        .arg("-Fo")
        .arg(out)
        .arg(hlsl)
        .status();
    match status {
        Ok(s) if s.success() => match fs::read(out) {
            Ok(bytes) if is_valid_dxbc(&bytes) => true,
            _ => {
                let _ = fs::remove_file(out);
                println!("cargo:warning=filmr: dxc output for {} is not ps_5_0 DXBC (dxc emits DXIL); ignoring", out.display());
                false
            }
        },
        _ => false,
    }
}

fn main() {
    // Item 12a: rebuild when the compiler choice changes.
    println!("cargo:rerun-if-env-changed=FXC");
    println!("cargo:rerun-if-env-changed=DXC");
    // Item 3: the shared helpers are #included by the entry shaders,
    // so changing one must rebuild every shader that includes it.
    println!("cargo:rerun-if-changed=shaders/common.hlsl");
    println!("cargo:rerun-if-changed=shaders/blur_common.hlsl");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shaders_out = out_dir.join("shaders");
    fs::create_dir_all(&shaders_out).unwrap();
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src_shaders = manifest_dir.join("shaders");

    let fxc = find_fxc();
    let dxc = find_dxc();
    let mut all_ok = true;

    for name in SHADERS {
        println!("cargo:rerun-if-changed=shaders/{name}.hlsl");
        println!("cargo:rerun-if-changed=shaders/{name}.cso");
        let hlsl = src_shaders.join(format!("{name}.hlsl"));
        let out_cso = shaders_out.join(format!("{name}.cso"));
        let mut done = false;

        if let Some(fxc) = &fxc {
            done = compile_with_fxc(fxc, &hlsl, &src_shaders, &out_cso);
        }
        if !done {
            if let Some(dxc) = &dxc {
                done = compile_with_dxc(dxc, &hlsl, &src_shaders, &out_cso);
            }
        }
        if !done {
            // Prebuilt .cso committed next to the .hlsl source.
            let prebuilt = src_shaders.join(format!("{name}.cso"));
            if let Ok(bytes) = fs::read(&prebuilt) {
                if is_valid_dxbc(&bytes) {
                    fs::write(&out_cso, bytes).unwrap();
                    done = true;
                } else {
                    println!("cargo:warning=filmr: prebuilt shaders/{name}.cso is not valid ps_5_0 DXBC; ignoring");
                }
            }
        }
        if !done {
            all_ok = false;
        }
    }

    if all_ok {
        println!("cargo:rustc-cfg=filmr_gpu_shaders");
    } else {
        println!("cargo:warning=filmr: HLSL shaders not compiled (no usable fxc.exe/dxc and no valid prebuilt .cso); GPU Fast path is disabled, CPU path is used");
    }
}
