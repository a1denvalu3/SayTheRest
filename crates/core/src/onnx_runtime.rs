//! Pinned native runtime/model assets. Downloading them never installs Python.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

pub const VERSION: &str = "1.24.2";

#[derive(Clone, Debug, Deserialize)]
pub struct Asset {
    pub path: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Deserialize)]
pub struct ModelAssets {
    pub repository: String,
    pub revision: String,
    pub upstream_revision: String,
    pub files: Vec<Asset>,
}

pub fn model_assets() -> ModelAssets {
    serde_json::from_str(include_str!("../data/qwen-onnx-assets.json"))
        .expect("compiled native model manifest")
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 128 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn download(
    asset: &Asset,
    destination: &Path,
    cancelled: &AtomicBool,
    mut progress: impl FnMut(u64),
) -> Result<()> {
    ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
    if destination.is_file()
        && fs::metadata(destination)?.len() == asset.size
        && sha256_file(destination)? == asset.sha256
    {
        progress(asset.size);
        return Ok(());
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let pending = destination.with_extension("download");
    let result = (|| -> Result<()> {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .build()?;
        let mut response = client.get(&asset.url).send()?.error_for_status()?;
        let mut file = File::create(&pending)?;
        let mut hasher = Sha256::new();
        let mut received = 0;
        let mut buffer = [0; 128 * 1024];
        loop {
            ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
            let count = response.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            received += count as u64;
            ensure!(
                received <= asset.size,
                "native asset exceeds its pinned size"
            );
            file.write_all(&buffer[..count])?;
            hasher.update(&buffer[..count]);
            progress(received);
        }
        ensure!(
            received == asset.size && format!("{:x}", hasher.finalize()) == asset.sha256,
            "native asset checksum mismatch: {}",
            asset.path
        );
        file.sync_all()?;
        drop(file);
        fs::rename(&pending, destination)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(pending);
    }
    result
}

#[derive(Clone)]
pub struct NativeRuntimeManager {
    root: PathBuf,
}

impl NativeRuntimeManager {
    pub fn new(state_dir: &Path) -> Self {
        Self {
            root: state_dir.join("runtimes/onnx"),
        }
    }

    pub fn install(&self, cuda: bool) -> Result<PathBuf> {
        if !cuda {
            let packaged = std::env::current_exe()?
                .parent()
                .context("missing application directory")?
                .join("runtime/native");
            let library = runtime_library(&packaged);
            if library.is_file() {
                return Ok(library);
            }
        }
        let pkg = runtime_package(cuda)?;
        fs::create_dir_all(&self.root)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.root.join("install.lock"))?;
        lock.lock()?;
        let destination = self
            .root
            .join(format!("{VERSION}-{}", if cuda { "cuda" } else { "cpu" }));
        let library = runtime_library(&destination);
        if library.is_file()
            && fs::read_to_string(destination.join("installed"))
                .is_ok_and(|installed| installed == pkg.sha256 || installed == pkg.legacy_sha256)
        {
            if cuda {
                self.install_cuda_libraries(&destination)?;
            }
            return Ok(library);
        }
        let archive = self.root.join(pkg.filename);
        let pinned = Asset {
            path: pkg.filename.into(),
            url: pkg.url.into(),
            sha256: pkg.sha256.into(),
            size: pkg.size,
        };
        eprintln!(
            "Preparing native ONNX Runtime {VERSION} ({})",
            if cuda { "CUDA" } else { "CPU" }
        );
        download(&pinned, &archive, &AtomicBool::new(false), |_| {})?;
        let staging = self.root.join(".installing");
        if staging.exists() {
            fs::remove_dir_all(&staging)?;
        }
        fs::create_dir_all(&staging)?;
        extract_nuget_runtime(&archive, pkg.native_prefix, &staging)?;
        ensure!(
            runtime_library(&staging).is_file(),
            "runtime archive is missing its library"
        );
        if destination.exists() {
            fs::remove_dir_all(&destination)?;
        }
        fs::rename(&staging, &destination)?;
        fs::write(destination.join("installed"), pkg.sha256)?;
        let _ = fs::remove_file(archive);
        if cuda {
            self.install_cuda_libraries(&destination)?;
        }
        Ok(library)
    }

    fn install_cuda_libraries(&self, destination: &Path) -> Result<()> {
        let manifest = include_str!("../data/onnx-cuda-assets.json");
        let version = format!("{:x}", Sha256::digest(manifest.as_bytes()));
        let receipt = destination.join("cuda-libraries");
        if fs::read_to_string(&receipt).is_ok_and(|installed| installed == version) {
            return Ok(());
        }
        let platforms: std::collections::HashMap<String, Vec<Asset>> =
            serde_json::from_str(manifest)?;
        let assets = platforms
            .get(std::env::consts::OS)
            .context("unsupported native CUDA platform")?;
        for asset in assets {
            let archive = self.root.join(&asset.path);
            download(asset, &archive, &AtomicBool::new(false), |_| {})?;
            let mut zip = zip::ZipArchive::new(File::open(&archive)?)?;
            for index in 0..zip.len() {
                let mut file = zip.by_index(index)?;
                if file.is_dir() {
                    continue;
                }
                let path = Path::new(file.name());
                let name = path
                    .file_name()
                    .context("invalid CUDA library filename")?
                    .to_owned();
                let native = name.to_string_lossy();
                let target = if native.contains(".so") || native.ends_with(".dll") {
                    destination.join("lib").join(name)
                } else if native.to_ascii_lowercase().contains("license") {
                    destination.join("licenses").join(&asset.path).join(name)
                } else {
                    continue;
                };
                fs::create_dir_all(target.parent().unwrap())?;
                let mut output = File::create(target)?;
                std::io::copy(&mut file, &mut output)?;
            }
            drop(zip);
            let _ = fs::remove_file(archive);
        }
        fs::write(receipt, version)?;
        Ok(())
    }
}

pub fn runtime_library(root: &Path) -> PathBuf {
    root.join("lib").join(if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so.1.24.2"
    })
}

struct RuntimePackage {
    filename: &'static str,
    url: &'static str,
    sha256: &'static str,
    legacy_sha256: &'static str,
    size: u64,
    native_prefix: &'static str,
}

fn extract_nuget_runtime(archive: &Path, native_prefix: &str, destination: &Path) -> Result<()> {
    let lib_dir = destination.join("lib");
    fs::create_dir_all(&lib_dir)?;
    let mut zip = zip::ZipArchive::new(File::open(archive)?)?;
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index)?;
        if entry.is_dir() {
            continue;
        }
        let entry_name = entry.name().to_owned();
        if entry_name == "LICENSE" || entry_name == "ThirdPartyNotices.txt" {
            let mut output = File::create(destination.join(&entry_name))?;
            std::io::copy(&mut entry, &mut output)?;
            continue;
        }
        let Some(relative) = entry_name.strip_prefix(native_prefix) else {
            continue;
        };
        if relative.contains('/') || relative.contains('\\') {
            continue;
        }
        let is_lib = if cfg!(windows) {
            relative.ends_with(".dll")
        } else {
            relative.ends_with(".so")
        };
        if !is_lib {
            continue;
        }
        let target_name = if !cfg!(windows) && relative == "libonnxruntime.so" {
            format!("libonnxruntime.so.{VERSION}")
        } else {
            relative.to_owned()
        };
        let target = lib_dir.join(&target_name);
        let mut output = File::create(&target)?;
        std::io::copy(&mut entry, &mut output)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&target, fs::Permissions::from_mode(0o755))?;
        }
    }
    #[cfg(unix)]
    {
        let versioned = format!("libonnxruntime.so.{VERSION}");
        if lib_dir.join(&versioned).is_file() {
            let soname = lib_dir.join("libonnxruntime.so.1");
            let unversioned = lib_dir.join("libonnxruntime.so");
            let _ = fs::remove_file(&soname);
            let _ = fs::remove_file(&unversioned);
            std::os::unix::fs::symlink(&versioned, &soname)?;
            std::os::unix::fs::symlink("libonnxruntime.so.1", &unversioned)?;
        }
    }
    Ok(())
}

fn runtime_package(cuda: bool) -> Result<RuntimePackage> {
    match (std::env::consts::OS, std::env::consts::ARCH, cuda) {
        ("linux", "x86_64", false) => Ok(RuntimePackage {
            filename: "microsoft.ml.onnxruntime.1.24.2.nupkg",
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.24.2/microsoft.ml.onnxruntime.1.24.2.nupkg",
            sha256: "782564d3d68e87269ea1812cc94710ad06fe014faf093f01a6f89d0bd58719d3",
            legacy_sha256: "43725474ba5663642e17684717946693850e2005efbd724ac72da278fead25e6",
            size: 124_756_536,
            native_prefix: "runtimes/linux-x64/native/",
        }),
        ("linux", "x86_64", true) => Ok(RuntimePackage {
            filename: "microsoft.ml.onnxruntime.gpu.linux.1.24.2.nupkg",
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.24.2/microsoft.ml.onnxruntime.gpu.linux.1.24.2.nupkg",
            sha256: "10b07b97e28c931f1c566c4ec6b21aa1e5e4ada96dbfb05aa7e78971f8d1d7ea",
            legacy_sha256: "bcb42da041f42192e5579de175f7410313c114740a611e230afe9d79be65cc49",
            size: 205_481_009,
            native_prefix: "runtimes/linux-x64/native/",
        }),
        ("windows", "x86_64", false) => Ok(RuntimePackage {
            filename: "microsoft.ml.onnxruntime.1.24.2.nupkg",
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.24.2/microsoft.ml.onnxruntime.1.24.2.nupkg",
            sha256: "782564d3d68e87269ea1812cc94710ad06fe014faf093f01a6f89d0bd58719d3",
            legacy_sha256: "8e3e9c826375352e29cb2614fe44f3d7a4b0ff7b8028ad7a456af9d949a7e8b0",
            size: 124_756_536,
            native_prefix: "runtimes/win-x64/native/",
        }),
        ("windows", "x86_64", true) => Ok(RuntimePackage {
            filename: "microsoft.ml.onnxruntime.gpu.windows.1.24.2.nupkg",
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.2/microsoft.ml.onnxruntime.gpu.windows.1.24.2.nupkg",
            sha256: "fa60fb517de7dd47e0b61bf0e52942bf4a6503bb8f74855f9c18a247d4b6f740",
            legacy_sha256: "4152b67ea67405cf642fdc484a4e24fb1d9bfda7a78dfd5f756c73812a40bdcd",
            size: 172_397_093,
            native_prefix: "runtimes/win-x64/native/",
        }),
        _ => bail!("native Qwen currently supports Linux/Windows x86-64"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_model_assets_have_immutable_sources_and_cover_each_precision() {
        let manifest = model_assets();
        let mut paths = std::collections::HashSet::new();
        for asset in &manifest.files {
            assert!(paths.insert(&asset.path));
            assert!(asset.size > 0);
            assert_eq!(asset.sha256.len(), 64);
            assert!(
                asset.url.contains(&manifest.revision)
                    || asset.url.contains(&manifest.upstream_revision)
            );
            assert!(!Path::new(&asset.path).is_absolute());
            assert!(!asset.path.contains(".."));
        }
        for precision in ["fp32", "int4"] {
            assert!(paths.contains(&format!("{precision}/talker_cache.onnx")));
            assert!(paths.contains(&format!("{precision}/speaker_encoder.onnx")));
            assert!(paths.contains(&format!("{precision}/tok_encoder.onnx")));
            assert!(paths.contains(&format!("{precision}/tok_decoder.onnx")));
        }
    }
    #[test]
    fn cached_asset_hash_is_checked_before_reuse() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("asset");
        fs::write(&path, b"model").unwrap();
        let asset = Asset {
            path: "asset".into(),
            url: "http://127.0.0.1:1/unreachable".into(),
            sha256: format!("{:x}", Sha256::digest(b"model")),
            size: 5,
        };
        download(&asset, &path, &AtomicBool::new(false), |bytes| {
            assert_eq!(bytes, 5)
        })
        .unwrap();
        fs::write(&path, b"wrong").unwrap();
        assert!(download(&asset, &path, &AtomicBool::new(false), |_| {}).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"wrong");
    }

    #[test]
    fn extract_nuget_runtime_stages_native_libraries_and_notices() {
        let dir = tempfile::tempdir().unwrap();
        let archive_path = dir.path().join("mock.nupkg");
        {
            let file = File::create(&archive_path).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("LICENSE", opts).unwrap();
            zip.write_all(b"MIT").unwrap();
            zip.start_file("ThirdPartyNotices.txt", opts).unwrap();
            zip.write_all(b"notices").unwrap();
            let (prefix, main_lib, shared_lib) = if cfg!(windows) {
                (
                    "runtimes/win-x64/native/",
                    "onnxruntime.dll",
                    "onnxruntime_providers_shared.dll",
                )
            } else {
                (
                    "runtimes/linux-x64/native/",
                    "libonnxruntime.so",
                    "libonnxruntime_providers_shared.so",
                )
            };
            zip.start_file(format!("{prefix}{main_lib}"), opts).unwrap();
            zip.write_all(b"ort-main").unwrap();
            zip.start_file(format!("{prefix}{shared_lib}"), opts)
                .unwrap();
            zip.write_all(b"ort-shared").unwrap();
            zip.start_file("runtimes/osx-arm64/native/libonnxruntime.dylib", opts)
                .unwrap();
            zip.write_all(b"ignore-other-os").unwrap();
            zip.finish().unwrap();
        }
        let dest = dir.path().join("staged");
        let prefix = if cfg!(windows) {
            "runtimes/win-x64/native/"
        } else {
            "runtimes/linux-x64/native/"
        };
        extract_nuget_runtime(&archive_path, prefix, &dest).unwrap();
        assert_eq!(fs::read(dest.join("LICENSE")).unwrap(), b"MIT");
        assert_eq!(
            fs::read(dest.join("ThirdPartyNotices.txt")).unwrap(),
            b"notices"
        );
        assert_eq!(fs::read(runtime_library(&dest)).unwrap(), b"ort-main");
        #[cfg(unix)]
        {
            assert!(dest.join("lib/libonnxruntime.so.1").is_symlink());
            assert!(dest.join("lib/libonnxruntime.so").is_symlink());
            assert!(dest.join("lib/libonnxruntime_providers_shared.so").is_file());
        }
        #[cfg(windows)]
        {
            assert!(
                dest.join("lib/onnxruntime_providers_shared.dll")
                    .is_file()
            );
        }
    }
}
