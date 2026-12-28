use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{io::Write, str::FromStr, sync::RwLock};
use tauri::{
    Emitter, Manager,
    image::Image,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

mod api_cache;
mod presentation;
mod recorder;
mod selection;
#[cfg(debug_assertions)]
mod ui_test;
use selection::CaptureKind;

const DEFAULT_SERVICE: &str = "http://127.0.0.1:55391/v1";

fn validate_local_service_url(value: &str) -> Result<String, String> {
    let parsed =
        url::Url::parse(value).map_err(|_| "service URL must be a localhost HTTP /v1 URL")?;
    let local = match parsed.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        _ => false,
    };
    if !(local
        && parsed.scheme() == "http"
        && parsed.path().trim_end_matches('/') == "/v1"
        && parsed.username().is_empty()
        && parsed.password().is_none()
        && parsed.query().is_none()
        && parsed.fragment().is_none())
    {
        return Err("service URL must be a localhost HTTP /v1 URL".into());
    }
    Ok(value.trim_end_matches('/').to_owned())
}

fn service_url_cache() -> &'static RwLock<Option<String>> {
    static CACHE: std::sync::OnceLock<RwLock<Option<String>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

fn invalidate_service_url_cache() {
    if let Ok(mut guard) = service_url_cache().write() {
        *guard = None;
    }
}

fn service_url() -> String {
    static ENV_OVERRIDE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    if let Some(override_url) = ENV_OVERRIDE.get_or_init(|| {
        std::env::var("SAYIT_SERVICE_URL").ok().map(|value| {
            validate_local_service_url(&value)
                .expect("SAYIT_SERVICE_URL must be a localhost HTTP /v1 URL")
        })
    }) {
        return override_url.clone();
    }
    if let Ok(guard) = service_url_cache().read()
        && let Some(cached) = guard.as_ref()
    {
        return cached.clone();
    }
    let discovered = std::fs::read(default_data_dir().join("service-endpoint.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|json| json.get("base_url").and_then(Value::as_str).map(str::to_owned))
        .and_then(|url| validate_local_service_url(&url).ok())
        .unwrap_or_else(|| DEFAULT_SERVICE.to_owned());
    if let Ok(mut guard) = service_url_cache().write() {
        *guard = Some(discovered.clone());
    }
    discovered
}
fn desktop_test_mode() -> bool {
    cfg!(debug_assertions) && std::env::var("SAYIT_DESKTOP_TEST_MODE").as_deref() == Ok("1")
}

const RELEASES_API: &str = "https://api.github.com/repos/a1denvalu3/SayTheRest/releases?per_page=1";
const RELEASES_PAGE: &str = "https://github.com/a1denvalu3/SayTheRest/releases";

#[derive(Clone, Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    html_url: String,
    assets: Vec<GitHubReleaseAsset>,
}

#[derive(Clone, Debug, Deserialize)]
struct GitHubReleaseAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

#[derive(Clone, Debug, Serialize)]
struct UpdateInfo {
    current_version: String,
    latest_version: String,
    update_available: bool,
    package_name: Option<String>,
    size_bytes: Option<u64>,
    download_url: String,
    release_url: String,
}

fn version_numbers(version: &str) -> Option<Vec<u64>> {
    let version = version.trim().trim_start_matches(['v', 'V']);
    let core = version.split(['-', '+']).next()?;
    let numbers = core
        .split('.')
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    (numbers.len() >= 2 && numbers.len() <= 4).then_some(numbers)
}

fn newer_version(latest: &str, current: &str) -> Result<bool, String> {
    let mut latest = version_numbers(latest).ok_or("release has an invalid version tag")?;
    let mut current = version_numbers(current).ok_or("application has an invalid version")?;
    let width = latest.len().max(current.len());
    latest.resize(width, 0);
    current.resize(width, 0);
    Ok(latest > current)
}

fn preferred_release_asset<'a>(assets: &'a [GitHubReleaseAsset]) -> Option<&'a GitHubReleaseAsset> {
    let suffixes: &[&str] = if cfg!(windows) {
        &["Setup-x64.exe", "windows-msvc.zip"]
    } else if std::env::var_os("APPIMAGE").is_some() {
        &["x86_64.AppImage", "amd64.deb", "linux-gnu.tar.gz"]
    } else {
        &["amd64.deb", "x86_64.AppImage", "linux-gnu.tar.gz"]
    };
    suffixes
        .iter()
        .find_map(|suffix| assets.iter().find(|asset| asset.name.ends_with(suffix)))
}

fn validate_release_url(candidate: &str) -> Result<(), String> {
    let url = url::Url::parse(candidate).map_err(|_| "release URL is invalid")?;
    if url.scheme() != "https"
        || !matches!(
            url.host_str(),
            Some("github.com" | "objects.githubusercontent.com")
        )
    {
        return Err("release URL is not hosted by GitHub over HTTPS".into());
    }
    Ok(())
}

#[tauri::command]
async fn check_for_updates() -> Result<UpdateInfo, String> {
    let releases = reqwest::Client::new()
        .get(RELEASES_API)
        .header(reqwest::header::USER_AGENT, "sayIt desktop updater")
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
        .map_err(|error| format!("cannot check GitHub releases: {error}"))?
        .error_for_status()
        .map_err(|error| format!("GitHub release check failed: {error}"))?
        .json::<Vec<GitHubRelease>>()
        .await
        .map_err(|error| format!("invalid GitHub release response: {error}"))?;
    let current = env!("CARGO_PKG_VERSION");
    let Some(release) = releases.into_iter().next() else {
        return Ok(UpdateInfo {
            current_version: current.into(),
            latest_version: current.into(),
            update_available: false,
            package_name: None,
            size_bytes: None,
            download_url: RELEASES_PAGE.into(),
            release_url: RELEASES_PAGE.into(),
        });
    };
    validate_release_url(&release.html_url)?;
    let asset = preferred_release_asset(&release.assets);
    let download_url = asset
        .map(|asset| asset.browser_download_url.as_str())
        .unwrap_or(&release.html_url);
    validate_release_url(download_url)?;
    Ok(UpdateInfo {
        current_version: current.into(),
        latest_version: release.tag_name.clone(),
        update_available: newer_version(&release.tag_name, current)?,
        package_name: asset.map(|asset| asset.name.clone()),
        size_bytes: asset.map(|asset| asset.size),
        download_url: download_url.into(),
        release_url: release.html_url,
    })
}

#[derive(Clone, Debug, Serialize)]
struct UpdateProgress {
    state: &'static str,
    downloaded_bytes: u64,
    total_bytes: u64,
}

fn safe_update_name(name: &str) -> Result<&str, String> {
    if name.is_empty()
        || std::path::Path::new(name)
            .file_name()
            .and_then(|value| value.to_str())
            != Some(name)
    {
        return Err("update package name is invalid".into());
    }
    Ok(name)
}

#[tauri::command]
async fn install_update(app: tauri::AppHandle, package_name: String) -> Result<(), String> {
    let package_name = safe_update_name(&package_name)?;
    let update = check_for_updates().await?;
    if !update.update_available || update.package_name.as_deref() != Some(package_name) {
        return Err("the requested package is not the current official update".into());
    }
    let url = update.download_url;
    let expected_suffix = if cfg!(windows) {
        "Setup-x64.exe"
    } else {
        "x86_64.AppImage"
    };
    if !package_name.ends_with(expected_suffix) {
        return Err(format!(
            "automatic installation requires a {expected_suffix} package"
        ));
    }
    #[cfg(target_os = "linux")]
    let current_appimage = std::env::var_os("APPIMAGE")
        .map(std::path::PathBuf::from)
        .ok_or("automatic installation is available when running the AppImage")?;
    #[cfg(target_os = "linux")]
    let download = current_appimage.with_extension("AppImage.download");
    #[cfg(windows)]
    let download = {
        let update_dir = std::env::temp_dir().join(format!("sayit-update-{}", std::process::id()));
        std::fs::create_dir_all(&update_dir)
            .map_err(|error| format!("cannot prepare update directory: {error}"))?;
        update_dir.join(package_name)
    };
    let response = reqwest::Client::new()
        .get(url)
        .header(reqwest::header::USER_AGENT, "sayIt desktop updater")
        .send()
        .await
        .map_err(|error| format!("cannot download update: {error}"))?
        .error_for_status()
        .map_err(|error| format!("update download failed: {error}"))?;
    let total = response.content_length().unwrap_or(0);
    let mut file = std::fs::File::create(&download)
        .map_err(|error| format!("cannot create update package: {error}"))?;
    let mut response = response;
    let mut downloaded = 0u64;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| format!("update download was interrupted: {error}"))?
    {
        file.write_all(&chunk)
            .map_err(|error| format!("cannot save update package: {error}"))?;
        downloaded += chunk.len() as u64;
        let _ = app.emit(
            "update-progress",
            UpdateProgress {
                state: "downloading",
                downloaded_bytes: downloaded,
                total_bytes: total,
            },
        );
    }
    file.sync_all()
        .map_err(|error| format!("cannot finish update package: {error}"))?;
    if total > 0 && downloaded != total {
        return Err("downloaded update size does not match the release asset".into());
    }
    let _ = app.emit(
        "update-progress",
        UpdateProgress {
            state: "installing",
            downloaded_bytes: downloaded,
            total_bytes: total,
        },
    );

    #[cfg(windows)]
    {
        std::process::Command::new(&download)
            .args(["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
            .spawn()
            .map_err(|error| format!("cannot start update installer: {error}"))?;
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&download, std::fs::Permissions::from_mode(0o755))
            .map_err(|error| format!("cannot make update executable: {error}"))?;
        std::fs::rename(&download, &current_appimage)
            .map_err(|error| format!("cannot replace current AppImage: {error}"))?;
        std::process::Command::new(&current_appimage)
            .spawn()
            .map_err(|error| format!("cannot restart updated AppImage: {error}"))?;
    }
    app.exit(0);
    Ok(())
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct DesktopSettings {
    selection_shortcut: String,
    clipboard_shortcut: String,
    #[serde(default = "default_true")]
    launch_at_login: bool,
}

fn default_true() -> bool {
    true
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            selection_shortcut: "ctrl+alt+s".into(),
            clipboard_shortcut: "ctrl+alt+v".into(),
            launch_at_login: true,
        }
    }
}

struct DesktopState(RwLock<DesktopSettings>);

fn desktop_settings_path() -> std::path::PathBuf {
    default_data_dir().join("desktop-settings.json")
}

fn load_desktop_settings() -> DesktopSettings {
    std::fs::read(desktop_settings_path())
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn parsed_shortcuts(settings: &DesktopSettings) -> Result<(Shortcut, Shortcut), String> {
    let selection = Shortcut::from_str(&settings.selection_shortcut)
        .map_err(|error| format!("invalid selection shortcut: {error}"))?;
    let clipboard = Shortcut::from_str(&settings.clipboard_shortcut)
        .map_err(|error| format!("invalid clipboard shortcut: {error}"))?;
    if selection == clipboard {
        return Err("selection and clipboard shortcuts must be different".into());
    }
    Ok((selection, clipboard))
}

#[cfg(target_os = "linux")]
fn is_wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
}

#[cfg(not(target_os = "linux"))]
fn is_wayland_session() -> bool {
    false
}

#[cfg(target_os = "linux")]
fn gnome_shortcut_command(action: &str) -> Result<String, String> {
    let executable = std::env::var_os("APPIMAGE")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::current_exe().ok())
        .ok_or("cannot locate the sayIt executable")?;
    let executable = executable
        .to_str()
        .ok_or("the sayIt executable path is not valid UTF-8")?;
    let quoted = format!("'{}'", executable.replace('\'', "'\\''"));
    let desktop_flag = std::env::var_os("APPIMAGE")
        .is_some()
        .then_some(" --desktop")
        .unwrap_or("");
    Ok(format!("{quoted}{desktop_flag} --{action}"))
}

#[cfg(target_os = "linux")]
fn run_gsettings(args: &[&str]) -> Result<String, String> {
    let output = std::process::Command::new("gsettings")
        .args(args)
        .output()
        .map_err(|error| format!("cannot run gsettings: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "gsettings rejected the global shortcut: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[cfg(target_os = "linux")]
fn set_gsettings_string(schema: &str, key: &str, value: &str) -> Result<(), String> {
    let value = serde_json::to_string(value).map_err(|error| error.to_string())?;
    run_gsettings(&["set", schema, key, &value]).map(|_| ())
}

#[cfg(target_os = "linux")]
fn gnome_accelerator(shortcut: &str) -> Result<String, String> {
    let mut parts = shortcut.split('+').map(str::trim).collect::<Vec<_>>();
    let key = parts.pop().ok_or("shortcut has no key")?;
    if key.is_empty() {
        return Err("shortcut has no key".into());
    }
    let mut accelerator = String::new();
    for modifier in parts {
        accelerator.push_str(match modifier.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => "<Control>",
            "alt" => "<Alt>",
            "shift" => "<Shift>",
            "super" | "meta" => "<Super>",
            _ => return Err(format!("unsupported GNOME shortcut modifier: {modifier}")),
        });
    }
    accelerator.push_str(key);
    Ok(accelerator)
}

#[cfg(target_os = "linux")]
fn register_gnome_wayland_shortcuts(settings: &DesktopSettings) -> Result<(), String> {
    const SCHEMA: &str = "org.gnome.settings-daemon.plugins.media-keys";
    const KEY: &str = "custom-keybindings";
    const BASE: &str = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings";
    let desktop = std::env::var("XDG_CURRENT_DESKTOP")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !desktop.contains("gnome") && !desktop.contains("ubuntu") {
        return Err("this Wayland compositor does not provide the XDG GlobalShortcuts portal; configure Ctrl+Alt+S to run sayIt from your desktop keyboard settings".into());
    }

    let selection_path = format!("{BASE}/sayit-selection/");
    let clipboard_path = format!("{BASE}/sayit-clipboard/");
    let legacy_selection_path = format!("{BASE}/say-the-rest-selection/");
    let legacy_clipboard_path = format!("{BASE}/say-the-rest-clipboard/");
    let current = run_gsettings(&["get", SCHEMA, KEY])?;
    let current = current.strip_prefix("@as ").unwrap_or(&current);
    let mut paths = current
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|item| item.trim().trim_matches('\''))
        .filter(|item| !item.is_empty())
        .filter(|item| item != &legacy_selection_path && item != &legacy_clipboard_path)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for path in [&selection_path, &clipboard_path] {
        if !paths.contains(path) {
            paths.push(path.clone());
        }
    }
    let encoded = format!(
        "[{}]",
        paths
            .iter()
            .map(|path| format!("'{path}'"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    run_gsettings(&["set", SCHEMA, KEY, &encoded])?;

    for (path, name, command, binding) in [
        (
            &selection_path,
            "sayIt: read selection",
            gnome_shortcut_command("read-selection")?,
            &settings.selection_shortcut,
        ),
        (
            &clipboard_path,
            "sayIt: read clipboard",
            gnome_shortcut_command("read-clipboard")?,
            &settings.clipboard_shortcut,
        ),
    ] {
        let schema =
            format!("org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:{path}");
        set_gsettings_string(&schema, "name", name)?;
        set_gsettings_string(&schema, "command", &command)?;
        let binding = gnome_accelerator(binding)?;
        set_gsettings_string(&schema, "binding", &binding)?;
    }
    Ok(())
}

fn register_shortcuts(app: &tauri::AppHandle, settings: &DesktopSettings) -> Result<(), String> {
    let (selection, clipboard) = parsed_shortcuts(settings)?;
    app.global_shortcut()
        .unregister_all()
        .map_err(|error| error.to_string())?;
    #[cfg(target_os = "linux")]
    if is_wayland_session() {
        return register_gnome_wayland_shortcuts(settings);
    }
    if let Err(error) = app
        .global_shortcut()
        .register_multiple([selection, clipboard])
    {
        return Err(format!(
            "shortcut is unavailable or conflicts with another application: {error}"
        ));
    }
    Ok(())
}

#[tauri::command]
fn desktop_settings(state: tauri::State<'_, DesktopState>) -> Result<DesktopSettings, String> {
    state
        .0
        .read()
        .map(|value| value.clone())
        .map_err(|_| "desktop settings lock is unavailable".into())
}

#[tauri::command]
fn update_desktop_settings(
    app: tauri::AppHandle,
    state: tauri::State<'_, DesktopState>,
    settings: DesktopSettings,
) -> Result<DesktopSettings, String> {
    let previous = state
        .0
        .read()
        .map_err(|_| "desktop settings lock is unavailable")?
        .clone();
    if let Err(error) = register_shortcuts(&app, &settings) {
        let _ = register_shortcuts(&app, &previous);
        return Err(error);
    }
    if settings.launch_at_login != previous.launch_at_login
        && let Err(error) = configure_launch_at_login(settings.launch_at_login)
    {
        let _ = register_shortcuts(&app, &previous);
        return Err(error);
    }
    let path = desktop_settings_path();
    std::fs::create_dir_all(path.parent().ok_or("invalid desktop settings path")?)
        .map_err(|error| format!("cannot create settings directory: {error}"))?;
    let bytes = serde_json::to_vec_pretty(&settings).map_err(|error| error.to_string())?;
    if let Err(error) = std::fs::write(&path, bytes) {
        let _ = register_shortcuts(&app, &previous);
        return Err(format!("cannot save desktop settings: {error}"));
    }
    *state
        .0
        .write()
        .map_err(|_| "desktop settings lock is unavailable")? = settings.clone();
    Ok(settings)
}

#[cfg(target_os = "linux")]
fn configure_launch_at_login(enabled: bool) -> Result<(), String> {
    let systemctl_action = if enabled { "enable" } else { "disable" };
    let status = std::process::Command::new("systemctl")
        .args([
            "--user",
            systemctl_action,
            "sayit.service",
            "sayit-desktop.service",
        ])
        .status()
        .map_err(|error| format!("cannot run systemctl: {error}"))?;
    if !status.success() {
        return Err(format!(
            "cannot {systemctl_action} the per-user sayIt service"
        ));
    }
    let autostart = std::env::var_os("XDG_CONFIG_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("HOME")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
                .join(".config")
        })
        .join("autostart/sayit.desktop");
    std::fs::create_dir_all(autostart.parent().ok_or("invalid autostart path")?)
        .map_err(|error| format!("cannot create the autostart directory: {error}"))?;
    let contents = linux_autostart_entry(enabled)?;
    std::fs::write(&autostart, contents)
        .map_err(|error| format!("cannot update desktop autostart: {error}"))
}

#[cfg(target_os = "linux")]
fn linux_autostart_entry(enabled: bool) -> Result<String, String> {
    if !enabled {
        return Ok("[Desktop Entry]\nType=Application\nName=sayIt\nHidden=true\n".into());
    }
    let executable = std::env::var_os("APPIMAGE")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::current_exe().ok())
        .ok_or("cannot determine the desktop executable")?;
    let executable = executable
        .to_str()
        .ok_or("desktop executable path is not valid UTF-8")?;
    let quoted = executable.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!(
        "[Desktop Entry]\nType=Application\nName=sayIt\nComment=Global offline text-to-speech shortcuts\nExec=\"{quoted}\"\nTerminal=false\nX-GNOME-Autostart-enabled=true\n"
    ))
}

#[cfg(windows)]
fn configure_launch_at_login(enabled: bool) -> Result<(), String> {
    let action = if enabled { "/ENABLE" } else { "/DISABLE" };
    for task in ["sayIt", "sayIt Desktop"] {
        let status = std::process::Command::new("schtasks.exe")
            .args(["/Change", "/TN", task, action])
            .status()
            .map_err(|error| format!("cannot update Windows startup task {task}: {error}"))?;
        if !status.success() {
            return Err(format!("cannot update Windows startup task {task}"));
        }
    }
    Ok(())
}

fn http_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .pool_max_idle_per_host(4)
            .build()
            .expect("HTTP client")
    })
}

fn api_token_cache() -> &'static RwLock<Option<String>> {
    static CACHE: std::sync::OnceLock<RwLock<Option<String>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

fn api_read_token_cache() -> &'static RwLock<Option<String>> {
    static CACHE: std::sync::OnceLock<RwLock<Option<String>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

fn invalidate_cached_tokens() {
    if let Ok(mut guard) = api_token_cache().write() {
        *guard = None;
    }
    if let Ok(mut guard) = api_read_token_cache().write() {
        *guard = None;
    }
}

fn api_token() -> Result<String, String> {
    if let Ok(token) = std::env::var("SAYIT_TOKEN").or_else(|_| std::env::var("SAY_THE_REST_TOKEN"))
    {
        return Ok(token);
    }
    if let Ok(guard) = api_token_cache().read()
        && let Some(cached) = guard.as_ref()
    {
        return Ok(cached.clone());
    }
    let token = std::fs::read_to_string(default_data_dir().join("api-token"))
        .map(|token| token.trim().to_owned())
        .map_err(|error| format!("cannot read the local service token: {error}"))?;
    if let Ok(mut guard) = api_token_cache().write() {
        *guard = Some(token.clone());
    }
    Ok(token)
}

fn api_read_token() -> Result<String, String> {
    if let Ok(guard) = api_read_token_cache().read()
        && let Some(cached) = guard.as_ref()
    {
        return Ok(cached.clone());
    }
    let token = std::fs::read_to_string(default_data_dir().join("api-read-token"))
        .map(|token| token.trim().to_owned())
        .map_err(|error| format!("cannot read the local service read token: {error}"))?;
    if let Ok(mut guard) = api_read_token_cache().write() {
        *guard = Some(token.clone());
    }
    Ok(token)
}

fn default_data_dir() -> std::path::PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
    } else {
        std::env::var_os("XDG_STATE_HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(std::env::temp_dir)
                    .join(".local/state")
            })
    };
    let current = base.join("sayit");
    let legacy = base.join(if cfg!(windows) {
        "SayTheRest"
    } else {
        "say-the-rest"
    });
    if !current.exists() && legacy.exists() && std::fs::rename(&legacy, &current).is_err() {
        return legacy;
    }
    current
}

#[tauri::command]
fn export_history(source: String, destination: String) -> Result<(), String> {
    let source = std::path::PathBuf::from(source)
        .canonicalize()
        .map_err(|error| format!("archived audio is unavailable: {error}"))?;
    let history = default_data_dir()
        .join("history")
        .canonicalize()
        .map_err(|error| format!("history directory is unavailable: {error}"))?;
    if !source.starts_with(history)
        || source.extension().and_then(|extension| extension.to_str()) != Some("wav")
    {
        return Err("only archived history WAV files can be exported".into());
    }
    let destination = std::path::PathBuf::from(destination);
    if destination.as_os_str().is_empty() || destination.is_dir() {
        return Err("choose a destination WAV filename".into());
    }
    std::fs::copy(source, destination)
        .map(|_| ())
        .map_err(|error| format!("cannot export audio: {error}"))
}

#[tauri::command]
fn start_voice_recording(
    state: tauri::State<'_, recorder::RecorderState>,
    maximum_seconds: Option<usize>,
) -> Result<recorder::RecordingStatus, String> {
    recorder::start(&state, maximum_seconds.unwrap_or(15))
}

#[tauri::command]
fn voice_recording_status(
    state: tauri::State<'_, recorder::RecorderState>,
) -> Result<recorder::RecordingStatus, String> {
    recorder::status(&state)
}

#[tauri::command]
fn stop_voice_recording(
    state: tauri::State<'_, recorder::RecorderState>,
) -> Result<recorder::RecordingResult, String> {
    recorder::stop(&state, &default_data_dir().join("recordings"))
}

#[tauri::command]
fn cancel_voice_recording(state: tauri::State<'_, recorder::RecorderState>) -> Result<(), String> {
    recorder::cancel(&state)
}

#[tauri::command]
fn discard_voice_recording(path: String) -> Result<(), String> {
    let recordings = default_data_dir().join("recordings");
    let candidate = std::path::PathBuf::from(path);
    if candidate.parent() != Some(recordings.as_path())
        || candidate.extension().and_then(|value| value.to_str()) != Some("wav")
    {
        return Err("only temporary sayIt recordings can be discarded".into());
    }
    match std::fs::remove_file(candidate) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("cannot discard temporary recording: {error}")),
    }
}

#[tauri::command]
fn desktop_diagnostics() -> Value {
    let session = if cfg!(windows) {
        "windows"
    } else if std::env::var_os("WAYLAND_DISPLAY").is_some() && std::env::var_os("DISPLAY").is_none()
    {
        "wayland-native"
    } else if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        "wayland-with-xwayland"
    } else {
        "x11"
    };
    let selection_support = match session {
        "wayland-native" => {
            "AT-SPI selection; explicit clipboard access uses compositor data-control or a user-approved desktop portal"
        }
        "windows" => "UI Automation selection with copy-based fallback available",
        _ => "AT-SPI selection with copy-based fallback available",
    };
    let startup_requested = load_desktop_settings().launch_at_login;
    #[cfg(target_os = "linux")]
    let startup_active = startup_requested
        && std::process::Command::new("systemctl")
            .args(["--user", "is-enabled", "--quiet", "sayit.service"])
            .status()
            .is_ok_and(|status| status.success());
    #[cfg(not(target_os = "linux"))]
    let startup_active = startup_requested;
    serde_json::json!({
        "platform": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
        "session": session,
        "selection_support": selection_support,
        "launch_at_login_requested": startup_requested,
        "launch_at_login_active": startup_active,
        "token_available": api_token().is_ok()
    })
}

fn authorized(request: reqwest::RequestBuilder) -> Result<reqwest::RequestBuilder, String> {
    Ok(request.bearer_auth(api_token()?))
}

fn authorized_read(request: reqwest::RequestBuilder) -> Result<reqwest::RequestBuilder, String> {
    Ok(request.bearer_auth(api_read_token()?))
}

#[tauri::command]
async fn service_get(
    resource: String,
    cache: tauri::State<'_, api_cache::SnapshotCache>,
) -> Result<Value, String> {
    let resource = safe_resource(&resource)?;
    if resource == "state" {
        return cache.get(|| read_service_resource(resource)).await;
    }
    read_service_resource(resource).await
}

async fn read_service_resource(resource: &str) -> Result<Value, String> {
    let requires_admin = resource == "tokens" || resource.starts_with("tokens/");
    let build_request = |url: &str| -> Result<reqwest::RequestBuilder, String> {
        if requires_admin {
            authorized(http_client().get(url))
        } else {
            authorized_read(http_client().get(url))
        }
    };
    let url = format!("{}/{resource}", service_url());
    let mut response = match build_request(&url)?.send().await {
        Ok(res) => res,
        Err(_) => {
            invalidate_service_url_cache();
            let retry_url = format!("{}/{resource}", service_url());
            build_request(&retry_url)?
                .send()
                .await
                .map_err(|error| error.to_string())?
        }
    };
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        invalidate_cached_tokens();
        let retry_url = format!("{}/{resource}", service_url());
        response = build_request(&retry_url)?
            .send()
            .await
            .map_err(|error| error.to_string())?;
    }
    checked_service_response(response)
        .await?
        .json()
        .await
        .map_err(|error| error.to_string())
}

async fn checked_service_response(
    mut response: reqwest::Response,
) -> Result<reqwest::Response, String> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status();
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| error.to_string())? {
        body.extend_from_slice(&chunk[..chunk.len().min(4096 - body.len())]);
        if body.len() == 4096 {
            break;
        }
    }
    let detail = String::from_utf8_lossy(&body);
    Err(if detail.trim().is_empty() {
        format!("Service request failed: {status}")
    } else {
        detail.trim().to_owned()
    })
}

#[tauri::command]
async fn service_post(
    resource: String,
    body: Option<Value>,
    cache: tauri::State<'_, api_cache::SnapshotCache>,
) -> Result<Option<Value>, String> {
    let resource = safe_resource(&resource)?;
    let url = format!("{}/{resource}", service_url());
    let send = |body: &Option<Value>| -> Result<reqwest::RequestBuilder, String> {
        let request = authorized(http_client().post(&url))?;
        Ok(match body {
            Some(body) => request.json(body),
            None => request,
        })
    };
    let mut response = send(&body)?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        invalidate_cached_tokens();
        response = send(&body)?
            .send()
            .await
            .map_err(|error| error.to_string())?;
    }
    let response = checked_service_response(response).await?;
    cache.invalidate();
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    if bytes.is_empty() {
        return Ok(None);
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn service_patch(
    resource: String,
    body: Option<Value>,
    cache: tauri::State<'_, api_cache::SnapshotCache>,
) -> Result<Option<Value>, String> {
    let resource = safe_resource(&resource)?;
    let url = format!("{}/{resource}", service_url());
    let send = |body: &Option<Value>| -> Result<reqwest::RequestBuilder, String> {
        let request = authorized(http_client().patch(&url))?;
        Ok(match body {
            Some(body) => request.json(body),
            None => request,
        })
    };
    let mut response = send(&body)?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        invalidate_cached_tokens();
        response = send(&body)?
            .send()
            .await
            .map_err(|error| error.to_string())?;
    }
    let response = checked_service_response(response).await?;
    cache.invalidate();
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    if bytes.is_empty() {
        return Ok(None);
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn service_delete(
    resource: String,
    cache: tauri::State<'_, api_cache::SnapshotCache>,
) -> Result<Option<Value>, String> {
    let resource = safe_resource(&resource)?;
    let url = format!("{}/{resource}", service_url());
    let mut response = authorized(http_client().delete(&url))?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        invalidate_cached_tokens();
        response = authorized(http_client().delete(&url))?
            .send()
            .await
            .map_err(|error| error.to_string())?;
    }
    let response = checked_service_response(response).await?;
    cache.invalidate();
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    if bytes.is_empty() {
        return Ok(None);
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn service_info() -> Result<Value, String> {
    invalidate_service_url_cache();
    let base = service_url();
    let health = http_client()
        .get(format!("{base}/health"))
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await
        .ok()
        .filter(|res| res.status().is_success());
    let health_json = match health {
        Some(res) => res.json::<Value>().await.ok(),
        None => None,
    };
    Ok(serde_json::json!({
        "connected": health_json.is_some(),
        "base_url": base,
        "desktop_version": env!("CARGO_PKG_VERSION"),
        "service_version": health_json.as_ref().and_then(|h| h.get("service_version")).cloned().unwrap_or(Value::Null),
        "protocol_version": health_json.as_ref().and_then(|h| h.get("protocol_version")).cloned().unwrap_or(Value::Null),
        "http_api_enabled": health_json.as_ref().and_then(|h| h.get("http_api_enabled")).and_then(Value::as_bool).unwrap_or(true),
        "http_api_port": health_json.as_ref().and_then(|h| h.get("http_api_port")).and_then(Value::as_u64).unwrap_or(55391),
    }))
}

#[tauri::command]
async fn restart_service(cache: tauri::State<'_, api_cache::SnapshotCache>) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(restart_platform_service)
        .await
        .map_err(|error| format!("service restart task failed: {error}"))??;
    invalidate_service_url_cache();
    invalidate_cached_tokens();
    cache.invalidate();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        invalidate_service_url_cache();
        let info = service_info().await?;
        if info.get("connected").and_then(Value::as_bool) == Some(true) {
            return Ok(info);
        }
        if std::time::Instant::now() >= deadline {
            return Err("timed out waiting for the restarted service to become ready".into());
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

#[cfg(target_os = "linux")]
fn restart_platform_service() -> Result<(), String> {
    let has_systemd = std::process::Command::new("systemctl")
        .args(["--user", "cat", "sayit.service"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if has_systemd {
        let output = std::process::Command::new("systemctl")
            .args(["--user", "restart", "sayit.service"])
            .output()
            .map_err(|error| format!("cannot run systemctl: {error}"))?;
        if !output.status.success() {
            return Err(format!(
                "failed to restart sayit.service: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        return Ok(());
    }
    let _ = std::process::Command::new("pkill")
        .args(["-TERM", "-x", "sayit-service"])
        .status();
    std::thread::sleep(std::time::Duration::from_millis(300));
    let service_bin = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("sayit-service")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("sayit-service"));
    std::process::Command::new(&service_bin)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|error| format!("cannot launch {}: {error}", service_bin.display()))?;
    Ok(())
}

#[cfg(windows)]
fn restart_platform_service() -> Result<(), String> {
    let _ = std::process::Command::new("schtasks.exe")
        .args(["/End", "/TN", "sayIt"])
        .status();
    let _ = std::process::Command::new("taskkill.exe")
        .args(["/IM", "sayit-service.exe", "/T", "/F"])
        .status();
    std::thread::sleep(std::time::Duration::from_millis(400));
    let started_task = std::process::Command::new("schtasks.exe")
        .args(["/Run", "/TN", "sayIt"])
        .status()
        .is_ok_and(|s| s.success());
    if !started_task {
        let service_bin = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join("sayit-service.exe")))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("sayit-service.exe"));
        std::process::Command::new(&service_bin)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|error| format!("cannot launch {}: {error}", service_bin.display()))?;
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn restart_platform_service() -> Result<(), String> {
    Err("service restart is not supported on this platform".into())
}

#[tauri::command]
async fn export_diagnostics(destination: String) -> Result<(), String> {
    let destination = std::path::PathBuf::from(destination);
    if destination.as_os_str().is_empty() || destination.is_dir() {
        return Err("choose a destination JSON filename".into());
    }
    let url = format!("{}/diagnostics/export", service_url());
    let mut response = authorized(http_client().get(&url))?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        invalidate_cached_tokens();
        response = authorized(http_client().get(&url))?
            .send()
            .await
            .map_err(|error| error.to_string())?;
    }
    let response = checked_service_response(response).await?;
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    std::fs::write(&destination, &bytes)
        .map_err(|error| format!("cannot save diagnostic bundle: {error}"))
}

fn safe_resource(resource: &str) -> Result<&str, String> {
    if resource.is_empty()
        || resource.starts_with('/')
        || resource.contains("..")
        || resource.contains('?')
    {
        return Err("invalid service resource".into());
    }
    Ok(resource)
}

fn tray_image() -> Image<'static> {
    let size = 32usize;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 4..28 {
        let half = 3 + ((y as isize - 16).unsigned_abs() / 3);
        for x in (16 - half)..=(16 + half) {
            let offset = (y * size + x) * 4;
            rgba[offset..offset + 4].copy_from_slice(&[238, 83, 47, 255]);
        }
    }
    Image::new_owned(rgba, size as u32, size as u32)
}

fn handle_capture(app: tauri::AppHandle, kind: CaptureKind) {
    tauri::async_runtime::spawn(async move {
        eprintln!("shortcut capture started: {}", kind.source());
        let result = tauri::async_runtime::spawn_blocking(move || selection::capture(kind)).await;
        let mut result = match result {
            Ok(result) => result,
            Err(error) => Err(format!("selection worker failed: {error}")),
        };
        #[cfg(target_os = "linux")]
        if kind == CaptureKind::Clipboard
            && result.is_err()
            && selection::portal_clipboard_required()
        {
            result = selection::capture_portal_clipboard().await;
        }
        let status = match result {
            Ok(text) => {
                let client = http_client();
                let threshold =
                    match authorized_read(client.get(format!("{}/settings", service_url()))) {
                        Ok(request) => match request.send().await {
                            Ok(response) => response
                                .json::<Value>()
                                .await
                                .ok()
                                .and_then(|settings| {
                                    settings
                                        .get("long_text_confirmation_characters")
                                        .and_then(Value::as_u64)
                                })
                                .unwrap_or(20_000),
                            Err(_) => 20_000,
                        },
                        Err(_) => 20_000,
                    };
                let character_count = text.chars().count();
                if character_count as u64 > threshold {
                    let _ = app.emit(
                        "long-text-request",
                        serde_json::json!({
                            "text": text,
                            "kind": kind.source(),
                            "characters": character_count,
                            "threshold": threshold
                        }),
                    );
                    let _ = presentation::show_management(&app, "player");
                    return;
                }
                let response = match authorized(client.post(format!("{}/jobs", service_url()))) {
                    Ok(request) => request,
                    Err(error) => {
                        return app
                            .emit(
                                "capture-status",
                                serde_json::json!({
                                    "ok": false,
                                    "kind": kind.source(),
                                    "error": error
                                }),
                            )
                            .map_err(|_| ())
                            .unwrap_or(());
                    }
                }
                .json(&serde_json::json!({
                    "text": text,
                    "source": kind.source(),
                    "queue_policy": "replace",
                    "confirmed_long_text": false
                }))
                .send()
                .await;
                match response {
                    Ok(response) if response.status().is_success() => {
                        serde_json::json!({"ok": true, "kind": kind.source()})
                    }
                    Ok(response) => serde_json::json!({
                        "ok": false,
                        "kind": kind.source(),
                        "error": format!("speech service returned {}", response.status())
                    }),
                    Err(error) => serde_json::json!({
                        "ok": false,
                        "kind": kind.source(),
                        "error": format!("speech service is unavailable: {error}")
                    }),
                }
            }
            Err(error) => serde_json::json!({
                "ok": false,
                "kind": kind.source(),
                "error": error
            }),
        };
        let failed = status.get("ok").and_then(Value::as_bool) == Some(false);
        if failed {
            eprintln!(
                "shortcut capture failed ({}): {}",
                kind.source(),
                status
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error")
            );
        } else {
            eprintln!("shortcut capture submitted: {}", kind.source());
        }
        let _ = app.emit("capture-status", status);
        if failed {
            let _ = presentation::show_player(&app, None);
        }
    });
}

fn handle_tray_playback(app: tauri::AppHandle, toggle: bool) {
    tauri::async_runtime::spawn(async move {
        let result = async {
            let client = http_client();
            let resource = if toggle {
                let state = authorized_read(client.get(format!("{}/state", service_url())))?
                    .send()
                    .await
                    .map_err(|error| error.to_string())?
                    .error_for_status()
                    .map_err(|error| error.to_string())?
                    .json::<Value>()
                    .await
                    .map_err(|error| error.to_string())?;
                match state.pointer("/playback/state").and_then(Value::as_str) {
                    Some("paused") => "playback/resume",
                    Some("playing") => "playback/pause",
                    _ => return Err("nothing is currently playing".into()),
                }
            } else {
                "playback/stop"
            };
            authorized(client.post(format!("{}/{resource}", service_url())))?
                .send()
                .await
                .map_err(|error| error.to_string())?
                .error_for_status()
                .map_err(|error| error.to_string())?;
            Ok::<_, String>(if toggle {
                "Playback updated"
            } else {
                "Playback stopped"
            })
        }
        .await;
        let failed = result.is_err();
        let status = match result {
            Ok(message) => serde_json::json!({"ok": true, "message": message}),
            Err(error) => serde_json::json!({"ok": false, "message": error}),
        };
        let _ = app.emit("desktop-action-status", status);
        if failed {
            let _ = presentation::show_player(&app, None);
        }
    });
}

fn tray_status_text(state: &Value) -> (String, String, bool) {
    let playback = &state["playback"];
    let status = playback["state"].as_str();
    let position = playback["position_seconds"].as_f64().unwrap_or(0.0);
    let duration = playback["duration_seconds"].as_f64().unwrap_or(0.0);
    let queue = state["queue_depth"].as_u64().unwrap_or(0);
    let clock = |seconds: f64| {
        let seconds = seconds.max(0.0).floor() as u64;
        format!("{}:{:02}", seconds / 60, seconds % 60)
    };
    match status {
        Some("playing") => (
            format!("Speaking · {} / {}", clock(position), clock(duration)),
            "Pause".into(),
            true,
        ),
        Some("paused") => (
            format!("Paused · {} / {}", clock(position), clock(duration)),
            "Resume".into(),
            true,
        ),
        Some("synthesizing") => (
            if queue > 0 {
                format!("Generating locally · {queue} queued")
            } else {
                "Generating speech locally".into()
            },
            "Pause / resume".into(),
            false,
        ),
        _ if queue > 0 => (
            format!("Ready · {queue} queued"),
            "Pause / resume".into(),
            false,
        ),
        _ => (
            "Ready · local speech".into(),
            "Pause / resume".into(),
            false,
        ),
    }
}

fn start_tray_status_poll(
    status_item: MenuItem<tauri::Wry>,
    pause_item: MenuItem<tauri::Wry>,
    stop_item: MenuItem<tauri::Wry>,
    refresh: std::sync::Arc<tokio::sync::Notify>,
) {
    tauri::async_runtime::spawn(async move {
        let mut last_rendered: Option<(String, String, bool)> = None;
        loop {
            let state = match authorized_read(http_client().get(format!("{}/state", service_url())))
            {
                Ok(request) => match request.send().await {
                    Ok(response) if response.status().is_success() => {
                        response.json::<Value>().await.ok()
                    }
                    Ok(response) if response.status() == reqwest::StatusCode::UNAUTHORIZED => {
                        invalidate_cached_tokens();
                        None
                    }
                    _ => None,
                },
                Err(_) => None,
            };
            let rendered = state
                .as_ref()
                .map(tray_status_text)
                .unwrap_or_else(|| ("Service unavailable".into(), "Pause / resume".into(), false));
            if last_rendered.as_ref() != Some(&rendered) {
                let (status, pause, controls_enabled) = &rendered;
                let _ = status_item.set_text(status);
                let _ = pause_item.set_text(pause);
                let _ = pause_item.set_enabled(*controls_enabled);
                let _ = stop_item.set_enabled(*controls_enabled);
                last_rendered = Some(rendered);
            }
            let active = state
                .as_ref()
                .and_then(|s| s.pointer("/playback/state").and_then(Value::as_str))
                .is_some_and(|s| matches!(s, "playing" | "synthesizing"));
            let delay = if active {
                std::time::Duration::from_secs(2)
            } else {
                std::time::Duration::from_secs(30)
            };
            tokio::select! {
                _ = tokio::time::sleep(delay) => {}
                _ = refresh.notified() => {}
            }
        }
    });
}

fn start_service_event_bridge(
    app: tauri::AppHandle,
    tray_refresh: std::sync::Arc<tokio::sync::Notify>,
) {
    tauri::async_runtime::spawn(async move {
        loop {
            let response = match authorized_read(http_client().get(format!("{}/events", service_url())))
            {
                Ok(request) => request.send().await,
                Err(error) => {
                    eprintln!("service event stream unavailable: {error}");
                    tokio::time::sleep(std::time::Duration::from_secs(15)).await;
                    continue;
                }
            };
            let Ok(mut response) = response else {
                tokio::time::sleep(std::time::Duration::from_secs(15)).await;
                continue;
            };
            if response.status() == reqwest::StatusCode::UNAUTHORIZED {
                invalidate_cached_tokens();
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                continue;
            }
            if !response.status().is_success() {
                tokio::time::sleep(std::time::Duration::from_secs(15)).await;
                continue;
            }
            tray_refresh.notify_one();
            let mut pending = String::new();
            loop {
                match response.chunk().await {
                    Ok(Some(chunk)) => {
                        pending.push_str(&String::from_utf8_lossy(&chunk));
                        while let Some(end) = pending.find("\n\n") {
                            let frame = pending[..end].to_owned();
                            pending.drain(..end + 2);
                            let data = frame
                                .lines()
                                .filter_map(|line| line.strip_prefix("data:"))
                                .map(str::trim_start)
                                .collect::<String>();
                            if let Ok(event) = serde_json::from_str::<Value>(&data) {
                                if matches!(
                                    event["resource"].as_str(),
                                    Some("playback" | "jobs" | "settings" | "state")
                                ) {
                                    app.state::<api_cache::SnapshotCache>().invalidate();
                                    tray_refresh.notify_one();
                                }
                                let _ = app.emit("service-event", event);
                            }
                        }
                    }
                    Ok(None) | Err(_) => break,
                }
            }
            tray_refresh.notify_one();
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
    });
}

fn main() {
    let mut builder = tauri::Builder::default().plugin(tauri_plugin_dialog::init());
    if !desktop_test_mode() {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, args, _cwd| {
            if args.iter().any(|arg| arg == "--read-selection") {
                handle_capture(app.clone(), CaptureKind::Selection);
                return;
            }
            if args.iter().any(|arg| arg == "--read-clipboard") {
                handle_capture(app.clone(), CaptureKind::Clipboard);
                return;
            }
            let _ = presentation::show_player(app, None);
        }));
    }
    builder
        .invoke_handler(tauri::generate_handler![
            presentation::open_management,
            presentation::open_player,
            presentation::close_player,
            presentation::window_visible,
            presentation::desktop_context,
            presentation::read_clipboard,
            presentation::quit_desktop,
            service_get,
            service_post,
            service_patch,
            service_delete,
            service_info,
            restart_service,
            export_diagnostics,
            export_history,
            desktop_diagnostics,
            desktop_settings,
            update_desktop_settings,
            check_for_updates,
            install_update,
            start_voice_recording,
            voice_recording_status,
            stop_voice_recording,
            cancel_voice_recording,
            discard_voice_recording
        ])
        .manage(presentation::PresentationState::default())
        .manage(api_cache::SnapshotCache::default())
        .manage(DesktopState(RwLock::new(load_desktop_settings())))
        .manage(recorder::RecorderState(std::sync::Mutex::new(None)))
        .setup(|app| {
            #[cfg(debug_assertions)]
            ui_test::install(app.handle());
            app.handle().plugin(
                tauri_plugin_global_shortcut::Builder::new()
                    .with_handler(|app, shortcut, event| {
                        // Capture after all shortcut modifiers have been released. The
                        // selection fallback emits Ctrl+C, which becomes an unintended
                        // Ctrl+Alt+C chord when started from the key-down event.
                        if event.state != ShortcutState::Released {
                            return;
                        }
                        let settings = app.state::<DesktopState>();
                        let Ok(settings) = settings.0.read() else {
                            return;
                        };
                        let Ok((selection, clipboard)) = parsed_shortcuts(&settings) else {
                            return;
                        };
                        if shortcut == &selection {
                            handle_capture(app.clone(), CaptureKind::Selection);
                        } else if shortcut == &clipboard {
                            handle_capture(app.clone(), CaptureKind::Clipboard);
                        }
                    })
                    .build(),
            )?;
            let settings = app
                .state::<DesktopState>()
                .0
                .read()
                .map_err(|_| "desktop settings lock is unavailable")?
                .clone();
            if !desktop_test_mode() {
                register_shortcuts(app.handle(), &settings)?;
            }
            let status = MenuItem::with_id(
                app,
                "status",
                "Connecting to local service…",
                false,
                None::<&str>,
            )?;
            let open = MenuItem::with_id(app, "open", "Show player", true, None::<&str>)?;
            let management = MenuItem::with_id(app, "settings", "Settings…", true, None::<&str>)?;
            let read_selection =
                MenuItem::with_id(app, "read-selection", "Read selection", true, None::<&str>)?;
            let read_clipboard =
                MenuItem::with_id(app, "read-clipboard", "Read clipboard", true, None::<&str>)?;
            let pause_resume =
                MenuItem::with_id(app, "pause-resume", "Pause / resume", false, None::<&str>)?;
            let stop = MenuItem::with_id(app, "stop", "Stop", false, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(
                app,
                &[
                    &status,
                    &open,
                    &management,
                    &read_selection,
                    &read_clipboard,
                    &pause_resume,
                    &stop,
                    &quit,
                ],
            )?;
            if !desktop_test_mode() {
                TrayIconBuilder::new()
                    .icon(tray_image())
                    .menu(&menu)
                    .show_menu_on_left_click(false)
                    .on_tray_icon_event(|tray, event| {
                        if let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            rect,
                            ..
                        } = event
                        {
                            let _ = presentation::show_player(tray.app_handle(), Some(rect));
                        }
                    })
                    .on_menu_event(|app, event| match event.id.as_ref() {
                        "open" => {
                            let _ = presentation::show_player(app, None);
                        }
                        "settings" => {
                            let _ = presentation::show_management(app, "settings");
                        }
                        "read-selection" => handle_capture(app.clone(), CaptureKind::Selection),
                        "read-clipboard" => handle_capture(app.clone(), CaptureKind::Clipboard),
                        "pause-resume" => handle_tray_playback(app.clone(), true),
                        "stop" => handle_tray_playback(app.clone(), false),
                        "quit" => app.exit(0),
                        _ => {}
                    })
                    .build(app)?;
            }
            let tray_refresh = std::sync::Arc::new(tokio::sync::Notify::new());
            start_service_event_bridge(app.handle().clone(), tray_refresh.clone());
            start_tray_status_poll(status, pause_resume, stop, tray_refresh);
            Ok(())
        })
        .on_page_load(|webview, payload| {
            #[cfg(debug_assertions)]
            ui_test::page_loaded(webview, payload);
            #[cfg(not(debug_assertions))]
            let _ = (webview, payload);
        })
        .on_window_event(|window, event| {
            if window.label() == "player"
                && let tauri::WindowEvent::Focused(focused) = event
            {
                let state = window.state::<presentation::PresentationState>();
                if *focused {
                    state
                        .has_focus
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    #[cfg(target_os = "linux")]
                    state
                        .focus_epoch
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else if state
                    .has_focus
                    .swap(false, std::sync::atomic::Ordering::Relaxed)
                {
                    #[cfg(target_os = "linux")]
                    {
                        let epoch = state
                            .focus_epoch
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                            .wrapping_add(1);
                        presentation::hide_after_focus_loss(window.clone(), epoch);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = presentation::hide(window.app_handle(), "player");
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = presentation::hide(window.app_handle(), window.label());
            }
        })
        .run(tauri::generate_context!())
        .expect("failed to run sayIt desktop application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_proxy_rejects_path_traversal() {
        assert!(safe_resource("../secrets").is_err());
        assert!(safe_resource("models/piper/install").is_ok());
        assert_eq!(
            validate_local_service_url("http://127.0.0.1:55400/v1/").unwrap(),
            "http://127.0.0.1:55400/v1"
        );
        assert!(validate_local_service_url("https://127.0.0.1:55400/v1").is_err());
        assert!(validate_local_service_url("http://example.com:55391/v1").is_err());
        assert!(validate_local_service_url("http://127.0.0.1:55391/v2").is_err());
    }

    #[test]
    fn linux_packages_supervise_the_shortcut_host_separately() {
        let appimage_unit =
            include_str!("../../../../packaging/linux-appimage/sayit-appimage-desktop.service");
        let installed_unit = include_str!("../../../../packaging/linux/sayit-desktop.service");
        let app_run = include_str!("../../../../packaging/linux-appimage/AppRun");
        for unit in [appimage_unit, installed_unit] {
            assert!(unit.contains("Restart=on-failure"));
            assert!(unit.contains("Wants=sayit.service"));
        }
        assert!(appimage_unit.contains("--desktop"));
        assert!(app_run.contains("restart sayit-desktop.service"));
        assert!(app_run.contains("import-environment DISPLAY WAYLAND_DISPLAY"));
        assert!(app_run.contains("cd \"$APP_ROOT/usr\""));
        assert!(app_run.contains("WEBKIT_INJECTED_BUNDLE_PATH"));
    }

    #[test]
    fn packaged_installers_are_offline_and_require_no_developer_toolchain() {
        let linux = include_str!("../../../../packaging/setup.sh");
        let windows = include_str!("../../../../packaging/setup.ps1");
        for setup in [linux, windows] {
            let lower = setup.to_ascii_lowercase();
            for forbidden in [
                "cargo",
                "python",
                "curl ",
                "wget ",
                "invoke-webrequest",
                "http://",
                "https://",
            ] {
                assert!(
                    !lower.contains(forbidden),
                    "installer contains forbidden dependency or network operation: {forbidden}"
                );
            }
            assert!(setup.contains("sayit-service"));
            assert!(setup.contains("sayit-desktop"));
        }
        assert!(windows.contains("-RestartCount 999"));
        assert!(windows.contains("-DontStopIfGoingOnBatteries"));
        let packaging = include_str!("../../../../scripts/package-release.sh");
        assert!(packaging.contains("SHERPA_SHA256="));
        assert!(packaging.contains("LINUXDEPLOY_SHA256="));
        assert!(packaging.contains("APPIMAGETOOL_SHA256="));
        assert!(packaging.contains("verify_sha256"));
        assert!(packaging.contains("WebKitNetworkProcess"));
        assert!(packaging.contains("WebKitWebProcess"));
        assert!(packaging.contains("libwebkit2gtkinjectedbundle.so"));
        assert!(packaging.contains("libwebkit2gtk-4.1.so*"));
        assert!(packaging.contains("skills/sayit/SKILL.md"));
        assert!(packaging.contains("$DEB_ROOT/opt/sayit/"));
        assert!(packaging.contains("$APPDIR/usr/share/sayit/"));
        let skill = include_str!("../../../../skills/sayit/SKILL.md");
        assert!(skill.contains("name: sayit"));
        assert!(skill.contains("sayit skill path"));
    }

    #[test]
    fn legacy_desktop_settings_keep_launch_at_login_enabled() {
        let settings: DesktopSettings = serde_json::from_str(
            r#"{"selection_shortcut":"ctrl+alt+s","clipboard_shortcut":"ctrl+alt+v"}"#,
        )
        .unwrap();
        assert!(settings.launch_at_login);
    }

    #[test]
    fn tray_status_reflects_service_and_player_state() {
        let playing = serde_json::json!({
            "queue_depth": 2,
            "playback": {
                "state": "playing",
                "position_seconds": 65.9,
                "duration_seconds": 130.2
            }
        });
        assert_eq!(
            tray_status_text(&playing),
            ("Speaking · 1:05 / 2:10".into(), "Pause".into(), true)
        );

        let paused = serde_json::json!({
            "queue_depth": 0,
            "playback": {"state": "paused", "position_seconds": 2, "duration_seconds": 9}
        });
        assert_eq!(tray_status_text(&paused).1, "Resume");
        assert!(tray_status_text(&paused).2);

        let generating = serde_json::json!({
            "queue_depth": 3,
            "playback": {"state": "synthesizing"}
        });
        assert_eq!(
            tray_status_text(&generating).0,
            "Generating locally · 3 queued"
        );
        assert!(!tray_status_text(&generating).2);
    }

    #[test]
    fn updater_compares_versions_and_accepts_only_github_https_urls() {
        assert!(newer_version("v0.2.0", "0.1.9").unwrap());
        assert!(newer_version("1.0.0", "0.99.99").unwrap());
        assert!(!newer_version("v0.1.0", "0.1.0").unwrap());
        assert!(!newer_version("0.1.0", "0.2.0").unwrap());
        assert!(newer_version("latest", "0.1.0").is_err());
        assert!(validate_release_url("https://github.com/a1denvalu3/SayTheRest/releases").is_ok());
        assert!(validate_release_url("http://github.com/a1denvalu3/SayTheRest").is_err());
        assert!(validate_release_url("https://example.com/sayIt.exe").is_err());
    }

    #[test]
    fn updater_selects_a_native_release_package() {
        let assets = vec![
            GitHubReleaseAsset {
                name: "sayit-x86_64-pc-windows-msvc.zip".into(),
                browser_download_url: "https://github.com/example/windows.zip".into(),
                size: 1,
            },
            GitHubReleaseAsset {
                name: "sayIt-Setup-x64.exe".into(),
                browser_download_url: "https://github.com/example/setup.exe".into(),
                size: 1,
            },
            GitHubReleaseAsset {
                name: "sayIt-0.2.0-x86_64.AppImage".into(),
                browser_download_url: "https://github.com/example/appimage".into(),
                size: 1,
            },
            GitHubReleaseAsset {
                name: "sayit_0.2.0_amd64.deb".into(),
                browser_download_url: "https://github.com/example/deb".into(),
                size: 1,
            },
        ];
        let selected = preferred_release_asset(&assets).unwrap();
        if cfg!(windows) {
            assert!(selected.name.ends_with("Setup-x64.exe"));
        } else {
            assert!(selected.name.ends_with("amd64.deb"));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_autostart_entries_enable_or_mask_the_desktop_process() {
        let enabled = linux_autostart_entry(true).unwrap();
        assert!(enabled.contains("Exec=\""));
        assert!(enabled.contains("X-GNOME-Autostart-enabled=true"));
        let disabled = linux_autostart_entry(false).unwrap();
        assert!(disabled.contains("Hidden=true"));
        assert!(!disabled.contains("Exec="));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn converts_shortcuts_to_gnome_accelerators() {
        assert_eq!(gnome_accelerator("ctrl+alt+s").unwrap(), "<Control><Alt>s");
        assert_eq!(
            gnome_accelerator("super+shift+F8").unwrap(),
            "<Super><Shift>F8"
        );
        assert!(gnome_accelerator("hyper+s").is_err());
    }
}
