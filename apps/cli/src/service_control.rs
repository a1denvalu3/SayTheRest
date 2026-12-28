use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use sayit_protocol::{DEFAULT_HTTP_API_PORT, Health, PROTOCOL_VERSION, ServiceEndpointInfo};
use std::{
    path::PathBuf,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct ServiceStatusReport {
    pub running: bool,
    pub base_url: String,
    pub service_version: Option<String>,
    pub cli_version: String,
    pub protocol_version: Option<u32>,
    pub expected_protocol_version: u32,
    pub protocol_compatible: Option<bool>,
    pub http_api_enabled: Option<bool>,
    pub http_api_port: Option<u16>,
    pub manager: String,
    pub manager_state: Option<String>,
}

pub fn default_data_dir() -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
    } else {
        std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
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
    if current.exists() || !legacy.exists() {
        current
    } else {
        legacy
    }
}

pub fn resolve_service_url(explicit: Option<&str>) -> String {
    if let Some(url) = explicit {
        return url.trim_end_matches('/').to_owned();
    }
    if let Ok(url) = std::env::var("SAYIT_SERVICE_URL")
        && !url.trim().is_empty()
    {
        return url.trim().trim_end_matches('/').to_owned();
    }
    let endpoint_path = default_data_dir().join("service-endpoint.json");
    if let Ok(bytes) = std::fs::read(&endpoint_path)
        && let Ok(info) = serde_json::from_slice::<ServiceEndpointInfo>(&bytes)
        && !info.base_url.trim().is_empty()
    {
        return info.base_url.trim().trim_end_matches('/').to_owned();
    }
    format!("http://127.0.0.1:{DEFAULT_HTTP_API_PORT}/v1")
}

pub fn check_protocol_compatibility(health: &Health) -> Result<()> {
    if health.protocol_version != PROTOCOL_VERSION {
        let svc_ver = if health.service_version.is_empty() {
            "unknown"
        } else {
            health.service_version.as_str()
        };
        bail!(
            "protocol version mismatch: CLI expects protocol v{PROTOCOL_VERSION} (sayit v{}), \
             but running service reports protocol v{} (sayit-service v{svc_ver}); \
             run `sayit service restart` or update to matching binaries",
            env!("CARGO_PKG_VERSION"),
            health.protocol_version
        );
    }
    Ok(())
}

pub fn probe_health(base: &str) -> Option<Health> {
    let client = Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .ok()?;
    let response = client.get(format!("{base}/health")).send().ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json::<Health>().ok()
}

pub fn status(explicit_url: Option<&str>, json: bool) -> Result<()> {
    let base = resolve_service_url(explicit_url);
    let health = probe_health(&base);
    let (manager, manager_state) = detect_service_manager();
    let report = build_report(&base, health.as_ref(), manager, manager_state);
    print_report(&report, json)?;
    if let Some(health) = health.as_ref() {
        check_protocol_compatibility(health)?;
    }
    Ok(())
}

pub fn start(explicit_url: Option<&str>, json: bool) -> Result<()> {
    let base = resolve_service_url(explicit_url);
    if let Some(health) = probe_health(&base) {
        check_protocol_compatibility(&health)?;
        let (manager, manager_state) = detect_service_manager();
        let report = build_report(&base, Some(&health), manager, manager_state);
        print_report(&report, json)?;
        return Ok(());
    }
    start_platform_service()?;
    let (final_base, health) = wait_for_health(explicit_url, Duration::from_secs(6))?;
    check_protocol_compatibility(&health)?;
    let (manager, manager_state) = detect_service_manager();
    let report = build_report(&final_base, Some(&health), manager, manager_state);
    print_report(&report, json)?;
    Ok(())
}

pub fn stop(explicit_url: Option<&str>, json: bool) -> Result<()> {
    stop_platform_service()?;
    let base = resolve_service_url(explicit_url);
    let deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < deadline {
        if probe_health(&base).is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    let health = probe_health(&base);
    let (manager, manager_state) = detect_service_manager();
    let report = build_report(&base, health.as_ref(), manager, manager_state);
    print_report(&report, json)?;
    if report.running {
        bail!("sayIt service is still responding at {base}");
    }
    Ok(())
}

pub fn restart(explicit_url: Option<&str>, json: bool) -> Result<()> {
    restart_platform_service()?;
    let (final_base, health) = wait_for_health(explicit_url, Duration::from_secs(6))?;
    check_protocol_compatibility(&health)?;
    let (manager, manager_state) = detect_service_manager();
    let report = build_report(&final_base, Some(&health), manager, manager_state);
    print_report(&report, json)?;
    Ok(())
}

fn build_report(
    base: &str,
    health: Option<&Health>,
    manager: String,
    manager_state: Option<String>,
) -> ServiceStatusReport {
    ServiceStatusReport {
        running: health.is_some(),
        base_url: base.to_owned(),
        service_version: health
            .map(|h| h.service_version.clone())
            .filter(|v| !v.is_empty()),
        cli_version: env!("CARGO_PKG_VERSION").to_owned(),
        protocol_version: health.map(|h| h.protocol_version),
        expected_protocol_version: PROTOCOL_VERSION,
        protocol_compatible: health.map(|h| h.protocol_version == PROTOCOL_VERSION),
        http_api_enabled: health.map(|h| h.http_api_enabled),
        http_api_port: health.map(|h| h.http_api_port),
        manager,
        manager_state,
    }
}

fn print_report(report: &ServiceStatusReport, json: bool) -> Result<()> {
    if json {
        let value = serde_json::json!({
            "running": report.running,
            "base_url": report.base_url,
            "service_version": report.service_version,
            "cli_version": report.cli_version,
            "protocol_version": report.protocol_version,
            "expected_protocol_version": report.expected_protocol_version,
            "protocol_compatible": report.protocol_compatible,
            "http_api_enabled": report.http_api_enabled,
            "http_api_port": report.http_api_port,
            "manager": report.manager,
            "manager_state": report.manager_state,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
        return Ok(());
    }
    println!(
        "Status:    {}",
        if report.running { "running" } else { "stopped" }
    );
    println!("Base URL:  {}", report.base_url);
    if let Some(version) = &report.service_version {
        println!("Version:   v{version} (CLI v{})", report.cli_version);
    } else {
        println!("CLI:       v{}", report.cli_version);
    }
    if let Some(proto) = report.protocol_version {
        let compat = if report.protocol_compatible == Some(true) {
            "compatible"
        } else {
            "MISMATCH"
        };
        println!(
            "Protocol:  v{proto} (expected v{} · {compat})",
            report.expected_protocol_version
        );
    }
    if let (Some(enabled), Some(port)) = (report.http_api_enabled, report.http_api_port) {
        println!(
            "HTTP API:  {} (port {port})",
            if enabled { "enabled" } else { "disabled" }
        );
    }
    match &report.manager_state {
        Some(state) => println!("Manager:   {} ({state})", report.manager),
        None => println!("Manager:   {}", report.manager),
    }
    Ok(())
}

fn wait_for_health(explicit_url: Option<&str>, timeout: Duration) -> Result<(String, Health)> {
    let deadline = Instant::now() + timeout;
    loop {
        let base = resolve_service_url(explicit_url);
        if let Some(health) = probe_health(&base) {
            return Ok((base, health));
        }
        if Instant::now() >= deadline {
            bail!(
                "timed out waiting for sayIt service to respond at {base}/health; \
                 check service logs for startup errors"
            );
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn sibling_service_binary() -> Result<PathBuf> {
    let binary_name = if cfg!(windows) {
        "sayit-service.exe"
    } else {
        "sayit-service"
    };
    if let Ok(exe) = std::env::current_exe() {
        for base in [std::fs::canonicalize(&exe).ok(), Some(exe)]
            .into_iter()
            .flatten()
        {
            if let Some(dir) = base.parent() {
                let candidate = dir.join(binary_name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    Ok(PathBuf::from(binary_name))
}

#[cfg(target_os = "linux")]
fn systemd_unit_exists() -> bool {
    let unit_path = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
                .join(".config")
        })
        .join("systemd/user/sayit.service");
    if unit_path.is_file() {
        return true;
    }
    Command::new("systemctl")
        .args(["--user", "cat", "sayit.service"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(target_os = "linux")]
fn detect_service_manager() -> (String, Option<String>) {
    if systemd_unit_exists() {
        let output = Command::new("systemctl")
            .args(["--user", "is-active", "sayit.service"])
            .output()
            .ok();
        let state = output
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty());
        ("systemd --user (sayit.service)".into(), state)
    } else {
        ("standalone".into(), None)
    }
}

#[cfg(target_os = "linux")]
fn run_systemctl(action: &str) -> Result<()> {
    let output = Command::new("systemctl")
        .args(["--user", action, "sayit.service"])
        .output()
        .with_context(|| format!("failed to execute `systemctl --user {action} sayit.service`"))?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        bail!(
            "`systemctl --user {action} sayit.service` failed{}",
            if detail.is_empty() {
                String::new()
            } else {
                format!(": {detail}")
            }
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn start_platform_service() -> Result<()> {
    if systemd_unit_exists() {
        return run_systemctl("start");
    }
    let service_bin = sibling_service_binary()?;
    Command::new(&service_bin)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("failed to launch {}", service_bin.display()))?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn stop_platform_service() -> Result<()> {
    if systemd_unit_exists() {
        return run_systemctl("stop");
    }
    let _ = Command::new("pkill")
        .args(["-TERM", "-x", "sayit-service"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    Ok(())
}

#[cfg(target_os = "linux")]
fn restart_platform_service() -> Result<()> {
    if systemd_unit_exists() {
        return run_systemctl("restart");
    }
    stop_platform_service()?;
    std::thread::sleep(Duration::from_millis(300));
    start_platform_service()
}

#[cfg(windows)]
fn scheduled_task_exists() -> bool {
    Command::new("schtasks.exe")
        .args(["/Query", "/TN", "sayIt"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(windows)]
fn detect_service_manager() -> (String, Option<String>) {
    if scheduled_task_exists() {
        ("Windows Scheduled Task (sayIt)".into(), Some("registered".into()))
    } else {
        ("standalone".into(), None)
    }
}

#[cfg(windows)]
fn start_platform_service() -> Result<()> {
    if scheduled_task_exists() {
        let status = Command::new("schtasks.exe")
            .args(["/Run", "/TN", "sayIt"])
            .status()
            .context("failed to run Windows Scheduled Task sayIt")?;
        if status.success() {
            return Ok(());
        }
    }
    let service_bin = sibling_service_binary()?;
    Command::new(&service_bin)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("failed to launch {}", service_bin.display()))?;
    Ok(())
}

#[cfg(windows)]
fn stop_platform_service() -> Result<()> {
    if scheduled_task_exists() {
        let _ = Command::new("schtasks.exe")
            .args(["/End", "/TN", "sayIt"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = Command::new("taskkill.exe")
        .args(["/IM", "sayit-service.exe", "/T", "/F"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    Ok(())
}

#[cfg(windows)]
fn restart_platform_service() -> Result<()> {
    stop_platform_service()?;
    std::thread::sleep(Duration::from_millis(400));
    start_platform_service()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn detect_service_manager() -> (String, Option<String>) {
    ("standalone".into(), None)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn start_platform_service() -> Result<()> {
    let service_bin = sibling_service_binary()?;
    Command::new(&service_bin)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("failed to launch {}", service_bin.display()))?;
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn stop_platform_service() -> Result<()> {
    let _ = Command::new("pkill")
        .args(["-TERM", "-x", "sayit-service"])
        .status();
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn restart_platform_service() -> Result<()> {
    stop_platform_service()?;
    std::thread::sleep(Duration::from_millis(300));
    start_platform_service()
}
