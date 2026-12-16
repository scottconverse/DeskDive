//! Local readiness checks. Never send credentials, prompts or screen pixels to a probe.
use std::{
    collections::BTreeSet,
    io::{self, Write},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

#[cfg(target_os = "linux")]
use deskdive::desktop::DesktopBackend;
use deskdive::{
    desktop::CaptureRequest,
    models::{
        ModelError,
        routing::{self, RoutingConfig},
    },
    overlay::{self, PillState, Scene},
};
use futures::{FutureExt, StreamExt};
use serde::Serialize;
use tokio::{process::Command, time::timeout};
use url::Url;

#[derive(Serialize)]
struct Check {
    name: String,
    ok: bool,
    detail: String,
    fix: Option<String>,
}

#[derive(Default)]
struct Report(Vec<Check>);

impl Report {
    fn check(
        &mut self,
        name: impl Into<String>,
        ok: bool,
        detail: impl Into<String>,
        fix: impl Into<String>,
    ) {
        self.0.push(Check {
            name: name.into(),
            ok,
            detail: detail.into(),
            fix: (!ok).then(|| fix.into()),
        });
    }

    fn print(&self, json: bool) -> io::Result<()> {
        let mut out = io::stdout().lock();
        if json {
            let mut next = Vec::new();
            for fix in self.0.iter().filter_map(|c| c.fix.as_deref()) {
                if !next.contains(&fix) {
                    next.push(fix);
                }
            }
            let status = if next.is_empty() { "ok" } else { "issues" };
            if next.is_empty() {
                next.push("deskdive run --text-only");
            }
            serde_json::to_writer(
                &mut out,
                &serde_json::json!({
                    "status":status, "checks":self.0, "next_steps":next
                }),
            )?;
            return writeln!(out);
        }
        writeln!(out, "DeskDive diagnostics")?;
        for check in &self.0 {
            let status = if check.ok { "ok" } else { "missing" };
            writeln!(out, "[{status}] {} {}", check.name, check.detail)?;
            if let Some(fix) = &check.fix {
                writeln!(out, "  Fix: {fix}")?;
            }
        }
        Ok(())
    }
}

async fn executable(command: &mut Command) -> bool {
    let probe = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status();
    matches!(timeout(Duration::from_secs(3), probe).await, Ok(Ok(status)) if status.success())
}

/// Captured output for probes whose answer is text, under the same 3 s bound.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
async fn stdout_of(command: &mut Command) -> Option<String> {
    let probe = command
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output();
    match timeout(Duration::from_secs(3), probe).await {
        Ok(Ok(output)) if output.status.success() => {
            Some(String::from_utf8_lossy(&output.stdout).into_owned())
        }
        _ => None,
    }
}

/// One definition of a worker interpreter, so a check and the hint beside it
/// cannot disagree about where the virtualenv lives.
fn venv_python(directory: &str) -> PathBuf {
    Path::new(directory).join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    })
}

/// Grounder ships a script rather than a module and shares the VLX environment.
fn grounder_hint() -> String {
    format!(
        "{} engine/grounder/serve.py --model Qwen/Qwen3.5-4B",
        venv_python("engine/vlx/.venv").display()
    )
}

fn dexter_hint() -> String {
    format!(
        "cd engine/dexter; {} -m deskdive_dexter --model-dir <model dir> --device cuda:0",
        venv_python("engine/dexter/.venv").display()
    )
}

fn vlx_hint() -> String {
    format!(
        "cd engine/vlx; {} -m deskdive_vlx --model-dir <model dir> --device cuda:0",
        venv_python("engine/vlx/.venv").display()
    )
}

async fn worker(report: &mut Report, name: &str, minor: u8, modules: &str) {
    let directory = format!("engine/{name}/.venv");
    // Installed binaries must never probe paths on the build machine.
    let python = venv_python(&directory);
    // Do not import CUDA or load weights in the diagnostic process.
    let check = format!(
        "import sys, importlib.util as u; sys.exit(0 if sys.version_info[:2] == (3,{minor}) and all(u.find_spec(m) for m in '{modules}'.split()) else 1)"
    );
    let ok = executable(Command::new(&python).args(["-I", "-c", &check])).await;
    let setup = if python.exists() {
        String::new()
    } else if cfg!(windows) {
        format!("py -3.{minor} -m venv {directory} && ")
    } else {
        format!("python3.{minor} -m venv {directory} && ")
    };
    let fix = format!(
        "{setup}{} -m pip install -r engine/{name}/requirements.txt",
        python.display()
    );
    report.check(
        directory,
        ok,
        format!("(optional Python 3.{minor} worker)"),
        fix,
    );
}

#[cfg(target_os = "linux")]
const DISPLAY_FIX: &str = "xvfb-run -a deskdive doctor";
#[cfg(not(target_os = "linux"))]
const DISPLAY_FIX: &str = "deskdive run --headless --text-only";

#[cfg(target_os = "linux")]
fn extensions(report: &mut Report) {
    use x11rb::protocol::xproto::ConnectionExt;
    let Ok((conn, _)) = x11rb::connect(None) else {
        return;
    };
    for name in [
        "RANDR",
        "MIT-SHM",
        "XTEST",
        "XInputExtension",
        "SHAPE",
        "RENDER",
        "XFIXES",
        "Composite",
        "XKEYBOARD",
    ] {
        let available = conn
            .query_extension(name.as_bytes())
            .is_ok_and(|reply| reply.reply().is_ok_and(|r| r.present));
        report.check(
            format!("X11 {name}"),
            available,
            if available {
                "available"
            } else {
                "unavailable on this server"
            },
            DISPLAY_FIX,
        );
    }
}

/// Wayland has no X11 extensions to probe and no native overlay yet, so it
/// reports the parts that exist and says plainly which do not.
#[cfg(target_os = "linux")]
async fn wayland_display(report: &mut Report) -> Result<(), super::Error> {
    use deskdive::session::Session;
    #[cfg(feature = "wayland")]
    {
        use deskdive::desktop::wayland::CaptureTool;
        if CaptureTool::detect() == CaptureTool::KWin {
            let registration = deskdive::desktop::kwin::inspect_current();
            report.check(
                "KWin desktop entry",
                registration.ok,
                registration.detail,
                registration.fix.unwrap_or_default(),
            );
        }
    }
    let fix = "install a Wayland capture tool (grim on wlroots, or spectacle on KDE Plasma); on KDE run deskdive register";
    let desktop = match deskdive::desktop::desktop_for(Session::Wayland) {
        Ok(desktop) => desktop,
        Err(e) => {
            report.check("Wayland capture", false, e.to_string(), fix);
            return Ok(());
        }
    };
    let obs = match desktop.observe(CaptureRequest::default()).await {
        Ok(obs) => obs,
        Err(e) => {
            report.check("Wayland capture", false, e.to_string(), fix);
            return Ok(());
        }
    };
    let via = desktop.capture_backend().unwrap_or("Wayland capture");
    report.check("Wayland capture", true, format!("via {via}"), "");
    for m in &obs.monitors {
        let b = m.bounds;
        report.check(
            format!("Monitor {}", m.id),
            true,
            format!(
                "{}x{} at ({}, {}) · {:.2}x{}",
                b.width,
                b.height,
                b.x,
                b.y,
                m.scale_factor,
                if m.primary { " primary" } else { "" }
            ),
            "",
        );
    }
    report.check(
        "Input injection",
        false,
        "not available on Wayland yet (in development)",
        "use --session x11 to drive XWayland windows only",
    );
    Ok(())
}

async fn display(report: &mut Report, hud_top_offset: u32) -> Result<(), super::Error> {
    #[cfg(target_os = "linux")]
    let desktop = {
        use deskdive::session::{self, Outcome, Session};
        match session::resolve() {
            Outcome::Headless => {
                report.check(
                    "DISPLAY",
                    false,
                    "unset. Use a graphical session for desktop control.",
                    DISPLAY_FIX,
                );
                return Ok(());
            }
            Outcome::Unreachable { reason } => {
                report.check("Display session", false, reason, DISPLAY_FIX);
                return Ok(());
            }
            Outcome::NeedsChoice { reason, .. } => {
                report.check(
                    "Display session",
                    false,
                    reason,
                    "deskdive doctor --session wayland (or --session x11)",
                );
                return Ok(());
            }
            Outcome::Unsupported {
                session,
                how,
                reason,
            } => {
                report.check("Display session", true, format!("{session}, {how}"), "");
                report.check(
                    format!("{session} support"),
                    false,
                    reason,
                    "cargo install --locked --features wayland --git https://github.com/lymvista/DeskDive",
                );
                return Ok(());
            }
            Outcome::Ready {
                session,
                how,
                control,
            } => {
                report.check("Display session", true, format!("{session}, {how}"), "");
                if let Some(note) = control.note {
                    report.check("Display control", true, note, "");
                }
                if control.backend == Session::Wayland {
                    return wayland_display(report).await;
                }
            }
        }
        let display = std::env::var("DISPLAY").unwrap_or_default();
        if display.is_empty() {
            report.check(
                "DISPLAY",
                false,
                "unset. Use an X11 session for desktop control.",
                DISPLAY_FIX,
            );
            return Ok(());
        }
        let desktop = deskdive::desktop::X11Desktop::new()?;
        report.check("DISPLAY", true, display, "");
        extensions(report);
        desktop
    };
    #[cfg(not(target_os = "linux"))]
    let desktop = deskdive::desktop::platform_desktop()?;
    let caps = desktop.capabilities();
    let monitoring = caps.physical_input_monitoring
        && !matches!(
            desktop.events().next().now_or_never(),
            Some(None | Some(Err(_)))
        );
    report.check(
        if cfg!(target_os = "linux") {
            "XI2 physical input monitoring"
        } else {
            "Physical input monitoring"
        },
        monitoring,
        if monitoring { "active" } else { "unavailable" },
        DISPLAY_FIX,
    );
    report.check(
        "Input injection",
        caps.input_injection,
        if caps.input_injection {
            "available"
        } else {
            "unavailable"
        },
        DISPLAY_FIX,
    );
    let obs = desktop.observe(CaptureRequest::default()).await?;
    #[cfg(target_os = "linux")]
    report.check(
        "X11 capture",
        true,
        if desktop.uses_shm() {
            "via MIT-SHM"
        } else {
            "via GetImage"
        },
        "",
    );
    for m in &obs.monitors {
        let b = m.bounds;
        report.check(
            format!("Monitor {}", m.id),
            true,
            format!(
                "{}x{} at ({}, {}) · {:.1} DPI ({:.2}x){}",
                b.width,
                b.height,
                b.x,
                b.y,
                m.scale_factor * 96.,
                m.scale_factor,
                if m.primary { " primary" } else { "" }
            ),
            "",
        );
    }
    let overlay = overlay::platform_overlay_with_top_offset(hud_top_offset)?;
    overlay
        .present(Scene {
            revision: 0,
            bounds: obs.bounds,
            shapes: vec![],
            pill: PillState::Ready,
        })
        .await?;
    overlay.hide_for_capture().await?;
    let capture = desktop.observe(CaptureRequest::default()).await;
    overlay.restore_after_capture().await?;
    let clean = capture?;
    report.check(
        "Capture exclusion",
        caps.capture_exclusion && clean.bounds == obs.bounds,
        "Canvas and Pill capture cycle",
        DISPLAY_FIX,
    );
    Ok(())
}

fn key_fix(key: &str) -> String {
    if cfg!(windows) {
        format!(
            "$env:{key} = [System.Net.NetworkCredential]::new('', (Read-Host '{key}' -AsSecureString)).Password"
        )
    } else {
        format!("read -rs -p '{key} ' {key} && export {key}")
    }
}

async fn models(report: &mut Report, config: &RoutingConfig) {
    let mut keys = BTreeSet::from(["DEEPSEEK_API_KEY", "GEMINI_API_KEY"]);
    let mut endpoints = BTreeSet::new();
    for profile in config.profiles.values() {
        keys.extend(profile.credential_env());
        if let Ok(endpoint) = profile.endpoint_url()
            && let Ok(mut url) = Url::parse(endpoint)
        {
            url.set_path("/");
            endpoints.insert(url);
        }
    }
    for key in keys {
        let present = routing::credential_present(key);
        report.check(
            key,
            present,
            if present { "present" } else { "missing" },
            key_fix(key),
        );
    }
    match routing::build_models(config) {
        Ok(_) => report.check("Model routing", true, "ready", ""),
        Err(error) => {
            let fix = match &error {
                ModelError::MissingEnv { variable, .. } => key_fix(variable),
                _ => "deskdive doctor --config deskdive.example.toml".into(),
            };
            report.check("Model routing", false, error.to_string(), fix);
        }
    }
    // Check each origin without transmitting credentials, paths or model input.
    let probes = endpoints.into_iter().map(|url| async move {
        let ok = routing::endpoint_reachable(&url).await;
        (url, ok)
    });
    for (url, ok) in futures::future::join_all(probes).await {
        let fix = match (url.host_str(), url.port_or_known_default()) {
            (Some("127.0.0.1"), Some(8001)) => grounder_hint(),
            (Some("127.0.0.1"), Some(8765)) => dexter_hint(),
            (Some("127.0.0.1"), Some(8000)) => vlx_hint(),
            _ => "deskdive doctor --config deskdive.example.toml".into(),
        };
        report.check(
            url.origin().ascii_serialization(),
            ok,
            if ok {
                "TCP reachable"
            } else {
                "TCP unreachable"
            },
            fix,
        );
    }
}

/// The display adapter class lists every installed adapter with its provider,
/// which is more reliable than guessing a driver service name per vendor.
#[cfg(target_os = "windows")]
async fn other_gpu() -> Option<&'static str> {
    let text = stdout_of(Command::new("reg").args([
        "query",
        r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
        "/s",
        "/v",
        "ProviderName",
    ]))
    .await?;
    let providers = provider_names(&text);
    if providers
        .iter()
        .any(|p| p.contains("Advanced Micro Devices"))
    {
        Some("AMD GPU")
    } else if providers.iter().any(|p| p.contains("Intel")) {
        Some("Intel GPU")
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
async fn other_gpu() -> Option<&'static str> {
    Path::new("/sys/module/amdgpu")
        .exists()
        .then_some("AMD GPU")
}

#[cfg(target_os = "macos")]
async fn other_gpu() -> Option<&'static str> {
    Some("Apple graphics")
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn provider_names(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.split_once("REG_SZ"))
        .map(|(_, value)| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .collect()
}

/// An AMD-only machine is not a broken install: the CUDA worker packs are
/// optional and every core path runs without them.
async fn gpu(report: &mut Report) {
    if executable(Command::new("nvidia-smi").arg("-L")).await {
        report.check("GPU", true, "NVIDIA driver detected", "");
        return;
    }
    if let Some(vendor) = other_gpu().await {
        report.check(
            "GPU",
            true,
            format!("{vendor} detected (no NVIDIA driver, CUDA worker packs unavailable)"),
            "",
        );
        return;
    }
    let fix = if cfg!(windows) {
        "Start-Process https://www.nvidia.com/drivers/"
    } else if cfg!(target_os = "macos") {
        "deskdive run --text-only"
    } else {
        "xdg-open https://www.nvidia.com/drivers/"
    };
    report.check("GPU", false, "no NVIDIA or AMD driver detected", fix);
}

pub async fn run(
    config: Result<RoutingConfig, super::Error>,
    json: bool,
    hud_top_offset: u32,
) -> Result<(), super::Error> {
    let mut report = Report::default();
    let config = match config {
        Ok(config) => config,
        Err(error) => {
            let fix = "deskdive doctor --config deskdive.example.toml";
            if json {
                report.check("Configuration", false, error.to_string(), fix);
                report.print(true)?;
                return Err(error);
            }
            return Err(format!("{error}\n  Fix: {fix}").into());
        }
    };
    if let Err(e) = display(&mut report, hud_top_offset).await {
        report.check("Desktop", false, e.to_string(), DISPLAY_FIX);
    }
    #[cfg(target_os = "linux")]
    for program in ["arecord", "aplay"] {
        report.check(
            program,
            executable(Command::new(program).arg("--version")).await,
            "voice audio tool",
            "sudo apt-get install alsa-utils",
        );
    }
    worker(
        &mut report,
        "dexter",
        13,
        "torch transformers lerobot dexter_server vla_protocol msgpack websockets PIL",
    )
    .await;
    worker(
        &mut report,
        "vlx",
        12,
        "torch transformers fla fastapi uvicorn PIL",
    )
    .await;
    gpu(&mut report).await;
    models(&mut report, &config).await;
    report.print(json)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn venv_python_matches_the_platform_layout() {
        let expected = if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        };
        assert_eq!(
            venv_python("engine/dexter/.venv"),
            Path::new("engine/dexter/.venv").join(expected)
        );
    }

    #[test]
    fn worker_hints_name_the_platform_interpreter_without_posix_shell_syntax() {
        let dexter = venv_python("engine/dexter/.venv").display().to_string();
        let vlx = venv_python("engine/vlx/.venv").display().to_string();

        assert!(dexter_hint().contains(&dexter));
        assert!(vlx_hint().contains(&vlx));
        // Grounder runs from the VLX environment and has no venv of its own.
        assert!(grounder_hint().contains(&vlx));

        for hint in [dexter_hint(), vlx_hint(), grounder_hint()] {
            assert!(!hint.contains("&&"));
            assert!(!hint.contains("$DEXTER_MODEL_DIR"));
            assert!(!hint.contains("$VLX_MODEL_DIR"));
        }
    }

    #[test]
    fn provider_names_reads_only_the_registry_values() {
        let output = r"
HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000
    ProviderName    REG_SZ    Advanced Micro Devices, Inc.

HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0001
    ProviderName    REG_SZ    Microsoft
";
        assert_eq!(
            provider_names(output),
            ["Advanced Micro Devices, Inc.", "Microsoft"]
        );
    }
}
