use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use reqwest::blocking::Client;
use sayit_core::{
    BenchmarkRunner, EngineConfig, InferenceRuntime, ManagedEngine, SynthesisRequest, TtsEngine,
};
use sayit_protocol::{
    HistoryItem, JobState, ModelDescriptor, QueuePolicy, ServiceSnapshot, SpeechJob, SpeechSource,
    SpeechSubmission, VoiceProfile, VoiceSynthesisMode,
};
use std::{
    fs::OpenOptions,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use uuid::Uuid;

mod format;
mod service_control;

static API_TOKEN: OnceLock<String> = OnceLock::new();
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[derive(Parser)]
#[command(version, about = "Private, local text-to-speech for Linux and Windows")]
struct Cli {
    /// Override the local speech service URL (defaults to SAYIT_SERVICE_URL, configured port, or http://127.0.0.1:55391/v1).
    #[arg(long, global = true)]
    service_url: Option<String>,
    /// Override the per-user service token (normally discovered automatically).
    #[arg(long, global = true)]
    token: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Speak text through the persistent background service.
    Speak {
        /// Text to read aloud. Reads UTF-8 from standard input when omitted.
        text: Vec<String>,
        /// Model identifier override for this request.
        #[arg(long)]
        model: Option<String>,
        /// Language code override for models supporting language selection.
        #[arg(long)]
        language: Option<String>,
        /// Built-in preset voice identifier for this request.
        #[arg(long)]
        voice: Option<String>,
        /// Saved voice profile UUID or exact profile name.
        #[arg(long, alias = "voice-profile-id")]
        voice_profile: Option<String>,
        /// Generate a fresh random voice for every paragraph (supported models only).
        #[arg(long)]
        random_voice_per_paragraph: bool,
        #[arg(long, value_enum, default_value_t = CliQueuePolicy::Replace)]
        queue: CliQueuePolicy,
        /// Allow submissions above the configured long-text confirmation threshold.
        #[arg(long, alias = "confirm-long-text")]
        allow_long_text: bool,
        /// Playback speed only (0.5 to 3.0); does not change saved audio.
        #[arg(long)]
        rate: Option<f64>,
        /// Native generation pace (0.75, 0.9, 1, 1.1, 1.25, or 1.5).
        #[arg(long)]
        pace: Option<f64>,
        /// Save generated speech to a new WAV file (waits until saved; never overwrites).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Pitch-preserving speed baked into the exported WAV only (0.5 to 3.0; requires --output).
        #[arg(long)]
        export_rate: Option<f64>,
        /// Generate speech silently without playback (requires --output).
        #[arg(long)]
        no_play: bool,
        /// Return as soon as the job is accepted without waiting for completion.
        #[arg(long)]
        detach: bool,
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Manage the per-user background speech service.
    Service {
        #[command(subcommand)]
        action: ServiceAction,
    },
    /// Show service and playback state.
    Status {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// List current and recent jobs.
    Jobs {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// List, install, select, cancel, or remove models.
    Models {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        action: Option<ModelAction>,
    },
    /// List or manage built-in presets and locally imported voice profiles.
    Voices {
        /// Filter voices to a specific model identifier.
        #[arg(long)]
        model: Option<String>,
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        action: Option<VoiceAction>,
    },
    /// List or manage persisted speech history.
    History {
        /// Limit the number of history entries displayed.
        #[arg(long)]
        limit: Option<usize>,
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        action: Option<HistoryAction>,
    },
    /// Pause current playback.
    Pause,
    /// Resume current playback.
    Resume,
    /// Stop current playback.
    Stop,
    /// Clear active speech and continue with queued work.
    Clear,
    /// Seek to an absolute position in seconds.
    Seek { seconds: f64 },
    /// Skip forward or backward by a signed number of seconds.
    Skip {
        #[arg(allow_hyphen_values = true)]
        seconds: f64,
    },
    /// Change playback speed (0.5 to 3.0).
    Rate { rate: f64 },
    /// Change playback volume (0.0 to 1.0).
    Volume { volume: f64 },
    /// Locate the bundled sayIt coding-agent skill.
    Skill {
        #[command(subcommand)]
        action: SkillAction,
    },
    /// Generate a WAV directly, bypassing the service (diagnostics).
    Synth {
        text: String,
        #[arg(short, long, default_value = "sayit.wav")]
        output: PathBuf,
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Native synthesis pace for supported models.
        #[arg(long, default_value_t = 1.0)]
        pace: f64,
    },
    /// Benchmark direct cold-process inference (diagnostics).
    Benchmark {
        #[arg(default_value = "The quick brown fox jumps over the lazy dog.")]
        text: String,
        #[arg(short, long, default_value_t = 5)]
        iterations: usize,
        #[arg(short, long)]
        config: Option<PathBuf>,
        #[arg(short, long, default_value = "output/benchmark.wav")]
        output: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CliQueuePolicy {
    Replace,
    Append,
    Interrupt,
}

#[derive(Subcommand)]
enum ModelAction {
    /// Select Qwen's native ONNX or legacy PyTorch backend (downloads asynchronously).
    Backend {
        id: String,
        #[arg(value_parser = ["onnx", "pytorch"])]
        backend: String,
        #[arg(long, value_parser = ["int4", "fp32"])]
        precision: Option<String>,
    },
    Install {
        id: String,
    },
    Update {
        id: String,
    },
    Select {
        id: String,
    },
    Voice {
        id: String,
        voice: String,
    },
    Unload {
        id: String,
    },
    Cancel {
        id: String,
    },
    Remove {
        id: String,
    },
    Benchmark {
        id: String,
    },
    ImportLocal {
        directory: PathBuf,
        display_name: String,
        #[arg(long)]
        license: String,
        #[arg(long)]
        license_url: String,
        /// Confirm the model is untested and its source license was reviewed.
        #[arg(long)]
        acknowledged: bool,
    },
    ImportHuggingFace {
        repository: String,
        display_name: String,
        #[arg(long)]
        revision: Option<String>,
        #[arg(long)]
        license: String,
        #[arg(long)]
        license_url: String,
        #[arg(long)]
        access_token: Option<String>,
        /// Confirm the model is untested and its model-card license was reviewed.
        #[arg(long)]
        acknowledged: bool,
    },
}

#[derive(Subcommand)]
enum VoiceAction {
    Clone {
        name: String,
        reference_wav: PathBuf,
        /// Exact words spoken in the reference WAV (required for Qwen cloning).
        #[arg(long)]
        reference_text: Option<String>,
        /// Confirm the recorded speaker granted permission for voice cloning.
        #[arg(long)]
        speaker_permission_confirmed: bool,
    },
    Select {
        id: String,
    },
    Preview {
        id: Uuid,
    },
    Rename {
        id: Uuid,
        name: String,
    },
    /// Add or correct the transcript of an existing voice's reference audio.
    Transcript {
        id: Uuid,
        reference_text: String,
    },
    Tune {
        id: Uuid,
        #[arg(value_parser = clap::value_parser!(u32).range(3..=8))]
        refinement_steps: u32,
    },
    Remove {
        id: Uuid,
    },
}

#[derive(Subcommand)]
enum ServiceAction {
    /// Start the per-user background service.
    Start {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Stop the per-user background service.
    Stop {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Restart the per-user background service.
    Restart {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Check service status, running version, and protocol compatibility.
    Status {
        /// Write machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum HistoryAction {
    Replay { id: Uuid },
    Regenerate { id: Uuid },
    Pin { id: Uuid },
    Unpin { id: Uuid },
    Remove { id: Uuid },
    /// Clear all unpinned history entries (preserving pinned items).
    Clear,
}

#[derive(Subcommand)]
enum SkillAction {
    /// Print the installed path of the bundled sayIt agent skill.
    Path,
}

impl From<CliQueuePolicy> for QueuePolicy {
    fn from(value: CliQueuePolicy) -> Self {
        match value {
            CliQueuePolicy::Replace => Self::Replace,
            CliQueuePolicy::Append => Self::Append,
            CliQueuePolicy::Interrupt => Self::Interrupt,
        }
    }
}

fn validate_rate(flag: &str, rate: f64) -> Result<()> {
    if !rate.is_finite() || !(0.5..=3.0).contains(&rate) {
        bail!("{flag} must be between 0.5 and 3.0");
    }
    Ok(())
}

fn validate_export_destination(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        bail!("--output path must not be empty");
    }
    if path.exists() {
        bail!(
            "output file already exists and will not be overwritten: {}",
            path.display()
        );
    }
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.is_dir() {
        bail!(
            "output directory does not exist: {}",
            parent.display()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_speak_options(
    voice: Option<&str>,
    voice_profile: Option<&str>,
    random_voice_per_paragraph: bool,
    rate: Option<f64>,
    output: Option<&Path>,
    export_rate: Option<f64>,
    no_play: bool,
    detach: bool,
) -> Result<()> {
    let selection_count = usize::from(voice.is_some())
        + usize::from(voice_profile.is_some())
        + usize::from(random_voice_per_paragraph);
    if selection_count > 1 {
        bail!("use only one of --voice, --voice-profile, or --random-voice-per-paragraph");
    }
    if let Some(rate) = rate {
        validate_rate("--rate", rate)?;
    }
    if let Some(export_rate) = export_rate {
        validate_rate("--export-rate", export_rate)?;
    }
    if output.is_none() && (export_rate.is_some() || no_play) {
        bail!("--export-rate and --no-play require --output");
    }
    if output.is_some() && detach {
        bail!("--output cannot be combined with --detach; saving waits for generation");
    }
    if let Some(path) = output {
        validate_export_destination(path)?;
    }
    Ok(())
}

fn resolve_voice_profile_from_list(
    identifier: &str,
    requested_model: Option<&str>,
    active_model: Option<&str>,
    profiles: &[VoiceProfile],
) -> Result<(Uuid, Option<String>)> {
    let trimmed = identifier.trim();
    if trimmed.is_empty() {
        bail!("--voice-profile must not be empty");
    }
    if let Ok(uuid) = Uuid::parse_str(trimmed) {
        let model_id = profiles
            .iter()
            .find(|p| p.id == uuid)
            .map(|p| p.model_id.clone());
        return Ok((uuid, requested_model.map(str::to_owned).or(model_id)));
    }
    let matches: Vec<&VoiceProfile> = profiles
        .iter()
        .filter(|profile| profile.name.trim() == trimmed)
        .filter(|profile| requested_model.is_none_or(|model| profile.model_id == model))
        .collect();
    match matches.as_slice() {
        [single] => Ok((single.id, Some(single.model_id.clone()))),
        [] => bail!("no saved voice profile matches \"{trimmed}\""),
        many => {
            if let Some(active) = active_model {
                let active_matches: Vec<&&VoiceProfile> =
                    many.iter().filter(|p| p.model_id == active).collect();
                if active_matches.len() == 1 {
                    let chosen = *active_matches[0];
                    return Ok((chosen.id, Some(chosen.model_id.clone())));
                }
            }
            bail!(
                "multiple saved voice profiles are named \"{trimmed}\"; specify a profile UUID or --model"
            );
        }
    }
}

fn install_interrupt_handler() {
    INTERRUPTED.store(false, Ordering::Relaxed);
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        extern "C" fn handle_sigint(_sig: i32) {
            INTERRUPTED.store(true, Ordering::Relaxed);
        }
        const SIGINT: i32 = 2;
        // SAFETY: `handle_sigint` only performs an async-signal-safe atomic store.
        unsafe {
            let _ = signal(SIGINT, handle_sigint);
        }
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(
                handler: Option<unsafe extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
        }
        unsafe extern "system" fn handle_ctrl(_ctrl_type: u32) -> i32 {
            INTERRUPTED.store(true, Ordering::Relaxed);
            1
        }
        // SAFETY: `handle_ctrl` only sets an atomic flag and returns TRUE (handled).
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(handle_ctrl), 1);
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse_from(normalized_args());
    match &cli.command {
        Command::Skill {
            action: SkillAction::Path,
        } => {
            let exe = std::env::current_exe().context("cannot determine sayit executable path")?;
            let cwd = std::env::current_dir().ok();
            let appdir = std::env::var_os("APPDIR").map(PathBuf::from);
            let path = resolve_bundled_skill_path(&exe, appdir.as_deref(), cwd.as_deref())?;
            println!("{}", path.display());
            return Ok(());
        }
        Command::Service { action } => {
            return match action {
                ServiceAction::Start { json } => {
                    service_control::start(cli.service_url.as_deref(), *json)
                }
                ServiceAction::Stop { json } => {
                    service_control::stop(cli.service_url.as_deref(), *json)
                }
                ServiceAction::Restart { json } => {
                    service_control::restart(cli.service_url.as_deref(), *json)
                }
                ServiceAction::Status { json } => {
                    service_control::status(cli.service_url.as_deref(), *json)
                }
            };
        }
        _ => {}
    }
    let _ = API_TOKEN.set(cli.token.map(Ok).unwrap_or_else(load_api_token)?);
    let resolved_base = service_control::resolve_service_url(cli.service_url.as_deref());
    let base = resolved_base.as_str();
    match cli.command {
        Command::Speak {
            text,
            model,
            language,
            voice,
            voice_profile,
            random_voice_per_paragraph,
            queue,
            allow_long_text,
            rate,
            pace,
            output,
            export_rate,
            no_play,
            detach,
            json,
        } => {
            validate_speak_options(
                voice.as_deref(),
                voice_profile.as_deref(),
                random_voice_per_paragraph,
                rate,
                output.as_deref(),
                export_rate,
                no_play,
                detach,
            )?;
            let text = if text.is_empty() {
                read_stdin()?
            } else {
                let joined = text.join(" ");
                if joined.trim().is_empty() {
                    bail!("provide text as an argument or on standard input");
                }
                joined
            };
            let (voice_profile_id, resolved_model) = if let Some(identifier) = voice_profile {
                let profiles: Vec<VoiceProfile> =
                    serde_json::from_value(get_json(base, "voices")?)
                        .context("service returned invalid voice profiles")?;
                let active_model = get_json(base, "state")
                    .ok()
                    .and_then(|s| s["active_model_id"].as_str().map(str::to_owned));
                let (id, profile_model) = resolve_voice_profile_from_list(
                    &identifier,
                    model.as_deref(),
                    active_model.as_deref(),
                    &profiles,
                )?;
                (Some(id), model.or(profile_model))
            } else {
                (None, model)
            };
            let voice_mode =
                random_voice_per_paragraph.then_some(VoiceSynthesisMode::RandomPerParagraph);
            let client = Client::new();
            let response = authorized(client.post(format!("{base}/jobs")))?
                .json(&SpeechSubmission {
                    preset_voice_id: voice,
                    voice_mode,
                    model_id: resolved_model,
                    language,
                    text,
                    voice_profile_id,
                    source: SpeechSource::Cli,
                    queue_policy: queue.into(),
                    confirmed_long_text: allow_long_text,
                    defer_long_text_confirmation: false,
                    speaking_pace: pace,
                    playback_rate: rate,
                    playback_enabled: no_play.then_some(false),
                })
                .send()
                .context("cannot connect to sayIt service")?;
            let job = parse_job_response(response)?;
            if detach {
                if json {
                    println!("{}", serde_json::to_string_pretty(&job)?);
                } else {
                    println!("{}", job.id);
                }
                return Ok(());
            }
            install_interrupt_handler();
            let completed = wait_for_job(&client, base, job.id, json)?;
            if let Some(destination) = output {
                save_job_audio(&client, base, completed.id, &destination, export_rate.unwrap_or(1.0))?;
                if !json {
                    eprintln!("Saved {}", destination.display());
                }
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&completed)?);
            }
        }
        Command::Service { .. } => unreachable!("handled before service token loading"),
        Command::Status { json } => {
            if let Some(health) = service_control::probe_health(base) {
                service_control::check_protocol_compatibility(&health)?;
            }
            let value = get_json(base, "state")?;
            if json {
                println!("{}", serde_json::to_string_pretty(&value)?);
            } else {
                let snap: ServiceSnapshot = serde_json::from_value(value)
                    .context("service returned invalid state snapshot")?;
                println!("{}", format::format_status(&snap));
            }
        }
        Command::Jobs { json } => {
            let value = get_json(base, "jobs")?;
            if json {
                println!("{}", serde_json::to_string_pretty(&value)?);
            } else {
                let jobs: Vec<SpeechJob> = serde_json::from_value(value)
                    .context("service returned invalid jobs list")?;
                print!("{}", format::format_jobs_table(&jobs));
            }
        }
        Command::Models { json, action: None } => {
            let value = get_json(base, "models")?;
            if json {
                println!("{}", serde_json::to_string_pretty(&value)?);
            } else {
                let models: Vec<ModelDescriptor> = serde_json::from_value(value)
                    .context("service returned invalid models catalog")?;
                print!("{}", format::format_models_table(&models));
            }
        }
        Command::Models {
            json: _,
            action:
                Some(ModelAction::Backend {
                    id,
                    backend,
                    precision,
                }),
        } => post_and_print(
            base,
            &format!("models/{id}/backend"),
            Some(serde_json::json!({"backend":backend,"precision":precision})),
        )?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Install { id }),
        } => post_and_print(base, &format!("models/{id}/install"), None)?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Update { id }),
        } => post_and_print(base, &format!("models/{id}/update"), None)?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Select { id }),
        } => post_and_print(base, &format!("models/{id}/select"), None)?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Voice { id, voice }),
        } => post_and_print(base, &format!("models/{id}/voices/{voice}/select"), None)?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Unload { id }),
        } => post_and_print(base, &format!("models/{id}/unload"), None)?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Cancel { id }),
        } => post_and_print(base, &format!("models/{id}/cancel"), None)?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Remove { id }),
        } => delete_and_print(base, &format!("models/{id}"))?,
        Command::Models {
            json: _,
            action: Some(ModelAction::Benchmark { id }),
        } => post_and_print(base, &format!("models/{id}/benchmark"), None)?,
        Command::Models {
            json: _,
            action:
                Some(ModelAction::ImportLocal {
                    directory,
                    display_name,
                    license,
                    license_url,
                    acknowledged,
                }),
        } => post_and_print(
            base,
            "models/imports/local",
            Some(serde_json::json!({
                "directory": directory,
                "display_name": display_name,
                "license": license,
                "license_url": license_url,
                "untested_model_and_license_review_confirmed": acknowledged
            })),
        )?,
        Command::Models {
            json: _,
            action:
                Some(ModelAction::ImportHuggingFace {
                    repository,
                    display_name,
                    revision,
                    license,
                    license_url,
                    access_token,
                    acknowledged,
                }),
        } => post_and_print(
            base,
            "models/imports/huggingface",
            Some(serde_json::json!({
                "repository": repository,
                "revision": revision,
                "display_name": display_name,
                "license": license,
                "license_url": license_url,
                "access_token": access_token,
                "untested_model_and_license_review_confirmed": acknowledged
            })),
        )?,
        Command::Voices {
            model,
            json,
            action: None,
        } => {
            let models: Vec<ModelDescriptor> = serde_json::from_value(get_json(base, "models")?)
                .context("service returned invalid models list")?;
            let settings = get_json(base, "settings").ok();
            let active_profile_id = settings
                .as_ref()
                .and_then(|s| s.get("active_voice_profile_id"))
                .and_then(|v| v.as_str())
                .and_then(|s| Uuid::parse_str(s).ok());
            let target_model = if let Some(ref model_id) = model {
                let found = models
                    .iter()
                    .find(|m| m.id == *model_id)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown model \"{model_id}\"; run `sayit models` to list available models"
                        )
                    })?;
                Some(found)
            } else {
                models.iter().find(|m| m.selected)
            };
            let voices_resource = match &model {
                Some(model_id) => format!("voices?model_id={model_id}"),
                None => "voices".into(),
            };
            let profiles: Vec<VoiceProfile> =
                serde_json::from_value(get_json(base, &voices_resource)?)
                    .context("service returned invalid voice profiles")?;
            let presets = target_model
                .map(|m| m.preset_voices.as_slice())
                .unwrap_or(&[]);
            let target_model_id = target_model.map(|m| m.id.as_str());
            let selected_profile_for_model = match (target_model_id, settings.as_ref()) {
                (Some(mid), Some(s)) => s
                    .pointer(&format!("/voice_profile_by_model/{mid}"))
                    .and_then(|v| v.as_str())
                    .and_then(|raw| Uuid::parse_str(raw).ok())
                    .or_else(|| {
                        if model.is_none() {
                            active_profile_id
                        } else {
                            None
                        }
                    }),
                _ => active_profile_id,
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "model_id": target_model_id,
                        "preset_voices": presets,
                        "profiles": profiles,
                    }))?
                );
            } else {
                print!(
                    "{}",
                    format::format_voices_table(
                        target_model_id,
                        presets,
                        &profiles,
                        selected_profile_for_model,
                    )
                );
            }
        }
        Command::Voices {
            model: _,
            json: _,
            action:
                Some(VoiceAction::Clone {
                    name,
                    reference_wav,
                    reference_text,
                    speaker_permission_confirmed,
                }),
        } => post_and_print(
            base,
            "voices",
            Some(serde_json::json!({
                "name": name,
                "reference_audio_path": reference_wav,
                "reference_text": reference_text,
                "speaker_permission_confirmed": speaker_permission_confirmed
            })),
        )?,
        Command::Voices {
            model: _,
            json: _,
            action: Some(VoiceAction::Select { id }),
        } => post_and_print(base, &format!("voices/{id}/select"), None)?,
        Command::Voices {
            model: _,
            json: _,
            action: Some(VoiceAction::Preview { id }),
        } => post_and_print(base, &format!("voices/{id}/preview"), None)?,
        Command::Voices {
            model: _,
            json: _,
            action: Some(VoiceAction::Rename { id, name }),
        } => post_and_print(
            base,
            &format!("voices/{id}/rename"),
            Some(serde_json::json!({"name": name})),
        )?,
        Command::Voices {
            model: _,
            json: _,
            action: Some(VoiceAction::Transcript { id, reference_text }),
        } => post_and_print(
            base,
            &format!("voices/{id}/transcript"),
            Some(serde_json::json!({"reference_text": reference_text})),
        )?,
        Command::Voices {
            model: _,
            json: _,
            action:
                Some(VoiceAction::Tune {
                    id,
                    refinement_steps,
                }),
        } => post_and_print(
            base,
            &format!("voices/{id}/tune"),
            Some(serde_json::json!({"refinement_steps": refinement_steps})),
        )?,
        Command::Voices {
            model: _,
            json: _,
            action: Some(VoiceAction::Remove { id }),
        } => delete_and_print(base, &format!("voices/{id}"))?,
        Command::History {
            limit,
            json,
            action: None,
        } => {
            let mut items: Vec<HistoryItem> =
                serde_json::from_value(get_json(base, "history")?)
                    .context("service returned invalid history list")?;
            if let Some(limit) = limit {
                items.truncate(limit);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else {
                print!("{}", format::format_history_table(&items));
            }
        }
        Command::History {
            limit: _,
            json: _,
            action: Some(HistoryAction::Replay { id }),
        } => post_and_print(base, &format!("history/{id}/replay"), None)?,
        Command::History {
            limit: _,
            json: _,
            action: Some(HistoryAction::Regenerate { id }),
        } => post_and_print(base, &format!("history/{id}/regenerate"), None)?,
        Command::History {
            limit: _,
            json: _,
            action: Some(HistoryAction::Pin { id }),
        } => post_and_print(
            base,
            &format!("history/{id}/pin"),
            Some(serde_json::json!({"pinned": true})),
        )?,
        Command::History {
            limit: _,
            json: _,
            action: Some(HistoryAction::Unpin { id }),
        } => post_and_print(
            base,
            &format!("history/{id}/pin"),
            Some(serde_json::json!({"pinned": false})),
        )?,
        Command::History {
            limit: _,
            json: _,
            action: Some(HistoryAction::Remove { id }),
        } => delete_and_print(base, &format!("history/{id}"))?,
        Command::History {
            limit: _,
            json: _,
            action: Some(HistoryAction::Clear),
        } => delete_and_print(base, "history")?,
        Command::Pause => post_and_print(base, "playback/pause", None)?,
        Command::Resume => post_and_print(base, "playback/resume", None)?,
        Command::Stop => post_and_print(base, "playback/stop", None)?,
        Command::Clear => post_and_print(base, "playback/clear", None)?,
        Command::Seek { seconds } => post_and_print(
            base,
            "playback/seek",
            Some(serde_json::json!({ "seconds": seconds })),
        )?,
        Command::Skip { seconds } => post_and_print(
            base,
            "playback/skip",
            Some(serde_json::json!({ "seconds": seconds })),
        )?,
        Command::Rate { rate } => post_and_print(
            base,
            "playback/rate",
            Some(serde_json::json!({ "rate": rate })),
        )?,
        Command::Volume { volume } => post_and_print(
            base,
            "playback/volume",
            Some(serde_json::json!({ "volume": volume })),
        )?,
        Command::Skill { .. } => unreachable!("handled before service token loading"),
        Command::Synth {
            text,
            output,
            config,
            pace,
        } => {
            let engine = load_engine(config)?;
            engine.synthesize(&SynthesisRequest {
                generation: None,
                text: &text,
                output: &output,
                reference_audio: None,
                reference_text: None,
                speaking_pace: pace,
            })?;
            println!("{}", output.display());
        }
        Command::Benchmark {
            text,
            iterations,
            config,
            output,
        } => {
            let engine = load_engine(config)?;
            let report = BenchmarkRunner::run(&engine, &text, &output, iterations)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

fn job_state_label(state: &JobState) -> &'static str {
    format::job_state_label(state)
}

fn sleep_interruptible(total: Duration) -> bool {
    let slice = Duration::from_millis(50);
    let mut remaining = total;
    while !remaining.is_zero() {
        if INTERRUPTED.load(Ordering::Relaxed) {
            return true;
        }
        let step = remaining.min(slice);
        std::thread::sleep(step);
        remaining = remaining.saturating_sub(step);
    }
    INTERRUPTED.load(Ordering::Relaxed)
}

fn wait_for_job(client: &Client, base: &str, id: Uuid, json: bool) -> Result<SpeechJob> {
    let mut last_state: Option<JobState> = None;
    loop {
        if INTERRUPTED.load(Ordering::Relaxed) {
            let _ = authorized(client.delete(format!("{base}/jobs/{id}")))?
                .send();
            if !json {
                eprintln!("cancelled");
            }
            bail!("speech job cancelled");
        }
        let response = authorized(client.get(format!("{base}/jobs/{id}")))?
            .send()
            .context("cannot connect to sayIt service")?;
        if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            sleep_interruptible(Duration::from_secs(1));
            continue;
        }
        let job = parse_job_response(response)?;
        if last_state.as_ref() != Some(&job.state) {
            if !json {
                eprintln!("{}", job_state_label(&job.state));
            }
            last_state = Some(job.state.clone());
        }
        match job.state {
            JobState::Completed => return Ok(job),
            JobState::Cancelled => bail!("speech job cancelled"),
            JobState::Failed => {
                if json {
                    println!("{}", serde_json::to_string_pretty(&job)?);
                }
                let detail = job
                    .error
                    .unwrap_or_else(|| "speech synthesis failed".into());
                bail!("{detail}");
            }
            JobState::AwaitingConfirmation
            | JobState::Queued
            | JobState::Synthesizing
            | JobState::Playing
            | JobState::Paused => {
                sleep_interruptible(Duration::from_millis(350));
            }
        }
    }
}

fn save_job_audio(
    client: &Client,
    base: &str,
    id: Uuid,
    destination: &Path,
    export_rate: f64,
) -> Result<()> {
    let url = format!("{base}/history/{id}/audio?rate={export_rate}");
    let response = authorized(client.get(url))?
        .send()
        .context("cannot download generated audio from sayIt service")?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().unwrap_or_default();
        bail!("service returned {status}: {body}");
    }
    let bytes = response.bytes()?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .with_context(|| format!("could not create {}", destination.display()))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

fn normalized_args() -> Vec<String> {
    normalize_args(std::env::args().collect())
}

fn normalize_args(mut args: Vec<String>) -> Vec<String> {
    let known = [
        "speak",
        "service",
        "status",
        "jobs",
        "models",
        "history",
        "voices",
        "pause",
        "resume",
        "stop",
        "clear",
        "seek",
        "skip",
        "rate",
        "volume",
        "skill",
        "synth",
        "benchmark",
        "help",
    ];
    let mut index = 1;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--service-url" || arg == "--token" {
            index += 2;
        } else if arg.starts_with("--service-url=") || arg.starts_with("--token=") {
            index += 1;
        } else if matches!(arg, "-h" | "--help" | "-V" | "--version") {
            return args;
        } else {
            if !known.contains(&arg) {
                args.insert(index, "speak".into());
            }
            return args;
        }
    }
    // No subcommand or positional text provided (e.g. `printf 'hi' | sayit`).
    args.push("speak".into());
    args
}

fn read_stdin() -> Result<String> {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    if text.trim().is_empty() {
        bail!("provide text as an argument or on standard input");
    }
    Ok(text)
}

fn parse_json_response(response: reqwest::blocking::Response) -> Result<serde_json::Value> {
    let status = response.status();
    let body = response.text()?;
    if !status.is_success() {
        bail!("service returned {status}: {body}");
    }
    serde_json::from_str(&body).context("service returned invalid JSON")
}

fn parse_job_response(response: reqwest::blocking::Response) -> Result<SpeechJob> {
    let value = parse_json_response(response)?;
    serde_json::from_value(value).context("service returned invalid speech job JSON")
}

fn get_json(base: &str, resource: &str) -> Result<serde_json::Value> {
    let response = authorized(Client::new().get(format!("{base}/{resource}")))?
        .send()
        .context("cannot connect to sayIt service")?;
    parse_json_response(response)
}

fn post_and_print(base: &str, resource: &str, body: Option<serde_json::Value>) -> Result<()> {
    let request = authorized(Client::new().post(format!("{base}/{resource}")))?;
    let response = match body {
        Some(body) => request.json(&body),
        None => request,
    }
    .send()
    .context("cannot connect to sayIt service")?;
    let status = response.status();
    let text = response.text()?;
    if !status.is_success() {
        bail!("service returned {status}: {text}");
    }
    if !text.is_empty() {
        println!("{text}");
    }
    Ok(())
}

fn delete_and_print(base: &str, resource: &str) -> Result<()> {
    let response = authorized(Client::new().delete(format!("{base}/{resource}")))?
        .send()
        .context("cannot connect to sayIt service")?;
    let status = response.status();
    let text = response.text()?;
    if !status.is_success() {
        bail!("service returned {status}: {text}");
    }
    if !text.is_empty() {
        println!("{text}");
    }
    Ok(())
}

fn load_engine(path: Option<PathBuf>) -> Result<ManagedEngine> {
    let path = match path {
        Some(path) => path,
        None if PathBuf::from("sayit.json").is_file() => PathBuf::from("sayit.json"),
        None if PathBuf::from("say-the-rest.json").is_file() => PathBuf::from("say-the-rest.json"),
        None => std::env::current_exe()?
            .parent()
            .and_then(|parent| {
                ["sayit.json", "say-the-rest.json"]
                    .into_iter()
                    .map(|name| parent.join(name))
                    .find(|candidate| candidate.is_file())
            })
            .ok_or_else(|| anyhow::anyhow!("cannot determine application directory"))?,
    };
    ManagedEngine::load(
        &EngineConfig::from_path(&path)?,
        &InferenceRuntime::for_current_user(),
        std::env::var("SAYIT_COMPUTE_DEVICE").as_deref() != Ok("cpu"),
    )
}

fn resolve_bundled_skill_path(
    exe_path: &Path,
    appdir: Option<&Path>,
    current_dir: Option<&Path>,
) -> Result<PathBuf> {
    const RELATIVE_SKILL: &str = "skills/sayit/SKILL.md";
    let mut candidates = Vec::new();
    let canonical_exe = std::fs::canonicalize(exe_path).ok();
    for exe in [canonical_exe.as_deref(), Some(exe_path)]
        .into_iter()
        .flatten()
    {
        if let Some(dir) = exe.parent() {
            // Portable tarball, Windows ZIP/installer, and .deb (/opt/sayit/skills/sayit/SKILL.md)
            candidates.push(dir.join(RELATIVE_SKILL));
            // AppImage ($APPDIR/usr/share/sayit/skills/sayit/SKILL.md) and FHS installs
            candidates.push(dir.join("../share/sayit").join(RELATIVE_SKILL));
        }
    }
    if let Some(appdir) = appdir {
        candidates.push(appdir.join("usr/share/sayit").join(RELATIVE_SKILL));
    }
    // Development builds under target/debug or target/<triple>/release.
    if let Some(dir) = canonical_exe
        .as_deref()
        .unwrap_or(exe_path)
        .parent()
    {
        for ancestor in dir.ancestors().skip(1).take(4) {
            candidates.push(ancestor.join(RELATIVE_SKILL));
        }
    }
    if let Some(cwd) = current_dir {
        candidates.push(cwd.join(RELATIVE_SKILL));
    }
    for candidate in candidates {
        if candidate.is_file() {
            return Ok(std::fs::canonicalize(&candidate).unwrap_or(candidate));
        }
    }
    bail!(
        "the bundled sayIt agent skill ({RELATIVE_SKILL}) could not be found next to {}",
        exe_path.display()
    )
}

fn authorized(
    request: reqwest::blocking::RequestBuilder,
) -> Result<reqwest::blocking::RequestBuilder> {
    let token = API_TOKEN
        .get()
        .context("service token was not initialized")?;
    Ok(request.bearer_auth(token))
}

fn load_api_token() -> Result<String> {
    if let Ok(token) = std::env::var("SAYIT_TOKEN").or_else(|_| std::env::var("SAY_THE_REST_TOKEN"))
    {
        return Ok(token);
    }
    let data_dir = service_control::default_data_dir();
    std::fs::read_to_string(data_dir.join("api-token"))
        .map(|token| token.trim().to_owned())
        .context("cannot read the local service token; start the service first or pass --token")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sayit_protocol::{VoiceQuality, VoiceReferenceKind};

    #[test]
    fn cli_parses_every_parity_command_family() {
        let cases: &[&[&str]] = &[
            &["sayit", "speak", "hello"],
            &[
                "sayit",
                "speak",
                "Save this speech",
                "--model",
                "phonon-31m-en",
                "--language",
                "en",
                "--voice",
                "Zoey",
                "--rate",
                "1.25",
                "--output",
                "./speech.wav",
                "--export-rate",
                "1.2",
                "--no-play",
                "--allow-long-text",
                "--json",
            ],
            &[
                "sayit",
                "speak",
                "Hello",
                "--voice-profile",
                "My Narrator",
                "--detach",
            ],
            &[
                "sayit",
                "speak",
                "Hello",
                "--voice-profile-id",
                "00000000-0000-0000-0000-000000000001",
                "--confirm-long-text",
            ],
            &[
                "sayit",
                "speak",
                "Paragraph one.\nParagraph two.",
                "--random-voice-per-paragraph",
            ],
            &["sayit", "service", "start"],
            &["sayit", "service", "stop"],
            &["sayit", "service", "restart", "--json"],
            &["sayit", "service", "status", "--json"],
            &["sayit", "status"],
            &["sayit", "status", "--json"],
            &["sayit", "jobs"],
            &["sayit", "jobs", "--json"],
            &["sayit", "models"],
            &["sayit", "models", "--json"],
            &["sayit", "models", "install", "piper-en-us-lessac-medium"],
            &[
                "sayit",
                "models",
                "backend",
                "qwen3-tts-06b-base",
                "onnx",
                "--precision",
                "int4",
            ],
            &[
                "sayit",
                "models",
                "backend",
                "qwen3-tts-06b-base",
                "onnx",
                "--precision",
                "fp32",
            ],
            &[
                "sayit",
                "models",
                "backend",
                "qwen3-tts-06b-base",
                "pytorch",
            ],
            &["sayit", "voices"],
            &["sayit", "voices", "--model", "phonon-31m-en"],
            &["sayit", "voices", "--model", "phonon-31m-en", "--json"],
            &[
                "sayit",
                "voices",
                "clone",
                "My voice",
                "voice.wav",
                "--reference-text",
                "The exact words in the recording.",
                "--speaker-permission-confirmed",
            ],
            &[
                "sayit",
                "voices",
                "transcript",
                "00000000-0000-0000-0000-000000000001",
                "The corrected reference transcript.",
            ],
            &["sayit", "history"],
            &["sayit", "history", "--json", "--limit", "10"],
            &["sayit", "history", "clear"],
            &["sayit", "pause"],
            &["sayit", "resume"],
            &["sayit", "stop"],
            &["sayit", "clear"],
            &["sayit", "seek", "12.5"],
            &["sayit", "skip", "-15"],
            &["sayit", "rate", "1.25"],
            &["sayit", "volume", "0.8"],
            &["sayit", "skill", "path"],
        ];
        for arguments in cases {
            Cli::try_parse_from(*arguments)
                .unwrap_or_else(|error| panic!("failed to parse {arguments:?}: {error}"));
        }
    }

    #[test]
    fn bare_text_stdin_and_speak_flags_normalize_to_speak() {
        for raw in [
            vec!["sayit", "Read this"],
            vec!["sayit"],
            vec!["sayit", "-o", "speech.wav", "--no-play"],
            vec!["sayit", "--token", "secret", "Read", "aloud"],
        ] {
            let normalized = normalize_args(raw.into_iter().map(String::from).collect());
            let cli = Cli::try_parse_from(normalized).unwrap();
            assert!(matches!(cli.command, Command::Speak { .. }));
        }
        let skill = normalize_args(vec!["sayit".into(), "skill".into(), "path".into()]);
        assert_eq!(skill, vec!["sayit", "skill", "path"]);
    }

    #[test]
    fn resolves_bundled_skill_across_packaged_and_dev_layouts() {
        let root = std::env::temp_dir().join(format!("sayit-skill-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();

        // 1. Portable / Windows / .deb sibling layout: <dir>/sayit + <dir>/skills/sayit/SKILL.md
        let portable = root.join("portable");
        let portable_skill = portable.join("skills/sayit/SKILL.md");
        std::fs::create_dir_all(portable_skill.parent().unwrap()).unwrap();
        std::fs::write(&portable_skill, "---\nname: sayit\n---\n").unwrap();
        let portable_exe = portable.join("sayit");
        std::fs::write(&portable_exe, b"").unwrap();
        assert_eq!(
            resolve_bundled_skill_path(&portable_exe, None, None).unwrap(),
            std::fs::canonicalize(&portable_skill).unwrap()
        );

        // 2. Symlinked .deb layout: /usr/bin/sayit -> /opt/sayit/sayit
        #[cfg(unix)]
        {
            let usr_bin = root.join("usr-bin");
            std::fs::create_dir_all(&usr_bin).unwrap();
            let symlink_exe = usr_bin.join("sayit");
            std::os::unix::fs::symlink(&portable_exe, &symlink_exe).unwrap();
            assert_eq!(
                resolve_bundled_skill_path(&symlink_exe, None, None).unwrap(),
                std::fs::canonicalize(&portable_skill).unwrap()
            );
        }

        // 3. AppImage / FHS layout: <appdir>/usr/bin/sayit -> <appdir>/usr/share/sayit/skills/sayit/SKILL.md
        let appimage = root.join("appdir");
        let appimage_skill = appimage.join("usr/share/sayit/skills/sayit/SKILL.md");
        let appimage_exe = appimage.join("usr/bin/sayit");
        std::fs::create_dir_all(appimage_skill.parent().unwrap()).unwrap();
        std::fs::create_dir_all(appimage_exe.parent().unwrap()).unwrap();
        std::fs::write(&appimage_skill, "---\nname: sayit\n---\n").unwrap();
        std::fs::write(&appimage_exe, b"").unwrap();
        assert_eq!(
            resolve_bundled_skill_path(&appimage_exe, Some(&appimage), None).unwrap(),
            std::fs::canonicalize(&appimage_skill).unwrap()
        );

        // 4. Development build layout: <repo>/target/debug/sayit -> <repo>/skills/sayit/SKILL.md
        let repo = root.join("repo");
        let dev_skill = repo.join("skills/sayit/SKILL.md");
        let dev_exe = repo.join("target/debug/sayit");
        std::fs::create_dir_all(dev_skill.parent().unwrap()).unwrap();
        std::fs::create_dir_all(dev_exe.parent().unwrap()).unwrap();
        std::fs::write(&dev_skill, "---\nname: sayit\n---\n").unwrap();
        std::fs::write(&dev_exe, b"").unwrap();
        assert_eq!(
            resolve_bundled_skill_path(&dev_exe, None, None).unwrap(),
            std::fs::canonicalize(&dev_skill).unwrap()
        );

        // 5. Missing skill reports an actionable error
        let empty = root.join("empty/sayit");
        std::fs::create_dir_all(empty.parent().unwrap()).unwrap();
        std::fs::write(&empty, b"").unwrap();
        assert!(resolve_bundled_skill_path(&empty, None, Some(empty.parent().unwrap())).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn speak_option_validation_rejects_invalid_combinations_and_existing_outputs() {
        let dir = std::env::temp_dir().join(format!("sayit-cli-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let existing = dir.join("existing.wav");
        std::fs::write(&existing, b"RIFF").unwrap();
        let fresh = dir.join("fresh.wav");
        let missing_dir = dir.join("nope/out.wav");

        // Valid export
        assert!(
            validate_speak_options(None, None, false, Some(1.2), Some(&fresh), Some(1.5), true, false)
                .is_ok()
        );
        // Existing output refused
        assert!(
            validate_speak_options(None, None, false, None, Some(&existing), None, false, false)
                .is_err()
        );
        // Non-existent parent directory refused
        assert!(
            validate_speak_options(None, None, false, None, Some(&missing_dir), None, false, false)
                .is_err()
        );
        // --no-play and --export-rate require --output
        assert!(
            validate_speak_options(None, None, false, None, None, None, true, false).is_err()
        );
        assert!(
            validate_speak_options(None, None, false, None, None, Some(1.2), false, false).is_err()
        );
        // --output cannot combine with --detach
        assert!(
            validate_speak_options(None, None, false, None, Some(&fresh), None, false, true)
                .is_err()
        );
        // Mutually exclusive voice flags
        assert!(
            validate_speak_options(Some("Zoey"), Some("Narrator"), false, None, None, None, false, false)
                .is_err()
        );
        assert!(
            validate_speak_options(Some("Zoey"), None, true, None, None, None, false, false)
                .is_err()
        );
        // Out of range rates
        assert!(
            validate_speak_options(None, None, false, Some(3.5), None, None, false, false).is_err()
        );
        assert!(
            validate_speak_options(None, None, false, None, Some(&fresh), Some(0.25), false, false)
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn voice_profile_resolution_supports_uuid_and_exact_name() {
        let id1 = Uuid::new_v4();
        let id2 = Uuid::new_v4();
        let make = |id, name: &str, model: &str| VoiceProfile {
            generated: false,
            language: None,
            generation_tuning: None,
            id,
            name: name.into(),
            model_id: model.into(),
            reference_kind: VoiceReferenceKind::Audio,
            reference_audio_path: "voice.wav".into(),
            reference_text: None,
            reference_duration_seconds: 5.0,
            created_at: Default::default(),
            quality: VoiceQuality::default(),
            refinement_steps: 5,
        };
        let profiles = vec![
            make(id1, "Narrator", "qwen3-tts-06b-base"),
            make(id2, "Narrator", "pocket-tts-int8"),
        ];
        assert_eq!(
            resolve_voice_profile_from_list(&id1.to_string(), None, None, &profiles).unwrap(),
            (id1, Some("qwen3-tts-06b-base".into()))
        );
        assert_eq!(
            resolve_voice_profile_from_list("Narrator", Some("pocket-tts-int8"), None, &profiles)
                .unwrap(),
            (id2, Some("pocket-tts-int8".into()))
        );
        assert_eq!(
            resolve_voice_profile_from_list("Narrator", None, Some("qwen3-tts-06b-base"), &profiles)
                .unwrap(),
            (id1, Some("qwen3-tts-06b-base".into()))
        );
        assert!(
            resolve_voice_profile_from_list("Narrator", None, None, &profiles).is_err()
        );
        assert!(
            resolve_voice_profile_from_list("Missing", None, None, &profiles).is_err()
        );
    }

    #[test]
    fn service_subcommand_normalization_and_protocol_mismatch_diagnostics() {
        let svc = normalize_args(vec![
            "sayit".into(),
            "service".into(),
            "status".into(),
            "--json".into(),
        ]);
        assert_eq!(svc, vec!["sayit", "service", "status", "--json"]);

        let ok_health = sayit_protocol::Health {
            status: "ok".into(),
            protocol_version: sayit_protocol::PROTOCOL_VERSION,
            service_version: "0.3.0".into(),
            http_api_enabled: true,
            http_api_port: 55391,
        };
        assert!(service_control::check_protocol_compatibility(&ok_health).is_ok());

        let mismatch_health = sayit_protocol::Health {
            protocol_version: sayit_protocol::PROTOCOL_VERSION + 1,
            service_version: "0.9.0".into(),
            ..ok_health
        };
        let err = service_control::check_protocol_compatibility(&mismatch_health)
            .unwrap_err()
            .to_string();
        assert!(err.contains("protocol version mismatch"));
        assert!(err.contains("0.9.0"));
        assert!(err.contains("sayit service restart"));
    }

    #[test]
    fn tabular_formatters_render_aligned_models_voices_and_history() {
        let model = ModelDescriptor {
            inference_backend: None,
            weight_precision: None,
            inference_device: None,
            id: "phonon-31m-en".into(),
            name: "Phonon 31M".into(),
            languages: vec!["en-US".into()],
            selected_language: None,
            size_bytes: 52_428_800,
            license: "Apache-2.0".into(),
            license_url: "https://example.com".into(),
            installed: true,
            update_available: false,
            resident: true,
            selected: true,
            requires_voice_profile: false,
            capabilities: sayit_protocol::ModelCapabilities {
                random_voice_sampling: false,
                voice_generation_tuning: false,
                voice_discovery: false,
                language_selection: false,
                voice_file_import: true,
                preset_voices: true,
                voice_cloning: false,
                voice_description: false,
                streaming: true,
                long_form: true,
            },
            download: None,
            quality_note: "Fast".into(),
            speed_note: "Real-time".into(),
            benchmark: None,
            recommended: true,
            supports_native_speaking_pace: false,
            preset_voices: vec![sayit_protocol::ModelPresetVoice {
                id: "zoey".into(),
                name: "Zoey".into(),
                language: "en-US".into(),
                selected: true,
                license: None,
                license_url: None,
                attribution: None,
            }],
        };
        let models_table = format::format_models_table(std::slice::from_ref(&model));
        assert!(models_table.contains("ID"));
        assert!(models_table.contains("phonon-31m-en"));
        assert!(models_table.contains("selected (loaded)"));
        assert!(models_table.contains("50 MB"));

        let voices_table = format::format_voices_table(
            Some("phonon-31m-en"),
            &model.preset_voices,
            &[],
            None,
        );
        assert!(voices_table.contains("KIND"));
        assert!(voices_table.contains("preset"));
        assert!(voices_table.contains("Zoey"));
        assert!(voices_table.contains("yes"));

        let history_table = format::format_history_table(&[]);
        assert_eq!(history_table, "No history.\n");
    }
}
