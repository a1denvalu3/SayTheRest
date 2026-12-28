use sayit_protocol::{
    DownloadState, HistoryItem, JobState, ModelDescriptor, ModelPresetVoice, ServiceSnapshot,
    SpeechJob, SpeechSource, VoiceProfile,
};

pub fn render_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if let Some(width) = widths.get_mut(i) {
                *width = (*width).max(cell.chars().count());
            }
        }
    }
    let mut out = String::new();
    for (i, header) in headers.iter().enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        if i + 1 == headers.len() {
            out.push_str(header);
        } else {
            out.push_str(&pad_right(header, widths[i]));
        }
    }
    out.push('\n');
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            if i + 1 == row.len() {
                out.push_str(cell);
            } else {
                out.push_str(&pad_right(cell, widths.get(i).copied().unwrap_or(0)));
            }
        }
        out.push('\n');
    }
    out
}

fn pad_right(value: &str, width: usize) -> String {
    let len = value.chars().count();
    if len >= width {
        value.to_owned()
    } else {
        format!("{value}{}", " ".repeat(width - len))
    }
}

pub fn truncate_single_line(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    if chars.len() <= max_chars {
        collapsed
    } else if max_chars <= 1 {
        "…".into()
    } else {
        let mut prefix: String = chars[..max_chars - 1].iter().collect();
        prefix = prefix.trim_end().to_owned();
        prefix.push('…');
        prefix
    }
}

pub fn format_duration(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    format!("{}:{:02}", total / 60, total % 60)
}

pub fn format_size(bytes: u64) -> String {
    const MIB: f64 = 1_048_576.0;
    const GIB: f64 = 1_073_741_824.0;
    if bytes as f64 >= GIB {
        format!("{:.1} GB", bytes as f64 / GIB)
    } else {
        format!("{} MB", (bytes as f64 / MIB).round() as u64)
    }
}

pub fn job_state_label(state: &JobState) -> &'static str {
    match state {
        JobState::AwaitingConfirmation => "awaiting_confirmation",
        JobState::Queued => "queued",
        JobState::Synthesizing => "synthesizing",
        JobState::Playing => "playing",
        JobState::Paused => "paused",
        JobState::Completed => "completed",
        JobState::Failed => "failed",
        JobState::Cancelled => "cancelled",
    }
}

pub fn source_label(source: &SpeechSource) -> &'static str {
    match source {
        SpeechSource::Selection => "selection",
        SpeechSource::Clipboard => "clipboard",
        SpeechSource::Cli => "cli",
        SpeechSource::Api => "api",
        SpeechSource::History => "history",
        SpeechSource::Desktop => "desktop",
    }
}

pub fn format_status(snapshot: &ServiceSnapshot) -> String {
    let playback = &snapshot.playback;
    let state = playback
        .state
        .as_ref()
        .map(job_state_label)
        .unwrap_or("idle");
    let model = snapshot
        .active_model_id
        .as_deref()
        .unwrap_or("(none)");
    let device = snapshot
        .inference_device
        .as_ref()
        .map(|d| format!("{} ({})", d.device.to_uppercase(), d.provider))
        .unwrap_or_else(|| "not loaded".into());
    let version = if snapshot.service_version.is_empty() {
        "unknown"
    } else {
        snapshot.service_version.as_str()
    };
    let api_status = if snapshot.http_api_enabled {
        format!("enabled (port {})", snapshot.http_api_port)
    } else {
        format!("disabled (port {})", snapshot.http_api_port)
    };
    let mut lines = vec![
        format!("Service:   v{version} (protocol v{})", snapshot.protocol_version),
        format!("HTTP API:  {api_status}"),
        format!("Model:     {model}"),
        format!("Device:    {device}"),
        format!(
            "Playback:  {state} ({} / {})",
            format_duration(playback.position_seconds),
            format_duration(playback.duration_seconds)
        ),
        format!(
            "Controls:  {:.2}x speed · {}% volume · {} queued",
            playback.rate,
            (playback.volume * 100.0).round() as u32,
            snapshot.queue_depth
        ),
    ];
    if !playback.current_title.is_empty() {
        lines.push(format!("Title:     {}", playback.current_title));
    }
    lines.join("\n")
}

pub fn format_jobs_table(jobs: &[SpeechJob]) -> String {
    if jobs.is_empty() {
        return "No jobs.\n".into();
    }
    let rows: Vec<Vec<String>> = jobs
        .iter()
        .map(|job| {
            vec![
                job.id.to_string(),
                job_state_label(&job.state).into(),
                source_label(&job.source).into(),
                job.model_id.clone().unwrap_or_else(|| "-".into()),
                job.created_at.format("%Y-%m-%d %H:%M:%S").to_string(),
                truncate_single_line(&job.text, 48),
            ]
        })
        .collect();
    render_table(&["ID", "STATE", "SOURCE", "MODEL", "CREATED", "TEXT"], &rows)
}

pub fn format_models_table(models: &[ModelDescriptor]) -> String {
    if models.is_empty() {
        return "No models.\n".into();
    }
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|model| {
            let status = if let Some(dl) = &model.download
                && matches!(
                    dl.state,
                    DownloadState::Downloading
                        | DownloadState::Verifying
                        | DownloadState::Installing
                ) {
                let pct = (dl.downloaded_bytes as f64 / dl.total_bytes.max(1) as f64 * 100.0)
                    .round() as u32;
                format!("{:?} ({pct}%)", dl.state).to_ascii_lowercase()
            } else if model.selected && model.resident {
                "selected (loaded)".into()
            } else if model.selected {
                "selected".into()
            } else if model.installed && model.update_available {
                "installed (update)".into()
            } else if model.installed {
                "installed".into()
            } else {
                "available".into()
            };
            let langs = if model.languages.len() <= 3 {
                model.languages.join(",")
            } else {
                format!("{} langs", model.languages.len())
            };
            let mut caps = Vec::new();
            if model.capabilities.preset_voices {
                caps.push(format!("{} presets", model.preset_voices.len()));
            }
            if model.capabilities.voice_cloning {
                caps.push("cloning".into());
            }
            if model.capabilities.voice_discovery {
                caps.push("discovery".into());
            }
            if model.capabilities.streaming {
                caps.push("streaming".into());
            }
            vec![
                model.id.clone(),
                model.name.clone(),
                status,
                format_size(model.size_bytes),
                langs,
                caps.join(", "),
            ]
        })
        .collect();
    render_table(
        &["ID", "NAME", "STATUS", "SIZE", "LANGUAGES", "CAPABILITIES"],
        &rows,
    )
}

pub fn format_voices_table(
    model_id: Option<&str>,
    presets: &[ModelPresetVoice],
    profiles: &[VoiceProfile],
    active_profile_id: Option<uuid::Uuid>,
) -> String {
    let mut rows = Vec::new();
    let preset_model = model_id.unwrap_or("-");
    for preset in presets {
        let selected = active_profile_id.is_none() && preset.selected;
        rows.push(vec![
            "preset".into(),
            preset.id.clone(),
            preset.name.clone(),
            preset_model.into(),
            preset.language.clone(),
            if selected { "yes".into() } else { String::new() },
        ]);
    }
    for profile in profiles {
        let selected = active_profile_id == Some(profile.id);
        rows.push(vec![
            "profile".into(),
            profile.id.to_string(),
            profile.name.clone(),
            profile.model_id.clone(),
            profile.language.clone().unwrap_or_else(|| "-".into()),
            if selected { "yes".into() } else { String::new() },
        ]);
    }
    if rows.is_empty() {
        return "No voices.\n".into();
    }
    render_table(
        &["KIND", "ID", "NAME", "MODEL", "LANGUAGE", "SELECTED"],
        &rows,
    )
}

pub fn format_history_table(items: &[HistoryItem]) -> String {
    if items.is_empty() {
        return "No history.\n".into();
    }
    let rows: Vec<Vec<String>> = items
        .iter()
        .map(|item| {
            vec![
                item.job.id.to_string(),
                if item.pinned { "yes" } else { "" }.into(),
                item.duration_seconds
                    .map(format_duration)
                    .unwrap_or_else(|| "-".into()),
                source_label(&item.job.source).into(),
                item.job.model_id.clone().unwrap_or_else(|| "-".into()),
                item.job.created_at.format("%Y-%m-%d %H:%M:%S").to_string(),
                truncate_single_line(&item.job.text, 48),
            ]
        })
        .collect();
    render_table(
        &["ID", "PIN", "DURATION", "SOURCE", "MODEL", "CREATED", "TEXT"],
        &rows,
    )
}
