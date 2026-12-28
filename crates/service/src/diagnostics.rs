use chrono::Utc;
use sayit_protocol::{
    DiagnosticCategory, DiagnosticEvent, DiagnosticExportBundle, DiagnosticModelSummary,
    DiagnosticSettingsSummary, DiagnosticSeverity, DiagnosticsSnapshot, InferenceDeviceStatus,
    ModelDescriptor, PROTOCOL_VERSION, ServiceSettings, SynthesisTimingMetrics,
};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Instant,
};

const MAX_EVENTS: usize = 500;
const EXPORT_SCHEMA_VERSION: u32 = 1;

struct DiagnosticsInner {
    next_id: u64,
    events: VecDeque<DiagnosticEvent>,
    last_synthesis_timings: Option<SynthesisTimingMetrics>,
}

#[derive(Clone)]
pub struct DiagnosticsLog {
    started_at: Instant,
    inner: Arc<Mutex<DiagnosticsInner>>,
}

impl Default for DiagnosticsLog {
    fn default() -> Self {
        Self::new()
    }
}

impl DiagnosticsLog {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            inner: Arc::new(Mutex::new(DiagnosticsInner {
                next_id: 1,
                events: VecDeque::with_capacity(64),
                last_synthesis_timings: None,
            })),
        }
    }

    pub fn record(
        &self,
        severity: DiagnosticSeverity,
        category: DiagnosticCategory,
        code: impl Into<String>,
        message: impl Into<String>,
        duration_ms: Option<f64>,
        model_id: Option<String>,
        timings: Option<SynthesisTimingMetrics>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        let id = inner.next_id;
        inner.next_id = inner.next_id.saturating_add(1);
        if let Some(ref synthesis) = timings {
            inner.last_synthesis_timings = Some(synthesis.clone());
        }
        if inner.events.len() >= MAX_EVENTS {
            inner.events.pop_front();
        }
        inner.events.push_back(DiagnosticEvent {
            id,
            occurred_at: Utc::now(),
            severity,
            category,
            code: code.into(),
            message: message.into(),
            duration_ms: duration_ms.map(round_ms),
            model_id: model_id.filter(|id| is_safe_model_id(id)),
            timings,
        });
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.events.clear();
        inner.last_synthesis_timings = None;
    }

    pub fn snapshot(
        &self,
        active_model_id: Option<String>,
        inference_device: Option<InferenceDeviceStatus>,
    ) -> DiagnosticsSnapshot {
        let inner = self.inner.lock().unwrap();
        let events: Vec<DiagnosticEvent> = inner.events.iter().rev().cloned().collect();
        DiagnosticsSnapshot {
            service_version: env!("CARGO_PKG_VERSION").to_owned(),
            protocol_version: PROTOCOL_VERSION,
            uptime_seconds: self.started_at.elapsed().as_secs(),
            platform: std::env::consts::OS.to_owned(),
            architecture: std::env::consts::ARCH.to_owned(),
            active_model_id: active_model_id.filter(|id| is_safe_model_id(id)),
            inference_device,
            last_synthesis_timings: inner.last_synthesis_timings.clone(),
            event_count: events.len(),
            events,
        }
    }

    pub fn export_bundle(
        &self,
        settings: &ServiceSettings,
        models: &[ModelDescriptor],
        inference_device: Option<InferenceDeviceStatus>,
    ) -> DiagnosticExportBundle {
        let inner = self.inner.lock().unwrap();
        let events: Vec<DiagnosticEvent> = inner.events.iter().cloned().collect();
        DiagnosticExportBundle {
            schema_version: EXPORT_SCHEMA_VERSION,
            exported_at: Utc::now(),
            service_version: env!("CARGO_PKG_VERSION").to_owned(),
            protocol_version: PROTOCOL_VERSION,
            uptime_seconds: self.started_at.elapsed().as_secs(),
            platform: std::env::consts::OS.to_owned(),
            architecture: std::env::consts::ARCH.to_owned(),
            active_model_id: settings
                .active_model_id
                .clone()
                .filter(|id| is_safe_model_id(id)),
            inference_device,
            settings: DiagnosticSettingsSummary {
                compute_device: settings.compute_device.clone(),
                playback_rate: settings.playback_rate,
                speaking_pace: settings.speaking_pace,
                volume: settings.volume,
                model_unload_delay_seconds: settings.model_unload_delay_seconds,
                history_quota_bytes: settings.history_quota_bytes,
                history_retention_days: settings.history_retention_days,
                long_text_confirmation_characters: settings.long_text_confirmation_characters,
                rewind_interval_seconds: settings.rewind_interval_seconds,
                forward_interval_seconds: settings.forward_interval_seconds,
                chunk_character_target: settings.chunk_character_target,
                chunk_delay_seconds: settings.chunk_delay_seconds,
                paragraph_pause_seconds: settings.paragraph_pause_seconds,
                show_block_separators: settings.show_block_separators,
                text_cleaning_enabled: settings.text_cleaning.enabled,
                http_api_enabled: settings.http_api_enabled,
                http_api_port: settings.http_api_port,
            },
            models: models
                .iter()
                .map(|model| DiagnosticModelSummary {
                    id: model.id.clone(),
                    installed: model.installed,
                    selected: model.selected,
                    resident: model.resident,
                    inference_backend: model.inference_backend.clone(),
                    weight_precision: model.weight_precision.clone(),
                    benchmark: model.benchmark.clone(),
                })
                .collect(),
            last_synthesis_timings: inner.last_synthesis_timings.clone(),
            events,
        }
    }
}

pub fn round_ms(value: f64) -> f64 {
    if !value.is_finite() || value < 0.0 {
        0.0
    } else {
        (value * 100.0).round() / 100.0
    }
}

fn is_safe_model_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 120
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}
