use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_HTTP_API_PORT: u16 = 55391;

fn default_http_api_enabled() -> bool {
    true
}

fn default_http_api_port() -> u16 {
    DEFAULT_HTTP_API_PORT
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ServiceEvent {
    pub sequence: u64,
    pub resource: String,
    pub occurred_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Health {
    pub status: String,
    pub protocol_version: u32,
    #[serde(default)]
    pub service_version: String,
    #[serde(default = "default_http_api_enabled")]
    pub http_api_enabled: bool,
    #[serde(default = "default_http_api_port")]
    pub http_api_port: u16,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ServiceEndpointInfo {
    pub port: u16,
    #[serde(default = "default_http_api_enabled")]
    pub http_api_enabled: bool,
    pub base_url: String,
    #[serde(default)]
    pub service_version: String,
    #[serde(default)]
    pub protocol_version: u32,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueuePolicy {
    #[default]
    Replace,
    Append,
    Interrupt,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct SpeechSubmission {
    pub text: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub voice_mode: Option<VoiceSynthesisMode>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub voice_profile_id: Option<Uuid>,
    #[serde(default)]
    pub preset_voice_id: Option<String>,
    #[serde(default)]
    pub source: SpeechSource,
    #[serde(default)]
    pub queue_policy: QueuePolicy,
    #[serde(default)]
    pub confirmed_long_text: bool,
    #[serde(default)]
    pub defer_long_text_confirmation: bool,
    #[serde(default)]
    pub speaking_pace: Option<f64>,
    #[serde(default)]
    pub playback_rate: Option<f64>,
    #[serde(default)]
    pub playback_enabled: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceSynthesisMode {
    #[default]
    Standard,
    AutomaticStable,
    RandomPerParagraph,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelVoiceModeRequest {
    pub mode: VoiceSynthesisMode,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechSource {
    Selection,
    Clipboard,
    Cli,
    Api,
    History,
    #[default]
    Desktop,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    AwaitingConfirmation,
    Queued,
    Synthesizing,
    Playing,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

fn default_playback_enabled() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SpeechJob {
    pub id: Uuid,
    pub text: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub voice_mode: VoiceSynthesisMode,
    #[serde(default)]
    pub preset_voice_id: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    pub source: SpeechSource,
    pub state: JobState,
    pub created_at: DateTime<Utc>,
    pub error: Option<String>,
    #[serde(default)]
    pub voice_profile_id: Option<Uuid>,
    #[serde(default)]
    pub speaking_pace: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub list_item_start_offsets: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paragraph_break_start_offsets: Vec<usize>,
    #[serde(default)]
    pub playback_rate: Option<f64>,
    #[serde(default = "default_playback_enabled")]
    pub playback_enabled: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlaybackSnapshot {
    pub state: Option<JobState>,
    pub job_id: Option<Uuid>,
    pub position_seconds: f64,
    pub duration_seconds: f64,
    pub rate: f64,
    pub volume: f64,
    #[serde(default)]
    pub buffering: bool,
    #[serde(default = "finished_generation")]
    pub generation_complete: bool,
    #[serde(default)]
    pub amplitudes: Vec<f32>,
    #[serde(default)]
    pub current_title: String,
    #[serde(default)]
    pub spoken_text: String,
    #[serde(default)]
    pub spoken_chunks: Vec<PlaybackTextChunk>,
}

fn finished_generation() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PlaybackTextChunk {
    /// Unicode character offset in `spoken_text`.
    pub text_start: usize,
    /// Exclusive Unicode character offset in `spoken_text`.
    pub text_end: usize,
    pub audio_start_seconds: f64,
    #[serde(default)]
    pub audio_end_seconds: Option<f64>,
}

impl Default for PlaybackSnapshot {
    fn default() -> Self {
        Self {
            state: None,
            job_id: None,
            position_seconds: 0.0,
            duration_seconds: 0.0,
            rate: 1.0,
            volume: 1.0,
            buffering: false,
            generation_complete: true,
            amplitudes: Vec::new(),
            current_title: String::new(),
            spoken_text: String::new(),
            spoken_chunks: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct HistoryItem {
    pub job: SpeechJob,
    pub audio_path: Option<String>,
    pub duration_seconds: Option<f64>,
    pub pinned: bool,
    #[serde(default)]
    pub spoken_chunks: Vec<PlaybackTextChunk>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ServiceSettings {
    #[serde(default = "automatic_compute_device")]
    pub compute_device: String,
    pub active_model_id: Option<String>,
    #[serde(default)]
    pub active_voice_profile_id: Option<Uuid>,
    #[serde(default)]
    pub voice_profile_by_model: HashMap<String, Option<Uuid>>,
    #[serde(default)]
    pub voice_mode_by_model: HashMap<String, VoiceSynthesisMode>,
    pub playback_rate: f64,
    #[serde(default = "natural_speaking_pace")]
    pub speaking_pace: f64,
    pub volume: f64,
    pub model_unload_delay_seconds: u64,
    pub history_quota_bytes: u64,
    /// Maximum age of unpinned history in days. Zero keeps history indefinitely.
    #[serde(default)]
    pub history_retention_days: u32,
    pub long_text_confirmation_characters: usize,
    #[serde(default)]
    pub text_cleaning: TextCleaningSettings,
    #[serde(default = "default_rewind_interval_seconds")]
    pub rewind_interval_seconds: u32,
    #[serde(default = "default_forward_interval_seconds")]
    pub forward_interval_seconds: u32,
    #[serde(default = "default_chunk_character_target")]
    pub chunk_character_target: usize,
    #[serde(default)]
    pub chunk_delay_seconds: f64,
    #[serde(default)]
    pub paragraph_pause_seconds: f64,
    #[serde(default)]
    pub show_block_separators: bool,
    #[serde(default = "default_http_api_enabled")]
    pub http_api_enabled: bool,
    #[serde(default = "default_http_api_port")]
    pub http_api_port: u16,
}

fn default_rewind_interval_seconds() -> u32 {
    15
}

fn default_forward_interval_seconds() -> u32 {
    30
}

fn default_chunk_character_target() -> usize {
    160
}

impl Default for ServiceSettings {
    fn default() -> Self {
        Self {
            compute_device: automatic_compute_device(),
            active_model_id: Some("piper-en-us-lessac-medium".into()),
            active_voice_profile_id: None,
            voice_profile_by_model: HashMap::new(),
            voice_mode_by_model: HashMap::new(),
            playback_rate: 1.0,
            speaking_pace: 1.0,
            volume: 1.0,
            model_unload_delay_seconds: 600,
            history_quota_bytes: 1_073_741_824,
            history_retention_days: 0,
            long_text_confirmation_characters: 20_000,
            text_cleaning: TextCleaningSettings::default(),
            rewind_interval_seconds: default_rewind_interval_seconds(),
            forward_interval_seconds: default_forward_interval_seconds(),
            chunk_character_target: default_chunk_character_target(),
            chunk_delay_seconds: 0.0,
            paragraph_pause_seconds: 0.0,
            show_block_separators: false,
            http_api_enabled: default_http_api_enabled(),
            http_api_port: default_http_api_port(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ServiceSettingsUpdate {
    pub compute_device: Option<String>,
    pub playback_rate: Option<f64>,
    pub speaking_pace: Option<f64>,
    pub volume: Option<f64>,
    pub model_unload_delay_seconds: Option<u64>,
    pub history_quota_bytes: Option<u64>,
    pub history_retention_days: Option<u32>,
    pub long_text_confirmation_characters: Option<usize>,
    pub text_cleaning: Option<TextCleaningSettings>,
    pub rewind_interval_seconds: Option<u32>,
    pub forward_interval_seconds: Option<u32>,
    pub chunk_character_target: Option<usize>,
    pub chunk_delay_seconds: Option<f64>,
    pub paragraph_pause_seconds: Option<f64>,
    pub show_block_separators: Option<bool>,
    pub http_api_enabled: Option<bool>,
    pub http_api_port: Option<u16>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct TextCleaningSettings {
    pub enabled: bool,
    pub strip_markdown: bool,
    pub strip_html: bool,
    pub strip_code_blocks: bool,
    pub strip_special_characters: bool,
    pub normalize_whitespace: bool,
}

impl Default for TextCleaningSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            strip_markdown: true,
            strip_html: true,
            strip_code_blocks: true,
            strip_special_characters: true,
            normalize_whitespace: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelDescriptor {
    #[serde(default)]
    pub inference_backend: Option<String>,
    #[serde(default)]
    pub weight_precision: Option<String>,
    #[serde(default)]
    pub inference_device: Option<InferenceDeviceStatus>,
    pub id: String,
    pub name: String,
    pub languages: Vec<String>,
    #[serde(default)]
    pub selected_language: Option<String>,
    pub size_bytes: u64,
    pub license: String,
    pub license_url: String,
    pub installed: bool,
    #[serde(default)]
    pub update_available: bool,
    #[serde(default)]
    pub resident: bool,
    pub selected: bool,
    #[serde(default)]
    pub requires_voice_profile: bool,
    pub capabilities: ModelCapabilities,
    pub download: Option<DownloadSnapshot>,
    pub quality_note: String,
    pub speed_note: String,
    pub benchmark: Option<ModelBenchmark>,
    pub recommended: bool,
    #[serde(default)]
    pub supports_native_speaking_pace: bool,
    #[serde(default)]
    pub preset_voices: Vec<ModelPresetVoice>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelPresetVoice {
    pub id: String,
    pub name: String,
    pub language: String,
    pub selected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<String>,
}

fn natural_speaking_pace() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelBenchmark {
    pub iterations: usize,
    pub cold_start_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub mean_rtf: f64,
    pub audio_seconds: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LocalModelImportRequest {
    pub directory: String,
    pub display_name: String,
    pub license: String,
    pub license_url: String,
    pub untested_model_and_license_review_confirmed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct HuggingFaceModelImportRequest {
    pub repository: String,
    pub revision: Option<String>,
    pub display_name: String,
    pub license: String,
    pub license_url: String,
    pub access_token: Option<String>,
    pub untested_model_and_license_review_confirmed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelCapabilities {
    #[serde(default)]
    pub random_voice_sampling: bool,
    #[serde(default)]
    pub voice_generation_tuning: bool,
    #[serde(default)]
    pub voice_discovery: bool,
    #[serde(default)]
    pub language_selection: bool,
    #[serde(default)]
    pub voice_file_import: bool,
    pub preset_voices: bool,
    pub voice_cloning: bool,
    pub voice_description: bool,
    pub streaming: bool,
    pub long_form: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLanguageRequest {
    pub language: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    Downloading,
    Verifying,
    Installing,
    Installed,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DownloadSnapshot {
    pub state: DownloadState,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceCloneRequest {
    pub name: String,
    pub reference_audio_path: String,
    #[serde(default)]
    pub reference_text: Option<String>,
    pub speaker_permission_confirmed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceProfile {
    #[serde(default)]
    pub generated: bool,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub generation_tuning: Option<VoiceGenerationTuning>,
    pub id: Uuid,
    pub name: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub reference_kind: VoiceReferenceKind,
    /// Legacy field name; for Phonon profiles this is the imported embedding.
    pub reference_audio_path: String,
    #[serde(default)]
    pub reference_text: Option<String>,
    pub reference_duration_seconds: f64,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub quality: VoiceQuality,
    #[serde(default = "default_voice_refinement_steps")]
    pub refinement_steps: u32,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceGenerationTuning {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

impl Default for VoiceGenerationTuning {
    fn default() -> Self {
        Self {
            temperature: 0.65,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.2,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceDiscoveryRequest {
    pub sample_text: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default = "default_candidate_count")]
    pub candidate_count: u8,
    #[serde(default)]
    pub seed: Option<u32>,
    #[serde(default)]
    pub randomize_tuning: bool,
    #[serde(default)]
    pub tuning: VoiceGenerationTuning,
}

fn default_candidate_count() -> u8 {
    4
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceCandidate {
    pub id: Uuid,
    pub sample_text: String,
    pub language: String,
    pub seed: u32,
    pub tuning: VoiceGenerationTuning,
    pub duration_seconds: f64,
    pub save_error: Option<String>,
    pub saved_voice_profile_id: Option<Uuid>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceDiscoveryState {
    Generating,
    Ready,
    Cancelled,
    Failed,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceDiscoverySnapshot {
    pub id: Uuid,
    pub model_id: String,
    pub state: VoiceDiscoveryState,
    pub completed: usize,
    pub total: usize,
    pub candidates: Vec<VoiceCandidate>,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum VoiceReferenceKind {
    #[default]
    Audio,
    PhononEmbedding,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceImportRequest {
    pub name: String,
    pub path: String,
    pub kind: VoiceReferenceKind,
}

fn default_voice_refinement_steps() -> u32 {
    5
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct VoiceQuality {
    pub sample_rate: u32,
    pub original_duration_seconds: f64,
    pub trimmed_duration_seconds: f64,
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub clipped_sample_percent: f64,
    pub quality_score: u8,
    pub issues: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceRenameRequest {
    pub name: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceTranscriptRequest {
    pub reference_text: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct VoiceTuningRequest {
    pub refinement_steps: u32,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct SecondsRequest {
    pub seconds: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PlaybackRateRequest {
    pub rate: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct VolumeRequest {
    pub volume: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PinRequest {
    pub pinned: bool,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct VoiceUpdateRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub refinement_steps: Option<u32>,
    #[serde(default)]
    pub generation_tuning: Option<VoiceGenerationTuning>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ClearHistoryResponse {
    pub deleted: usize,
    pub preserved_pinned: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiTokenScope {
    ReadState,
    Speak,
    PlaybackControl,
    HistoryWrite,
    VoicesWrite,
    ModelsWrite,
    SettingsWrite,
    DiagnosticsRead,
    TokensAdmin,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiTokenPreset {
    ReadOnly,
    SpeechControl,
    FullAccess,
}

impl ApiTokenPreset {
    pub fn scopes(self) -> Vec<ApiTokenScope> {
        match self {
            Self::ReadOnly => vec![ApiTokenScope::ReadState, ApiTokenScope::DiagnosticsRead],
            Self::SpeechControl => vec![
                ApiTokenScope::ReadState,
                ApiTokenScope::Speak,
                ApiTokenScope::PlaybackControl,
            ],
            Self::FullAccess => vec![
                ApiTokenScope::ReadState,
                ApiTokenScope::Speak,
                ApiTokenScope::PlaybackControl,
                ApiTokenScope::HistoryWrite,
                ApiTokenScope::VoicesWrite,
                ApiTokenScope::ModelsWrite,
                ApiTokenScope::SettingsWrite,
                ApiTokenScope::DiagnosticsRead,
                ApiTokenScope::TokensAdmin,
            ],
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ApiTokenCreateRequest {
    pub name: String,
    #[serde(default)]
    pub preset: Option<ApiTokenPreset>,
    #[serde(default)]
    pub scopes: Vec<ApiTokenScope>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ApiTokenSummary {
    pub id: Uuid,
    pub name: String,
    pub prefix: String,
    pub scopes: Vec<ApiTokenScope>,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub last_used_at: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ApiTokenCreated {
    pub token: ApiTokenSummary,
    pub secret: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticCategory {
    Service,
    Synthesis,
    Playback,
    Model,
    Api,
    Voice,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct SynthesisTimingMetrics {
    pub model_load_ms: f64,
    pub voice_preparation_ms: f64,
    #[serde(default)]
    pub first_audio_ms: Option<f64>,
    #[serde(default)]
    pub first_playback_ms: Option<f64>,
    pub rebuffering_ms: f64,
    pub rebuffering_count: u32,
    pub total_ms: f64,
    #[serde(default)]
    pub audio_duration_seconds: Option<f64>,
    #[serde(default)]
    pub realtime_factor: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DiagnosticEvent {
    pub id: u64,
    pub occurred_at: DateTime<Utc>,
    pub severity: DiagnosticSeverity,
    pub category: DiagnosticCategory,
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<SynthesisTimingMetrics>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DiagnosticsSnapshot {
    pub service_version: String,
    pub protocol_version: u32,
    pub uptime_seconds: u64,
    pub platform: String,
    pub architecture: String,
    #[serde(default)]
    pub active_model_id: Option<String>,
    #[serde(default)]
    pub inference_device: Option<InferenceDeviceStatus>,
    #[serde(default)]
    pub last_synthesis_timings: Option<SynthesisTimingMetrics>,
    pub event_count: usize,
    pub events: Vec<DiagnosticEvent>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DiagnosticSettingsSummary {
    pub compute_device: String,
    pub playback_rate: f64,
    pub speaking_pace: f64,
    pub volume: f64,
    pub model_unload_delay_seconds: u64,
    pub history_quota_bytes: u64,
    pub history_retention_days: u32,
    pub long_text_confirmation_characters: usize,
    pub rewind_interval_seconds: u32,
    pub forward_interval_seconds: u32,
    pub chunk_character_target: usize,
    pub chunk_delay_seconds: f64,
    pub paragraph_pause_seconds: f64,
    pub show_block_separators: bool,
    pub text_cleaning_enabled: bool,
    pub http_api_enabled: bool,
    pub http_api_port: u16,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DiagnosticModelSummary {
    pub id: String,
    pub installed: bool,
    pub selected: bool,
    pub resident: bool,
    #[serde(default)]
    pub inference_backend: Option<String>,
    #[serde(default)]
    pub weight_precision: Option<String>,
    #[serde(default)]
    pub benchmark: Option<ModelBenchmark>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DiagnosticExportBundle {
    pub schema_version: u32,
    pub exported_at: DateTime<Utc>,
    pub service_version: String,
    pub protocol_version: u32,
    pub uptime_seconds: u64,
    pub platform: String,
    pub architecture: String,
    #[serde(default)]
    pub active_model_id: Option<String>,
    #[serde(default)]
    pub inference_device: Option<InferenceDeviceStatus>,
    pub settings: DiagnosticSettingsSummary,
    pub models: Vec<DiagnosticModelSummary>,
    #[serde(default)]
    pub last_synthesis_timings: Option<SynthesisTimingMetrics>,
    pub events: Vec<DiagnosticEvent>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ServiceSnapshot {
    #[serde(default)]
    pub inference_device: Option<InferenceDeviceStatus>,
    pub protocol_version: u32,
    #[serde(default)]
    pub service_version: String,
    #[serde(default = "default_http_api_enabled")]
    pub http_api_enabled: bool,
    #[serde(default = "default_http_api_port")]
    pub http_api_port: u16,
    pub active_model_id: Option<String>,
    pub queue_depth: usize,
    pub playback: PlaybackSnapshot,
}

fn automatic_compute_device() -> String {
    "auto".into()
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InferenceDeviceStatus {
    pub provider: String,
    pub device: String,
    pub dtype: Option<String>,
    pub fallback_reason: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub quantization: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelBackendRequest {
    pub backend: String,
    pub precision: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_snapshots_remain_usable_by_streaming_clients() {
        let playback: PlaybackSnapshot = serde_json::from_value(serde_json::json!({
            "state": "playing", "job_id": null, "position_seconds": 1.0,
            "duration_seconds": 10.0, "rate": 1.0, "volume": 1.0
        }))
        .unwrap();
        assert!(playback.generation_complete);
        assert!(!playback.buffering);
        assert!(playback.amplitudes.is_empty());
    }
}
