mod benchmark;
mod config;
pub mod cpu_topology;
mod device;
mod engine;
mod inference;
pub mod language;
pub mod onnx_runtime;
pub mod pcm_codec;
pub mod phonon;
pub mod pocket;
mod qwen;
mod qwen_code_predictor;
pub mod qwen_onnx;
pub mod qwen_runtime;
mod resident;
mod text;
mod wav;

pub use benchmark::{BenchmarkReport, BenchmarkRunner};
pub use config::{
    EngineConfig, KittenConfig, KokoroConfig, PhononConfig, PocketConfig, Qwen3TtsConfig,
    Qwen3TtsMode, QwenOnnxConfig, VitsConfig, native_worker_path,
};
pub use device::{CudaDevice, TorchFlavor};
pub use engine::{
    AudioSink, QwenGenerationOptions, QwenSamplingOptions, SherpaOnnxEngine, SynthesisRequest,
    TtsEngine,
};
pub use inference::{InferenceDevice, InferenceRuntime, ManagedEngine};
pub use qwen::{
    ResidentQwenEngine, ResidentSpeechWorker, WorkerErrorKind, WorkerSynthesisError,
};
pub use resident::ResidentSherpaEngine;
pub use text::{CleanedText, TextCleaningOptions, clean_text};
pub use wav::wav_duration_seconds;
