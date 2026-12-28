use anyhow::{Context, Result};
use axum::http::{Method, StatusCode};
use chrono::{DateTime, Utc};
use rand::RngCore;
use sayit_protocol::{ApiTokenCreateRequest, ApiTokenCreated, ApiTokenScope, ApiTokenSummary};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use uuid::Uuid;

const TOKEN_PREFIX_LABEL: &str = "sayit_tok_";
const MAX_TOKENS: usize = 64;
const LAST_USED_PERSIST_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Clone, Debug, Deserialize, Serialize)]
struct StoredApiToken {
    id: Uuid,
    name: String,
    prefix: String,
    secret_sha256: String,
    scopes: Vec<ApiTokenScope>,
    created_at: DateTime<Utc>,
    #[serde(default)]
    last_used_at: Option<DateTime<Utc>>,
}

impl StoredApiToken {
    fn summary(&self) -> ApiTokenSummary {
        ApiTokenSummary {
            id: self.id,
            name: self.name.clone(),
            prefix: self.prefix.clone(),
            scopes: self.scopes.clone(),
            created_at: self.created_at,
            last_used_at: self.last_used_at,
        }
    }
}

struct TokenStoreInner {
    tokens: Vec<StoredApiToken>,
    last_persisted_usage: Option<Instant>,
}

#[derive(Clone)]
pub struct TokenStore {
    path: PathBuf,
    inner: Arc<Mutex<TokenStoreInner>>,
}

impl TokenStore {
    pub fn open(path: PathBuf) -> Result<Self> {
        let tokens = if path.is_file() {
            let bytes = fs::read(&path)
                .with_context(|| format!("failed reading token store at {}", path.display()))?;
            serde_json::from_slice::<Vec<StoredApiToken>>(&bytes)
                .with_context(|| format!("invalid token store JSON at {}", path.display()))?
        } else {
            Vec::new()
        };
        Ok(Self {
            path,
            inner: Arc::new(Mutex::new(TokenStoreInner {
                tokens,
                last_persisted_usage: None,
            })),
        })
    }

    pub fn list(&self) -> Vec<ApiTokenSummary> {
        let inner = self.inner.lock().unwrap();
        inner.tokens.iter().map(StoredApiToken::summary).collect()
    }

    pub fn create(
        &self,
        request: ApiTokenCreateRequest,
    ) -> Result<ApiTokenCreated, (StatusCode, String)> {
        let name = request.name.trim();
        if name.is_empty() || name.chars().count() > 80 {
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                "token name must contain 1 to 80 characters".into(),
            ));
        }
        let mut scopes = if !request.scopes.is_empty() {
            request.scopes
        } else if let Some(preset) = request.preset {
            preset.scopes()
        } else {
            Vec::new()
        };
        let mut deduped = Vec::with_capacity(scopes.len());
        for scope in scopes.drain(..) {
            if !deduped.contains(&scope) {
                deduped.push(scope);
            }
        }
        if deduped.is_empty() {
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                "select a scope preset or at least one token scope".into(),
            ));
        }

        let mut random_bytes = [0u8; 24];
        rand::rng().fill_bytes(&mut random_bytes);
        let hex_secret = encode_hex(&random_bytes);
        let secret = format!("{TOKEN_PREFIX_LABEL}{hex_secret}");
        let prefix = format!("{TOKEN_PREFIX_LABEL}{}", &hex_secret[..8]);
        let secret_sha256 = sha256_hex(secret.as_bytes());
        let stored = StoredApiToken {
            id: Uuid::new_v4(),
            name: name.to_owned(),
            prefix,
            secret_sha256,
            scopes: deduped,
            created_at: Utc::now(),
            last_used_at: None,
        };
        let summary = stored.summary();

        let mut inner = self.inner.lock().unwrap();
        if inner.tokens.len() >= MAX_TOKENS {
            return Err((
                StatusCode::CONFLICT,
                format!("maximum of {MAX_TOKENS} active API tokens reached; revoke an unused token first"),
            ));
        }
        inner.tokens.push(stored);
        if let Err(error) = write_token_store(&self.path, &inner.tokens) {
            inner.tokens.pop();
            return Err((StatusCode::INTERNAL_SERVER_ERROR, error.to_string()));
        }
        Ok(ApiTokenCreated {
            token: summary,
            secret,
        })
    }

    pub fn revoke(&self, id: Uuid) -> Result<bool, (StatusCode, String)> {
        let mut inner = self.inner.lock().unwrap();
        let Some(index) = inner.tokens.iter().position(|t| t.id == id) else {
            return Ok(false);
        };
        let removed = inner.tokens.remove(index);
        if let Err(error) = write_token_store(&self.path, &inner.tokens) {
            inner.tokens.insert(index, removed);
            return Err((StatusCode::INTERNAL_SERVER_ERROR, error.to_string()));
        }
        Ok(true)
    }

    pub fn authenticate(&self, supplied_secret: &str) -> Option<(Uuid, Vec<ApiTokenScope>)> {
        if !supplied_secret.starts_with(TOKEN_PREFIX_LABEL) {
            return None;
        }
        let supplied_hash = sha256_hex(supplied_secret.as_bytes());
        let mut inner = self.inner.lock().unwrap();
        let mut matched_index = None;
        for (index, token) in inner.tokens.iter().enumerate() {
            if constant_time_eq(token.secret_sha256.as_bytes(), supplied_hash.as_bytes()) {
                matched_index = Some(index);
            }
        }
        let index = matched_index?;
        let now = Utc::now();
        inner.tokens[index].last_used_at = Some(now);
        let result = (inner.tokens[index].id, inner.tokens[index].scopes.clone());
        let should_persist = inner
            .last_persisted_usage
            .is_none_or(|last| last.elapsed() >= LAST_USED_PERSIST_INTERVAL);
        if should_persist {
            if write_token_store(&self.path, &inner.tokens).is_ok() {
                inner.last_persisted_usage = Some(Instant::now());
            }
        }
        Some(result)
    }
}

pub fn required_scope(method: &Method, path: &str) -> ApiTokenScope {
    if path == "/v1/tokens" || path.starts_with("/v1/tokens/") {
        return ApiTokenScope::TokensAdmin;
    }
    if path == "/v1/diagnostics" || path.starts_with("/v1/diagnostics/") {
        return ApiTokenScope::DiagnosticsRead;
    }
    if method == Method::GET {
        return ApiTokenScope::ReadState;
    }
    if path == "/v1/jobs" || path.starts_with("/v1/jobs/") {
        return ApiTokenScope::Speak;
    }
    if path.starts_with("/v1/playback/")
        || (path.starts_with("/v1/history/") && path.ends_with("/replay"))
    {
        return ApiTokenScope::PlaybackControl;
    }
    if path == "/v1/history" || path.starts_with("/v1/history/") {
        return ApiTokenScope::HistoryWrite;
    }
    if path == "/v1/voices" || path.starts_with("/v1/voices/") {
        return ApiTokenScope::VoicesWrite;
    }
    if path == "/v1/models" || path.starts_with("/v1/models/") {
        return ApiTokenScope::ModelsWrite;
    }
    if path == "/v1/settings" {
        return ApiTokenScope::SettingsWrite;
    }
    ApiTokenScope::TokensAdmin
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    encode_hex(&digest)
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&a, &b) in left.iter().zip(right.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

fn write_token_store(path: &Path, tokens: &[StoredApiToken]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(tokens)?;
    let temp = path.with_extension("json.tmp");
    let mut file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&temp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&temp, fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(windows)]
    {
        if path.is_file() {
            let _ = fs::remove_file(path);
        }
    }
    fs::rename(&temp, path)?;
    Ok(())
}
