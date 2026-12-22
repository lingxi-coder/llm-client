//! Account-scoped local Live call. The host owns the WebRTC peer and Opus.
//! The gateway and observer are fixed, never derived from a user-provided URL.
//! A lost answer may have allocated a call. Never replay the offer.
use crate::{
    audio::{AudioOperation, AudioRoute},
    protocol::{AuthStrategy, Secret},
    realtime::*,
    ClientSnapshot, HttpRequest, Transport,
};
use async_trait::async_trait;
use bytes::Bytes;
use futures::{stream, StreamExt};
use serde_json::{json, Value};
use std::{sync::Arc, time::Duration};

pub const MODEL: &str = "gpt-live-1.1-codex";
const GATEWAY: &str = "https://chatgpt.com/realtime/v1/voice/connections";
const OBSERVER: &str = "wss://chatgpt.com/backend-api/codex-voice/live";
const SDP_LIMIT: usize = 64 * 1024;

fn invalid() -> RealtimeError {
    RealtimeError::InvalidConfig {
        message: "invalid ChatGPT voice profile or account".into(),
    }
}
fn failed() -> RealtimeError {
    RealtimeError::Transport {
        message: "ChatGPT voice call could not be established".into(),
    }
}
fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 256
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// Not a service API key. Only the two account-bound voice endpoints can use it.
#[derive(Clone)]
pub struct VoiceLogin {
    profile: String,
    token: Secret<String>,
    account_id: String,
    fedramp: bool,
}
impl VoiceLogin {
    pub fn new(
        profile: String,
        token: Secret<String>,
        account_id: String,
        fedramp: bool,
    ) -> Result<Self, RealtimeError> {
        if profile.is_empty()
            || !identifier(&account_id)
            || token.expose_secret().is_empty()
            || token.expose_secret().len() > 32768
            || !token.expose_secret().bytes().all(|b| b.is_ascii_graphic())
        {
            return Err(invalid());
        }
        Ok(Self {
            profile,
            token,
            account_id,
            fedramp,
        })
    }
}

/// A one-shot WebRTC peer with an ordered oai-events channel. The returned
/// connection carries only binary mono PCM16LE at 24 kHz in both directions.
#[async_trait]
pub trait VoicePeer: Send {
    async fn offer(&mut self) -> Result<String, RealtimeError>;
    async fn accept(
        self: Box<Self>,
        answer: String,
        bootstrap: String,
    ) -> Result<RealtimeConnection, RealtimeError>;
}

fn parse_answer(bytes: &[u8]) -> Result<(String, String), RealtimeError> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| failed())?;
    if v["transport"]["type"] != "webrtc" {
        return Err(failed());
    }
    let id = v["call_id"]
        .as_str()
        .filter(|id| identifier(id) && id.starts_with("live_") && id.len() > 5)
        .ok_or_else(failed)?;
    let answer = v["transport"]["sdp"]
        .as_str()
        .filter(|s| !s.trim().is_empty() && s.len() <= SDP_LIMIT)
        .ok_or_else(failed)?;
    Ok((id.into(), answer.into()))
}

/// Connect an explicitly selected, standalone local call. No Agent instructions,
/// tools, existing conversation or device credentials are sent as voice history.
#[allow(clippy::too_many_arguments)]
pub async fn connect(
    snapshot: &ClientSnapshot,
    route: &AudioRoute,
    login: VoiceLogin,
    thread_id: &str,
    voice_id: &str,
    mut peer: Box<dyn VoicePeer>,
    http: &dyn Transport,
    ws: Arc<dyn RealtimeTransport>,
    limits: RealtimeLimits,
) -> Result<ConnectedAudioConversation, RealtimeError> {
    validate_limits(limits)?;
    let caps = snapshot
        .audio()
        .capabilities(route)
        .map_err(|_| invalid())?;
    if login.profile != route.profile_name
        || caps.auth != AuthStrategy::ChatGptOAuth
        || caps
            .model(AudioOperation::NativeRealtime, Some(MODEL))
            .is_err()
        || !identifier(thread_id)
        || !identifier(voice_id)
    {
        return Err(invalid());
    }
    let mut headers = vec![
        (
            "Authorization".to_string(),
            format!("Bearer {}", login.token.expose_secret()),
        ),
        ("ChatGPT-Account-ID".into(), login.account_id),
        ("thread-id".into(), thread_id.into()),
        ("session-id".into(), thread_id.into()),
        ("voice-session-id".into(), voice_id.into()),
        ("originator".into(), "lingxi".into()),
    ];
    if login.fedramp {
        headers.push(("X-OpenAI-Fedramp".into(), "true".into()));
    }
    let offer = peer.offer().await?;
    if offer.trim().is_empty() || offer.len() > SDP_LIMIT {
        return Err(invalid());
    }
    let mut http_headers = headers.clone();
    http_headers.push(("Content-Type".into(), "application/json".into()));
    http_headers.push(("x-session-id".into(), thread_id.into()));
    let body = json!({"app":{"product":"codex","execution_variant":"local","thread_id":thread_id,"model":MODEL},
        "transport":{"type":"webrtc","sdp":offer}});
    let mut response = http
        .send(HttpRequest {
            method: "POST".into(),
            url: GATEWAY.into(),
            headers: http_headers,
            body: body.to_string().into(),
            http1_header_layout: None,
            timeout: Some(Duration::from_secs(20)),
        })
        .await
        .map_err(|_| failed())?;
    if !(200..300).contains(&response.status) {
        return Err(failed());
    }
    let mut bytes = Vec::new();
    while let Some(part) = response.body.next().await {
        let part = part.map_err(|_| failed())?;
        if bytes.len().saturating_add(part.len()) > 128 * 1024 {
            return Err(failed());
        }
        bytes.extend_from_slice(&part);
    }
    let (call_id, answer) = parse_answer(&bytes)?;
    headers.push(("x-session-id".into(), call_id.clone()));
    headers.push(("openai-alpha".into(), "quicksilver=v2".into()));
    let bootstrap = json!({"type":"application.event","event":{"type":"application.call.bootstrap",
        "app":{"product":"codex","model":MODEL},"app_prewarm":{"thread_id":thread_id}}})
    .to_string();
    // The gateway waits for BOTH bootstrap and history. Do not block one on the other.
    let observer = async {
        let mut observer = ws
            .connect(RealtimeConnectRequest {
                endpoint: format!("{OBSERVER}/{call_id}"),
                headers,
                max_frame_bytes: limits.max_frame_bytes,
            })
            .await
            .map_err(|_| failed())?;
        observer
            .outbound
            .send(RealtimeFrame::text(
                json!({"type":"session.history","items":[]}).to_string(),
            ))
            .await
            .map_err(|_| failed())?;
        Ok::<_, RealtimeError>(observer)
    };
    let (media, mut observer) = futures::try_join!(peer.accept(answer, bootstrap), observer)?;
    let first = observer
        .inbound
        .next()
        .await
        .ok_or_else(failed)?
        .map_err(|_| failed())?;
    validate_frame(&first, limits.max_frame_bytes)?;
    let RealtimeFrame::Text(ref bytes) = first else {
        return Err(failed());
    };
    let started: Value = serde_json::from_slice(bytes).map_err(|_| failed())?;
    if started["type"] != "session.started"
        || started["session"]["id"] != call_id
        || started["session"]["model"]
            .as_str()
            .is_some_and(|m| m != MODEL)
    {
        return Err(failed());
    }
    // Keep both legs live. An EOF on either leg must stop the other and capture.
    let eof = || stream::once(async { Err(RealtimeError::UnexpectedRemoteClose) });
    let events = observer.inbound.map(|f| match f {
        Ok(RealtimeFrame::Text(data)) => Ok(RealtimeFrame::Text(data)),
        _ => Err(failed()),
    });
    let audio = media.inbound.map(|f| match f {
        Ok(RealtimeFrame::Binary(data)) => Ok(RealtimeFrame::Binary(data)),
        _ => Err(failed()),
    });
    let inbound = stream::iter([Ok(first)])
        .chain(stream::select(events.chain(eof()), audio.chain(eof())))
        .boxed();
    continuous::connected(
        RealtimeConnection {
            inbound,
            outbound: Box::new(Pair {
                media: media.outbound,
                observer: observer.outbound,
            }),
        },
        MODEL,
        limits,
    )
}
struct Pair {
    media: Box<dyn RealtimeSink>,
    observer: Box<dyn RealtimeSink>,
}
#[async_trait]
impl RealtimeSink for Pair {
    async fn send(&mut self, f: RealtimeFrame) -> Result<(), RealtimeError> {
        if !matches!(f, RealtimeFrame::Binary(_)) {
            return Err(invalid());
        }
        self.media.send(f).await
    }
    async fn ping(&mut self, p: Bytes) -> Result<(), RealtimeError> {
        self.observer.ping(p).await
    }
    fn abort(&mut self) {
        self.media.abort();
        self.observer.abort();
    }
    async fn close(&mut self, c: RealtimeClose) -> Result<(), RealtimeError> {
        let (a, b) = futures::join!(self.media.close(c.clone()), self.observer.close(c));
        a.and(b)
    }
}
