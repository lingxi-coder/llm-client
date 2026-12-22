//! Account-scoped local Live call. The host owns the WebRTC peer and Opus.
//! Signaling is pinned to ChatGPT and never derived from a user-provided URL.
//! A lost answer may have allocated a call. Never replay the offer.
use crate::{
    audio::{AudioOperation, AudioRoute},
    protocol::{AuthStrategy, Secret},
    realtime::*,
    ClientSnapshot, HttpRequest, Transport,
};
use async_trait::async_trait;
use futures::{stream, StreamExt};
use serde_json::{json, Value};
use std::time::Duration;

pub const MODEL: &str = "gpt-live-1.1-codex";
const GATEWAY: &str =
    "https://chatgpt.com/backend-api/codex/realtime/calls?intent=quicksilver&architecture=avas";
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

/// Account-bound access grant for the ChatGPT signaling endpoint.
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

/// A single-use peer with an ordered oai-events data channel. Send and receive
/// mono PCM16LE (24 kHz) as binary frames, and receive channel events as text.
#[async_trait]
pub trait VoicePeer: Send {
    async fn offer(&mut self) -> Result<String, RealtimeError>;
    async fn accept(self: Box<Self>, answer: String) -> Result<RealtimeConnection, RealtimeError>;
}

// The Location is metadata, never a redirect or an authority for credentials.
fn call_id(headers: &[(String, String)]) -> Result<String, RealtimeError> {
    let mut locations = headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("location"));
    let (_, location) = locations.next().ok_or_else(failed)?;
    if locations.next().is_some() || location.len() > 4096 {
        return Err(failed());
    }
    let path = location
        .split(['?', '#'])
        .next()
        .unwrap_or_default()
        .trim_end_matches('/');
    let id = path.rsplit('/').next().unwrap_or_default();
    let uuid = id.len() == 36
        && id.bytes().enumerate().all(|(i, c)| match i {
            8 | 13 | 18 | 23 => c == b'-',
            _ => c.is_ascii_hexdigit(),
        });
    if !identifier(id) || !(uuid || (id.starts_with("rtc_") && id.len() > 4)) {
        return Err(failed());
    }
    Ok(id.to_owned())
}

async fn await_session(
    media: &mut RealtimeConnection,
    call_id: &str,
    max_frame_bytes: usize,
) -> Result<RealtimeFrame, RealtimeError> {
    // RTP and SCTP arrive independently. Silence can precede session.started.
    // Never admit the microphone on an SDP answer or media packet alone.
    // Bound even a synchronous injected stream that never yields to the timer.
    // At 20 ms per packet this also covers the full 10 s handshake deadline.
    for _ in 0..=500 {
        let frame = media.inbound.next().await.ok_or_else(failed)??;
        validate_frame(&frame, max_frame_bytes)?;
        let RealtimeFrame::Text(data) = &frame else {
            continue;
        };
        let event: Value = serde_json::from_slice(data).map_err(|_| failed())?;
        if event["type"] != "session.started"
            || event["session"]["id"] != call_id
            || event["session"].get("model").is_some_and(|m| m != MODEL)
        {
            return Err(failed());
        }
        return Ok(frame);
    }
    Err(failed())
}

/// Start the Codex V3 WebRTC call on the selected ChatGPT account. The SDP
/// request configures a standalone session with no Agent history or tools.
/// Both the media and the session events arrive on this one peer.
#[allow(clippy::too_many_arguments)]
pub async fn connect(
    snapshot: &ClientSnapshot,
    route: &AudioRoute,
    login: VoiceLogin,
    thread_id: &str,
    voice_id: &str,
    realtime_id: &str,
    mut peer: Box<dyn VoicePeer>,
    http: &dyn Transport,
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
        || !identifier(realtime_id)
    {
        return Err(invalid());
    }
    let mut headers = vec![
        (
            "Authorization".into(),
            format!("Bearer {}", login.token.expose_secret()),
        ),
        ("ChatGPT-Account-ID".into(), login.account_id),
        ("thread-id".into(), thread_id.into()),
        ("session-id".into(), thread_id.into()),
        ("voice-session-id".into(), voice_id.into()),
        ("x-session-id".into(), realtime_id.into()),
        ("openai-alpha".into(), "quicksilver=v2".into()),
        ("originator".into(), "lingxi".into()),
        ("version".into(), env!("CARGO_PKG_VERSION").into()),
        ("Content-Type".into(), "application/json".into()),
    ];
    if login.fedramp {
        headers.push(("X-OpenAI-Fedramp".into(), "true".into()));
    }
    let offer = peer.offer().await?;
    if offer.trim().is_empty() || offer.len() > SDP_LIMIT {
        return Err(invalid());
    }
    let body = json!({"sdp":offer, "session":{"model":MODEL,"instructions":"","delegation":{"type":"client"}}});
    let mut response = http
        .send(HttpRequest {
            method: "POST".into(),
            url: GATEWAY.into(),
            headers,
            body: body.to_string().into(),
            http1_header_layout: None,
            timeout: Some(Duration::from_secs(20)),
        })
        .await
        .map_err(|_| failed())?;
    if !(200..300).contains(&response.status) {
        return Err(failed());
    }
    let id = call_id(&response.headers)?;
    let mut bytes = Vec::new();
    while let Some(part) = response.body.next().await {
        let part = part.map_err(|_| failed())?;
        if bytes.len().saturating_add(part.len()) > SDP_LIMIT {
            return Err(failed());
        }
        bytes.extend_from_slice(&part);
    }
    let answer = String::from_utf8(bytes).map_err(|_| failed())?;
    if answer.lines().next() != Some("v=0") {
        return Err(failed());
    }
    let mut media = peer.accept(answer).await?;
    let first = crate::runtime::Deadline::after(Some(Duration::from_secs(10)))
        .run(await_session(&mut media, &id, limits.max_frame_bytes))
        .await
        .map_err(|_| failed())??;
    media.inbound = stream::iter([Ok(first)]).chain(media.inbound).boxed();
    continuous::connected(media, MODEL, limits)
}
