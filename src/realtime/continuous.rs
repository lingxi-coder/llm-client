//! Continuous PCM sessions. These models own speech timing. No manual commits,
//! prompt imports or implicit tool execution are permitted.
use super::*;
use crate::protocol::Secret;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::json;
use std::collections::HashMap;

/// Models that cannot accept a push-to-talk commit or a posted audio clip.
pub fn requires_continuous_audio(model: &str) -> bool {
    matches!(
        model,
        "gemini-live-duplex-1"
            | "gpt-live-1"
            | "gpt-live-1.2"
            | crate::providers::openai::codex_voice::MODEL
    )
}
/// A provider can expose both tool-aware Agent models and standalone models.
pub fn supports_agent_audio(model: &str) -> bool {
    matches!(model, "gpt-realtime-2.1" | "gemini-3.8-live")
}
/// Check the requested mode after resolving an exact NativeRealtime model.
pub fn supports_voice_interaction(model: &str, interruptible: bool) -> bool {
    if requires_continuous_audio(model) {
        interruptible
    } else {
        !interruptible || model != "gemini-3.8-live"
    }
}
fn invalid(reason: &str) -> RealtimeError {
    RealtimeError::Codec {
        message: reason.into(),
    }
}
fn frame(value: Value) -> RealtimeFrame {
    RealtimeFrame::text(value.to_string())
}
fn pcm(rate: u32) -> RealtimeAudioFormat {
    RealtimeAudioFormat::Pcm16 {
        sample_rate_hz: rate,
    }
}

pub(super) async fn connect(
    provider: &str,
    model: &str,
    voice: Option<String>,
    key: Secret<String>,
    transport: Arc<dyn RealtimeTransport>,
    limits: RealtimeLimits,
) -> Result<ConnectedAudioConversation, RealtimeError> {
    validate_limits(limits)?;
    let connection = match (provider, model) {
        ("openai", "gpt-live-1" | "gpt-live-1.2") => {
            crate::providers::openai::live::connect_pcm(transport, key, model, voice, limits)
                .await?
        }
        ("google", "gemini-live-duplex-1") => {
            let request = authenticated_request(
                "https://generativelanguage.googleapis.com/v1beta",
                "interactions/live",
                model,
                "x-goog-api-key",
                key,
                limits,
            )?;
            let mut start = json!({"event_type":"interaction.create","model":model,"store":false,
                "generation_config":{"thinking_level":"medium","audio_config":{"input_stream":"audio/pcm;rate=16000"}}});
            if let Some(voice) = voice {
                start["generation_config"]["speech_config"] = json!([{"voice":voice}]);
            }
            let setup = frame(start);
            validate_frame(&setup, limits.max_frame_bytes)?;
            let mut connection = transport.connect(request).await?;
            connection.outbound.send(setup).await?;
            // Only open the microphone after acceptance, never on a bare socket.
            let first = connection
                .inbound
                .next()
                .await
                .ok_or(RealtimeError::UnexpectedRemoteClose)??;
            validate_frame(&first, limits.max_frame_bytes)?;
            let RealtimeFrame::Text(bytes) = &first else {
                return Err(invalid("invalid Gemini handshake"));
            };
            let event: Value =
                serde_json::from_slice(bytes).map_err(|_| invalid("invalid Gemini handshake"))?;
            if event["event_type"] != "interaction.created"
                || event.get("model").is_some_and(|m| m != model)
                || event["interaction"]
                    .get("model")
                    .is_some_and(|m| m != model)
            {
                return Err(invalid(
                    "Gemini did not accept the selected Live interaction",
                ));
            }
            connection.inbound = futures::stream::iter([Ok(first)])
                .chain(connection.inbound)
                .boxed();
            connection
        }
        _ => {
            return Err(invalid(
                "this voice model requires its own account-bound transport",
            ))
        }
    };
    connected(connection, model, limits)
}

pub(crate) fn connected(
    connection: RealtimeConnection,
    model: &str,
    limits: RealtimeLimits,
) -> Result<ConnectedAudioConversation, RealtimeError> {
    let codec = Arc::new(Continuous {
        google: model == "gemini-live-duplex-1",
        rtc: model == crate::providers::openai::codex_voice::MODEL,
        transcripts: Mutex::new(HashMap::new()),
    });
    let input_format = pcm(if codec.google { 16000 } else { 24000 });
    let capabilities = codec.capabilities();
    let (session, driver) = RealtimeSession::from_connection(connection, codec, limits)?;
    let (control, events) = session.into_parts();
    Ok(ConnectedAudioConversation {
        control,
        events,
        driver,
        model: model.into(),
        input_format,
        output_format: pcm(24000),
        capabilities,
    })
}

struct Continuous {
    google: bool,
    rtc: bool,
    transcripts: Mutex<HashMap<String, RealtimeTranscriptDirection>>,
}
impl RealtimeCodec for Continuous {
    fn capabilities(&self) -> RealtimeCapabilities {
        RealtimeCapabilities {
            interruption: true,
            input_transcription: true,
            output_transcription: true,
            usage: true,
            ..Default::default()
        }
    }
    fn encode(&self, input: &RealtimeInput) -> Result<Vec<RealtimeFrame>, RealtimeError> {
        if matches!(input, RealtimeInput::FinishSession) && !self.rtc {
            return Ok(vec![frame(if self.google {
                json!({"event_type":"interaction.complete"})
            } else {
                json!({"type":"session.close"})
            })]);
        }
        let RealtimeInput::Audio { data, format } = input else {
            return Err(invalid("continuous voice accepts microphone audio only"));
        };
        if data.is_empty()
            || !data.len().is_multiple_of(2)
            || format != &pcm(if self.google { 16000 } else { 24000 })
        {
            return Err(invalid("unexpected PCM geometry"));
        }
        Ok(vec![if self.rtc {
            RealtimeFrame::Binary(data.clone())
        } else if self.google {
            frame(json!({"event_type":"input.audio.append","data":STANDARD.encode(data)}))
        } else {
            frame(json!({"type":"session.input_audio.append","audio":STANDARD.encode(data)}))
        }])
    }
    fn decode(&self, frame: RealtimeFrame) -> Result<Vec<RealtimeEvent>, RealtimeError> {
        let audio = |data: Bytes| {
            if data.is_empty() || !data.len().is_multiple_of(2) {
                return Err(invalid("incomplete PCM audio"));
            }
            Ok(vec![RealtimeEvent::AudioDelta {
                data,
                format: pcm(24000),
                item_id: None,
            }])
        };
        let bytes = match frame {
            RealtimeFrame::Text(data) => data,
            RealtimeFrame::Binary(data) if self.rtc => return audio(data),
            _ => return Err(invalid("unexpected binary voice event")),
        };
        let v: Value =
            serde_json::from_slice(&bytes).map_err(|_| invalid("malformed live event"))?;
        let name = v[if self.google { "event_type" } else { "type" }]
            .as_str()
            .ok_or_else(|| invalid("missing voice event type"))?;
        let mut events = Vec::new();
        let text = |k: &str| v[k].as_str().unwrap_or_default().to_owned();
        let direction = || {
            if v["source"] == "user" || name == "session.input_transcript.delta" {
                RealtimeTranscriptDirection::Input
            } else {
                RealtimeTranscriptDirection::Output
            }
        };
        match name {
            "session.started" if !self.google => events.push(RealtimeEvent::SessionReady),
            "interaction.created" if self.google => events.push(RealtimeEvent::SessionReady),
            "session.output_audio.delta" | "output_audio.delta" if self.rtc => {} // Opus already carries the audio.
            "input_transcript.added" | "output_transcript.added" if self.rtc => {
                if let Some(delta) = v["item"]["text"].as_str() {
                    events.push(RealtimeEvent::Transcript {
                        direction: if name == "input_transcript.added" {
                            RealtimeTranscriptDirection::Input
                        } else {
                            RealtimeTranscriptDirection::Output
                        },
                        update: RealtimeTranscriptUpdate::Delta,
                        text: delta.into(),
                        item_id: v["item"]["id"].as_str().map(str::to_owned),
                        turn_id: None,
                        final_chunk: false,
                    });
                }
            }
            "turn.done" if self.rtc => {
                let turn = &v["turn"];
                let direction = match turn["role"].as_str() {
                    Some("user") => RealtimeTranscriptDirection::Input,
                    Some("assistant") => RealtimeTranscriptDirection::Output,
                    _ => return Ok(events),
                };
                if let Some(transcript) = turn["transcript"].as_str() {
                    events.push(RealtimeEvent::Transcript {
                        direction,
                        update: RealtimeTranscriptUpdate::Replace,
                        text: transcript.into(),
                        item_id: None,
                        turn_id: turn["id"].as_str().map(str::to_owned),
                        final_chunk: true,
                    });
                }
            }
            "session.output_audio.delta" | "output.audio.append" => {
                if let Some(mime) = v["mime_type"].as_str() {
                    if !matches!(mime, "audio/pcm;rate=24000" | "audio/pcm") {
                        return Err(invalid("unexpected output mime type"));
                    }
                }
                let data = v[if self.google { "data" } else { "delta" }]
                    .as_str()
                    .ok_or_else(|| invalid("missing PCM"))?;
                return audio(
                    STANDARD
                        .decode(data)
                        .map_err(|_| invalid("invalid PCM encoding"))?
                        .into(),
                );
            }
            "output.transcript.start" => {
                let mut map = self
                    .transcripts
                    .lock()
                    .map_err(|_| invalid("transcript state unavailable"))?;
                let id = text("transcript_id");
                if id.is_empty() || id.len() > 512 || map.len() >= 64 {
                    return Err(invalid("invalid transcript identity"));
                }
                map.insert(id, direction());
            }
            "output.transcript.stop" => {
                self.transcripts
                    .lock()
                    .map_err(|_| invalid("transcript state unavailable"))?
                    .remove(&text("transcript_id"));
            }
            "output.transcript.delta"
            | "session.input_transcript.delta"
            | "session.output_transcript.delta" => {
                if v["transcription_type"] != "interim" {
                    let id = v["transcript_id"].as_str().map(str::to_string);
                    let direction = self
                        .transcripts
                        .lock()
                        .map_err(|_| invalid("transcript state unavailable"))?
                        .get(id.as_deref().unwrap_or(""))
                        .copied()
                        .unwrap_or_else(direction);
                    events.push(RealtimeEvent::Transcript {
                        direction,
                        update: RealtimeTranscriptUpdate::Delta,
                        text: text(if self.google { "text" } else { "delta" }),
                        item_id: id,
                        turn_id: None,
                        final_chunk: false,
                    });
                }
            }
            "interaction.status_update"
            | "session.usage.updated"
            | "interaction.completed"
            | "session.closed" => {
                if matches!(v["status"].as_str(), Some("failed" | "cancelled")) {
                    return Err(invalid("voice interaction failed"));
                }
                if v["status"] == "idle" {
                    events.push(RealtimeEvent::TurnCompleted {
                        turn_id: None,
                        status: None,
                    })
                }
                if let Some(usage) = v.get("usage").filter(|u| u.is_object()) {
                    events.push(RealtimeEvent::Usage {
                        turn_id: None,
                        input_tokens: usage["input_tokens"].as_u64(),
                        output_tokens: usage["output_tokens"].as_u64(),
                        total_tokens: usage["total_tokens"].as_u64(),
                        native: usage.clone(),
                    })
                }
                // Consumers stop polling at Closed. A terminal frame may also
                // contain the final usage for this voice session.
                if matches!(name, "session.closed" | "interaction.completed")
                    || v["status"] == "completed"
                {
                    events.push(RealtimeEvent::Closed {
                        code: 1000,
                        reason: String::new(),
                    });
                }
            }
            "output.interrupted" | "session.output_audio.interrupted" => {
                events.push(RealtimeEvent::Interrupted)
            }
            "error"
            | "session.error"
            | "interaction.error"
            | "interaction.requires_reconnection" => {
                return Err(invalid("live session requires a new connection"))
            }
            _ => {}
        }
        Ok(events)
    }
}
