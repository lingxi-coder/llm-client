//! Provider-owned ephemeral conversations. No Agent tool, project or history inputs.
use super::*;
use crate::{audio::AudioRoute, protocol::Secret, ClientSnapshot};

fn invalid(message: &str) -> RealtimeError {
    RealtimeError::InvalidConfig {
        message: message.to_owned(),
    }
}

/// Start a fresh native audio session, retaining only the provider's own context.
pub async fn connect_isolated_audio(
    snapshot: &ClientSnapshot,
    route: &AudioRoute,
    config: AudioRealtimeConfig,
    credential: Secret<String>,
    transport: Arc<dyn RealtimeTransport>,
    limits: RealtimeLimits,
) -> Result<ConnectedAudioConversation, RealtimeError> {
    connect_isolated_audio_in(snapshot, route, config, credential, transport, limits, None).await
}

/// A per-connection workspace can override the Qwen profile default.
#[allow(clippy::too_many_arguments)]
pub async fn connect_isolated_audio_in(
    snapshot: &ClientSnapshot,
    route: &AudioRoute,
    config: AudioRealtimeConfig,
    credential: Secret<String>,
    transport: Arc<dyn RealtimeTransport>,
    limits: RealtimeLimits,
    workspace_id: Option<&str>,
) -> Result<ConnectedAudioConversation, RealtimeError> {
    if config.instructions.is_some() {
        return Err(invalid(
            "standalone conversations cannot import instructions",
        ));
    }
    let caps = snapshot
        .audio()
        .capabilities(route)
        .map_err(|_| invalid("unavailable audio profile"))?;
    let requested = caps
        .model(
            crate::audio::AudioOperation::NativeRealtime,
            config.model.as_deref(),
        )
        .map_err(|_| invalid("unsupported standalone model"))?;
    let model_id = requested
        .id
        .as_deref()
        .ok_or_else(|| invalid("missing model"))?;
    if config.voice.as_ref().is_some_and(|v| {
        (requires_continuous_audio(model_id) || caps.provider_id == "xai")
            && !requested.voices.iter().any(|voice| &voice.id == v)
    }) {
        return Err(invalid("unknown voice for the selected model"));
    }
    if requires_continuous_audio(model_id) {
        return continuous::connect(
            &caps.provider_id,
            model_id,
            config.voice,
            credential,
            transport,
            limits,
        )
        .await;
    }
    if caps.provider_id == "xai" {
        return connect_grok_audio(
            snapshot, route, config, credential, transport, limits, false,
        )
        .await;
    }
    if caps.agent_conversation {
        return connect_audio_conversation(
            snapshot,
            route,
            config,
            vec![],
            vec![],
            credential,
            transport,
            limits,
        )
        .await;
    }
    let model = model_id.to_owned();
    let capabilities = caps
        .native_realtime_contract
        .ok_or_else(|| invalid("unsupported voice service"))?;
    let profile = snapshot
        .native_profile(&route.profile_name)
        .ok_or_else(|| invalid("invalid profile"))?;
    let (control, events, driver) = match caps.provider_id.as_str() {
        "qwen" => {
            use crate::providers::qwen::realtime::*;
            let region = if caps.service_region == "beijing" {
                QwenRealtimeRegion::Beijing
            } else {
                QwenRealtimeRegion::Singapore
            };
            let workspace = workspace_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| profile.extra.get("workspace_id").and_then(Value::as_str))
                .ok_or_else(|| invalid("Qwen requires a workspace ID"))?;
            let endpoint = QwenRealtimeRoute::new(region, workspace)?;
            let scope =
                QwenRealtimeScope::new(&route.profile_name, &route.account_scope, &endpoint)?;
            let mut options = QwenRealtimeConfig::new(
                serde_json::from_value(Value::String(model.clone()))
                    .map_err(|_| invalid("invalid Qwen model"))?,
            );
            options.turn_detection = QwenRealtimeTurnDetection::Manual;
            options.voice = config.voice;
            let client = snapshot
                .provider::<crate::providers::QwenClient>(&route.profile_name)
                .map_err(|_| invalid("invalid Qwen binding"))?;
            let (session, driver) = client
                .connect_realtime(transport, endpoint, scope, credential, options, limits)
                .await?;
            let (control, events) = session.audio_parts();
            (control, events, driver)
        }
        "zhipu" if config.voice.is_none() && model == "glm-realtime" => {
            use crate::providers::zhipu::realtime::*;
            let endpoint = GlmRealtimeRoute::mainland_china();
            let scope =
                GlmRealtimeScope::new(&route.profile_name, &route.account_scope, &endpoint)?;
            let options = GlmRealtimeConfig {
                turn_detection: GlmRealtimeTurnDetection::ClientVad,
                ..Default::default()
            };
            let client = snapshot
                .provider::<crate::providers::ZhipuClient>(&route.profile_name)
                .map_err(|_| invalid("invalid GLM binding"))?;
            let (session, driver) = client
                .connect_realtime(transport, endpoint, scope, credential, options, limits)
                .await?;
            let (control, events) = session.audio_parts();
            (control, events, driver)
        }
        _ => return Err(invalid("unsupported standalone audio provider or voice")),
    };
    Ok(ConnectedAudioConversation {
        control,
        events,
        driver,
        model,
        capabilities,
        input_format: RealtimeAudioFormat::Pcm16 {
            sample_rate_hz: 16000,
        },
        output_format: RealtimeAudioFormat::Pcm16 {
            sample_rate_hz: 24000,
        },
    })
}

/// Validate the restricted set of user actions and wrap each GLM append as WAV.
pub fn isolated_input(model: &str, input: RealtimeInput) -> Result<RealtimeInput, RealtimeError> {
    match input {
        RealtimeInput::Audio { data, format } if model == "glm-realtime" => {
            if format
                != (RealtimeAudioFormat::Pcm16 {
                    sample_rate_hz: 16000,
                })
                || data.is_empty()
                || !data.len().is_multiple_of(2)
                || data.len() > 262144
            {
                return Err(invalid("invalid GLM audio frame"));
            }
            let len = data.len() as u32;
            let mut wav = Vec::with_capacity(data.len() + 44);
            wav.extend(b"RIFF");
            wav.extend((len + 36).to_le_bytes());
            wav.extend(b"WAVEfmt ");
            for n in [16_u32, 65537, 16000, 32000, 1048578] {
                wav.extend(n.to_le_bytes());
            }
            wav.extend(b"data");
            wav.extend(len.to_le_bytes());
            wav.extend(data);
            Ok(RealtimeInput::Audio {
                data: wav.into(),
                format: RealtimeAudioFormat::Encoded {
                    mime_type: "audio/wav".into(),
                },
            })
        }
        RealtimeInput::Audio { .. }
        | RealtimeInput::CommitAudio
        | RealtimeInput::ContinueResponse
        | RealtimeInput::Interrupt => Ok(input),
        _ => Err(invalid("only microphone and turn controls are permitted")),
    }
}

/// Convert typed provider frames to the standard playback and transcript events.
pub fn isolated_events(
    model: &str,
    event: RealtimeEvent,
) -> Result<Vec<RealtimeEvent>, RealtimeError> {
    let pcm = RealtimeAudioFormat::Pcm16 {
        sample_rate_hz: 24000,
    };
    let events = match event {
        RealtimeEvent::ProviderEvent { native, .. } if model.starts_with("qwen") => {
            normalize_json_events(native, pcm, false)?
        }
        RealtimeEvent::AudioDelta {
            data,
            format: RealtimeAudioFormat::Encoded { mime_type },
            item_id,
        } if model == "glm-realtime" && mime_type == "audio/pcm" => {
            vec![RealtimeEvent::AudioDelta {
                data,
                format: pcm,
                item_id,
            }]
        }
        other => vec![other],
    };
    if events
        .iter()
        .any(|e| matches!(e, RealtimeEvent::ToolCall { .. }))
    {
        return Err(invalid("unexpected tool request in standalone audio"));
    }
    Ok(events
        .into_iter()
        .filter(|e| {
            !matches!(
                e,
                RealtimeEvent::ProviderEvent { .. } | RealtimeEvent::ToolCancelled { .. }
            )
        })
        .collect())
}

/// Grok's server VAD owns interruptions in duplex mode. Push-to-talk uses manual turns.
pub async fn connect_grok_audio(
    snapshot: &ClientSnapshot,
    route: &AudioRoute,
    config: AudioRealtimeConfig,
    credential: Secret<String>,
    transport: Arc<dyn RealtimeTransport>,
    limits: RealtimeLimits,
    duplex: bool,
) -> Result<ConnectedAudioConversation, RealtimeError> {
    use crate::providers::xai::realtime::{XaiRealtimeConfig, XaiTurnDetection};
    let caps = snapshot
        .audio()
        .capabilities(route)
        .map_err(|_| invalid("unavailable Grok profile"))?;
    if caps.provider_id != "xai" || config.instructions.is_some() {
        return Err(invalid("invalid standalone Grok scope"));
    }
    let descriptor = caps
        .model(
            crate::audio::AudioOperation::NativeRealtime,
            config.model.as_deref(),
        )
        .map_err(|_| invalid("unsupported Grok model"))?;
    let model = descriptor
        .id
        .clone()
        .ok_or_else(|| invalid("missing Grok model"))?;
    if config
        .voice
        .as_ref()
        .is_some_and(|v| !descriptor.voices.iter().any(|known| &known.id == v))
    {
        return Err(invalid("unknown Grok voice"));
    }
    let client = snapshot
        .provider::<crate::providers::XaiClient>(&route.profile_name)
        .map_err(|_| invalid("invalid Grok profile"))?;
    let request = authenticated_request(
        "https://api.grok.com/v1",
        "realtime",
        &model,
        "Authorization",
        credential,
        limits,
    )?;
    let options = XaiRealtimeConfig {
        model: model.clone(),
        credential_scope: route.account_scope.clone(),
        voice: config.voice.or_else(|| descriptor.default_voice.clone()),
        turn_detection: if duplex {
            XaiTurnDetection::ServerVad
        } else {
            XaiTurnDetection::Manual
        },
        input_transcription: true,
        ..Default::default()
    };
    let (session, driver) = client
        .connect_realtime(transport, request, options, limits)
        .await?;
    let (control, events) = session.into_realtime_parts();
    Ok(ConnectedAudioConversation {
        control,
        events,
        driver,
        model,
        capabilities: caps
            .native_realtime_contract
            .ok_or_else(|| invalid("missing Grok voice capabilities"))?,
        input_format: RealtimeAudioFormat::Pcm16 {
            sample_rate_hz: 24000,
        },
        output_format: RealtimeAudioFormat::Pcm16 {
            sample_rate_hz: 24000,
        },
    })
}
