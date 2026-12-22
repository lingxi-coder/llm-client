use async_trait::async_trait;
use futures::{stream, StreamExt};
use lingxi_llm_client::{
    audio::AudioRoute,
    protocol::{ProviderProfile, Region, Secret, ToolSpec},
    realtime::*,
    LlmClientBuilder,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Transport {
    requests: Mutex<Vec<RealtimeConnectRequest>>,
    frames: Arc<Mutex<Vec<RealtimeFrame>>>,
    google: bool,
}
struct Sink(Arc<Mutex<Vec<RealtimeFrame>>>);
#[async_trait]
impl RealtimeSink for Sink {
    async fn ping(&mut self, _payload: bytes::Bytes) -> Result<(), RealtimeError> {
        Err(RealtimeError::InvalidInput {
            message: "test transport does not support explicit WebSocket Ping frames".into(),
        })
    }

    fn abort(&mut self) {
        // The test transport releases its local state when dropped.
    }

    async fn send(&mut self, frame: RealtimeFrame) -> Result<(), RealtimeError> {
        self.0.lock().unwrap().push(frame);
        Ok(())
    }
    async fn close(&mut self, _: RealtimeClose) -> Result<(), RealtimeError> {
        Ok(())
    }
}
#[async_trait]
impl RealtimeTransport for Transport {
    async fn connect(
        &self,
        request: RealtimeConnectRequest,
    ) -> Result<RealtimeConnection, RealtimeError> {
        let standalone = request.endpoint.contains("bigmodel.cn")
            || request.endpoint.contains("maas.aliyuncs.com");
        self.requests.lock().unwrap().push(request);
        let inbound = if standalone {
            stream::iter(["session.created", "session.updated"].map(|kind| {
                Ok(RealtimeFrame::text(
                    json!({"type":kind,"session":{}}).to_string(),
                ))
            }))
            .chain(stream::pending())
            .boxed()
        } else if self.google {
            stream::once(async { Ok(RealtimeFrame::text(r#"{"setupComplete":{}}"#)) })
                .chain(stream::pending())
                .boxed()
        } else {
            stream::pending().boxed()
        };
        Ok(RealtimeConnection {
            outbound: Box::new(Sink(self.frames.clone())),
            inbound,
        })
    }
}
fn snapshot(provider: &str, base: &str) -> lingxi_llm_client::ClientSnapshot {
    let profile:ProviderProfile=serde_json::from_value(json!({"provider_id":provider,"profile_name":"audio-account","base_url":base,"auth":"api_key","protocol":"open_ai_chat","models":[]})).unwrap();
    LlmClientBuilder::new(&[profile])
        .unwrap()
        .with_region(Region::International)
        .build()
        .unwrap()
        .snapshot()
}
fn tool() -> ToolSpec {
    serde_json::from_value(json!({"name":"lookup","description":"lookup a value","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}})).unwrap()
}
fn history() -> Vec<RealtimeHistoryItem> {
    vec![
        RealtimeHistoryItem::Message {
            item_id: None,
            role: RealtimeRole::User,
            text: "earlier question".into(),
        },
        RealtimeHistoryItem::Message {
            item_id: None,
            role: RealtimeRole::Assistant,
            text: "earlier answer".into(),
        },
    ]
}
fn frames(transport: &Transport) -> Vec<Value> {
    transport
        .frames
        .lock()
        .unwrap()
        .iter()
        .map(|frame| {
            let RealtimeFrame::Text(data) = frame else {
                panic!()
            };
            serde_json::from_slice(data).unwrap()
        })
        .collect()
}

#[tokio::test]
async fn openai_connector_requires_no_chat_model_and_builds_auth_tools_history() {
    let transport = Arc::new(Transport::default());
    let connected = connect_audio_conversation(
        &snapshot("openai", "https://api.openai.com/v1"),
        &AudioRoute::new("audio-account", "account"),
        AudioRealtimeConfig::default(),
        vec![tool()],
        history(),
        Secret::new("private-key".into()),
        transport.clone(),
        RealtimeLimits::default(),
    )
    .await
    .unwrap();
    assert_eq!(connected.model, "gpt-realtime-2.1");
    assert!(connected.capabilities.agent_conversation());
    let requests = transport.requests.lock().unwrap();
    assert_eq!(
        requests[0].endpoint,
        "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1"
    );
    assert_eq!(requests[0].headers[0].1, "Bearer private-key");
    drop(requests);
    let sent = frames(&transport);
    assert_eq!(sent.len(), 3);
    assert!(sent[0]["session"]["audio"]["input"]["turn_detection"].is_null());
    assert_eq!(sent[0]["session"]["tools"][0]["name"], "lookup");
    assert_eq!(sent[1]["item"]["role"], "user");
    assert_eq!(sent[2]["item"]["role"], "assistant");
    assert!(sent.iter().all(|v| v["type"] != "response.create"));
}

#[tokio::test]
async fn google_connector_seeds_no_response_history_and_builds_native_tool_schema() {
    let transport = Arc::new(Transport {
        google: true,
        ..Default::default()
    });
    let connected = connect_audio_conversation(
        &snapshot("google", "https://generativelanguage.googleapis.com/v1beta"),
        &AudioRoute::new("audio-account", "account"),
        AudioRealtimeConfig::default(),
        vec![tool()],
        history(),
        Secret::new("private-key".into()),
        transport.clone(),
        RealtimeLimits::default(),
    )
    .await
    .unwrap();
    assert_eq!(connected.model, "gemini-3.8-live");
    assert_eq!(
        connected.input_format,
        RealtimeAudioFormat::Pcm16 {
            sample_rate_hz: 16000
        }
    );
    let setup = &frames(&transport)[0]["setup"];
    assert_eq!(
        setup["historyConfig"]["initialHistoryInClientContent"],
        true
    );
    assert_eq!(
        setup["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
        "object"
    );
    assert!(setup.get("inputAudioTranscription").is_some());
    assert!(setup.get("outputAudioTranscription").is_some());
    let task = async {
        connected
            .control
            .close(RealtimeClose::normal("done"))
            .await
            .unwrap()
    };
    let (_, result) = futures::join!(task, connected.driver.run());
    result.unwrap();
    let sent = frames(&transport);
    assert_eq!(sent[1]["clientContent"]["turnComplete"], true);
    assert_eq!(sent[1]["clientContent"]["turns"][1]["role"], "model");
}

#[tokio::test]
async fn unsupported_routes_models_and_tools_fail_before_connect() {
    for (provider, base, config, mut tools) in [
        (
            "google",
            "https://us-central1-aiplatform.googleapis.com",
            AudioRealtimeConfig::default(),
            vec![],
        ),
        (
            "openai",
            "https://api.openai.com/v1",
            AudioRealtimeConfig {
                model: Some("chat-model".into()),
                ..Default::default()
            },
            vec![],
        ),
        (
            "openai",
            "https://api.openai.com/v1",
            AudioRealtimeConfig::default(),
            vec![tool()],
        ),
    ] {
        if !tools.is_empty() {
            tools[0].defer_loading = true;
        }
        let transport = Arc::new(Transport::default());
        assert!(connect_audio_conversation(
            &snapshot(provider, base),
            &AudioRoute::new("audio-account", "account"),
            config,
            tools,
            history(),
            Secret::new("private-key".into()),
            transport.clone(),
            RealtimeLimits::default()
        )
        .await
        .is_err());
        assert!(transport.requests.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn isolated_voice_websockets_never_import_history_or_tools() {
    for (provider, base, target) in [
        (
            "qwen",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "ws-fixture.cn-beijing.maas.aliyuncs.com",
        ),
        (
            "qwen",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "ws-fixture.ap-southeast-1.maas.aliyuncs.com",
        ),
        (
            "zhipu",
            "https://open.bigmodel.cn/api/paas/v4",
            "open.bigmodel.cn",
        ),
    ] {
        let profile:ProviderProfile=serde_json::from_value(json!({"provider_id":provider,"profile_name":"audio-account","base_url":base,"auth":"api_key","protocol":"open_ai_chat","models":[],"extra":{"workspace_id":"ws-fixture"}})).unwrap();
        let snapshot = LlmClientBuilder::new(&[profile])
            .unwrap()
            .with_region(Region::International)
            .build()
            .unwrap()
            .snapshot();
        let transport = Arc::new(Transport::default());
        let route = AudioRoute::new("audio-account", "account");
        let caps = snapshot.audio().capabilities(&route).unwrap();
        assert!(!caps.agent_conversation);
        assert!(!caps.native_realtime_contract.unwrap().history_import);
        let connect = |config| {
            connect_isolated_audio(
                &snapshot,
                &route,
                config,
                Secret::new("fixture".into()),
                transport.clone(),
                RealtimeLimits::default(),
            )
        };
        assert!(connect(AudioRealtimeConfig {
            instructions: Some("do not forward".into()),
            ..Default::default()
        })
        .await
        .is_err());
        assert!(connect(AudioRealtimeConfig {
            model: Some("other".into()),
            ..Default::default()
        })
        .await
        .is_err());
        assert!(transport.requests.lock().unwrap().is_empty());
        let connected = connect(AudioRealtimeConfig::default()).await.unwrap();
        assert!(transport.requests.lock().unwrap()[0]
            .endpoint
            .starts_with(&format!("wss://{target}/")));
        let setup = frames(&transport);
        assert_eq!(setup.len(), 1);
        assert_eq!(setup[0]["type"], "session.update");
        assert!(setup[0]["session"].get("tools").is_none());
        assert!(setup[0]["session"].get("instructions").is_none());
        let input = isolated_input(
            &connected.model,
            RealtimeInput::Audio {
                format: connected.input_format.clone(),
                data: bytes::Bytes::from_static(&[7, 0]),
            },
        )
        .unwrap();
        let RealtimeInput::Audio { data, .. } = input else {
            panic!()
        };
        if provider == "zhipu" {
            assert_eq!(&data[..4], b"RIFF");
            assert_eq!(&data[44..], &[7, 0]);
        } else {
            assert_eq!(data.len(), 2);
            let frames = isolated_events(
                &connected.model,
                RealtimeEvent::ProviderEvent {
                    name: "response.audio.delta".into(),
                    native: json!({"type":"response.audio.delta","delta":"BwA="}),
                },
            )
            .unwrap();
            assert!(matches!(&frames[..],[RealtimeEvent::AudioDelta{data,..}] if data.len()==2));
        }
        assert!(isolated_input(&connected.model, RealtimeInput::Text("hidden".into())).is_err());
        assert!(isolated_events(
            &connected.model,
            RealtimeEvent::ToolCall {
                call_id: "bad".into(),
                name: "write".into(),
                arguments: json!({})
            }
        )
        .is_err());
    }
}

#[derive(Default)]
struct StreamFixture {
    io: Transport,
    replies: Vec<Value>,
}
#[async_trait]
impl RealtimeTransport for StreamFixture {
    async fn connect(
        &self,
        request: RealtimeConnectRequest,
    ) -> Result<RealtimeConnection, RealtimeError> {
        self.io.requests.lock().unwrap().push(request);
        Ok(RealtimeConnection {
            outbound: Box::new(Sink(self.io.frames.clone())),
            inbound: stream::iter(
                self.replies
                    .clone()
                    .into_iter()
                    .map(|v| Ok(RealtimeFrame::text(v.to_string()))),
            )
            .chain(stream::pending())
            .boxed(),
        })
    }
}

#[tokio::test]
async fn full_duplex_wire_is_pinned_and_sends_pcm_without_manual_commits() {
    for (provider, base, model, rate) in [
        (
            "google",
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-live-duplex-1",
            16000,
        ),
        ("openai", "https://api.openai.com/v1", "gpt-live-1.2", 24000),
        ("openai", "https://api.openai.com/v1", "gpt-live-1", 24000),
        ("xai", "https://api.x.ai/v1", "grok-voice-3.0", 24000),
    ] {
        let stream = Arc::new(StreamFixture {
            replies: match provider {
                "google" => vec![
                    json!({"event_type":"interaction.created","interaction_id":"i"}),
                    json!({"event_type":"output.audio.append","data":"AQI="}),
                ],
                "xai" => vec![
                    json!({"type":"session.created"}),
                    json!({"type":"session.updated"}),
                    json!({"type":"response.output_audio.delta","delta":"AQI="}),
                ],
                _ => vec![
                    json!({"type":"session.started","session":{"model":model}}),
                    json!({"type":"session.output_audio.delta","delta":"AQI="}),
                ],
            },
            ..Default::default()
        });
        let s = snapshot(provider, base);
        let route = AudioRoute::new("audio-account", "account");
        let config = AudioRealtimeConfig {
            model: Some(model.into()),
            ..Default::default()
        };
        assert!(!supports_agent_audio(model));
        assert!(connect_audio_conversation(
            &s,
            &route,
            config.clone(),
            vec![tool()],
            history(),
            Secret::new("fake".into()),
            stream.clone(),
            RealtimeLimits::default()
        )
        .await
        .is_err());
        assert!(stream.io.requests.lock().unwrap().is_empty());
        let key = Secret::new("fake".into());
        let mut c = if provider == "xai" {
            connect_grok_audio(
                &s,
                &route,
                config,
                key,
                stream.clone(),
                RealtimeLimits::default(),
                true,
            )
            .await
            .unwrap()
        } else {
            connect_isolated_audio(
                &s,
                &route,
                config,
                key,
                stream.clone(),
                RealtimeLimits::default(),
            )
            .await
            .unwrap()
        };
        assert_eq!(c.model, model);
        assert!(!c.capabilities.tools && !c.capabilities.history_import);
        assert_eq!(
            c.input_format,
            RealtimeAudioFormat::Pcm16 {
                sample_rate_hz: rate
            }
        );
        let pump = tokio::spawn(c.driver.run());
        assert_eq!(c.events.next().await, Some(RealtimeEvent::SessionReady));
        if provider == "xai" {
            // The advanced Grok adapter retains raw events alongside normalized events.
            for name in ["session.created", "session.updated"] {
                if name == "session.updated" {
                    assert_eq!(c.events.next().await, Some(RealtimeEvent::SessionReady));
                }
                assert!(
                    matches!(c.events.next().await,Some(RealtimeEvent::ProviderEvent{name:ref n,..}) if n==name)
                );
            }
        }
        let Some(RealtimeEvent::AudioDelta { data, format, .. }) = c.events.next().await else {
            panic!("no output audio")
        };
        assert_eq!(&data[..], &[1, 2]);
        assert_eq!(
            format,
            RealtimeAudioFormat::Pcm16 {
                sample_rate_hz: 24000
            }
        );
        assert!(c.control.send(RealtimeInput::CommitAudio).is_err());
        c.control
            .send(RealtimeInput::Audio {
                data: vec![0, 0].into(),
                format: c.input_format,
            })
            .unwrap();
        c.control
            .close(RealtimeClose::normal("test"))
            .await
            .unwrap();
        pump.await.unwrap().unwrap();
        let requests = stream.io.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        let sent = frames(&stream.io);
        assert_eq!(sent.len(), 2);
        match provider {
            "google" => {
                assert_eq!(
                    requests[0].endpoint,
                    "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
                );
                assert_eq!(requests[0].headers[0].0, "x-goog-api-key");
                assert_eq!(sent[0]["model"], model);
                assert_eq!(sent[0]["store"], false);
                assert_eq!(
                    sent[1],
                    json!({"event_type":"input.audio.append","data":"AAA="})
                );
            }
            "xai" => {
                assert_eq!(
                    requests[0].endpoint,
                    "wss://api.grok.com/v1/realtime?model=grok-voice-3.0"
                );
                assert_eq!(sent[0]["session"]["turn_detection"]["type"], "server_vad");
                assert_eq!(sent[1]["type"], "input_audio_buffer.append");
            }
            _ => {
                assert_eq!(
                    requests[0].endpoint,
                    "wss://api.openai.com/v1/live/sessions"
                );
                assert_eq!(sent[0]["session"]["model"], model);
                assert_eq!(sent[1]["type"], "session.input_audio.append");
            }
        }
    }
}

#[tokio::test]
async fn duplex_never_substitutes_a_different_model_or_uses_a_voice_key_on_a_proxy() {
    for (provider, base, id, welcome) in [
        (
            "google",
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-live-duplex-1",
            json!({"event_type":"interaction.created","model":"gemini-3.8-live"}),
        ),
        (
            "openai",
            "https://api.openai.com/v1",
            "gpt-live-1.2",
            json!({"type":"session.started","session":{"model":"gpt-live-1"}}),
        ),
        (
            "xai",
            "https://proxy.invalid/v1",
            "grok-voice-latest",
            json!({}),
        ),
    ] {
        let fixture = Arc::new(StreamFixture {
            replies: vec![welcome],
            ..Default::default()
        });
        let result = connect_isolated_audio(
            &snapshot(provider, base),
            &AudioRoute::new("audio-account", "account"),
            AudioRealtimeConfig {
                model: Some(id.into()),
                ..Default::default()
            },
            Secret::new("fake".into()),
            fixture.clone(),
            RealtimeLimits::default(),
        )
        .await;
        assert!(result.is_err());
        assert_eq!(
            fixture.io.requests.lock().unwrap().len(),
            usize::from(provider != "xai")
        );
    }
    assert!(!supports_voice_interaction("gemini-3.8-live", true));
    assert!(supports_voice_interaction("gemini-live-duplex-1", true));
    assert!(!supports_voice_interaction("gpt-live-1.2", false));
}

use lingxi_llm_client::{
    protocol::{AuthStrategy, LlmError},
    providers::openai::codex_voice as voice,
    HttpRequest, StreamResponse,
};
struct VoiceGateway {
    offers: Mutex<Vec<HttpRequest>>,
    location: Option<&'static str>,
}
#[async_trait]
impl lingxi_llm_client::Transport for VoiceGateway {
    async fn send(&self, req: HttpRequest) -> Result<StreamResponse, LlmError> {
        self.offers.lock().unwrap().push(req);
        Ok(StreamResponse {
            status: 201,
            headers: self
                .location
                .into_iter()
                .map(|v| ("location".to_owned(), v.to_owned()))
                .collect(),
            body: stream::iter([Ok("v=0\r\n".into()), Ok("m=audio".into())]).boxed(),
        })
    }
}
struct Peer {
    output: Arc<Mutex<Vec<RealtimeFrame>>>,
    welcome: Value,
}
#[async_trait]
impl voice::VoicePeer for Peer {
    async fn offer(&mut self) -> Result<String, RealtimeError> {
        Ok("synthetic-sdp".into())
    }
    async fn accept(self: Box<Self>, answer: String) -> Result<RealtimeConnection, RealtimeError> {
        assert_eq!(answer, "v=0\r\nm=audio");
        let event = |v: Value| Ok(RealtimeFrame::text(v.to_string()));
        Ok(RealtimeConnection {
            outbound:Box::new(Sink(self.output)),
            inbound:stream::iter([
                Ok(RealtimeFrame::binary(vec![0,0])),
                event(self.welcome),
                event(json!({"type":"input_transcript.added","item":{"id":"i","text":"海豚"}})),
                event(json!({"type":"output_transcript.added","item":{"id":"o","text":"729"}})),
                event(json!({"type":"turn.done","turn":{"id":"t","role":"assistant","transcript":"海豚729"}})),
                event(json!({"type":"output_audio.delta","audio":"invalid-duplicate"})),
                Ok(RealtimeFrame::binary(vec![1,2])),
                event(json!({"type":"session.usage.updated","usage":{"audio_duration_ms":160}})),
            ]).chain(stream::pending()).boxed(),
        })
    }
}

#[tokio::test]
async fn codex_voice_is_one_shot_webrtc_and_workspace_bound() {
    let p:ProviderProfile=serde_json::from_value(json!({"provider_id":"openai-chatgpt","profile_name":"account.A",
        "base_url":"https://chatgpt.com/backend-api/codex","auth":AuthStrategy::ChatGptOAuth,"protocol":"open_ai_responses","models":[]})).unwrap();
    let mut builder = LlmClientBuilder::new(&[p])
        .unwrap()
        .with_region(Region::International);
    builder.register_authenticator(
        AuthStrategy::ChatGptOAuth,
        Arc::new(lingxi_llm_client::BearerAuthenticator),
    );
    let snapshot = builder.build().unwrap().snapshot();
    let route = AudioRoute::new("account.A", "scope");
    let caps = snapshot.audio().capabilities(&route).unwrap();
    assert_eq!(caps.operations.len(), 1);
    assert!(!caps.agent_conversation);
    assert!(caps
        .model(
            lingxi_llm_client::audio::AudioOperation::NativeRealtime,
            Some("gpt-live-1")
        )
        .is_err());
    let valid = Some("/v1/realtime/calls/rtc_123");
    let welcome = json!({"type":"session.started","session":{"id":"rtc_123","expires_at":42}});
    for (account, location, first, passes) in [
        ("account.B", valid, welcome.clone(), false),
        ("account.A", None, welcome.clone(), false),
        (
            "account.A",
            Some("/v1/realtime/calls/rtc_123/redirect"),
            welcome.clone(),
            false,
        ),
        (
            "account.A",
            Some("/v1/realtime/calls/rtc_other"),
            welcome.clone(),
            false,
        ),
        ("account.A", valid, json!({"type":"error"}), false),
        (
            "account.A",
            valid,
            json!({"type":"session.started","session":{"id":"rtc_123","model":"other"}}),
            false,
        ),
        ("account.A", valid, welcome, true),
    ] {
        let fixture = VoiceGateway {
            offers: Mutex::default(),
            location,
        };
        let login = voice::VoiceLogin::new(
            account.into(),
            Secret::new("synthetic-token".into()),
            "workspace".into(),
            false,
        )
        .unwrap();
        let mic = Arc::new(Mutex::new(vec![]));
        let out = voice::connect(
            &snapshot,
            &route,
            login,
            "thread",
            "voice",
            "rt",
            Box::new(Peer {
                output: mic.clone(),
                welcome: first,
            }),
            &fixture,
            RealtimeLimits::default(),
        )
        .await;
        assert_eq!(out.is_ok(), passes);
        assert_eq!(
            fixture.offers.lock().unwrap().len(),
            usize::from(account == "account.A")
        );
        assert!(mic.lock().unwrap().is_empty());
        if !passes {
            continue;
        }
        let mut c = out.unwrap();
        let pump = tokio::spawn(c.driver.run());
        assert_eq!(c.events.next().await, Some(RealtimeEvent::SessionReady));
        for (who, content, done) in [
            (RealtimeTranscriptDirection::Input, "海豚", false),
            (RealtimeTranscriptDirection::Output, "729", false),
            (RealtimeTranscriptDirection::Output, "海豚729", true),
        ] {
            assert!(
                matches!(c.events.next().await,Some(RealtimeEvent::Transcript{direction,text,final_chunk,..}) if direction==who && text==content && final_chunk==done)
            );
        }
        assert!(
            matches!(c.events.next().await,Some(RealtimeEvent::AudioDelta{data,..}) if data.as_ref()==[1,2])
        );
        assert!(
            matches!(c.events.next().await,Some(RealtimeEvent::Usage{native,..}) if native["audio_duration_ms"]==160)
        );
        c.control
            .send(RealtimeInput::Audio {
                format: c.input_format,
                data: vec![3, 4].into(),
            })
            .unwrap();
        c.control
            .close(RealtimeClose::normal("test"))
            .await
            .unwrap();
        pump.await.unwrap().unwrap();
        assert_eq!(
            mic.lock().unwrap().as_slice(),
            &[RealtimeFrame::binary(vec![3, 4])]
        );
        let req = &fixture.offers.lock().unwrap()[0];
        assert_eq!(req.url,"https://chatgpt.com/backend-api/codex/realtime/calls?intent=quicksilver&architecture=avas");
        assert_eq!(req.method, "POST");
        assert!(!format!("{req:?}").contains("synthetic-"));
        assert_eq!(
            serde_json::from_slice::<Value>(&req.body).unwrap(),
            json!({
                "sdp":"synthetic-sdp","session":{"model":voice::MODEL,"instructions":"","delegation":{"type":"client"}}
            })
        );
        for (k, v) in [
            ("Authorization", "Bearer synthetic-token"),
            ("ChatGPT-Account-ID", "workspace"),
            ("thread-id", "thread"),
            ("session-id", "thread"),
            ("voice-session-id", "voice"),
            ("x-session-id", "rt"),
            ("openai-alpha", "quicksilver=v2"),
        ] {
            assert!(req.headers.contains(&(k.into(), v.into())));
        }
    }
}

#[tokio::test]
async fn fixed_voice_endpoints_do_not_override_a_custom_service_base() {
    for (provider, base, model) in [
        ("openai", "https://api.openai.com:9443/v1", "gpt-live-1.2"),
        ("openai", "https://api.openai.com/custom", "gpt-live-1"),
        (
            "google",
            "https://generativelanguage.googleapis.com/custom",
            "gemini-live-duplex-1",
        ),
        (
            "google",
            "https://generativelanguage.googleapis.com:9443/v1beta",
            "gemini-live-duplex-1",
        ),
        ("xai", "https://api.x.ai:9443/v1", "grok-voice-latest"),
    ] {
        let transport = Arc::new(StreamFixture::default());
        let result = connect_isolated_audio(
            &snapshot(provider, base),
            &AudioRoute::new("audio-account", "account"),
            AudioRealtimeConfig {
                model: Some(model.into()),
                ..Default::default()
            },
            Secret::new("only-for-this-base".into()),
            transport.clone(),
            RealtimeLimits::default(),
        )
        .await;
        assert!(result.is_err(), "{base}");
        assert!(transport.io.requests.lock().unwrap().is_empty(), "{base}");
    }
}

#[tokio::test]
async fn terminal_usage_precedes_close_for_continuous_voice() {
    for (provider, base, model, welcome, terminal) in [
        (
            "google",
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-live-duplex-1",
            json!({"event_type":"interaction.created"}),
            json!({"event_type":"interaction.status_update","status":"completed","usage":{"total_tokens":17}}),
        ),
        (
            "openai",
            "https://api.openai.com/v1",
            "gpt-live-1.2",
            json!({"type":"session.started","session":{"model":"gpt-live-1.2"}}),
            json!({"type":"session.closed","usage":{"total_tokens":17}}),
        ),
    ] {
        let fixture = Arc::new(StreamFixture {
            replies: vec![welcome, terminal],
            ..Default::default()
        });
        let mut c = connect_isolated_audio(
            &snapshot(provider, base),
            &AudioRoute::new("audio-account", "account"),
            AudioRealtimeConfig {
                model: Some(model.into()),
                ..Default::default()
            },
            Secret::new("test".into()),
            fixture,
            RealtimeLimits::default(),
        )
        .await
        .unwrap();
        let driver = tokio::spawn(c.driver.run());
        assert_eq!(c.events.next().await, Some(RealtimeEvent::SessionReady));
        assert!(matches!(
            c.events.next().await,
            Some(RealtimeEvent::Usage {
                total_tokens: Some(17),
                ..
            })
        ));
        assert!(matches!(
            c.events.next().await,
            Some(RealtimeEvent::Closed { .. })
        ));
        c.control
            .close(RealtimeClose::normal("test"))
            .await
            .unwrap();
        driver.await.unwrap().unwrap();
    }
}
