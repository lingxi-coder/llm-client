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
