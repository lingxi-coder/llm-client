//! Fixtures for the two Qwen Responses API hosted-tool suites.

use super::support::NoHttp;
use lingxi_llm_client::{
    codecs::{openai::responses::OpenAiResponsesCodec, CodecContext, WireCodec},
    protocol::{ProviderProfile, Region, StreamEvent},
    LlmClient, LlmClientBuilder,
};
use serde_json::{json, Value};
use std::sync::Arc;

pub fn offline_client(profile: ProviderProfile) -> LlmClient {
    LlmClientBuilder::with_transport(Arc::new(NoHttp), &[profile])
        .with_region(Region::International)
        .build()
        .unwrap()
}

pub fn completed(item: &Value, tool_usage: Value) -> Value {
    json!({
        "id":"resp-1",
        "status":"completed",
        "model":"qwen3.8-max",
        "output":[item],
        "usage":{
            "input_tokens":8,
            "output_tokens":5,
            "total_tokens":13,
            "x_tools":tool_usage
        }
    })
}

pub fn decode_frames(context: &CodecContext, frames: &[Value]) -> Vec<StreamEvent> {
    let stream = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect::<String>();
    let mut decoder = OpenAiResponsesCodec.stream_decoder(context);
    let mut events = Vec::new();
    for chunk in stream.as_bytes().chunks(13) {
        events.extend(
            decoder
                .push_bytes(chunk)
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
        );
    }
    events.extend(
        decoder
            .finish()
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );

    events
}
