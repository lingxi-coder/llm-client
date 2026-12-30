//! OpenAI background routing with a test-specific response transport.
use lingxi_llm_client::{
    protocol::{ChatRequest, ProviderProfile, Region, Secret},
    LlmClient, LlmClientBuilder, RequestOptions, Transport,
};
use serde_json::json;
use std::sync::Arc;

pub fn profile() -> ProviderProfile {
    serde_json::from_value(json!({
        "provider_id":"openai", "profile_name":"openai", "base_url":"https://api.openai.com/v1",
        "protocol":"open_ai_responses", "auth":"none",
        "extra":{"supports_previous_response_id":true},
        "models":[{"display_model":"test","request_model":"test","billing_model":"test"}],
        "background":{"mode":"enabled","value":{"endpoint":"https://api.openai.com/v1/responses","auth":{"type":"bearer"}}}
    })).unwrap()
}
pub fn request() -> ChatRequest {
    serde_json::from_value(json!({"model":"test","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]})).unwrap()
}
pub fn options(scope: &str) -> RequestOptions {
    RequestOptions {
        account_scope: Some(scope.into()),
        credential: Some(Secret::new("key".into())),
        ..Default::default()
    }
}

pub fn client(mock: Arc<dyn Transport>) -> LlmClient {
    LlmClientBuilder::with_transport(mock, &[profile()])
        .with_region(Region::International)
        .build()
        .unwrap()
}
