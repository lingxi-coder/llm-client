//! Shared wire inputs. The provider-specific profiles stay in each test binary.
use lingxi_llm_client::protocol::{
    ChatRequest, ContentBlock, ConversationMessage, FailoverTriggers, MessageRole,
    ModelCapabilitySupport, ProviderId, ToolChoice, ToolUseId,
};
use lingxi_llm_client::{PricingModelRef, ResolvedRoute};
use serde_json::{json, Value};

pub fn route() -> ResolvedRoute {
    ResolvedRoute {
        provider_id: ProviderId::new("acme"),
        profile_name: "acme".to_owned(),
        request_model: "wire-m".to_owned(),
        display_model: "m".to_owned(),
        pricing_model: PricingModelRef {
            pricing_provider_id: ProviderId::new("acme"),
            billing_model: "wire-m".to_owned(),
            request_model: "wire-m".to_owned(),
            display_model: "m".to_owned(),
        },
        capability_support: ModelCapabilitySupport::default(),
        connection_chain: vec![],
        failover: FailoverTriggers::default(),
    }
}

pub fn request(messages: Vec<ConversationMessage>) -> ChatRequest {
    ChatRequest {
        prompt_cache: Default::default(),
        output_format: Default::default(),
        controls: Default::default(),
        service_tier: None,
        model: "m".to_owned(),
        model_source: None,
        native_options: Vec::new(),
        hosted_tools: vec![],
        continuation: None,
        system: vec![],
        messages,
        tools: vec![],
        tool_choice: ToolChoice::Auto,
        max_tokens: None,
        temperature: None,
        thinking: None,
        stop_sequences: vec![],
        metadata: lingxi_llm_client::protocol::JsonPayload::default(),
    }
}

#[allow(dead_code)]
pub fn user(text: &str) -> ConversationMessage {
    ConversationMessage {
        native_options: Vec::new(),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
            thought_signature: None,
            citations: None,
        }],
    }
}

pub fn body(http: &lingxi_llm_client::HttpRequest) -> Value {
    serde_json::from_slice(&http.body).unwrap()
}

#[allow(dead_code)]
pub fn tool_exchange(name: &str) -> [ConversationMessage; 2] {
    [
        ConversationMessage {
            native_options: Vec::new(),
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: ToolUseId::new("call-1"),
                name: name.to_owned(),
                input: lingxi_llm_client::protocol::JsonPayload::parse(
                    &json!({"path": "a"}).to_string(),
                )
                .unwrap(),
                provider_id: None,
                caller: None,
                toolset_name: None,
                thought_signature: None,
            }],
        },
        ConversationMessage {
            native_options: Vec::new(),
            role: MessageRole::User,
            content: vec![ContentBlock::ToolResult {
                cache_reference: None,
                tool_use_id: ToolUseId::new("call-1"),
                content: lingxi_llm_client::protocol::JsonPayload::string("contents"),
                is_error: Some(false),
                blocks: None,
                toolset_name: None,
            }],
        },
    ]
}
