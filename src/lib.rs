//! Provider-neutral LLM client with built-in wire codecs and provider presets.
//!
//! A protocol family is a [`WireCodec`]; a credential scheme is an
//! [`Authenticator`]. Use [`LlmClientBuilder::new`] for built-in
//! HTTP/HTTPS or inject a custom HTTP client through [`Transport`].
//! [`LlmClientBuilder`] registers the built-in codecs and model directories;
//! the built-in HTTP constructor also registers API-key, bearer, and restricted
//! ChatGPT plan authentication.
//!
//! It does not hold, fetch or store credentials. A secret arrives per request
//! on `RequestOptions::credential`, from whoever owns it; key and token
//! storage, expiry and refresh all stay outside a crate whose job is HTTP.
//!
//! Request, response and provider types are defined by this crate in
//! [`protocol`]. See [`api`] for the detailed API guide.
#![forbid(unsafe_code)]

/// Version of the `lingxi-llm-client` package compiled into this application.
pub const PACKAGE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[doc = include_str!("../docs/api.md")]
pub use lingxi_provider_reports as daily_reports;

pub mod api {}

#[doc = include_str!("../docs/inference.md")]
pub mod inference {}
#[doc = include_str!("../docs/images.md")]
pub mod image_generation {}

#[doc = include_str!("../docs/web-search.md")]
pub mod web_search {}

pub mod account;
#[doc = include_str!("../docs/unified-audio.md")]
pub mod audio;
pub mod auth;
pub mod client;
pub mod codecs;
pub mod configuration;
pub mod directory;
pub mod exact_json;
pub use lingxi_exact_text as exact_text;
pub mod execution_safety;
pub mod files;
pub mod framing;
pub mod hosting;
pub mod images;
pub mod message_projection;
pub mod presets;
pub mod protocol;
pub mod providers;
pub mod realtime;
pub mod reasoning;
pub mod replay;
mod response_json;
mod rfc3339;
mod runtime;
pub mod stream_assembly;
pub use stream_assembly::{IncompleteTool, StreamAccumulator, StreamAssembly, StreamAssemblyError};
pub mod token_count;
pub mod transport;
pub mod websocket;
mod wire_options;

pub use account::AccountRpc;
pub use auth::{ApiKeyAuthenticator, Authenticator, BearerAuthenticator, ChatGptPlanAuthenticator};
pub use client::route::{ConnectionHop, PricingModelRef, ResolvedRoute};
pub use client::{
    resolve_anthropic_server_fallback_summary_model, AccountBalance, AccountCostBucket,
    AccountCostUsage, AccountExecutionOptions, AccountFailure, AccountFetchContext,
    AccountIdentity, AccountMetric, AccountQuery, AccountQuotaWindow, AccountReport, AccountScope,
    AccountScopeKind, AccountSelector, AccountSnapshot, AccountSubscription, AccountTokenBucket,
    AccountTokenUsage, AccountUsageError, AccountUsageSource, AnthropicFallbackCostBuckets,
    AnthropicFallbackCostCompleteness, AnthropicFallbackCostComponent,
    AnthropicFallbackCostComponentKind, AnthropicFallbackCostQuote, AnthropicFallbackCostUsage,
    AttachmentResolver, BuildError, ChatService, ClientConfigManager, ClientSnapshot,
    CollectedResponse, ContinuationCapability, ConversationRequestMode,
    ConversationRequestSnapshot, ConversationSession, FrozenPricing, LlmClient, LlmClientBuilder,
    LocalTokenCountError, LocalTokenEstimate, LocalTokenEstimateOmission, ModelStream,
    NativeAnthropicContextInput, NativeAnthropicEndpointAdmission, NativeAnthropicRequestContext,
    NativeAnthropicServerClassifierContext, NativeLsnManualBudget, PreparedCall,
    ProviderStoreError, ProviderSyncOperation, ProviderSyncResult, ReceivedCall, RequestDraft,
    RequestOptions, ResolveError, ResponsesSession, RoutingCatalog, StreamBatch,
    StructuredStreamError, StructuredStreamResult, SubscriptionStatus, MAX_ATTACHMENT_BYTES,
};
pub use codecs::anthropic::AnthropicMessagesCodec;
pub use codecs::gemini::GeminiCodec;
pub use codecs::gemini_interactions::GeminiInteractionsCodec;
pub use codecs::openai::{chat::OpenAiChatCodec, responses::OpenAiResponsesCodec};
pub use codecs::{
    CodecContext, ContentBinding, EncodeRequest, PreparedMedia, RequestMode, StreamDecoder,
    WireCodec,
};
pub use directory::{
    AnthropicMessagesDirectory, DecodedModelPage, GeminiDirectory, LiveModel, ModelDirectory,
    ModelPage, OpenAiChatDirectory,
};
pub use files::{
    capabilities as provider_file_capabilities,
    capabilities_for_purpose as provider_file_capabilities_for_purpose, DownloadSupport,
    FileCapabilities, FileOperation, FilePurpose, FileService, ModelFileReference,
    ProviderFileContent, ProviderFileMetadata, ProviderFilePage, ProviderFileRef, UploadFile,
    MAX_PROVIDER_FILE_DOWNLOAD_BYTES,
};
pub use framing::sse::SseFrameSplitter;
pub use hosting::{
    AzureOpenAiCodec, BedrockClaudeCodec, FoundryClaudeCodec, VertexClaudeCodec, VertexGeminiCodec,
};
pub use images::{ImageAdapter, ImageAuthenticator, ImageDispatch, ImageError, ImageService};
pub use presets::{
    builtin as builtin_providers, builtin_catalog, merge as merge_providers, PresetError,
};
pub use transport::{
    Clock, Http1HeaderLayout, HttpExecutor, HttpRequest, HttpResponse, HttpStreamRequest,
    HttpTransport, StreamResponse, SystemClock, Transport,
};

pub mod embeddings;

pub mod hosted_search;
