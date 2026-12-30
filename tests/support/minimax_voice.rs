//! Fixed cloned-voice reference for scoped MiniMax requests.
use lingxi_llm_client::{
    files::provider_file_endpoint_fingerprint,
    protocol::ProviderId,
    providers::minimax::voices::{
        MiniMaxVoiceKind, MiniMaxVoiceRef, MiniMaxVoicesRegion, MiniMaxVoicesScope,
    },
};

pub fn voice_reference(
    provider_id: &str,
    profile_name: &str,
    endpoint_root: &str,
    account_scope: &str,
    region: MiniMaxVoicesRegion,
) -> MiniMaxVoiceRef {
    MiniMaxVoiceRef {
        scope: MiniMaxVoicesScope {
            provider_id: ProviderId::new(provider_id),
            profile_name: profile_name.to_owned(),
            endpoint_fingerprint: provider_file_endpoint_fingerprint(endpoint_root),
            account_scope: account_scope.to_owned(),
            region,
        },
        kind: MiniMaxVoiceKind::Cloned,
        voice_id: "created-voice-17".into(),
    }
}
