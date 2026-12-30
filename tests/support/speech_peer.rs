//! Common control surface for the speech tests' scripted WebSocket peer.
//! The parent suite owns its channel gates and provider-specific session state.
use super::Shared;
use lingxi_llm_client::realtime::{RealtimeConnectRequest, RealtimeError, RealtimeFrame};
use serde_json::Value;
use std::sync::Arc;

pub(super) struct FakePeer {
    pub(super) shared: Arc<Shared>,
}

impl Shared {
    pub(super) fn respond(&self, event: Value) {
        let sender = self.inbound_sender.lock().unwrap().clone();
        if let Some(sender) = sender {
            let _ = sender.unbounded_send(Ok(RealtimeFrame::text(event.to_string())));
        }
    }
}

impl FakePeer {
    pub(super) fn respond(&self, event: Value) {
        self.shared.respond(event);
    }

    #[allow(dead_code)]
    pub(super) fn respond_raw(&self, frame: RealtimeFrame) {
        let sender = self.shared.inbound_sender.lock().unwrap().clone();
        if let Some(sender) = sender {
            let _ = sender.unbounded_send(Ok(frame));
        }
    }

    pub(super) fn fail_inbound(&self, message: &str) {
        let sender = self.shared.inbound_sender.lock().unwrap().clone();
        if let Some(sender) = sender {
            let _ = sender.unbounded_send(Err(RealtimeError::Transport {
                message: message.to_owned(),
            }));
        }
    }

    pub(super) fn close_inbound(&self) {
        self.shared.inbound_sender.lock().unwrap().take();
    }

    pub(super) fn outbound(&self) -> Vec<Value> {
        self.shared.outbound.lock().unwrap().clone()
    }

    pub(super) fn connect_request(&self) -> RealtimeConnectRequest {
        self.shared
            .connect_request
            .lock()
            .unwrap()
            .clone()
            .expect("transport request captured")
    }

    pub(super) fn connect_count(&self) -> usize {
        *self.shared.connect_count.lock().unwrap()
    }

    pub(super) fn close_count(&self) -> usize {
        *self.shared.close_count.lock().unwrap()
    }
}
