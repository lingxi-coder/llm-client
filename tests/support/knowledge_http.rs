//! Recorded Qwen Knowledge requests. Keep response IDs specific to each API.

use async_trait::async_trait;
use lingxi_llm_client::{protocol::LlmError, HttpRequest, HttpResponse, StreamResponse, Transport};
use serde_json::Value;
use std::{collections::VecDeque, sync::Mutex};

pub enum Reply {
    Response {
        status: u16,
        body: Value,
    },
    // Monitoring fixtures exercise HTTP responses only.
    #[allow(dead_code)]
    Timeout(&'static str),
}

pub struct Mock {
    request_id: &'static str,
    replies: Mutex<VecDeque<Reply>>,
    pub requests: Mutex<Vec<HttpRequest>>,
}

impl Mock {
    pub fn new(request_id: &'static str, replies: impl IntoIterator<Item = Reply>) -> Self {
        Self {
            request_id,
            replies: Mutex::new(replies.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl Transport for Mock {
    async fn send(&self, request: HttpRequest) -> Result<StreamResponse, LlmError> {
        self.requests.lock().unwrap().push(request);
        let reply = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected HTTP request");
        match reply {
            Reply::Response { status, body } => Ok(HttpResponse {
                status,
                headers: vec![("x-request-id".into(), self.request_id.into())],
                body: serde_json::to_vec(&body).unwrap().into(),
            }
            .into()),
            Reply::Timeout(message) => Err(LlmError::TransportTimeout {
                message: message.into(),
            }),
        }
    }
}
