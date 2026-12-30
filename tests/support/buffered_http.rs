//! Buffered JSON requests with a single response chunk and no response headers.

use async_trait::async_trait;
use lingxi_llm_client::{protocol::LlmError, HttpRequest, HttpResponse, StreamResponse, Transport};
use serde_json::Value;
use std::{collections::VecDeque, sync::Mutex};

pub fn reply(status: u16, body: Value) -> Result<HttpResponse, LlmError> {
    Ok(HttpResponse {
        status,
        headers: Vec::new(),
        body: serde_json::to_vec(&body).unwrap().into(),
    })
}

pub struct MockTransport {
    replies: Mutex<VecDeque<Result<HttpResponse, LlmError>>>,
    sent: Mutex<Vec<HttpRequest>>,
}

impl MockTransport {
    pub fn new(replies: impl IntoIterator<Item = Result<HttpResponse, LlmError>>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            sent: Mutex::new(Vec::new()),
        }
    }

    pub fn sent(&self) -> Vec<HttpRequest> {
        self.sent.lock().unwrap().clone()
    }
}

#[async_trait]
impl Transport for MockTransport {
    async fn send(&self, request: HttpRequest) -> Result<StreamResponse, LlmError> {
        self.sent.lock().unwrap().push(request);
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected buffered HTTP request")
            .map(Into::into)
    }
}
