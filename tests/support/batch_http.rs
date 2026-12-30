//! Scripted batch and container HTTP calls, including chunked JSONL replies.

use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use lingxi_llm_client::{
    protocol::LlmError,
    transport::{HttpRequest, HttpStreamRequest, StreamResponse, Transport},
};
use serde_json::Value;
use std::{collections::VecDeque, sync::Mutex};

pub struct Reply {
    pub status: u16,
    pub body: Vec<Bytes>,
    pub headers: Vec<(String, String)>,
}

pub fn reply(status: u16, body: Value) -> Result<Reply, LlmError> {
    Ok(Reply {
        status,
        body: vec![Bytes::from(serde_json::to_vec(&body).unwrap())],
        headers: vec![("content-type".into(), "application/json".into())],
    })
}

pub struct MockTransport {
    replies: Mutex<VecDeque<Result<Reply, LlmError>>>,
    pub requests: Mutex<Vec<HttpRequest>>,
}

impl MockTransport {
    pub fn new(replies: impl IntoIterator<Item = Result<Reply, LlmError>>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
        }
    }

    pub fn requests(&self) -> Vec<HttpRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl Transport for MockTransport {
    async fn send(&self, request: HttpRequest) -> Result<StreamResponse, LlmError> {
        self.requests.lock().unwrap().push(request);
        let reply = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected HTTP request")?;
        Ok(StreamResponse {
            status: reply.status,
            headers: reply.headers,
            body: futures::stream::iter(reply.body.into_iter().map(Ok)).boxed(),
        })
    }

    async fn send_stream(&self, _request: HttpStreamRequest) -> Result<StreamResponse, LlmError> {
        panic!("expected a buffered HTTP request, not a streaming upload")
    }
}
