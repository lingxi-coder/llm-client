//! One-shot speech synthesis transport. A second request always fails the test.
use async_trait::async_trait;
use bytes::Bytes;
use futures::{stream, StreamExt};
use lingxi_llm_client::{
    protocol::LlmError,
    transport::{HttpRequest, StreamResponse, Transport},
};
use std::sync::Mutex;

pub enum Reply {
    Response {
        status: u16,
        headers: Vec<(String, String)>,
        body: Bytes,
    },
    Stream {
        status: u16,
        headers: Vec<(String, String)>,
        chunks: Vec<Result<Bytes, LlmError>>,
    },
    #[allow(dead_code)]
    Error(LlmError),
}

pub struct Mock {
    reply: Mutex<Option<Reply>>,
    pub requests: Mutex<Vec<HttpRequest>>,
}

impl Mock {
    pub fn new(reply: Reply) -> Self {
        Self {
            reply: Mutex::new(Some(reply)),
            requests: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl Transport for Mock {
    async fn send(&self, request: HttpRequest) -> Result<StreamResponse, LlmError> {
        self.requests.lock().unwrap().push(request);
        match self.reply.lock().unwrap().take().expect("unexpected retry") {
            Reply::Error(error) => Err(error),
            Reply::Response {
                status,
                headers,
                body,
            } => Ok(StreamResponse {
                status,
                headers,
                body: stream::once(async move { Ok(body) }).boxed(),
            }),
            Reply::Stream {
                status,
                headers,
                chunks,
            } => Ok(StreamResponse {
                status,
                headers,
                body: stream::iter(chunks).boxed(),
            }),
        }
    }
}
