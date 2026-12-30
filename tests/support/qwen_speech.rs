//! Shared ASR and TTS WebSocket contract checks.

use futures::{stream::BoxStream, Stream};
use lingxi_llm_client::realtime::{RealtimeConnectRequest, RealtimeError, RealtimeFrame};
use serde_json::Value;
use std::{
    pin::Pin,
    sync::atomic::{AtomicUsize, Ordering},
    sync::Arc,
    task::{Context, Poll},
};

pub type Incoming = Result<RealtimeFrame, RealtimeError>;

pub struct EofCountingStream {
    pub inner: BoxStream<'static, Incoming>,
    pub eof_poll_count: Arc<AtomicUsize>,
    pub ended: bool,
}

impl Stream for EofCountingStream {
    type Item = Incoming;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        assert!(!this.ended, "fake inbound stream polled after EOF");
        match this.inner.as_mut().poll_next(context) {
            Poll::Ready(None) => {
                this.ended = true;
                this.eof_poll_count.fetch_add(1, Ordering::SeqCst);
                Poll::Ready(None)
            }
            result => result,
        }
    }
}

pub fn assert_client_event_ids_are_unique_uuids(events: &[Value]) {
    let ids = events
        .iter()
        .map(|event| {
            let id = event["event_id"]
                .as_str()
                .expect("each client event includes event_id");
            assert!(is_uuid(id), "client event_id must be a UUID: {id}");
            id
        })
        .collect::<Vec<_>>();
    for (index, id) in ids.iter().enumerate() {
        assert!(
            !ids[index + 1..].contains(id),
            "client event IDs must be unique within the WebSocket session"
        );
    }
}

fn is_uuid(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                *byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
}

pub fn header<'a>(request: &'a RealtimeConnectRequest, name: &str) -> Option<&'a str> {
    request
        .headers
        .iter()
        .find(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}
