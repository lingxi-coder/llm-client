//! Single-connection in-memory WebSocket peer with scripted setup frames.

use async_trait::async_trait;
use futures::{
    channel::mpsc,
    stream::{self, BoxStream},
    StreamExt,
};
use lingxi_llm_client::realtime::{
    RealtimeClose, RealtimeConnectRequest, RealtimeConnection, RealtimeError, RealtimeFrame,
    RealtimeSink, RealtimeTransport,
};
use serde_json::Value;
use std::sync::{Arc, Mutex};

type Incoming = Result<RealtimeFrame, RealtimeError>;

pub struct FakeTransport {
    incoming: Mutex<Option<BoxStream<'static, Incoming>>>,
    sent: Arc<Mutex<Vec<RealtimeFrame>>>,
    request: Arc<Mutex<Option<RealtimeConnectRequest>>>,
    connect_count: Arc<Mutex<usize>>,
}

pub struct FakePeer {
    pub incoming: mpsc::UnboundedSender<Incoming>,
    sent: Arc<Mutex<Vec<RealtimeFrame>>>,
    pub request: Arc<Mutex<Option<RealtimeConnectRequest>>>,
    pub connect_count: Arc<Mutex<usize>>,
}

impl FakePeer {
    pub fn sent_json(&self) -> Vec<Value> {
        self.sent
            .lock()
            .unwrap()
            .iter()
            .map(|frame| match frame {
                RealtimeFrame::Text(bytes) => serde_json::from_slice(bytes).unwrap(),
                RealtimeFrame::Binary(_) => panic!("expected a JSON text event"),
            })
            .collect()
    }
}

struct FakeSink {
    sent: Arc<Mutex<Vec<RealtimeFrame>>>,
}

pub fn fake_transport(preface: &[Value]) -> (Arc<FakeTransport>, FakePeer) {
    let (incoming_tx, incoming_rx) = mpsc::unbounded();
    let prefix = preface
        .iter()
        .map(|value| Ok(RealtimeFrame::text(value.to_string())))
        .collect::<Vec<_>>();
    let incoming = stream::iter(prefix).chain(incoming_rx).boxed();
    let sent = Arc::new(Mutex::new(Vec::new()));
    let request = Arc::new(Mutex::new(None));
    let connect_count = Arc::new(Mutex::new(0));
    (
        Arc::new(FakeTransport {
            incoming: Mutex::new(Some(incoming)),
            sent: sent.clone(),
            request: request.clone(),
            connect_count: connect_count.clone(),
        }),
        FakePeer {
            incoming: incoming_tx,
            sent,
            request,
            connect_count,
        },
    )
}

#[async_trait]
impl RealtimeTransport for FakeTransport {
    async fn connect(
        &self,
        request: RealtimeConnectRequest,
    ) -> Result<RealtimeConnection, RealtimeError> {
        *self.request.lock().unwrap() = Some(request);
        *self.connect_count.lock().unwrap() += 1;
        let incoming = self
            .incoming
            .lock()
            .unwrap()
            .take()
            .expect("one connection per fake transport");
        Ok(RealtimeConnection {
            outbound: Box::new(FakeSink {
                sent: self.sent.clone(),
            }),
            inbound: incoming,
        })
    }
}

#[async_trait]
impl RealtimeSink for FakeSink {
    async fn ping(&mut self, _payload: bytes::Bytes) -> Result<(), RealtimeError> {
        Err(RealtimeError::InvalidInput {
            message: "test transport does not support explicit WebSocket Ping frames".into(),
        })
    }

    fn abort(&mut self) {
        // The test transport releases its local state when dropped.
    }

    async fn send(&mut self, frame: RealtimeFrame) -> Result<(), RealtimeError> {
        self.sent.lock().unwrap().push(frame);
        Ok(())
    }

    async fn close(&mut self, _close: RealtimeClose) -> Result<(), RealtimeError> {
        Ok(())
    }
}

pub fn transport(transport: Arc<FakeTransport>) -> Arc<dyn RealtimeTransport> {
    transport
}
