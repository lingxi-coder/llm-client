//! Provider-neutral, executor-neutral primitives for bidirectional sessions.
//!
//! Hosts can supply a [`RealtimeTransport`] or enable the optional
//! `realtime-websocket` feature for the Rustls-backed `HttpTransport`.
//! The host runs the returned [`RealtimeDriver`] on its executor; the built-in
//! WebSocket transport specifically requires a Tokio runtime.

#[cfg(feature = "realtime-websocket")]
mod websocket;

pub(crate) mod continuous;
pub use continuous::{requires_continuous_audio, supports_agent_audio, supports_voice_interaction};
mod isolated;
pub use isolated::{
    connect_grok_audio, connect_isolated_audio, connect_isolated_audio_in, isolated_events,
    isolated_input,
};
mod audio;
pub use audio::{connect_audio_conversation, AudioRealtimeConfig, ConnectedAudioConversation};
mod normalize;
pub(crate) use normalize::{decode_json_events, normalize_json_events};

use async_trait::async_trait;
use bytes::Bytes;
use futures::{
    channel::{mpsc, oneshot},
    future::{poll_fn, select, Either},
    stream::BoxStream,
    FutureExt, Sink, SinkExt, StreamExt,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fmt,
    pin::Pin,
    sync::{Arc, Mutex, Weak},
    task::Poll,
};

const MAX_QUEUE_CAPACITY: usize = 65_536;
/// A local upper bound for one queued batch of function outputs. This is a
/// memory/latency guard, not a provider limit.
pub const MAX_REALTIME_TOOL_RESULTS: usize = 128;
/// Maximum immediately ready provider frames drained before one local input.
pub const MAX_REALTIME_INPUT_FENCE_FRAMES: usize = 1024;
/// Maximum combined size of those frames, independent of event queue capacity.
pub const MAX_REALTIME_INPUT_FENCE_BYTES: usize = 16 * 1024 * 1024;

// HttpTransport implements RealtimeTransport with this feature enabled.

/// A WebSocket-style data frame. Ping/Pong/Close stay outside provider data
/// frames: callers may request Ping through [`RealtimeSink::ping`], while the
/// concrete transport owns WebSocket framing and automatic Pong replies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealtimeFrame {
    Text(Bytes),
    Binary(Bytes),
}

impl RealtimeFrame {
    pub fn text(value: impl Into<Bytes>) -> Self {
        Self::Text(value.into())
    }

    pub fn binary(value: impl Into<Bytes>) -> Self {
        Self::Binary(value.into())
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Text(bytes) | Self::Binary(bytes) => bytes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Connection details passed to an injected transport. Header values and the
/// endpoint are intentionally omitted from `Debug` because either can contain
/// a credential.
#[derive(Clone)]
pub struct RealtimeConnectRequest {
    pub endpoint: String,
    pub headers: Vec<(String, String)>,
    pub max_frame_bytes: usize,
}

impl fmt::Debug for RealtimeConnectRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeConnectRequest")
            .field("endpoint", &"<redacted>")
            .field(
                "header_names",
                &self
                    .headers
                    .iter()
                    .map(|(name, _)| name)
                    .collect::<Vec<_>>(),
            )
            .field("max_frame_bytes", &self.max_frame_bytes)
            .finish()
    }
}

/// Bounds for the session's queues and provider frames. A queued frame is at
/// most `max_frame_bytes`, so the outbound queue has a finite upper bound of
/// `outbound_capacity * max_frame_bytes` plus channel bookkeeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealtimeLimits {
    pub outbound_capacity: usize,
    pub event_capacity: usize,
    pub max_frame_bytes: usize,
}

impl Default for RealtimeLimits {
    fn default() -> Self {
        Self {
            outbound_capacity: 8,
            event_capacity: 32,
            max_frame_bytes: 1024 * 1024,
        }
    }
}

/// A provider-agnostic audio encoding declaration. Codec implementations may
/// reject formats they do not support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealtimeAudioFormat {
    Pcm16 { sample_rate_hz: u32 },
    G711MuLaw,
    G711ALaw,
    Encoded { mime_type: String },
}

/// Events callers can enqueue. Audio should be split into small chunks by the
/// host before enqueueing so the driver can keep latency and memory bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeRole {
    System,
    User,
    Assistant,
}

/// Text and tool history owned by the host. Import never requests a response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RealtimeHistoryItem {
    Message {
        item_id: Option<String>,
        role: RealtimeRole,
        text: String,
    },
    ToolCall {
        item_id: Option<String>,
        call_id: String,
        name: String,
        arguments: Value,
    },
    ToolResult {
        item_id: Option<String>,
        call_id: String,
        name: Option<String>,
        output: Value,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeTranscriptDirection {
    Input,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeTranscriptUpdate {
    Delta,
    Replace,
}

/// Implemented adapter operations, independently of a model's availability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RealtimeCapabilities {
    pub history_import: bool,
    pub tools: bool,
    pub input_transcription: bool,
    pub output_transcription: bool,
    pub usage: bool,
    pub interruption: bool,
    pub audio_truncation: bool,
    pub session_resumption: bool,
}
impl RealtimeCapabilities {
    pub fn agent_conversation(self) -> bool {
        self.history_import
            && self.tools
            && self.input_transcription
            && self.output_transcription
            && self.interruption
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum RealtimeInput {
    ImportHistory {
        items: Vec<RealtimeHistoryItem>,
    },
    Text(String),
    Audio {
        data: Bytes,
        format: RealtimeAudioFormat,
    },
    /// One image or video frame. Provider codecs enforce their own MIME and
    /// sequencing requirements; callers retain frame capture and pacing.
    Image {
        data: Bytes,
        mime_type: String,
    },
    /// Request the server's current representation of a conversation item.
    /// Provider codecs may reject this operation when the protocol lacks it.
    RetrieveItem {
        item_id: String,
    },
    /// Remove a conversation item from provider history when supported.
    DeleteItem {
        item_id: String,
    },
    /// Truncate assistant audio and synchronize the provider transcript to
    /// the point the host has played, when supported.
    TruncateAudio {
        item_id: String,
        content_index: u32,
        audio_end_ms: u32,
    },
    CommitAudio,
    /// Clear uncommitted input audio, when the provider protocol supports it.
    ClearAudio,
    /// Finish the provider session and wait for its final lifecycle event.
    FinishSession,
    ToolResult {
        call_id: String,
        output: Value,
    },
    /// Submit several function outputs atomically as one bounded queue entry.
    /// Providers may require an explicit continuation after all outputs.
    ToolResults {
        results: Vec<RealtimeToolResult>,
    },
    /// Ask a provider to continue after submitted tool results. The host can
    /// delay this input until playback or other turn-specific work is done.
    ContinueResponse,
    Interrupt,
}

/// One caller-executed function result. `call_id` must be the ID sent by the
/// provider's function-call event; `output` is serialized by the codec.
#[derive(Debug, Clone, PartialEq)]
pub struct RealtimeToolResult {
    pub call_id: String,
    pub output: Value,
}

/// Normalized provider events. Provider details remain available in
/// `ProviderEvent` for capabilities that are not represented here yet.
#[derive(Debug, Clone, PartialEq)]
pub enum RealtimeEvent {
    SessionReady,
    /// `update` distinguishes deltas from interim snapshots. Final events
    /// carry complete text for the corresponding item.
    Transcript {
        direction: RealtimeTranscriptDirection,
        update: RealtimeTranscriptUpdate,
        text: String,
        item_id: Option<String>,
        turn_id: Option<String>,
        final_chunk: bool,
    },
    ToolCancelled {
        call_ids: Vec<String>,
    },
    Usage {
        turn_id: Option<String>,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
        total_tokens: Option<u64>,
        native: Value,
    },
    SessionResumption {
        handle: Option<String>,
        resumable: bool,
    },
    TurnStarted {
        turn_id: Option<String>,
    },
    TurnCompleted {
        turn_id: Option<String>,
        status: Option<String>,
    },
    AudioDelta {
        data: Bytes,
        format: RealtimeAudioFormat,
        item_id: Option<String>,
    },
    TextDelta {
        text: String,
        item_id: Option<String>,
        final_chunk: bool,
    },
    ToolCall {
        call_id: String,
        name: String,
        arguments: Value,
    },
    UserSpeechStarted,
    Interrupted,
    ProviderError {
        code: Option<String>,
        message: String,
    },
    ProviderEvent {
        name: String,
        native: Value,
    },
    ConnectionInterrupted {
        message: String,
    },
    Closed {
        code: u16,
        reason: String,
    },
}

/// A close frame to send through the transport. The default is a normal close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RealtimeClose {
    pub code: u16,
    pub reason: String,
}

impl RealtimeClose {
    pub fn new(code: u16, reason: impl Into<String>) -> Result<Self, RealtimeError> {
        let reason = reason.into();
        let standard_code = (1000..=1014).contains(&code) && !matches!(code, 1004..=1006);
        let application_code = (3000..=4999).contains(&code);
        if !standard_code && !application_code {
            return Err(RealtimeError::InvalidCloseCode { code });
        }
        if reason.len() > 123 {
            return Err(RealtimeError::CloseReasonTooLong {
                actual: reason.len(),
            });
        }
        Ok(Self { code, reason })
    }

    pub fn normal(reason: impl Into<String>) -> Self {
        Self {
            code: 1000,
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RealtimeError {
    #[error("realtime TLS certificate validation failed: {message}")]
    TlsCert { message: String },
    #[error("invalid realtime configuration: {message}")]
    InvalidConfig { message: String },
    #[error("invalid realtime input: {message}")]
    InvalidInput { message: String },
    #[error("realtime provider codec failed: {message}")]
    Codec { message: String },
    #[error("realtime transport failed: {message}")]
    Transport { message: String },
    #[error("realtime frame is {actual} bytes; configured maximum is {max}")]
    FrameTooLarge { actual: usize, max: usize },
    #[error("realtime outbound queue is full")]
    QueueFull,
    #[error("realtime session is closed")]
    Closed,
    #[error("realtime event receiver was dropped")]
    EventReceiverDropped,
    #[error("realtime connection ended before a local close")]
    UnexpectedRemoteClose,
    #[error("invalid WebSocket close code {code}")]
    InvalidCloseCode { code: u16 },
    #[error("WebSocket close reason is {actual} bytes; maximum is 123")]
    CloseReasonTooLong { actual: usize },
}

/// An injected bidirectional transport. Implementations own authentication,
/// TLS, WebSocket framing and ping/pong handling; they must not retry or
/// reconnect implicitly. Dropping the returned halves must release the live
/// connection promptly.
#[async_trait]
pub trait RealtimeTransport: Send + Sync + 'static {
    async fn connect(
        &self,
        request: RealtimeConnectRequest,
    ) -> Result<RealtimeConnection, RealtimeError>;
}

/// The writable half of an injected connection.
#[async_trait]
pub trait RealtimeSink: Send + 'static {
    async fn send(&mut self, frame: RealtimeFrame) -> Result<(), RealtimeError>;

    /// Send a WebSocket Ping control frame when this transport supports it.
    ///
    /// Implementations without Ping support must return an explicit error.
    /// Transports remain responsible for WebSocket Pong handling.
    async fn ping(&mut self, payload: Bytes) -> Result<(), RealtimeError>;

    /// Release local transport state without flushing pending network writes.
    /// The driver drops both connection halves immediately after this hook.
    /// Implementations must never perform a graceful close or drain here.
    fn abort(&mut self);

    async fn close(&mut self, close: RealtimeClose) -> Result<(), RealtimeError>;
}

/// Split transport connection. The incoming stream must yield one complete
/// message at a time; frames are checked against the configured size limit
/// before provider decoding.
pub struct RealtimeConnection {
    pub outbound: Box<dyn RealtimeSink>,
    pub inbound: BoxStream<'static, Result<RealtimeFrame, RealtimeError>>,
}

/// Maps provider-neutral input and raw frames to normalized realtime events.
/// `initial_frames` are sent synchronously after connecting and before the
/// session becomes visible to its caller.
pub trait RealtimeCodec: Send + Sync + 'static {
    /// Unclaimed optional features remain unavailable to generic consumers.
    /// Provider-native operations may have their own narrower contracts.
    fn capabilities(&self) -> RealtimeCapabilities {
        RealtimeCapabilities::default()
    }
    /// Some protocols resume automatically after tool outputs. Their explicit
    /// continuation is a local no-op so hosts use one result/continue flow.
    fn continuation_is_automatic(&self) -> bool {
        false
    }
    fn initial_frames(&self) -> Result<Vec<RealtimeFrame>, RealtimeError> {
        Ok(Vec::new())
    }

    fn encode(&self, input: &RealtimeInput) -> Result<Vec<RealtimeFrame>, RealtimeError>;

    /// Called after a fully encoded input passes frame bounds and is accepted
    /// by the outbound queue. This is not a provider acknowledgement. Codecs
    /// may release local lookup state already captured in the queued frames.
    /// Failed validation, a full queue, and a closed queue do not invoke it.
    fn input_queued(&self, _input: &RealtimeInput) {}

    fn decode(&self, frame: RealtimeFrame) -> Result<Vec<RealtimeEvent>, RealtimeError>;
}

enum Command {
    Frames(Vec<RealtimeFrame>),
    FencedFrames { frames: Vec<RealtimeFrame>, id: u64 },
    Close(RealtimeClose, oneshot::Sender<Result<(), RealtimeError>>),
}

/// Control and receive handles for a connected session. Run the companion
/// [`RealtimeDriver`] concurrently on the host's executor.
pub struct RealtimeSession {
    control: RealtimeControl,
    events: RealtimeEvents,
}

impl RealtimeSession {
    pub async fn connect(
        transport: &dyn RealtimeTransport,
        mut request: RealtimeConnectRequest,
        codec: Arc<dyn RealtimeCodec>,
        limits: RealtimeLimits,
    ) -> Result<(Self, RealtimeDriver), RealtimeError> {
        validate_limits(limits)?;
        request.max_frame_bytes = limits.max_frame_bytes;
        let initial = codec.initial_frames()?;
        // Validate the entire initialization before opening a remote session
        // or sending any part of its configuration.
        for frame in &initial {
            validate_frame(frame, limits.max_frame_bytes)?;
        }
        let mut connection = transport.connect(request).await?;
        for frame in initial {
            connection_send_initial(connection.outbound.as_mut(), frame).await?;
        }

        Self::from_connection(connection, codec, limits)
    }

    pub(crate) fn from_connection(
        connection: RealtimeConnection,
        codec: Arc<dyn RealtimeCodec>,
        limits: RealtimeLimits,
    ) -> Result<(Self, RealtimeDriver), RealtimeError> {
        validate_limits(limits)?;
        // futures mpsc gives every sender a private slot in addition to the
        // shared buffer. There is exactly one channel sender for each of these
        // channels, so subtract that slot to get the caller's exact limit.
        let (outbound_tx, outbound_rx) = mpsc::channel(limits.outbound_capacity - 1);
        let (event_tx, event_rx) = mpsc::channel(limits.event_capacity - 1);
        let (abort_tx, abort_rx) = oneshot::channel();
        let control = RealtimeControl {
            abort: Arc::new(Mutex::new(Some(abort_tx))),
            outbound: Arc::new(Mutex::new(outbound_tx)),
            codec: codec.clone(),
            limits,
        };
        let driver = RealtimeDriver {
            abort: Some(abort_rx),
            outbound: outbound_rx,
            events: event_tx,
            codec,
            connection,
            max_frame_bytes: limits.max_frame_bytes,
        };
        let events = RealtimeEvents {
            receiver: event_rx,
            wrong_receiver: false,
            outbound: Arc::downgrade(&control.outbound),
            abort: control.abort.clone(),
        };
        Ok((Self { control, events }, driver))
    }

    pub fn into_parts(self) -> (RealtimeControl, RealtimeEvents) {
        (self.control, self.events)
    }
}

type CloseRequest = (RealtimeClose, oneshot::Sender<Result<(), RealtimeError>>);

/// Cloneable bounded sender for one realtime session.
#[derive(Clone)]
pub struct RealtimeControl {
    abort: Arc<Mutex<Option<oneshot::Sender<CloseRequest>>>>,
    outbound: Arc<Mutex<mpsc::Sender<Command>>>,
    codec: Arc<dyn RealtimeCodec>,
    limits: RealtimeLimits,
}

impl RealtimeControl {
    pub fn capabilities(&self) -> RealtimeCapabilities {
        self.codec.capabilities()
    }
    pub fn import_history(&self, items: Vec<RealtimeHistoryItem>) -> Result<(), RealtimeError> {
        self.send(RealtimeInput::ImportHistory { items })
    }
    pub fn continue_response(&self) -> Result<(), RealtimeError> {
        self.send(RealtimeInput::ContinueResponse)
    }
    /// Cancel pending sends, discard the outbound queue, and close immediately.
    /// The driver polls this independently of provider/event backpressure.
    pub async fn abort(&self, close: RealtimeClose) -> Result<(), RealtimeError> {
        let close = RealtimeClose::new(close.code, close.reason)?;
        let (ack_tx, ack_rx) = oneshot::channel();
        {
            let mut outbound = self.outbound.lock().unwrap();
            let sender = self
                .abort
                .lock()
                .unwrap()
                .take()
                .ok_or(RealtimeError::Closed)?;
            outbound.close_channel();
            sender
                .send((close, ack_tx))
                .map_err(|_| RealtimeError::Closed)?;
        }
        ack_rx.await.map_err(|_| RealtimeError::Closed)?
    }

    /// Queue one provider-native command with the same frame and queue bounds.
    pub(crate) fn send_provider_frame(&self, frame: RealtimeFrame) -> Result<(), RealtimeError> {
        validate_frame(&frame, self.limits.max_frame_bytes)?;
        self.outbound
            .lock()
            .unwrap()
            .try_send(Command::Frames(vec![frame]))
            .map_err(|error| {
                if error.is_full() {
                    RealtimeError::QueueFull
                } else {
                    RealtimeError::Closed
                }
            })
    }

    /// Encode and enqueue one logical input without waiting. Returns
    /// [`RealtimeError::QueueFull`] when the bounded queue cannot accept it.
    pub fn send(&self, input: RealtimeInput) -> Result<(), RealtimeError> {
        self.send_inner(input, None)
    }

    /// Queue a local input behind a driver-observed inbound boundary.
    ///
    /// The driver first decodes inbound frames immediately ready at its
    /// transport stream, then sends every frame for this input. After the send
    /// succeeds it emits [`RealtimeOrderedEvent::InputSent`] on the same
    /// ordered channel as the previously decoded provider events. `id` must be
    /// unique among this session's outstanding fenced inputs. The caller must
    /// consume [`RealtimeEvents::into_ordered`] continuously, including while
    /// waiting for the marker, so provider backpressure cannot deadlock the
    /// driver. An enqueue, decode, transport, or backlog error emits no marker.
    /// The ready backlog is bounded by [`MAX_REALTIME_INPUT_FENCE_FRAMES`] and
    /// [`MAX_REALTIME_INPUT_FENCE_BYTES`]; exceeding either closes the driver.
    ///
    /// The boundary covers only frames immediately observable by the driver;
    /// it cannot order data still in flight in the network or provider. The
    /// marker confirms a local send, not provider acknowledgement or ownership
    /// of any provider event. Only audio, audio commits, and text can establish
    /// such a local input boundary.
    pub fn send_with_fence(&self, input: RealtimeInput, id: u64) -> Result<(), RealtimeError> {
        if !matches!(
            input,
            RealtimeInput::Audio { .. } | RealtimeInput::CommitAudio | RealtimeInput::Text(_)
        ) {
            return Err(RealtimeError::InvalidInput {
                message: "input fence requires audio, an audio commit, or text".into(),
            });
        }
        self.send_inner(input, Some(id))
    }

    fn send_inner(&self, input: RealtimeInput, fence_id: Option<u64>) -> Result<(), RealtimeError> {
        let mut outbound = self.outbound.lock().unwrap();
        if outbound.is_closed() {
            return Err(RealtimeError::Closed);
        }
        preflight_input(&input, self.limits.max_frame_bytes)?;
        if matches!(input, RealtimeInput::ContinueResponse)
            && self.codec.continuation_is_automatic()
        {
            return Ok(());
        }
        let frames = self.codec.encode(&input)?;
        if frames.is_empty() {
            return Err(RealtimeError::InvalidInput {
                message: "codec encoded input to no frames".into(),
            });
        }
        let mut total_bytes = 0usize;
        for frame in &frames {
            validate_frame(frame, self.limits.max_frame_bytes)?;
            total_bytes = total_bytes.saturating_add(frame.len());
        }
        if total_bytes > self.limits.max_frame_bytes {
            return Err(RealtimeError::FrameTooLarge {
                actual: total_bytes,
                max: self.limits.max_frame_bytes,
            });
        }
        let command = match fence_id {
            Some(id) => Command::FencedFrames { frames, id },
            None => Command::Frames(frames),
        };
        outbound.try_send(command).map_err(|error| {
            if error.is_full() {
                RealtimeError::QueueFull
            } else {
                RealtimeError::Closed
            }
        })?;
        self.codec.input_queued(&input);
        Ok(())
    }

    pub fn interrupt(&self) -> Result<(), RealtimeError> {
        self.send(RealtimeInput::Interrupt)
    }

    /// Close the remote connection after already queued messages are sent.
    /// This waits for the driver to perform and acknowledge the close.
    pub async fn close(&self, close: RealtimeClose) -> Result<(), RealtimeError> {
        let close = RealtimeClose::new(close.code, close.reason)?;
        let (ack_tx, ack_rx) = oneshot::channel();
        let outbound = self.outbound.clone();
        let mut command = Some(Command::Close(close, ack_tx));
        poll_fn(move |cx| {
            let mut sender = outbound.lock().unwrap();
            match Pin::new(&mut *sender).poll_ready(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(Err(_)) => Poll::Ready(Err(RealtimeError::Closed)),
                Poll::Ready(Ok(())) => {
                    let command = command.take().expect("close is queued once");
                    Poll::Ready(
                        Pin::new(&mut *sender)
                            .start_send(command)
                            .map_err(|_| RealtimeError::Closed),
                    )
                }
            }
        })
        .await?;
        ack_rx.await.map_err(|_| RealtimeError::Closed)?
    }
}

/// Bounded stream of normalized provider events.
pub struct RealtimeEvents {
    receiver: mpsc::Receiver<RealtimeOrderedEvent>,
    wrong_receiver: bool,
    // Keep only a weak handle to the sender, so the receiver does not prevent
    // normal close after the last control is dropped. The independent abort
    // signal is kept alive to cancel queued work even after that last drop.
    outbound: Weak<Mutex<mpsc::Sender<Command>>>,
    abort: Arc<Mutex<Option<oneshot::Sender<CloseRequest>>>>,
}

impl RealtimeEvents {
    pub async fn next(&mut self) -> Option<RealtimeEvent> {
        if self.wrong_receiver {
            return None;
        }
        match self.receiver.next().await? {
            RealtimeOrderedEvent::Provider(event) => Some(event),
            RealtimeOrderedEvent::InputSent { .. } => {
                self.wrong_receiver = true;
                self.receiver.close();
                // Match RealtimeControl::abort's lock order. Closing first
                // also rejects sends before the driver observes the abort.
                let outbound = self.outbound.upgrade();
                let mut outbound = outbound.as_ref().map(|sender| sender.lock().unwrap());
                if let Some(outbound) = outbound.as_mut() {
                    outbound.close_channel();
                }
                if let Some(abort) = self.abort.lock().unwrap().take() {
                    let (ack, _) = oneshot::channel();
                    let _ = abort.send((RealtimeClose::normal("ordered receiver required"), ack));
                }
                Some(RealtimeEvent::ConnectionInterrupted {
                    message: "fenced inputs require an ordered realtime event receiver".into(),
                })
            }
        }
    }

    /// Consume this receiver to observe driver-owned input fences alongside
    /// provider events, without allowing the two receiver modes to be mixed.
    pub fn into_ordered(self) -> RealtimeOrderedEvents {
        RealtimeOrderedEvents {
            receiver: self.receiver,
        }
    }
}

/// An event from the driver. Providers can produce only `Provider` values;
/// `InputSent` is generated by the local driver after a fenced send succeeds.
#[derive(Debug, Clone, PartialEq)]
pub enum RealtimeOrderedEvent {
    Provider(RealtimeEvent),
    InputSent { id: u64 },
}

/// Exclusive receiver for provider events and local input-sent markers.
pub struct RealtimeOrderedEvents {
    receiver: mpsc::Receiver<RealtimeOrderedEvent>,
}

impl RealtimeOrderedEvents {
    pub async fn next(&mut self) -> Option<RealtimeOrderedEvent> {
        self.receiver.next().await
    }
}

/// Executor-neutral pump. Poll [`RealtimeDriver::run`] on the same executor
/// that runs the host session; dropping it releases the connection immediately.
pub struct RealtimeDriver {
    abort: Option<oneshot::Receiver<CloseRequest>>,
    outbound: mpsc::Receiver<Command>,
    events: mpsc::Sender<RealtimeOrderedEvent>,
    codec: Arc<dyn RealtimeCodec>,
    connection: RealtimeConnection,
    max_frame_bytes: usize,
}

impl RealtimeDriver {
    pub async fn run(mut self) -> Result<(), RealtimeError> {
        let abort = self.abort.take().expect("driver runs once");
        let request = {
            let pump = self.run_loop().fuse();
            // Dropping all controls should keep the normal graceful-close path.
            let abort = async move {
                match abort.await {
                    Ok(request) => request,
                    Err(_) => futures::future::pending().await,
                }
            }
            .fuse();
            futures::pin_mut!(pump, abort);
            futures::select_biased! { request = abort => request, result = pump => return result }
        };
        let (close, ack) = request;
        self.outbound.close();
        while self.outbound.try_recv().is_ok() {}
        self.connection.outbound.abort();
        let _ = ack.send(Ok(()));
        let _ = self
            .events
            .try_send(RealtimeOrderedEvent::Provider(RealtimeEvent::Closed {
                code: close.code,
                reason: close.reason,
            }));
        Ok(())
    }

    async fn run_loop(&mut self) -> Result<(), RealtimeError> {
        loop {
            // Drop the unselected borrowed future before a fenced command
            // drains the same inbound stream.
            let selected = {
                let outbound = self.outbound.next().fuse();
                let inbound = self.connection.inbound.next().fuse();
                futures::pin_mut!(outbound, inbound);
                match select(outbound, inbound).await {
                    Either::Left((command, _)) => Either::Left(command),
                    Either::Right((event, _)) => Either::Right(event),
                }
            };
            match selected {
                Either::Left(Some(Command::Frames(frames))) => {
                    self.send_frames(frames).await?;
                }
                Either::Left(Some(Command::FencedFrames { frames, id })) => {
                    self.drain_ready_inbound().await?;
                    self.send_frames(frames).await?;
                    self.events
                        .send(RealtimeOrderedEvent::InputSent { id })
                        .await
                        .map_err(|_| RealtimeError::EventReceiverDropped)?;
                }
                Either::Left(Some(Command::Close(close, ack))) => {
                    let result = self.connection.outbound.close(close.clone()).await;
                    let _ = ack.send(result.clone());
                    if result.is_ok() {
                        self.emit(RealtimeEvent::Closed {
                            code: close.code,
                            reason: close.reason,
                        })
                        .await?;
                    }
                    return result;
                }
                Either::Left(None) => {
                    let close = RealtimeClose::normal("realtime control dropped");
                    self.connection.outbound.close(close.clone()).await?;
                    self.emit(RealtimeEvent::Closed {
                        code: close.code,
                        reason: close.reason,
                    })
                    .await?;
                    return Ok(());
                }
                Either::Right(event) => self.process_inbound(event).await?,
            }
        }
    }

    async fn send_frames(&mut self, frames: Vec<RealtimeFrame>) -> Result<(), RealtimeError> {
        for frame in frames {
            if let Err(error) = validate_frame(&frame, self.max_frame_bytes) {
                let _ = self
                    .emit(RealtimeEvent::ProviderError {
                        code: Some("frame_too_large".into()),
                        message: error.to_string(),
                    })
                    .await;
                return Err(error);
            }
            if let Err(error) = self.connection.outbound.send(frame).await {
                let _ = self
                    .emit(RealtimeEvent::ConnectionInterrupted {
                        message: error.to_string(),
                    })
                    .await;
                return Err(error);
            }
        }
        Ok(())
    }

    async fn drain_ready_inbound(&mut self) -> Result<(), RealtimeError> {
        let mut count = 0usize;
        let mut bytes = 0usize;
        loop {
            let Some(event) = self.connection.inbound.next().now_or_never() else {
                return Ok(());
            };
            if let Some(Ok(frame)) = &event {
                count = count.saturating_add(1);
                bytes = bytes.saturating_add(frame.len());
                if count > MAX_REALTIME_INPUT_FENCE_FRAMES || bytes > MAX_REALTIME_INPUT_FENCE_BYTES
                {
                    let error = RealtimeError::Codec {
                        message: "realtime input fence inbound backlog exceeds its limit".into(),
                    };
                    let _ = self
                        .emit(RealtimeEvent::ProviderError {
                            code: Some("input_fence_backlog_full".into()),
                            message: error.to_string(),
                        })
                        .await;
                    return Err(error);
                }
            }
            self.process_inbound(event).await?;
        }
    }

    async fn process_inbound(
        &mut self,
        incoming: Option<Result<RealtimeFrame, RealtimeError>>,
    ) -> Result<(), RealtimeError> {
        let frame = match incoming {
            Some(Ok(frame)) => frame,
            Some(Err(error)) => {
                let _ = self
                    .emit(RealtimeEvent::ConnectionInterrupted {
                        message: error.to_string(),
                    })
                    .await;
                return Err(error);
            }
            None => {
                let error = RealtimeError::UnexpectedRemoteClose;
                let _ = self
                    .emit(RealtimeEvent::ConnectionInterrupted {
                        message: error.to_string(),
                    })
                    .await;
                return Err(error);
            }
        };
        if let Err(error) = validate_frame(&frame, self.max_frame_bytes) {
            let _ = self
                .emit(RealtimeEvent::ProviderError {
                    code: Some("frame_too_large".into()),
                    message: error.to_string(),
                })
                .await;
            return Err(error);
        }
        let events = match self.codec.decode(frame) {
            Ok(events) => events,
            Err(error) => {
                let _ = self
                    .emit(RealtimeEvent::ProviderError {
                        code: Some("invalid_provider_frame".into()),
                        message: error.to_string(),
                    })
                    .await;
                return Err(error);
            }
        };
        for event in events {
            self.emit(event).await?;
        }
        Ok(())
    }

    async fn emit(&mut self, event: RealtimeEvent) -> Result<(), RealtimeError> {
        self.events
            .send(RealtimeOrderedEvent::Provider(event))
            .await
            .map_err(|_| RealtimeError::EventReceiverDropped)
    }
}

async fn connection_send_initial(
    sink: &mut dyn RealtimeSink,
    frame: RealtimeFrame,
) -> Result<(), RealtimeError> {
    sink.send(frame).await
}

pub(crate) fn validate_limits(limits: RealtimeLimits) -> Result<(), RealtimeError> {
    if limits.outbound_capacity == 0
        || limits.event_capacity == 0
        || limits.outbound_capacity > MAX_QUEUE_CAPACITY
        || limits.event_capacity > MAX_QUEUE_CAPACITY
        || limits.max_frame_bytes == 0
    {
        return Err(RealtimeError::InvalidConfig {
            message: format!(
                "queue capacities must be between 1 and {MAX_QUEUE_CAPACITY}; max_frame_bytes must be non-zero"
            ),
        });
    }
    Ok(())
}

pub(crate) fn validate_frame(frame: &RealtimeFrame, max: usize) -> Result<(), RealtimeError> {
    if frame.len() > max {
        return Err(RealtimeError::FrameTooLarge {
            actual: frame.len(),
            max,
        });
    }
    Ok(())
}

pub(crate) fn preflight_input(input: &RealtimeInput, max: usize) -> Result<(), RealtimeError> {
    let raw_len = match input {
        RealtimeInput::ImportHistory { items } => {
            if items.len() > 1024 {
                return Err(RealtimeError::InvalidInput {
                    message: "history exceeds the local limit of 1024 items".into(),
                });
            }
            serde_json::to_vec(items)
                .map_err(|error| RealtimeError::Codec {
                    message: error.to_string(),
                })?
                .len()
        }
        RealtimeInput::Text(text) => text.len(),
        RealtimeInput::Audio { data, .. } => data.len(),
        RealtimeInput::Image { data, mime_type } => data.len().saturating_add(mime_type.len()),
        RealtimeInput::RetrieveItem { item_id } | RealtimeInput::DeleteItem { item_id } => {
            item_id.len()
        }
        RealtimeInput::TruncateAudio { item_id, .. } => item_id.len(),
        RealtimeInput::ToolResult {
            call_id, output, ..
        } => call_id.len() + output.to_string().len(),
        RealtimeInput::ToolResults { results } => {
            if results.is_empty() {
                return Err(RealtimeError::InvalidInput {
                    message: "tool result batch must contain at least one result".into(),
                });
            }
            if results.len() > MAX_REALTIME_TOOL_RESULTS {
                return Err(RealtimeError::InvalidInput {
                    message: format!(
                        "tool result batch exceeds the local limit of {MAX_REALTIME_TOOL_RESULTS} results"
                    ),
                });
            }
            results.iter().fold(0usize, |total, result| {
                total
                    .saturating_add(result.call_id.len())
                    .saturating_add(result.output.to_string().len())
            })
        }
        RealtimeInput::CommitAudio
        | RealtimeInput::ClearAudio
        | RealtimeInput::FinishSession
        | RealtimeInput::ContinueResponse
        | RealtimeInput::Interrupt => 0,
    };
    if raw_len > max {
        return Err(RealtimeError::FrameTooLarge {
            actual: raw_len,
            max,
        });
    }
    Ok(())
}

#[cfg(feature = "realtime-websocket")]
pub use crate::HttpTransport;

pub(crate) struct SeededCodec {
    pub inner: Arc<dyn RealtimeCodec>,
    pub history: Vec<RealtimeFrame>,
}
impl RealtimeCodec for SeededCodec {
    fn capabilities(&self) -> RealtimeCapabilities {
        self.inner.capabilities()
    }
    fn initial_frames(&self) -> Result<Vec<RealtimeFrame>, RealtimeError> {
        let mut frames = self.inner.initial_frames()?;
        frames.extend(self.history.clone());
        Ok(frames)
    }
    fn encode(&self, input: &RealtimeInput) -> Result<Vec<RealtimeFrame>, RealtimeError> {
        self.inner.encode(input)
    }
    fn input_queued(&self, input: &RealtimeInput) {
        self.inner.input_queued(input)
    }
    fn decode(&self, frame: RealtimeFrame) -> Result<Vec<RealtimeEvent>, RealtimeError> {
        self.inner.decode(frame)
    }
}

pub(crate) fn authenticated_request(
    base_url: &str,
    path: &str,
    model: &str,
    header: &str,
    credential: crate::protocol::Secret<String>,
    limits: RealtimeLimits,
) -> Result<RealtimeConnectRequest, RealtimeError> {
    let mut endpoint = url::Url::parse(base_url).map_err(|_| RealtimeError::InvalidConfig {
        message: "invalid realtime base URL".into(),
    })?;
    if !matches!(endpoint.scheme(), "https" | "wss")
        || !endpoint.username().is_empty()
        || endpoint.password().is_some()
        || endpoint.query().is_some()
        || endpoint.fragment().is_some()
    {
        return Err(RealtimeError::InvalidConfig {
            message: "realtime base URL requires HTTPS/WSS without credentials, query or fragment"
                .into(),
        });
    }
    endpoint
        .set_scheme("wss")
        .map_err(|_| RealtimeError::InvalidConfig {
            message: "invalid realtime URL scheme".into(),
        })?;
    endpoint.set_path(&format!(
        "{}/{}",
        endpoint.path().trim_end_matches('/'),
        path
    ));
    if header == "Authorization" {
        if model.trim().is_empty() || model.contains('\0') {
            return Err(RealtimeError::InvalidConfig {
                message: "realtime model must be nonempty and NUL-free".into(),
            });
        }
        endpoint.query_pairs_mut().append_pair("model", model);
    }
    let credential = credential.expose_secret();
    if credential.is_empty()
        || credential.len() > 16384
        || credential
            .bytes()
            .any(|b| b.is_ascii_control() || b == b' ')
    {
        return Err(RealtimeError::InvalidConfig {
            message: "invalid realtime credential".into(),
        });
    }
    Ok(RealtimeConnectRequest {
        endpoint: endpoint.to_string(),
        headers: vec![(
            header.into(),
            if header == "Authorization" {
                format!("Bearer {credential}")
            } else {
                credential.clone()
            },
        )],
        max_frame_bytes: limits.max_frame_bytes,
    })
}
