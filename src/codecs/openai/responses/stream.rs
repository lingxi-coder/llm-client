//! The Responses API stream decoder.
//!
//! Every event names the output index it belongs to, so block indices come from
//! the wire rather than being synthesised.

use super::decode;
use crate::codecs::file_search_decode::FileSearchStream;
use crate::codecs::usage;
use crate::codecs::web_search_decode::{self, SearchStream};
use crate::codecs::EventDecoder;
use crate::protocol::{
    JsonPayload, JsonPayloadFragment, LlmError, LlmErrorKind, NativeExtension, ResponseId,
    StopReason, StreamEvent, ToolUseId,
};
use crate::providers::openai::computer::OpenAiComputerCall;
use crate::response_json::ResponseJson;
use crate::response_json::{text_delta, ResponseJsonScanner};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
struct StreamedFunctionCall {
    index: usize,
    id: ToolUseId,
    name: String,
    arguments_decoder: crate::response_json::ArgumentJsonDecoder,
    arguments: Vec<u16>,
}

fn finalize_function_arguments(
    call: &mut StreamedFunctionCall,
    arguments: &[u16],
    out: &mut Vec<StreamEvent>,
) -> Result<(), LlmError> {
    let finalized_fragment = JsonPayloadFragment::from_utf16_code_units(arguments.to_vec());
    let finalized = JsonPayload::parse_fragments([&finalized_fragment]).map_err(|_| {
        LlmError::InvalidRequest {
            message: "finalized function call arguments are malformed".into(),
        }
    })?;
    if let Some(remainder) = arguments.strip_prefix(call.arguments.as_slice()) {
        if !remainder.is_empty() {
            out.push(StreamEvent::ToolCallDelta {
                block: call.index,
                id: call.id.clone(),
                caller: None,
                toolset_name: None,
                name: call.name.clone(),
                arguments_fragment: JsonPayloadFragment::from_utf16_code_units(remainder.to_vec()),
                provider_id: None,
            });
        }
    } else {
        let streamed_fragment = if call.arguments.is_empty() {
            JsonPayloadFragment::from_text("{}")
        } else {
            JsonPayloadFragment::from_utf16_code_units(call.arguments.clone())
        };
        let streamed = JsonPayload::parse_fragments([&streamed_fragment]).map_err(|_| {
            LlmError::InvalidRequest {
                message: "streamed function call arguments are malformed".into(),
            }
        })?;
        if !streamed.semantically_eq(&finalized)? {
            return Err(LlmError::InvalidRequest {
                message: "finalized function call arguments conflict with streamed fragments"
                    .into(),
            });
        }
    }
    call.arguments = arguments.to_vec();
    Ok(())
}

fn parse_argument_string(
    source: &JsonPayload,
    pointer: &str,
    missing_message: &str,
    malformed_message: &str,
) -> Result<JsonPayload, LlmError> {
    let units = source
        .string_units_at(pointer)
        .ok_or_else(|| LlmError::InvalidRequest {
            message: missing_message.into(),
        })?;
    let fragment = JsonPayloadFragment::from_utf16_code_units(units);
    JsonPayload::parse_fragments([&fragment]).map_err(|_| LlmError::InvalidRequest {
        message: malformed_message.into(),
    })
}

#[derive(Debug, Default)]
pub struct ResponsesStreamDecoder {
    continuation_response: Option<JsonPayload>,
    inference: crate::codecs::inference::StreamInference,
    started: bool,
    created_response_id: Option<ResponseId>,
    native_items: std::collections::BTreeSet<usize>,
    /// Function calls learned from `output_item.added` and argument deltas.
    calls: Vec<StreamedFunctionCall>,
    /// Final computer items observed before the terminal response.
    done_computer_calls: BTreeMap<usize, OpenAiComputerCall>,
    /// Stable computer identity learned when an output item is added.
    added_computer_calls: BTreeMap<usize, (String, String)>,
    /// A computer item was observed, but only a terminal response can publish it.
    observed_computer_call: bool,
    /// The provider's usage object as sent. Kept raw so the report can be
    /// checked for self-consistency: the buckets we publish are derived by
    /// subtraction, and a saturated subtraction must not read as a measurement.
    ///
    /// This wire restates the whole object each time it reports, so the latest
    /// one wins outright; only the Anthropic wire splits its report across
    /// frames and needs a field-by-field fold.
    usage_raw: Option<Value>,
    stop: Option<StopReason>,
    saw_tool_call: bool,
    saw_refusal: bool,
    requires_action: bool,
    openai_approval_semantics: bool,
    openai_tool_search_semantics: bool,
    qwen_code_interpreter: bool,
    chatgpt_plan: bool,
    http_status: Option<u16>,
    request_id: Option<String>,
    done: bool,
    search: SearchStream,
    file_search: FileSearchStream,
}

impl EventDecoder for ResponsesStreamDecoder {
    fn continuation_response(&self) -> Option<&JsonPayload> {
        self.continuation_response.as_ref()
    }
    fn decode_frame(&mut self, frame: &[u8]) -> Result<Vec<StreamEvent>, LlmError> {
        if self.done {
            return Ok(Vec::new());
        }
        let text = std::str::from_utf8(frame).map_err(|_| LlmError::InvalidRequest {
            message: "stream frame is not valid UTF-8".to_owned(),
        })?;
        let data = text.trim();
        let mut out = Vec::new();

        // This wire ends at `response.completed` and sends no sentinel, but an
        // OpenAI-compatible gateway in front of it may append one.
        if data == "[DONE]" {
            if self.chatgpt_plan {
                return Err(LlmError::StreamInterrupted {
                    message: "ChatGPT plan stream ended without response.completed".into(),
                });
            }
            if self.observed_computer_call {
                return Err(LlmError::StreamInterrupted {
                    message: "Responses stream ended before its computer call was confirmed by a terminal response".into(),
                });
            }
            self.finish_into(&mut out);
            return Ok(out);
        }
        if data.is_empty() {
            return Ok(out);
        }
        let scanner =
            ResponseJsonScanner::parse(data.as_bytes(), "stream frame is not valid JSON")?;
        let event_type = scanner.string_at("/type").unwrap_or_default();
        if event_type == "response.failed" {
            // A terminal failure can still carry a billable partial usage
            // observation. Capture it before the error branch returns so the
            // Host can settle the attempt before surfacing the provider error.
            if let Some(source) = scanner.raw_source_at("/response/usage") {
                if let Ok(usage) = serde_json::from_str::<Value>(source) {
                    if !usage.is_null() {
                        self.usage_raw = Some(usage);
                    }
                }
            }
        }
        let error_route = match event_type {
            "response.failed" => Some((
                "/response/error",
                "/response/error/message",
                if scanner.raw_source_at("/response/error").is_some() {
                    "/response/error"
                } else {
                    "/response"
                },
                500,
            )),
            "error" if scanner.raw_source_at("/error").is_some() => Some((
                "/error",
                "/error/message",
                "/error",
                scanner
                    .number_source_at("/status")
                    .and_then(|status| status.parse::<u16>().ok())
                    .unwrap_or(500),
            )),
            "error" => Some((
                "",
                "/message",
                "",
                scanner
                    .number_source_at("/status")
                    .and_then(|status| status.parse::<u16>().ok())
                    .unwrap_or(500),
            )),
            _ => None,
        };
        if let Some((error_pointer, message_pointer, source_pointer, status)) = error_route {
            let selected_text = scanner.provider_error_text_at(message_pointer, None)?;
            let provider_text = match &selected_text {
                Some(text) => text.prefixed(&format!("{status} ")),
                None => scanner.provider_error_text_or_source_at(
                    message_pointer,
                    Some(status),
                    source_pointer,
                )?,
            };
            let body = scanner.provider_error_classification_body(
                error_pointer,
                &["message", "code", "type"],
                selected_text.as_ref(),
            );
            let retry_after = scanner
                .string_at("/headers/retry-after")
                .and_then(|value| value.parse::<f64>().ok())
                .and_then(|value| std::time::Duration::try_from_secs_f64(value).ok());
            let classified = decode::classify_error(status, &body, retry_after, false)
                .with_provider_error_text(provider_text);
            if self.chatgpt_plan {
                let envelope: Value =
                    serde_json::from_str(data).map_err(|error| LlmError::InvalidRequest {
                        message: error.to_string(),
                    })?;
                let body = if event_type == "response.failed" {
                    envelope.get("response").cloned().unwrap_or(Value::Null)
                } else if envelope.get("error").is_some() {
                    envelope
                } else {
                    serde_json::json!({"error":envelope})
                };
                return Err(LlmError::ProviderResponse {
                    status: self.http_status.unwrap_or(200),
                    request_id: self.request_id.clone(),
                    body: Box::new(body),
                    classification: classified.kind(),
                    retry_after,
                });
            }
            return Err(classified);
        }
        let root_payload = JsonPayload::parse(data).map_err(|error| LlmError::InvalidRequest {
            message: format!("Responses stream frame is invalid JSON: {error}"),
        })?;
        let mut opaque_paths = Vec::new();
        if event_type == "response.output_text.annotation.added"
            && scanner.raw_source_at("/annotation").is_some()
        {
            opaque_paths.push("/annotation".to_owned());
        }
        if event_type == "response.output_item.done"
            && matches!(
                scanner.string_at("/item/type"),
                Some("web_search_call" | "file_search_call")
            )
        {
            opaque_paths.push("/item".to_owned());
        }
        if matches!(event_type, "response.completed" | "response.incomplete") {
            for output_index in 0..scanner.array_len("/response/output").unwrap_or(0) {
                let item = format!("/response/output/{output_index}");
                match scanner.string_at(&format!("{item}/type")) {
                    Some("web_search_call" | "file_search_call") => opaque_paths.push(item),
                    Some("message") => {
                        for content_index in
                            0..scanner.array_len(&format!("{item}/content")).unwrap_or(0)
                        {
                            let annotations = format!("{item}/content/{content_index}/annotations");
                            if scanner.raw_source_at(&annotations).is_some() {
                                opaque_paths.push(annotations);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut response_json = scanner.into_response_json_with_opaque_paths(&opaque_paths)?;
        for pointer in &opaque_paths {
            let _ = response_json.take_raw_json_source_at(pointer)?;
        }
        let root = response_json.value.clone();

        if let Some(u) = root.pointer("/response/usage").filter(|v| !v.is_null()) {
            self.usage_raw = Some(u.clone());
        }

        let index = |r: &Value| {
            r.get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or_default() as usize
        };
        let delta = |r: &Value| {
            r.get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };

        self.inference.observe(&root, &mut out);
        match root.get("type").and_then(Value::as_str) {
            Some("response.output_text.annotation.added")
                if root_payload.string_at("/annotation/type").as_deref()
                    == Some("url_citation") =>
            {
                if let Some(annotation) = root_payload
                    .raw_source_at("/annotation")
                    .and_then(|source| JsonPayload::parse(&source).ok())
                {
                    self.search.emit(
                        web_search_decode::responses_annotation(
                            index(&root),
                            root.get("content_index")
                                .and_then(Value::as_u64)
                                .unwrap_or(0) as usize,
                            &annotation,
                        ),
                        &mut out,
                    );
                }
            }
            Some("response.output_item.done") => {
                let item = &root["item"];
                if item["type"] != "function_call"
                    && self.calls.iter().any(|call| call.index == index(&root))
                {
                    return Err(LlmError::InvalidRequest {
                        message: "function call type changed before output_item.done".into(),
                    });
                }
                if item["type"] == "function_call" {
                    let call = self
                        .calls
                        .iter_mut()
                        .find(|call| call.index == index(&root))
                        .ok_or_else(|| LlmError::InvalidRequest {
                            message: "completed function call has no preceding call identity"
                                .into(),
                        })?;
                    if item["call_id"].as_str() != Some(call.id.as_str())
                        || item["name"].as_str() != Some(call.name.as_str())
                    {
                        return Err(LlmError::InvalidRequest {
                            message: "function call identity changed before output_item.done"
                                .into(),
                        });
                    }
                    let arguments =
                        root_payload
                            .string_units_at("/item/arguments")
                            .ok_or_else(|| LlmError::InvalidRequest {
                                message: "completed function call has no arguments string".into(),
                            })?;
                    finalize_function_arguments(call, &arguments, &mut out)?;
                }
                if let Some((id, call_id)) = self.added_computer_calls.get(&index(&root)) {
                    if item.get("type").and_then(Value::as_str) != Some("computer_call")
                        || item.get("id").and_then(Value::as_str) != Some(id.as_str())
                        || item.get("call_id").and_then(Value::as_str) != Some(call_id.as_str())
                    {
                        return Err(LlmError::InvalidRequest {
                            message:
                                "Responses computer call identity changed before output_item.done"
                                    .into(),
                        });
                    }
                }
                if item.get("type").and_then(Value::as_str) == Some("computer_call") {
                    self.observed_computer_call = true;
                    let call = OpenAiComputerCall::from_response_item(item)?;
                    if self
                        .done_computer_calls
                        .insert(index(&root), call)
                        .is_some()
                    {
                        return Err(LlmError::InvalidRequest {
                            message:
                                "Responses stream repeated a completed computer call output index"
                                    .into(),
                        });
                    }
                }
                out.push(StreamEvent::BlockEnd {
                    block: index(&root),
                });
                let item_payload = root_payload
                    .raw_source_at("/item")
                    .and_then(|source| JsonPayload::parse(&source).ok());
                if item.get("type").and_then(Value::as_str) != Some("computer_call") {
                    if let Some(item_payload) = &item_payload {
                        self.emit_native_payload(
                            index(&root),
                            item_payload,
                            "/item",
                            &mut response_json,
                            &mut out,
                        )?;
                    } else {
                        self.emit_native(
                            index(&root),
                            item,
                            "/item",
                            &mut response_json,
                            &mut out,
                        )?;
                    }
                }
                self.saw_refusal |= decode::has_refusal(item);
                if item_payload.as_ref().is_some_and(|item| {
                    item.string_at("/type").as_deref() == Some("file_search_call")
                }) {
                    let item_source = item_payload
                        .as_ref()
                        .map(JsonPayload::as_json_source)
                        .unwrap_or("null");
                    let body = JsonPayload::parse(&format!("{{\"output\":[{item_source}]}}"))
                        .map_err(|error| LlmError::InvalidRequest {
                            message: format!("Responses output item is invalid JSON: {error}"),
                        })?;
                    self.file_search.emit_payload(&body, &mut out);
                }
                if let Some(item_payload) = item_payload
                    .as_ref()
                    .filter(|item| item.string_at("/type").as_deref() == Some("web_search_call"))
                {
                    let search = web_search_decode::responses_item(item_payload);
                    self.search.emit(search, &mut out);
                }
            }
            Some("response.created") if !self.started => {
                self.started = true;
                self.created_response_id = root
                    .pointer("/response/id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .map(ResponseId::new);
                out.push(StreamEvent::Start {
                    model: root
                        .get("response")
                        .and_then(|r| r.get("model"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    response_id: self.created_response_id.clone(),
                });
            }
            Some("response.output_item.added") => {
                let item = root.get("item").unwrap_or(&Value::Null);
                self.saw_refusal |= decode::has_refusal(item);
                if item.get("type").and_then(Value::as_str) == Some("computer_call") {
                    self.observed_computer_call = true;
                    let id = item.get("id").and_then(Value::as_str).ok_or_else(|| {
                        LlmError::InvalidRequest {
                            message: "streamed computer call has no item id".into(),
                        }
                    })?;
                    let call_id = item.get("call_id").and_then(Value::as_str).ok_or_else(|| {
                        LlmError::InvalidRequest {
                            message: "streamed computer call has no call_id".into(),
                        }
                    })?;
                    if self
                        .added_computer_calls
                        .insert(index(&root), (id.to_owned(), call_id.to_owned()))
                        .is_some()
                    {
                        return Err(LlmError::InvalidRequest {
                            message: "Responses stream repeated a computer call output index"
                                .into(),
                        });
                    }
                }
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    if self.calls.iter().any(|call| call.index == index(&root)) {
                        return Err(LlmError::InvalidRequest {
                            message: "Responses stream repeated a function call output index"
                                .into(),
                        });
                    }
                    self.saw_tool_call = true;
                    let id = ToolUseId::new(
                        item.get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    );
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    // Only this event names the call; the argument deltas that
                    // follow carry the index alone. Its arguments field is a
                    // provisional snapshot, not an additional argument delta.
                    self.calls.push(StreamedFunctionCall {
                        index: index(&root),
                        id: id.clone(),
                        name: name.clone(),
                        arguments_decoder: Default::default(),
                        arguments: Vec::new(),
                    });
                    out.push(StreamEvent::ToolCallDelta {
                        block: index(&root),
                        id,
                        caller: None,
                        toolset_name: None,
                        name,
                        arguments_fragment: JsonPayloadFragment::from_text(""),
                        provider_id: None,
                    });
                }
            }
            Some("response.output_text.delta") => {
                let text = delta(&root);
                let decoded = response_json.take_text("/delta", &text)?;
                out.push(text_delta(index(&root), decoded));
            }
            Some("response.refusal.delta" | "response.refusal.done") => {
                self.saw_refusal = true;
            }
            Some("response.content_part.added" | "response.content_part.done") => {
                self.saw_refusal |= decode::has_refusal(root.get("part").unwrap_or(&Value::Null));
            }
            Some("response.reasoning_text.delta" | "response.reasoning_summary_text.delta") => out
                .push(StreamEvent::ReasoningDelta {
                    block: index(&root),
                    text: delta(&root),
                }),
            Some(
                "response.code_interpreter_call.in_progress"
                | "response.code_interpreter_call.interpreting"
                | "response.code_interpreter_call.completed",
            ) if self.qwen_code_interpreter => {
                let source = response_json.take_raw_json_source_at("")?.ok_or_else(|| {
                    LlmError::InvalidRequest {
                        message: "Responses event source was not retained".into(),
                    }
                })?;
                out.push(StreamEvent::ProviderContent {
                    block: index(&root),
                    protocol: crate::protocol::ProtocolFamily::OpenAiResponses,
                    value: JsonPayload::parse(source).map_err(|error| {
                        LlmError::InvalidRequest {
                            message: format!("Responses event is invalid JSON: {error}"),
                        }
                    })?,
                });
            }
            Some("response.function_call_arguments.delta") => {
                let i = index(&root);
                if let Some(call) = self.calls.iter_mut().find(|call| call.index == i) {
                    let decoded = response_json.take_text("/delta", &delta(&root))?;
                    let fragment = call.arguments_decoder.push(decoded)?;
                    call.arguments
                        .extend(fragment.utf16_code_units().iter().copied());
                    out.push(StreamEvent::ToolCallDelta {
                        block: i,
                        id: call.id.clone(),
                        caller: None,
                        toolset_name: None,
                        name: call.name.clone(),
                        arguments_fragment: fragment,
                        provider_id: None,
                    });
                } else {
                    return Err(LlmError::InvalidRequest {
                        message: "tool argument delta has no preceding call identity".into(),
                    });
                }
            }
            Some("response.function_call_arguments.done") => {
                let i = index(&root);
                let arguments = root_payload.string_units_at("/arguments").ok_or_else(|| {
                    LlmError::InvalidRequest {
                        message: "finalized function call has no arguments string".into(),
                    }
                })?;
                let call = self
                    .calls
                    .iter_mut()
                    .find(|call| call.index == i)
                    .ok_or_else(|| LlmError::InvalidRequest {
                        message: "finalized function call has no preceding call identity".into(),
                    })?;
                finalize_function_arguments(call, &arguments, &mut out)?;
            }
            Some("response.completed" | "response.incomplete") => {
                let response = root.get("response").unwrap_or(&Value::Null);
                let response_payload = root_payload
                    .raw_source_at("/response")
                    .and_then(|source| JsonPayload::parse(&source).ok());
                let completed_event = root["type"] == "response.completed";
                if let (Some(created), Some(terminal)) = (
                    self.created_response_id.as_ref(),
                    response.get("id").and_then(Value::as_str),
                ) {
                    if created.as_str() != terminal {
                        return Err(LlmError::InvalidRequest {
                            message:
                                "Responses terminal response ID does not match response.created"
                                    .into(),
                        });
                    }
                }
                if self.chatgpt_plan && root["type"] == "response.incomplete" {
                    return Err(LlmError::ProviderResponse {
                        status: self.http_status.unwrap_or(200),
                        request_id: self.request_id.clone(),
                        body: Box::new(response.clone()),
                        classification: LlmErrorKind::StreamInterrupted,
                        retry_after: None,
                    });
                }
                if self.chatgpt_plan
                    && response
                        .get("status")
                        .and_then(Value::as_str)
                        .is_some_and(|status| status != "completed")
                {
                    return Err(LlmError::ProviderResponse {
                        status: self.http_status.unwrap_or(200),
                        request_id: self.request_id.clone(),
                        body: Box::new(response.clone()),
                        classification: LlmErrorKind::ProviderInternal,
                        retry_after: None,
                    });
                }
                let output = response.get("output").and_then(Value::as_array);
                if completed_event && self.observed_computer_call && output.is_none() {
                    return Err(LlmError::InvalidRequest {
                        message: "completed Responses computer call response has no output array"
                            .into(),
                    });
                }
                if let Some(items) = output {
                    if completed_event {
                        self.validate_streamed_function_calls(items)?;
                    }
                    // Some gateways publish only the final argument snapshot.
                    // Reconcile it once; never concatenate an added snapshot
                    // with the subsequent delta stream.
                    for call in &mut self.calls {
                        if items.get(call.index).is_some_and(|item| {
                            item["type"] == "function_call"
                                && item["call_id"].as_str() == Some(call.id.as_str())
                                && item["name"].as_str() == Some(call.name.as_str())
                        }) {
                            let arguments = response_payload
                                .as_ref()
                                .and_then(|payload| {
                                    payload.string_units_at(&format!(
                                        "/output/{}/arguments",
                                        call.index
                                    ))
                                })
                                .ok_or_else(|| LlmError::InvalidRequest {
                                    message: "terminal function call has no arguments string"
                                        .into(),
                                })?;
                            finalize_function_arguments(call, &arguments, &mut out)?;
                        }
                    }
                    let terminal_status = response.get("status").and_then(Value::as_str);
                    let has_computer_calls = items.iter().any(|item| {
                        item.get("type").and_then(Value::as_str) == Some("computer_call")
                    });
                    if has_computer_calls || completed_event && self.observed_computer_call {
                        let terminal_id = response
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|id| !id.is_empty());
                        if self.created_response_id.as_ref().map(ResponseId::as_str) != terminal_id
                            || terminal_id.is_none()
                        {
                            return Err(LlmError::InvalidRequest {
                                message: "Responses computer call terminal response ID does not match response.created".into(),
                            });
                        }
                        let expected_status = if completed_event {
                            "completed"
                        } else {
                            "incomplete"
                        };
                        if terminal_status != Some(expected_status) {
                            return Err(LlmError::InvalidRequest {
                                message: format!(
                                    "Responses {} event contains computer calls but response.status is {:?}",
                                    root["type"].as_str().unwrap_or("unknown terminal"),
                                    terminal_status,
                                ),
                            });
                        }
                    }
                    let completed_response =
                        completed_event && terminal_status == Some("completed");
                    let computer_calls = self.decode_terminal_computer_calls(
                        items,
                        completed_response,
                        response_payload.as_ref(),
                    )?;
                    for (output_index, item) in items.iter().enumerate() {
                        if let Some(value) = computer_calls.get(&output_index) {
                            self.saw_tool_call = true;
                            out.push(StreamEvent::Native {
                                block: output_index,
                                value: value.clone(),
                            });
                        } else if item.get("type").and_then(Value::as_str) == Some("computer_call")
                        {
                            // An incomplete terminal response remains visible
                            // as raw provider content, never as an executable
                            // typed call.
                            out.push(StreamEvent::ProviderContent {
                                block: output_index,
                                protocol: crate::protocol::ProtocolFamily::OpenAiResponses,
                                value: JsonPayload::from_generated_value(item).map_err(
                                    |error| LlmError::InvalidRequest {
                                        message: format!("cannot retain provider item: {error}"),
                                    },
                                )?,
                            });
                        } else {
                            let pointer = format!("/response/output/{output_index}");
                            if item.is_null() {
                                if let Some(payload) = root_payload
                                    .raw_source_at(&pointer)
                                    .and_then(|source| JsonPayload::parse(&source).ok())
                                {
                                    self.emit_native_payload(
                                        output_index,
                                        &payload,
                                        &pointer,
                                        &mut response_json,
                                        &mut out,
                                    )?;
                                }
                            } else {
                                self.emit_native(
                                    output_index,
                                    item,
                                    &pointer,
                                    &mut response_json,
                                    &mut out,
                                )?;
                            }
                        }
                    }
                }
                self.continuation_response = response_payload.clone();
                if let Some(response_payload) = &response_payload {
                    self.file_search.emit_payload(response_payload, &mut out);
                    let usage_payload = response_payload
                        .raw_source_at("/usage")
                        .and_then(|source| JsonPayload::parse(&source).ok());
                    self.search.emit(
                        web_search_decode::with_usage_payload(
                            web_search_decode::responses_payload(response_payload),
                            usage_payload.as_ref(),
                        ),
                        &mut out,
                    );
                }
                if let Some(u) = response.get("usage") {
                    self.usage_raw = Some(u.clone());
                }
                self.saw_refusal |= response
                    .get("output")
                    .and_then(Value::as_array)
                    .is_some_and(|items| items.iter().any(decode::has_refusal));
                self.stop = Some(decode::stop_reason_with_approval_support(
                    response,
                    self.openai_approval_semantics,
                    self.openai_tool_search_semantics,
                ));
                self.finish_into(&mut out);
            }
            // Unknown types (`response.in_progress`, `…output_text.done`, and
            // whatever is added next) are ignored.
            _ => {}
        }
        response_json.finish()?;
        Ok(out)
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, LlmError> {
        if !self.done {
            return Err(LlmError::StreamInterrupted {
                message: "provider stream ended before a terminal event".to_owned(),
            });
        }
        let mut out = Vec::new();
        self.finish_into(&mut out);
        Ok(out)
    }

    fn inference_report(&self) -> crate::protocol::InferenceReport {
        self.inference.report.clone()
    }
    fn set_response_headers(&mut self, headers: &[(String, String)]) {
        self.inference.headers(headers);
        self.request_id = headers
            .iter()
            .find(|(name, _)| {
                name.eq_ignore_ascii_case("x-request-id")
                    || name.eq_ignore_ascii_case("openai-request-id")
            })
            .map(|(_, value)| value.clone());
    }
    fn set_response_status(&mut self, status: u16) {
        self.http_status = Some(status);
    }
    fn usage_report(&self) -> crate::protocol::UsageReport {
        usage::report(
            self.usage_raw.as_ref(),
            &usage::OPENAI_RESPONSES,
            decode::usage,
            self.done,
        )
    }
}

impl ResponsesStreamDecoder {
    /// Validate the complete call batch before emitting any computer call.
    /// Earlier function-call observations must agree with the terminal items.
    fn decode_terminal_computer_calls(
        &self,
        items: &[Value],
        completed_response: bool,
        response_source: Option<&JsonPayload>,
    ) -> Result<BTreeMap<usize, NativeExtension>, LlmError> {
        let mut calls = BTreeMap::new();
        let mut call_ids = BTreeSet::new();
        for (index, item) in items.iter().enumerate() {
            match item.get("type").and_then(Value::as_str) {
                Some("function_call") => {
                    if completed_response {
                        for key in ["call_id", "name"] {
                            if item.get(key).and_then(Value::as_str).is_none() {
                                return Err(LlmError::InvalidRequest {
                                    message: format!("provider function call has no {key} string"),
                                });
                            }
                        }
                        let response_source =
                            response_source.ok_or_else(|| LlmError::InvalidRequest {
                                message: "Responses terminal source was not retained".into(),
                            })?;
                        let _ = parse_argument_string(
                            response_source,
                            &format!("/output/{index}/arguments"),
                            "provider function call has no arguments string",
                            "provider returned malformed tool arguments",
                        )?;
                    }
                    if let Some(call_id) = item.get("call_id").and_then(Value::as_str) {
                        if !call_ids.insert(call_id.to_owned()) {
                            return Err(LlmError::InvalidRequest {
                                message: "Responses output contains duplicate call_id values"
                                    .into(),
                            });
                        }
                    }
                }
                Some("computer_call") => {
                    if !self.openai_tool_search_semantics {
                        return Err(LlmError::UnsupportedCapability {
                            message: "OpenAI computer calls require the official OpenAI Responses profile".into(),
                        });
                    }
                    if let Some(call_id) = item.get("call_id").and_then(Value::as_str) {
                        if !call_ids.insert(call_id.to_owned()) {
                            return Err(LlmError::InvalidRequest {
                                message: "Responses output contains duplicate call_id values"
                                    .into(),
                            });
                        }
                    }
                    if completed_response {
                        let call = OpenAiComputerCall::from_response_item(item)?;
                        call.validate_completed_generation()?;
                        calls.insert(index, call.into_native_extension()?);
                    }
                }
                _ => {}
            }
        }
        if completed_response {
            for (index, (id, call_id)) in &self.added_computer_calls {
                let Some(item) = items.get(*index) else {
                    return Err(LlmError::InvalidRequest {
                        message: "added computer call is missing from terminal output".into(),
                    });
                };
                if item.get("type").and_then(Value::as_str) != Some("computer_call")
                    || item.get("id").and_then(Value::as_str) != Some(id.as_str())
                    || item.get("call_id").and_then(Value::as_str) != Some(call_id.as_str())
                {
                    return Err(LlmError::InvalidRequest {
                        message: "added computer call identity changed before terminal response"
                            .into(),
                    });
                }
            }
            for (index, observed) in &self.done_computer_calls {
                let Some(item) = items.get(*index) else {
                    return Err(LlmError::InvalidRequest {
                        message: "completed computer call is missing from terminal output".into(),
                    });
                };
                let terminal = OpenAiComputerCall::from_response_item(item)?;
                if observed != &terminal {
                    return Err(LlmError::InvalidRequest {
                        message: "completed computer call changed before terminal response".into(),
                    });
                }
            }
        }
        Ok(calls)
    }

    /// All completed batches must agree with the streamed identities before
    /// finalize_function_arguments reconciles the exact argument snapshots.
    fn validate_streamed_function_calls(&self, items: &[Value]) -> Result<(), LlmError> {
        let mut observed_indices = BTreeSet::new();
        for call in &self.calls {
            observed_indices.insert(call.index);
            let Some(item) = items.get(call.index) else {
                return Err(LlmError::InvalidRequest {
                    message: "Responses stream function call is missing from terminal output"
                        .into(),
                });
            };
            if item["type"] != "function_call"
                || item["call_id"].as_str() != Some(call.id.as_str())
                || item["name"].as_str() != Some(call.name.as_str())
            {
                return Err(LlmError::InvalidRequest {
                    message: "Responses stream function call identity changed before completion"
                        .into(),
                });
            }
        }
        if items.iter().enumerate().any(|(index, item)| {
            item["type"] == "function_call" && !observed_indices.contains(&index)
        }) {
            return Err(LlmError::InvalidRequest {
                message: "Responses terminal function call has no preceding stream identity".into(),
            });
        }
        Ok(())
    }

    fn emit_native_payload(
        &mut self,
        block: usize,
        item: &JsonPayload,
        pointer: &str,
        response_json: &mut crate::response_json::ResponseJson,
        out: &mut Vec<StreamEvent>,
    ) -> Result<(), LlmError> {
        let kind = item.string_at("/type").unwrap_or_default();
        if kind == "message" {
            if let Some(phase) = item.payload_at("/phase") {
                if self.native_items.insert(block) {
                    out.push(StreamEvent::ProviderContent {
                        block,
                        protocol: crate::protocol::ProtocolFamily::OpenAiResponses,
                        value: super::message_phase(phase)?,
                    });
                }
            }
            return Ok(());
        }
        self.requires_action |= self.openai_approval_semantics && kind == "mcp_approval_request"
            || self.openai_tool_search_semantics
                && kind == "tool_search_call"
                && item.string_at("/execution").as_deref() == Some("client");
        if !matches!(kind.as_str(), "message" | "function_call") && self.native_items.insert(block)
        {
            let source = response_json
                .take_raw_json_source_at(pointer)?
                .ok_or_else(|| LlmError::InvalidRequest {
                    message: "Responses native output source was not retained".into(),
                })?;
            out.push(StreamEvent::ProviderContent {
                block,
                protocol: crate::protocol::ProtocolFamily::OpenAiResponses,
                value: JsonPayload::parse(source).map_err(|error| LlmError::InvalidRequest {
                    message: format!("Responses native output is invalid JSON: {error}"),
                })?,
            });
        }
        Ok(())
    }

    fn emit_native(
        &mut self,
        block: usize,
        item: &Value,
        pointer: &str,
        response_json: &mut ResponseJson,
        out: &mut Vec<StreamEvent>,
    ) -> Result<(), LlmError> {
        if item["type"] == "message" {
            if item.get("phase").is_some() && self.native_items.insert(block) {
                let source = response_json
                    .take_raw_json_source_at(&format!("{pointer}/phase"))?
                    .ok_or_else(|| LlmError::InvalidRequest {
                        message: "Responses message phase source was not retained".into(),
                    })?;
                let phase =
                    JsonPayload::parse(source).map_err(|error| LlmError::InvalidRequest {
                        message: error.to_string(),
                    })?;
                out.push(StreamEvent::ProviderContent {
                    block,
                    protocol: crate::protocol::ProtocolFamily::OpenAiResponses,
                    value: super::message_phase(phase)?,
                });
            }
            return Ok(());
        }
        self.requires_action |= self.openai_approval_semantics
            && item["type"] == "mcp_approval_request"
            || self.openai_tool_search_semantics && decode::is_client_tool_search_call(item);
        if item.get("type").and_then(Value::as_str) == Some("computer_call") {
            return Ok(());
        }
        if item["type"]
            .as_str()
            .is_some_and(|kind| !matches!(kind, "message" | "function_call"))
            && self.native_items.insert(block)
        {
            let source = response_json
                .take_raw_json_source_at(pointer)?
                .ok_or_else(|| LlmError::InvalidRequest {
                    message: "Responses native output source was not retained".into(),
                })?;
            out.push(StreamEvent::ProviderContent {
                block,
                protocol: crate::protocol::ProtocolFamily::OpenAiResponses,
                value: JsonPayload::parse(source).map_err(|error| LlmError::InvalidRequest {
                    message: format!("Responses native output is invalid JSON: {error}"),
                })?,
            });
        }
        Ok(())
    }

    fn finish_into(&mut self, out: &mut Vec<StreamEvent>) {
        if self.done {
            return;
        }
        self.done = true;
        out.push(StreamEvent::End {
            stop_reason: if self
                .stop
                .as_ref()
                .is_some_and(|reason| *reason != StopReason::EndTurn)
            {
                self.stop.clone().unwrap()
            } else if self.requires_action {
                StopReason::Other("requires_action".into())
            } else if self.saw_tool_call {
                StopReason::ToolUse
            } else if self.saw_refusal {
                StopReason::Refusal
            } else {
                self.stop.clone().unwrap_or(StopReason::EndTurn)
            },
            usage: self.usage_report(),
            inference: self.inference.report.clone(),
        });
    }
}

#[cfg(test)]
mod utf16_stream_tests {
    use super::*;
    use crate::codecs::EventDecoder;

    #[test]
    fn failed_stream_response_keeps_exact_error_units() {
        let mut decoder = ResponsesStreamDecoder::default();
        let error = decoder
            .decode_frame(
                br#"{"type":"response.failed","response":{"error":{"code":"invalid_prompt","message":"bad\ud800"}}}"#,
            )
            .unwrap_err();
        assert!(matches!(
            error.classification_source(),
            LlmError::InvalidRequest { .. }
        ));
        let text = error.provider_error_text().unwrap();
        assert_eq!(text.display(), "500 bad�");
        assert_eq!(
            text.utf16_code_units(),
            &[53, 48, 48, 32, 98, 97, 100, 0xd800]
        );
    }

    #[test]
    fn stream_output_delta_retains_lone_units() {
        let mut decoder = ResponsesStreamDecoder::default();
        let events = decoder
            .decode_frame(
                br#"{"type":"response.output_text.delta","output_index":0,"delta":"A\ud800B"}"#,
            )
            .unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDeltaJsUtf16 { text, utf16_code_units, .. }
                if text == "A�B" && utf16_code_units == &[0x41, 0xd800, 0x42]
        )));
    }

    #[test]
    fn failed_response_retains_partial_usage_before_returning_error() {
        let mut decoder = ResponsesStreamDecoder::default();
        let error = decoder
            .decode_frame(
                br#"{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"failed"},"usage":{"input_tokens":10,"output_tokens":7,"output_tokens_details":{"reasoning_tokens":3}}}}"#,
            )
            .expect_err("failed response still surfaces its provider error");
        assert!(error.provider_error_text().is_some());

        let report = decoder.usage_report();
        assert_eq!(report.state, crate::protocol::UsageState::Partial);
        let usage = report.usage.expect("failure frame reported usage");
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 7);
        assert_eq!(usage.reasoning_tokens, 3);
    }
}

#[cfg(test)]
mod function_argument_snapshot_tests {
    use super::*;
    use serde_json::json;

    fn call(arguments: &str) -> Value {
        json!({"type":"function_call","id":"item","call_id":"call","name":"Read","arguments":arguments})
    }
    fn fragments(frames: &[Value]) -> Result<String, LlmError> {
        let mut decoder = ResponsesStreamDecoder::default();
        let mut result = String::new();
        for frame in frames {
            for event in decoder.decode_frame(&serde_json::to_vec(frame).unwrap())? {
                if let StreamEvent::ToolCallDelta {
                    arguments_fragment, ..
                } = event
                {
                    result.push_str(&String::from_utf16_lossy(
                        arguments_fragment.utf16_code_units(),
                    ));
                }
            }
        }
        Ok(result)
    }
    #[test]
    fn added_snapshot_does_not_duplicate_argument_deltas() {
        let item = call("{}");
        let frames = [
            json!({"type":"response.output_item.added","output_index":0,"item":item}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}),
            json!({"type":"response.output_item.done","output_index":0,"item":item}),
            json!({"type":"response.completed","response":{"id":"response","status":"completed","output":[item]}}),
        ];
        assert_eq!(fragments(&frames).unwrap(), "{}");
    }
    #[test]
    fn final_snapshot_without_deltas_is_emitted_once() {
        let item = call(r#"{"path":"file"}"#);
        let frames = [
            json!({"type":"response.output_item.added","output_index":0,"item":item}),
            json!({"type":"response.output_item.done","output_index":0,"item":item}),
            json!({"type":"response.completed","response":{"id":"response","status":"completed","output":[item]}}),
        ];
        assert_eq!(fragments(&frames).unwrap(), r#"{"path":"file"}"#);
    }
    #[test]
    fn final_snapshot_compares_json_values_not_object_source_order() {
        let frames = [
            json!({"type":"response.output_item.added","output_index":0,"item":call("")}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":r#"{"a":1,"b":2}"#}),
            json!({"type":"response.output_item.done","output_index":0,"item":call(r#"{"b":2,"a":1}"#)}),
        ];
        assert_eq!(fragments(&frames).unwrap(), r#"{"a":1,"b":2}"#);
    }
    #[test]
    fn final_snapshot_does_not_round_large_integer_arguments() {
        let frames = [
            json!({"type":"response.output_item.added","output_index":0,"item":call("")}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":r#"{"n":9007199254740993}"#}),
            json!({"type":"response.output_item.done","output_index":0,"item":call(r#"{"n":9007199254740992}"#)}),
        ];
        assert!(
            matches!(fragments(&frames), Err(LlmError::InvalidRequest { message }) if message.contains("conflict"))
        );
    }
    #[test]
    fn final_snapshot_cannot_change_streamed_arguments() {
        let frames = [
            json!({"type":"response.output_item.added","output_index":0,"item":call("")}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":r#"{"path":"first"}"#}),
            json!({"type":"response.output_item.done","output_index":0,"item":call(r#"{"path":"changed"}"#)}),
        ];
        assert!(
            matches!(fragments(&frames),Err(LlmError::InvalidRequest{message}) if message.contains("conflict"))
        );
    }

    #[test]
    fn ordinary_function_stream_rejects_changed_or_missing_terminal_identity() {
        let mut changed_name = call("{}");
        changed_name["name"] = json!("Write");
        let mut changed_id = call("{}");
        changed_id["call_id"] = json!("other");
        for output in [
            json!([changed_name]),
            json!([changed_id]),
            json!([{"type":"message","content":[]}]),
            json!([]),
        ] {
            let frames = [
                json!({"type":"response.output_item.added","output_index":0,"item":call("")}),
                json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}),
                json!({"type":"response.completed","response":{"status":"completed","output":output}}),
            ];
            assert!(
                matches!(fragments(&frames), Err(LlmError::InvalidRequest { .. })),
                "{output}"
            );
        }
    }

    #[test]
    fn terminal_response_cannot_switch_continuation_identity() {
        let mut decoder = ResponsesStreamDecoder::default();
        decoder
            .decode_frame(br#"{"type":"response.created","response":{"id":"first"}}"#)
            .unwrap();
        let result = decoder.decode_frame(
            br#"{"type":"response.completed","response":{"id":"second","status":"completed","output":[],"usage":{"input_tokens":4,"output_tokens":2}}}"#,
        );
        assert!(matches!(result, Err(LlmError::InvalidRequest { .. })));
        assert!(decoder.continuation_response().is_none());
        assert_eq!(decoder.usage_report().usage.unwrap().input_tokens, 4);
    }

    #[test]
    fn duplicate_function_index_is_rejected_before_another_delta() {
        let added = json!({"type":"response.output_item.added","output_index":0,"item":call("")});
        assert!(matches!(
            fragments(&[added.clone(), added]),
            Err(LlmError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn terminal_snapshot_can_fill_arguments_but_cannot_introduce_a_new_call() {
        let added = json!({"type":"response.output_item.added","output_index":0,"item":call("")});
        let terminal = json!({"type":"response.completed","response":{
            "status":"completed","output":[call(r#"{"path":"file"}"#)]
        }});
        assert_eq!(
            fragments(&[added, terminal.clone()]).unwrap(),
            r#"{"path":"file"}"#
        );
        assert!(matches!(
            fragments(&[terminal]),
            Err(LlmError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn terminal_snapshot_cannot_override_arguments_or_change_item_type() {
        for terminal in [
            json!({"type":"response.completed","response":{
                "status":"completed","output":[call(r#"{"n":9007199254740992}"#)]
            }}),
            json!({"type":"response.output_item.done","output_index":0,"item":{"type":"message"}}),
        ] {
            let frames = [
                json!({"type":"response.output_item.added","output_index":0,"item":call("")}),
                json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":r#"{"n":9007199254740993}"#}),
                terminal,
            ];
            assert!(matches!(
                fragments(&frames),
                Err(LlmError::InvalidRequest { .. })
            ));
        }
    }
}

impl ResponsesStreamDecoder {
    pub(crate) fn configured(context: &crate::codecs::CodecContext) -> Self {
        Self {
            inference: crate::codecs::inference::StreamInference::new(context),
            openai_approval_semantics:
                crate::providers::xai::responses_policy::uses_openai_approval_semantics(
                    context.profile(),
                ),
            openai_tool_search_semantics:
                crate::providers::openai::responses_policy::is_official_openai_responses_profile(
                    context.profile(),
                ),
            qwen_code_interpreter: crate::providers::qwen::hosted::supports_code_interpreter(
                context.profile(),
                context.request_model(),
            ),
            chatgpt_plan: context.profile().auth == crate::protocol::AuthStrategy::ChatGptPlan,
            ..Self::default()
        }
    }
}
