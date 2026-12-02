//! Provider-owned UTC daily token reports. Callers supply a bounded authenticated GET.
#![forbid(unsafe_code)]
use jiff::{civil::Date, Timestamp};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use url::Url;

const DAY: u64 = 86_400;
const MAX_COUNT: u64 = (1 << 53) - 1;
pub const OPENROUTER_ACTIVITY: &str = "https://openrouter.ai/api/v1/activity";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    AccessDenied,
    Unavailable,
    InvalidReport,
}

#[derive(Debug, Default, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Day {
    pub day: String,
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cache_read: Option<u64>,
    pub cache_write: Option<u64>,
}

#[derive(Debug)]
pub struct Report {
    /// Inclusive start and exclusive end of the queried interval, in UTC seconds.
    pub from: u64,
    pub until: u64,
    pub days: Vec<Day>,
}

fn utc(time: u64) -> Result<Timestamp, Error> {
    Timestamp::from_second(i64::try_from(time).map_err(|_| Error::InvalidReport)?)
        .map_err(|_| Error::InvalidReport)
}
fn date(time: u64) -> Result<String, Error> {
    Ok(utc(time)?.strftime("%F").to_string())
}
fn add(total: &mut Option<u64>, count: u64) -> Result<(), Error> {
    *total = Some(
        total
            .unwrap_or(0)
            .checked_add(count)
            .filter(|n| *n <= MAX_COUNT)
            .ok_or(Error::InvalidReport)?,
    );
    Ok(())
}

/// OpenRouter returns thirty completed UTC dates. A management key can be scoped
/// to a single workspace, so an unfiltered result belongs to that credential's scope.
pub async fn openrouter<F, Fut>(hash: Option<&str>, now: u64, mut get: F) -> Result<Report, Error>
where
    F: FnMut(Url) -> Fut,
    Fut: Future<Output = Result<Value, Error>>,
{
    let mut url = Url::parse(OPENROUTER_ACTIVITY).expect("constant URL");
    if let Some(hash) = hash {
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::InvalidReport);
        }
        url.query_pairs_mut().append_pair("api_key_hash", hash);
    }
    let until = now / DAY * DAY;
    let from = until.saturating_sub(30 * DAY);
    let first = date(from)?;
    let end = date(until)?;
    let body = get(url).await?;
    let rows = body["data"].as_array().ok_or(Error::InvalidReport)?;
    let mut days = BTreeMap::new();
    let mut missing_reads = HashSet::new();
    for row in rows {
        let raw = row["date"].as_str().ok_or(Error::InvalidReport)?;
        let day = raw
            .parse::<Date>()
            .map_err(|_| Error::InvalidReport)?
            .to_string();
        if day < first || day >= end {
            continue;
        }
        let entry = days.entry(day.clone()).or_insert_with(|| Day {
            day: day.clone(),
            ..Day::default()
        });
        let input = row["prompt_tokens"].as_u64().ok_or(Error::InvalidReport)?;
        add(&mut entry.input, input)?;
        add(
            &mut entry.output,
            row["completion_tokens"]
                .as_u64()
                .ok_or(Error::InvalidReport)?,
        )?;
        if row["cached_tokens"].is_null() {
            missing_reads.insert(day);
        } else {
            let n = row["cached_tokens"]
                .as_u64()
                .filter(|n| *n <= input)
                .ok_or(Error::InvalidReport)?;
            add(&mut entry.cache_read, n)?;
        }
    }
    for id in missing_reads {
        if let Some(day) = days.get_mut(&id) {
            day.cache_read = None;
        }
    }
    Ok(Report {
        from,
        until,
        days: days.into_values().collect(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoogleApi {
    Gemini,
    Vertex,
}

/// Ask Monitoring to sum its DELTA metrics. End full-day queries at midnight
/// and query today's completed UTC minutes separately so alignment is stable.
pub async fn google<F, Fut>(
    api: GoogleApi,
    project: &str,
    now: u64,
    mut get: F,
) -> Result<Report, Error>
where
    F: FnMut(Url) -> Fut,
    Fut: Future<Output = Result<Value, Error>>,
{
    if project.is_empty()
        || project.len() > 200
        || !project
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        return Err(Error::InvalidReport);
    }
    let until = now / 60 * 60;
    let midnight = now / DAY * DAY;
    let from = midnight.saturating_sub(29 * DAY);
    let (metric, resource) = match api {
        GoogleApi::Gemini => (
            "generativelanguage.googleapis.com/generate_content_usage_output_token_count",
            "generativelanguage.googleapis.com/Location",
        ),
        GoogleApi::Vertex => (
            "aiplatform.googleapis.com/publisher/online_serving/token_count",
            "aiplatform.googleapis.com/PublisherModel",
        ),
    };
    let mut days = BTreeMap::new();
    for (start, end, align) in [(from, midnight, DAY), (midnight, until, until - midnight)] {
        if end <= start {
            continue;
        }
        let mut url =
            Url::parse("https://monitoring.googleapis.com/v3/projects/").expect("constant URL");
        url.path_segments_mut()
            .expect("constant base")
            .pop_if_empty()
            .push(project)
            .push("timeSeries");
        url.query_pairs_mut().append_pair("filter", &format!("metric.type = \"{metric}\" AND resource.type = \"{resource}\" AND resource.labels.resource_container = \"{project}\""))
            .append_pair("interval.startTime", &utc(start)?.to_string())
            .append_pair("interval.endTime", &utc(end)?.to_string())
            .append_pair("aggregation.alignmentPeriod", &format!("{align}s"))
            .append_pair("aggregation.perSeriesAligner", "ALIGN_SUM")
            .append_pair("view","FULL").append_pair("pageSize","1000");
        let mut page = url.clone();
        let mut seen = HashSet::new();
        loop {
            let body = get(page).await?;
            if !body.is_object()
                || ["executionErrors", "unreachable"]
                    .iter()
                    .any(|k| body[*k].as_array().is_some_and(|a| !a.is_empty()))
            {
                return Err(Error::InvalidReport);
            }
            if let Some(series) = body.get("timeSeries") {
                for series in series.as_array().ok_or(Error::InvalidReport)? {
                    if series.pointer("/metric/type").and_then(Value::as_str) != Some(metric) {
                        return Err(Error::InvalidReport);
                    }
                    let direction = if api == GoogleApi::Vertex {
                        series
                            .pointer("/metric/labels/type")
                            .and_then(Value::as_str)
                            .ok_or(Error::InvalidReport)?
                    } else {
                        "output"
                    };
                    for point in series["points"].as_array().ok_or(Error::InvalidReport)? {
                        let timestamp: Timestamp = point
                            .pointer("/interval/endTime")
                            .and_then(Value::as_str)
                            .ok_or(Error::InvalidReport)?
                            .parse()
                            .map_err(|_| Error::InvalidReport)?;
                        let sample_end = u64::try_from(timestamp.as_second())
                            .map_err(|_| Error::InvalidReport)?;
                        if sample_end <= start || sample_end > end {
                            continue;
                        }
                        // Monitoring labels each aligned sum by its inclusive interval end.
                        let key = date(sample_end - 1)?;
                        let row = days.entry(key.clone()).or_insert_with(|| Day {
                            day: key,
                            ..Day::default()
                        });
                        let field = match direction {
                            "input" => &mut row.input,
                            "output" => &mut row.output,
                            _ => return Err(Error::InvalidReport),
                        };
                        let value = point
                            .pointer("/value/int64Value")
                            .and_then(Value::as_str)
                            .ok_or(Error::InvalidReport)?
                            .parse()
                            .map_err(|_| Error::InvalidReport)?;
                        add(field, value)?;
                    }
                }
            }
            let Some(next) = body["nextPageToken"].as_str().filter(|s| !s.is_empty()) else {
                break;
            };
            if seen.len() >= 99 || !seen.insert(next.to_owned()) {
                return Err(Error::InvalidReport);
            }
            page = url.clone();
            page.query_pairs_mut().append_pair("pageToken", next);
        }
    }
    Ok(Report {
        from,
        until,
        days: days.into_values().collect(),
    })
}
