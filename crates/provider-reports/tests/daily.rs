use futures::executor::block_on;
use lingxi_provider_reports::{google, openrouter, Error, GoogleApi};
use serde_json::json;
use std::future::ready;

const MIDNIGHT: u64 = 1_735_776_000;
#[test]
fn openrouter_reads_only_selected_hash_and_completed_dates() {
    let hash = "a".repeat(64);
    let report = block_on(openrouter(Some(&hash), MIDNIGHT + 600, |url| {
        assert_eq!(url.query(), Some(format!("api_key_hash={hash}").as_str()));
        ready(Ok(json!({"data":[
            {"date":"2025-01-01","prompt_tokens":61,"completion_tokens":17,"cached_tokens":31},
            {"date":"2025-01-01","prompt_tokens":40,"completion_tokens":3,"cached_tokens":0},
            {"date":"2025-01-02","prompt_tokens":2,"completion_tokens":1}
        ]})))
    }))
    .unwrap();
    assert_eq!(
        (report.from, report.until),
        (MIDNIGHT - 30 * 86_400, MIDNIGHT)
    );
    assert_eq!(report.days.len(), 1);
    let row = &report.days[0];
    assert_eq!(
        (row.input, row.output, row.cache_read, row.cache_write),
        (Some(101), Some(20), Some(31), None)
    );
    assert_eq!(
        block_on(openrouter(Some("not-a-hash"), MIDNIGHT, |_| async {
            panic!("invalid selector reached transport")
        }))
        .unwrap_err(),
        Error::InvalidReport
    );
}
#[test]
fn monitoring_aligns_days_and_combines_independent_directions() {
    let metric = "aiplatform.googleapis.com/publisher/online_serving/token_count";
    let sample = |direction: &str, start: &str, end: &str, count: &str| json!({"metric":{"type":metric,"labels":{"type":direction}},"points":[{"interval":{"startTime":start,"endTime":end},"value":{"int64Value":count}}]});
    let mut urls = Vec::new();
    let report=block_on(google(GoogleApi::Vertex,"project-1",MIDNIGHT+121, |url|{
        let params: std::collections::HashMap<_,_>=url.query_pairs().into_owned().collect();
        assert_eq!(params["aggregation.perSeriesAligner"],"ALIGN_SUM");
        assert!(params["filter"].contains("project-1"));
        urls.push(params["aggregation.alignmentPeriod"].clone());
        ready(Ok(if urls.len()==1 {
            json!({"timeSeries":[sample("input","2024-12-31T23:59:30Z","2025-01-01T00:00:30Z","61"),sample("output","2025-01-01T09:01:00Z","2025-01-01T09:02:00Z","17")]})
        } else { json!({"timeSeries":[sample("output","2025-01-02T00:00:00Z","2025-01-02T00:02:00Z","3")]}) }))
    })).unwrap();
    assert_eq!(urls, ["86400s", "120s"]);
    assert_eq!(
        (report.days[0].input, report.days[0].output),
        (Some(61), Some(17))
    );
    assert_eq!(
        (report.days[1].input, report.days[1].output),
        (None, Some(3))
    );
    assert_eq!(report.until, MIDNIGHT + 120);
}
