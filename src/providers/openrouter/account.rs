//! Provider-owned key balance reporting.
use crate::account::support::*;
use crate::account::*;
use async_trait::async_trait;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

const OPENROUTER_KEY: &str = "https://openrouter.ai/api/v1/key";
const OPENROUTER_CREDITS: &str = "https://openrouter.ai/api/v1/credits";

pub(crate) fn register(
    sources: &mut BTreeMap<(String, AccountIdentity), Arc<dyn AccountUsageSource>>,
) {
    sources.insert(
        ("openrouter".into(), AccountIdentity::ApiKey),
        Arc::new(OpenRouter),
    );
}

struct OpenRouter;

fn user_scope() -> AccountScope {
    AccountScope::new(AccountScopeKind::User, None)
}

fn key_scope() -> AccountScope {
    // /key returns the credential used for this request, without a canonical
    // key ID. A caller-supplied selector cannot identify that credential.
    AccountScope::new(AccountScopeKind::ApiKey, None)
}

#[async_trait]
impl AccountUsageSource for OpenRouter {
    async fn fetch(
        &self,
        context: &crate::account::AccountFetchContext<'_>,
        report: &mut crate::account::AccountReport,
    ) -> Result<(), AccountFailure> {
        let query = context.query;
        let http = context.http();
        let result = report;
        result.unsupported();
        result.balance = if query.management_credential.is_none() {
            Some(AccountMetric::CredentialRequired)
        } else {
            None
        };
        result.quota_windows = None;
        let key_details = match &query.credential {
            Some(key) => Some(
                get_json(http, OPENROUTER_KEY.into(), header_bearer(key))
                    .await
                    .and_then(parse_openrouter_key),
            ),
            None => None,
        };

        result.quota_windows = Some(match &key_details {
            Some(Ok(details)) => details
                .quota
                .clone()
                .map(|quota| AccountMetric::available(key_scope(), OPENROUTER_KEY, vec![quota]))
                .unwrap_or(AccountMetric::NotReported),
            Some(Err(reason)) => AccountMetric::Failed { reason: *reason },
            None => AccountMetric::CredentialRequired,
        });

        result.balance = Some(if let Some(key) = &query.management_credential {
            let balance = get_json(http, OPENROUTER_CREDITS.into(), header_bearer(key))
                .await
                .and_then(parse_openrouter_credits);
            field_from_result(
                balance.map(|value| vec![value]),
                user_scope(),
                OPENROUTER_CREDITS,
            )
        } else {
            AccountMetric::CredentialRequired
        });
        // Balance-only callers need no Analytics permission or additional request.
        if query.since_unix.is_some() || query.until_unix.is_some() {
            let selectors = &query.selector;
            if selectors.workspace_id.is_some()
                || selectors.project_id.is_some()
                || selectors.organization_id.is_some()
                || selectors.team_id.is_some()
            {
                result.token_usage = Some(AccountMetric::Unsupported);
                return Ok(());
            }
            let scope = match &query.selector.api_key_id {
                Some(hash) => AccountScope::new(AccountScopeKind::ApiKey, Some(hash.clone())),
                None => AccountScope::new(AccountScopeKind::Account, None),
            };
            result.token_usage = Some(match &query.management_credential {
                Some(key) => field_from_result(
                    activity(context, key).await,
                    scope,
                    lingxi_provider_reports::OPENROUTER_ACTIVITY,
                ),
                None => AccountMetric::CredentialRequired,
            });
        }
        Ok(())
    }
}

async fn activity(
    context: &AccountFetchContext<'_>,
    key: &crate::protocol::Secret<String>,
) -> Result<AccountTokenUsage, AccountFailure> {
    use lingxi_provider_reports::Error;
    let report = lingxi_provider_reports::openrouter(
        context.query.selector.api_key_id.as_deref(),
        context.fetched_at_unix,
        |url| async move {
            get_json(context.http(), url.into(), header_bearer(key))
                .await
                .map_err(|e| match e {
                    AccountFailure::Unauthorized | AccountFailure::PermissionDenied => {
                        Error::AccessDenied
                    }
                    AccountFailure::InvalidResponse => Error::InvalidReport,
                    _ => Error::Unavailable,
                })
        },
    )
    .await;
    let mut buckets = Vec::new();
    for day in report
        .map_err(|error| match error {
            Error::AccessDenied => AccountFailure::PermissionDenied,
            Error::InvalidReport => AccountFailure::InvalidResponse,
            Error::Unavailable => AccountFailure::ProviderError,
        })?
        .days
    {
        let start = parse_iso_utc(&day.day).ok_or(AccountFailure::InvalidResponse)?;
        let end = start + 86_400;
        if end > context.range.0 && start < context.range.1 {
            buckets.push(AccountTokenBucket {
                start_unix: start,
                end_unix: end,
                model: None,
                input_tokens: day.input,
                output_tokens: day.output,
                cached_input_tokens: day.cache_read,
                cache_write_tokens: day.cache_write,
                total_tokens: day
                    .input
                    .zip(day.output)
                    .and_then(|(a, b)| a.checked_add(b)),
            });
        }
    }
    Ok(AccountTokenUsage {
        lifetime_tokens: None,
        buckets,
    })
}

struct OpenRouterKeyDetails {
    quota: Option<AccountQuotaWindow>,
}

fn parse_openrouter_key(body: Value) -> Result<OpenRouterKeyDetails, AccountFailure> {
    let data = body
        .get("data")
        .and_then(Value::as_object)
        .ok_or(AccountFailure::InvalidResponse)?;
    let Some(limit) = data.get("limit").filter(|value| !value.is_null()) else {
        return Ok(OpenRouterKeyDetails { quota: None });
    };
    let limit = decimal(limit)?;
    let remaining = decimal(
        data.get("limit_remaining")
            .ok_or(AccountFailure::InvalidResponse)?,
    )?;
    let limit_text = limit.to_text();
    let remaining_text = remaining.to_text();
    let duration_mins = match data.get("limit_reset").and_then(Value::as_str) {
        Some("daily") => Some(1_440),
        Some("weekly") => Some(10_080),
        Some("monthly") | None => None,
        Some(_) => None,
    };
    let remaining_percent =
        if limit.units > 0 && remaining.units >= 0 && limit.subtract(remaining)?.units >= 0 {
            let fraction = remaining.to_f64() / limit.to_f64();
            Some(fraction * 100.0)
        } else {
            None
        };
    let quota = AccountQuotaWindow {
        name: "api_key_spend_limit".into(),
        duration_mins,
        used_percent: remaining_percent.map(|value| 100.0 - value),
        remaining_percent,
        resets_at_unix: None,
        // Money can have fractional units; these integer slots must stay empty.
        limit: None,
        used: None,
        remaining: None,
        limit_decimal: Some(limit_text),
        remaining_decimal: Some(remaining_text),
        unit: Some("USD".into()),
    };
    Ok(OpenRouterKeyDetails { quota: Some(quota) })
}

fn parse_openrouter_credits(body: Value) -> Result<AccountBalance, AccountFailure> {
    let data = body.get("data").ok_or(AccountFailure::InvalidResponse)?;
    let total = decimal(
        data.get("total_credits")
            .ok_or(AccountFailure::InvalidResponse)?,
    )?;
    let used = decimal(
        data.get("total_usage")
            .ok_or(AccountFailure::InvalidResponse)?,
    )?;
    Ok(AccountBalance {
        unit: "USD".into(),
        remaining: total.subtract(used)?.to_text(),
        total: Some(total.to_text()),
        is_available: None,
    })
}
