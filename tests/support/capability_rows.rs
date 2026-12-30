//! Shared row schema and evidence checks. Each catalog supplies its own
//! strict matrix envelope, evidence date policy and first-party hosts.
use super::{allowed_host, check_evidence_date, Matrix};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub category: String,
    pub scope: String,
    pub endpoint: String,
    pub description: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub url: String,
    pub evidence_date: String,
    pub section: String,
    pub note: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub profile: String,
    pub provider_id: String,
    pub catalog_path: String,
    pub operation_ids: Vec<String>,
    pub models: Vec<Model>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub model_id: String,
    pub evidence_date: String,
    pub live_validation: String,
    pub account_region_validation: String,
    pub availability: Availability,
    pub cells: BTreeMap<String, Cell>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Availability {
    pub state: String,
    pub source_ids: Vec<String>,
    pub note: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub status: Status,
    pub source_ids: Vec<String>,
    pub basis: String,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Supported,
    Unsupported,
    Unknown,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Service {
    pub profile: String,
    pub operation_id: String,
    pub evidence_date: String,
    pub live_validation: String,
    pub account_region_validation: String,
    pub cell: Cell,
}

pub fn model<'a>(matrix: &'a Matrix, profile: &str, id: &str) -> &'a Model {
    matrix
        .profiles
        .iter()
        .find(|row| row.profile == profile)
        .unwrap()
        .models
        .iter()
        .find(|row| row.model_id == id)
        .unwrap()
}

pub fn status(matrix: &Matrix, profile: &str, id: &str, operation: &str) -> Status {
    model(matrix, profile, id).cells[operation].status
}

pub fn check_sources(matrix: &Matrix, profile: &str, ids: &[String], used: &mut BTreeSet<String>) {
    assert!(
        !ids.is_empty(),
        "even Unknown needs a reviewed source context"
    );
    let unique: BTreeSet<_> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len());
    for id in ids {
        let source = matrix.sources.get(id).expect("dangling source reference");
        let url = url::Url::parse(&source.url).expect("source must be a URL");
        assert_eq!(url.scheme(), "https");
        let allowed = allowed_host(profile, &url);
        assert!(
            allowed,
            "source must be first-party for {profile}: {}",
            source.url
        );
        check_evidence_date(matrix, &source.evidence_date);
        assert!(!source.section.trim().is_empty());
        if let Some(note) = &source.note {
            assert!(!note.trim().is_empty());
        }
        used.insert(id.clone());
    }
}

pub fn check_cell(matrix: &Matrix, profile: &str, cell: &Cell, used: &mut BTreeSet<String>) {
    check_sources(matrix, profile, &cell.source_ids, used);
    assert!(matrix.basis_definitions.contains_key(&cell.basis));
    match cell.status {
        Status::Unknown => assert_eq!(cell.basis, "not_established"),
        Status::Unsupported => assert_eq!(cell.basis, "explicit_limitation"),
        Status::Supported => assert!(matches!(
            cell.basis.as_str(),
            "explicit_support" | "documented_family" | "documented_alias"
        )),
    }
    if let Some(note) = &cell.note {
        assert!(!note.trim().is_empty());
    }
}

pub fn check_profiles(matrix: &Matrix) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut used_sources = BTreeSet::new();
    let mut used_operations = BTreeSet::new();
    for profile in &matrix.profiles {
        for row in &profile.models {
            check_evidence_date(matrix, &row.evidence_date);
            assert_eq!(row.live_validation, "not_run");
            assert_eq!(row.account_region_validation, "unknown");
            assert!(matches!(
                row.availability.state.as_str(),
                "unknown" | "documented" | "restricted" | "deprecated" | "shut_down"
            ));
            assert!(!row.availability.note.trim().is_empty());
            check_sources(
                matrix,
                &profile.profile,
                &row.availability.source_ids,
                &mut used_sources,
            );
            for (operation, cell) in &row.cells {
                used_operations.insert(operation.clone());
                check_cell(matrix, &profile.profile, cell, &mut used_sources);
            }
        }
    }
    (used_sources, used_operations)
}

pub fn check_services(
    matrix: &Matrix,
    mut used_sources: BTreeSet<String>,
    mut used_operations: BTreeSet<String>,
) {
    let mut services = BTreeSet::new();
    for service in &matrix.services {
        assert!(services.insert((&service.profile, &service.operation_id)));
        assert!(service
            .operation_id
            .starts_with(&format!("{}.", service.profile)));
        assert_eq!(matrix.operations[&service.operation_id].scope, "service");
        check_evidence_date(matrix, &service.evidence_date);
        assert_eq!(service.live_validation, "not_run");
        assert_eq!(service.account_region_validation, "unknown");
        check_cell(matrix, &service.profile, &service.cell, &mut used_sources);
        used_operations.insert(service.operation_id.clone());
    }
    assert_eq!(used_sources, matrix.sources.keys().cloned().collect());
    assert_eq!(used_operations, matrix.operations.keys().cloned().collect());
    for operation in matrix.operations.values() {
        assert!(!operation.endpoint.is_empty());
        assert!(!operation.description.is_empty());
    }
}
