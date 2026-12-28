// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Finite provider recipes, replacement rights and checkpoint identity.
//! The caller owns the buffers and invokes its generator only after preflight.
use crate::public_dataset::{selected_rows, strings, DatasetResult};
use serde_json::{json, Value};

const RUN: &str = "nirs4all.data-provider";
const VIEW: &str = "nirs4all.data-provider-view";
const BATCH: &str = "nirs4all.provider-batches";
const TARGETS: [&str; 4] = ["y", "target_names", "target_mask", "task_type"];

pub fn provider_recipe(request: &Value) -> DatasetResult<Value> {
    for field in ["provider_id", "provider_version"] {
        if request[field]
            .as_str()
            .is_none_or(|name| name.trim().is_empty())
        {
            return Err(format!("{field} must be a non-empty string"));
        }
    }
    let base = request["base"].as_array();
    let replacements = strings(&request["replace_sources"], true)?;
    let targets = request["replace_targets"]
        .as_bool()
        .ok_or("replace_targets must be boolean")?;
    if base.is_none() && (targets || !replacements.is_empty()) {
        return Err("Replacement rules require an explicit base cohort".into());
    }
    if replacements
        .iter()
        .any(|name| !base.unwrap().iter().any(|n| n == name))
    {
        return Err("replace_sources names must exist in the fixed base".into());
    }
    let mut params = request["params"].clone();
    if !params.is_object() || !request["seed"].is_u64() || !request["context"].is_object() {
        return Err("Invalid provider parameters, seed or context".into());
    }
    if params.get("_io_assembly").is_some() {
        return Err("params._io_assembly is reserved for provider assembly provenance".into());
    }
    let mut assembly = json!({"base_fingerprint":request["base_fingerprint"],"replace_sources":replacements,"replace_targets":targets});
    if request["view"] == true {
        if base.is_none() || request["labelled"] != true {
            return Err(
                "View generation requires targets fixed in the base before CV planning".into(),
            );
        }
        if targets {
            return Err("View generation cannot replace targets after fold planning".into());
        }
        assembly["view_generation"] = json!(true);
    }
    params["_io_assembly"] = assembly;
    Ok(
        json!({"provider_id":request["provider_id"],"provider_version":request["provider_version"],"params":params,
            "seed":request["seed"],"scope":"run","finite":true,"learned":false,"context":request["context"]}),
    )
}

/// Decide which fields may be inherited. A generator may reorder all rows of its view.
pub fn provider_fields(request: &Value) -> DatasetResult<Value> {
    let fields = strings(&request["fields"], true)?;
    let supplied = |field: &str| fields.iter().any(|key| key == field);
    let allowed = [
        "sources",
        "sample_ids",
        "source_alignment",
        "groups",
        "partitions",
        "name",
    ];
    if !supplied("sample_ids")
        || fields
            .iter()
            .any(|key| !allowed.contains(&key.as_str()) && !TARGETS.contains(&key.as_str()))
    {
        return Err("Provider output requires sample_ids and only dataset fields".into());
    }
    let Some(base) = request["base"].as_array() else {
        if !supplied("sources") {
            return Err("A complete provider output requires sources when no base is given".into());
        }
        return Ok(json!([]));
    };
    if request["rows"] != request["count"] {
        return Err("Provider output sample_ids must equal the fixed base universe".into());
    }
    let assembly = &request["assembly"];
    let replacements = assembly["replace_sources"]
        .as_array()
        .ok_or("Missing replacement rules")?;
    let planned = request["planned"].as_array();
    let generated = request["sources"]
        .as_array()
        .ok_or("Provider sources must be a mapping")?;
    for name in generated {
        if planned.is_some_and(|known| !known.contains(name)) {
            return Err(format!(
                "Provider view cannot add sources after PLAN: {name}"
            ));
        }
        if base.contains(name) && !replacements.contains(name) {
            return Err(format!(
                "Replacing sources requires replace_sources: {name}"
            ));
        }
    }
    if planned.is_none() && replacements.iter().any(|name| !generated.contains(name)) {
        return Err("Provider output must supply every declared replace_sources entry".into());
    }
    if request["labelled"] == true
        && assembly["replace_targets"] != true
        && TARGETS.iter().any(|field| supplied(field))
    {
        return Err("Replacing existing targets requires replace_targets=True".into());
    }
    let mut inherit = Vec::new();
    for field in [
        "groups",
        "partitions",
        "independent_unit_ids",
        "repetition_ids",
        "metadata",
        "name",
        "source_alignment",
        "y",
        "target_names",
        "target_mask",
        "task_type",
    ] {
        if supplied(field) {
            if request["changed"].get(field) == Some(&Value::Bool(true)) {
                return Err(format!("Provider output cannot change fixed base {field}"));
            }
        } else if !(supplied("y") && matches!(field, "target_names" | "target_mask")) {
            inherit.push(field);
        }
    }
    Ok(json!(inherit))
}

pub fn provider_view(request: &Value) -> DatasetResult<Value> {
    let ids = strings(&request["sample_ids"], true)?;
    if ids.is_empty() {
        return Err("View generation requires at least one sample ID".into());
    }
    selected_rows(&strings(&request["base"], true)?, &ids)?;
    let key = &request["view_key"];
    if !key.is_null() && key.as_str().is_none_or(|key| key.trim().is_empty()) {
        return Err("view_key must be non-empty text".into());
    }
    let mut state = json!({
        "schema": VIEW, "version": if key.is_null(){1}else{2},
        "recipe":request["recipe"], "seed": request["seed"],
        "context":request["context"], "sample_ids":ids
    });
    if !key.is_null() {
        state["view_key"] = key.clone();
        let prior = &request["previous"];
        if !prior.is_null()
            && state
                .as_object()
                .unwrap()
                .iter()
                .any(|(name, v)| prior[name] != *v)
        {
            return Err("Provider view key was reused with a different request or content".into());
        }
    }
    Ok(state)
}

pub fn provider_checkpoint(request: &Value) -> DatasetResult<Value> {
    let state = &request["state"];
    let view = request["view"] == true;
    let mut fields = vec![
        "schema",
        "version",
        "recipe",
        "seed",
        "context",
        "fingerprint",
    ];
    let mut version = 1;
    if view {
        fields.extend(["sample_ids", "schema_fingerprint"]);
        strings(&state["sample_ids"], true)?;
        if let Some(key) = state.get("view_key") {
            if key.as_str().is_none_or(|s| s.trim().is_empty()) {
                return Err("Provider view checkpoint view_key must be non-empty text".into());
            }
            fields.push("view_key");
            version = 2;
        }
    }
    let schema = if view { VIEW } else { RUN };
    if state["schema"] != schema
        || state["version"] != version
        || state.as_object().is_none_or(|object| {
            object.len() != fields.len() || fields.iter().any(|&name| !object.contains_key(name))
        })
    {
        return Err(format!("Invalid {schema} checkpoint fields or version"));
    }
    if state["recipe"] != request["recipe"] {
        return Err("Provider checkpoint recipe does not match this provider".into());
    }
    if !state["seed"].is_u64() || !state["context"].is_object() {
        return Err("Invalid provider checkpoint seed or context".into());
    }
    for field in ["fingerprint", "schema_fingerprint"] {
        if let Some(v) = state.get(field) {
            if v.as_str().is_none_or(|s| {
                s.len() != 64
                    || !s
                        .bytes()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            }) {
                return Err(format!(
                    "Provider checkpoint {field} must be a SHA-256 hex digest"
                ));
            }
        }
    }
    if let Some(content) = request.get("fingerprint") {
        if *content != state["fingerprint"]
            || view
                && (request["schema"] != state["schema_fingerprint"]
                    || request["sample_ids"] != state["sample_ids"])
        {
            return Err("Provider content changed after generation".into());
        }
        if state.get("view_key").is_some() && request["previous"] != *state {
            return Err("Provider view key evidence changed after generation".into());
        }
    }
    Ok(state.clone())
}

/// Returning only the arrays would discard the meaning of an unobserved cell.
pub fn check_unmasked(sources: bool, targets: bool) -> DatasetResult<()> {
    if !sources {
        return Err("Missing sources require return_metadata=True to preserve source masks".into());
    }
    if !targets {
        return Err("Missing targets require return_metadata=True to preserve target_mask".into());
    }
    Ok(())
}

pub fn provider_batch(request: &Value) -> DatasetResult<Value> {
    let start = request["position"]
        .as_u64()
        .ok_or("Invalid checkpoint position")?;
    let size = request["batch_size"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or("batch_size must be positive")?;
    let count = request["count"]
        .as_u64()
        .filter(|n| *n >= start)
        .ok_or("Invalid checkpoint position")?;
    let drop_last = request["drop_last"]
        .as_bool()
        .ok_or("drop_last must be boolean")?;
    if start == count || drop_last && count - start < size {
        return Ok(Value::Null);
    }
    Ok(json!(start.saturating_add(size).min(count)))
}

pub fn batch_checkpoint(request: &Value) -> DatasetResult<Value> {
    let mut state = Value::Object(
        request["current"]
            .as_object()
            .ok_or("Batch state required")?
            .clone(),
    );
    if let Some(actual) = request.get("fingerprint") {
        if *actual != state["provider"]["fingerprint"] {
            return Err("Materialized provider content changed after batch creation".into());
        }
    }
    state["schema"] = json!(BATCH);
    state["version"] = json!(1);
    if let Some(saved) = request.get("saved") {
        state["position"] = saved["position"].clone();
        if *saved != state
            || saved["position"]
                .as_u64()
                .is_none_or(|p| p > state["sample_ids"].as_array().map_or(0, Vec::len) as u64)
        {
            return Err("Batch checkpoint provider or view configuration does not match".into());
        }
    }
    Ok(state)
}

/// Hash the typed cohort with the same compact, sorted encoding as replay schemas.
pub fn provider_fingerprint(value: &Value) -> DatasetResult<String> {
    use sha2::{Digest, Sha256};
    let text = crate::canonical_json::canonical_json_compact(value).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", Sha256::digest(text)))
}

/// Bind axes and types but leave the number of samples open for a view.
pub fn view_schema(mut schema: Value) -> DatasetResult<String> {
    let target = &mut schema["targets"];
    let shape = target
        .as_object_mut()
        .ok_or("Expected target declaration")?
        .remove("shape");
    target["layout"] = json!("sample_major");
    let axes = match shape.as_ref().and_then(Value::as_array) {
        Some(shape) if shape.len() == 1 => json!(["sample"]),
        Some(_) => json!(["sample", "target"]),
        None => Value::Null,
    };
    target["target_mask"] = if axes.is_null() {
        Value::Null
    } else {
        json!({"dtype":"bool","true_means":"observed"})
    };
    target["axes"] = axes;
    provider_fingerprint(&schema)
}

/// Commit a generated view or run only after checking its schema, key and any restore request.
pub fn provider_evidence(request: &Value) -> DatasetResult<Value> {
    let mut state = request["state"].clone();
    let view = state["schema"] == VIEW;
    let schema = &request["schema"];
    if !request["frozen"].is_null() && *schema != request["frozen"] {
        return Err(if view {
            "Provider view schema changed between requests"
        } else {
            "Provider PLAN schema changed after a view was generated"
        }
        .into());
    }
    if view {
        state["schema_fingerprint"] = schema.clone();
    } else {
        state["schema"] = json!(RUN);
        state["version"] = json!(1);
    }
    state["fingerprint"] = request["fingerprint"].clone();
    if !request["previous"].is_null() && request["previous"] != state {
        return Err("Provider view key was reused with a different request or content".into());
    }
    if !request["saved"].is_null() && request["saved"] != state {
        let kind = if view { "provider view" } else { "provider" };
        if view && request["saved"]["schema_fingerprint"] != *schema {
            return Err("Regenerated provider view schema does not match checkpoint".into());
        }
        return Err(format!(
            "Regenerated {kind} content does not match checkpoint fingerprint"
        ));
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generated_sources_inherit_the_row_annotations() {
        let mut request = json!({"fields":["sources","sample_ids"],"base":["nir"],"sources":["image"],"count":2,"rows":2,"assembly":{"replace_sources":[]}});
        let fields = provider_fields(&request).unwrap();
        for field in ["metadata", "independent_unit_ids", "repetition_ids"] {
            assert!(fields.as_array().unwrap().contains(&json!(field)));
        }
        request["sources"] = json!(["nir"]);
        assert!(provider_fields(&request).is_err());
    }
    #[test]
    fn a_key_fixes_the_seed_before_generation() {
        let mut request =
            json!({"sample_ids":["b","a"],"base":["a","b"],"seed":31,"view_key":"fold"});
        request["previous"] = provider_view(&request).unwrap();
        request["seed"] = json!(32);
        assert!(provider_view(&request).is_err());
    }
    #[test]
    fn checkpoint_binds_the_recipe_seed_and_fingerprint_before_generation() {
        let recipe = json!({"count":7});
        let run =
            json!({"state":{"recipe":recipe,"seed":91,"context":{}},"fingerprint":"a".repeat(64)});
        let state = provider_evidence(&run).unwrap();
        let mut check = json!({"state":state,"recipe":recipe});
        assert_eq!(provider_checkpoint(&check).unwrap(), state);
        for (field, invalid) in [
            ("version", json!(2)),
            ("extra", json!(0)),
            ("seed", json!(true)),
            ("context", json!([])),
            ("fingerprint", json!("invalid")),
        ] {
            check["state"] = state.clone();
            check["state"][field] = invalid;
            assert!(provider_checkpoint(&check).is_err());
        }
        check["state"] = state.clone();
        for other in [json!(8), json!(7.0)] {
            check["recipe"]["count"] = other;
            assert!(provider_checkpoint(&check).unwrap_err().contains("recipe"));
        }
        let mut replay = run;
        replay["saved"] = state;
        replay["fingerprint"] = json!("b".repeat(64));
        assert!(provider_evidence(&replay).is_err());
    }

    #[test]
    fn arrays_alone_require_observed_sources_and_targets() {
        assert!(check_unmasked(false, true).is_err());
        assert!(check_unmasked(true, false).is_err());
        assert!(check_unmasked(true, true).is_ok());
    }
    #[test]
    fn a_batch_of_two_drops_the_fifth_row() {
        let request = json!({"position":4,"count":5,"batch_size":2,"drop_last":true});
        assert_eq!(provider_batch(&request).unwrap(), Value::Null);
    }

    #[test]
    fn provider_batches_refuse_invalid_cursors_and_sizes() {
        let request = json!({"position":0,"count":3,"batch_size":2,"drop_last":false});
        assert_eq!(provider_batch(&request).unwrap(), 2);
        for (key, value) in [
            ("batch_size", json!(0)),
            ("position", json!(4)),
            ("drop_last", json!(1)),
        ] {
            let mut wrong = request.clone();
            wrong[key] = value;
            assert!(provider_batch(&wrong).is_err());
        }
    }

    #[test]
    fn a_view_binds_target_axes_and_mask_meaning_but_not_row_count() {
        let mut schema = json!({"sources":[],"targets":{"shape":[3,2],"dtype":"float32","target_names":["a","b"],"task_type":"regression"}});
        let expected = json!({"sources":[],"targets":{"layout":"sample_major","axes":["sample","target"],"dtype":"float32","target_names":["a","b"],"task_type":"regression","target_mask":{"dtype":"bool","true_means":"observed"}}});
        for rows in [3, 1] {
            schema["targets"]["shape"][0] = json!(rows);
            assert_eq!(
                view_schema(schema.clone()).unwrap(),
                provider_fingerprint(&expected).unwrap()
            );
        }
    }
}
