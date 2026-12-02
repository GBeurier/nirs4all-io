// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

fn source(name: &str, value: &str) -> InMemorySource {
    InMemorySource {
        name: name.into(),
        payload: SourcePayload::Bytes(format!("x; y\n{value};1.5\n").into_bytes()),
    }
}

#[test]
fn exact_metacharacter_names_win_and_ambiguous_exact_names_refuse() {
    let sources = vec![source("run[2]/x.csv", "0.1"), source("run2/x.csv", "7.1")];
    let selected = resolve_inputs_mem(&json!("run[2]/x.csv"), &sources).unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].name, "run[2]/x.csv");
    let duplicate = vec![source("*.csv", "0.1"), source("*.csv", "7.1")];
    assert!(resolve_inputs_mem(&json!("*.csv"), &duplicate)
        .err()
        .unwrap()
        .message
        .contains("ambiguous"));
}

#[test]
fn genuine_patterns_keep_order_and_name_deduplication() {
    let sources = vec![source("b.csv", "0.2"), source("a.csv", "0.1")];
    let selected = resolve_inputs_mem(&json!(["b.csv", "*.csv", "a.csv"]), &sources).unwrap();
    assert_eq!(
        selected.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        vec!["b.csv", "a.csv"]
    );
    let literal = vec![source("*.csv", "0.1"), source("a.csv", "7.1")];
    assert_eq!(
        resolve_inputs_mem(&json!("*.csv"), &literal).unwrap().len(),
        1
    );
}

#[test]
fn public_memory_source_and_variation_select_literal_payloads() {
    let spec = DatasetSpec::from_value(&json!({"params":{"delimiter":";"},"sources":[{
        "id":"x","role":"features","input":"main.csv",
        "variations":[{"name":"filtered","input":"run[2]/x.csv"}]
    }]}))
    .unwrap();
    let sources = vec![
        source("main.csv", "0.5"),
        source("run[2]/x.csv", "0.1"),
        source("run2/x.csv", "7.1"),
    ];
    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
    let block = &assembled.blocks["train"];
    assert_eq!(block.x[0].data[0].to_bits(), 0.5_f64.to_bits());
    assert_eq!(block.processings[0][0].0, "filtered");
    assert_eq!(
        block.processings[0][0].1.data[0].to_bits(),
        0.1_f64.to_bits()
    );
    assert_eq!(block.x[0].n_rows, 1);
}
