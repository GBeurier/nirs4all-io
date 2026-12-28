// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

#[test]
fn collected_native_columns_drive_decimal_and_explicit_axis_coordinates() {
    let table = |id: &str, mut columns: Vec<Column>, roles: Vec<(String, String)>| {
        columns.push(Column::from_cells(
            &row_idx_col(id),
            vec![Cell::Int(0), Cell::Int(1)],
        ));
        SourceTable {
            warnings: vec![],
            source_id: id.into(),
            df: Frame::from_columns(columns, "text"),
            numeric_scope: NumericScope::Uniform('.'),
            roles,
            key: None,
            partition: None,
            kind: "table".into(),
            join: None,
            signal_type: None,
            header_unit: "text".into(),
            raw_unit: None,
            raw_coordinates: None,
            variations: vec![],
            remove_rows: None,
            first_row: FirstRow::Names,
            text_metadata: vec![],
            word_features: vec![],
            findings: Map::new(),
        }
    };
    let anchor = table(
        "anchor",
        vec![Column::from_cells(
            "0",
            vec![Cell::Int(100), Cell::Int(200)],
        )],
        vec![("0".into(), "features".into())],
    );
    let bare = Column::from_cells(
        "0",
        vec![Cell::Str("10,5".into()), Cell::Str("20,5".into())],
    );
    let literal = Column::from_cells(
        "train_x__0",
        vec![Cell::Str("11.5".into()), Cell::Str("21.5".into())],
    );
    let mut mixed = table(
        "train_x",
        vec![bare, literal],
        vec![
            ("train_x__0".into(), "features".into()),
            ("0".into(), "features".into()),
        ],
    );
    mixed.numeric_scope = NumericScope::Columns(IndexMap::from([
        ("0".into(), ','),
        ("train_x__0".into(), '.'),
    ]));
    mixed.raw_coordinates = Some(IndexMap::from([
        ("0".into(), json!(900.25)),
        ("train_x__0".into(), json!(1000.5)),
    ]));
    mixed.raw_unit = Some("nm".into());
    let tables = IndexMap::from([(&anchor.source_id, &anchor), (&mixed.source_id, &mixed)]);
    let spec=DatasetSpec::from_value(&json!({"sources":[{"id":"anchor","input":"a.csv","role":"features"},{"id":"train_x","input":"b.csv","role":"features"}]})).unwrap();
    let (block, _) = assemble_block(
        &tables,
        &spec,
        &mut vec![],
        &mut vec![],
        None,
        &NumericStorageOptions::default(),
    )
    .unwrap();
    assert_eq!(block.feature_headers[1], vec!["0", "train_x__0"]);
    assert_eq!(block.x[1].data, vec![10.5, 11.5, 20.5, 21.5]);
    assert_eq!(block.x[1].validity, vec![true, true, true, true]);
    assert_eq!(
        block.feature_axes[1][0]["coordinates"],
        json!([900.25, 1000.5])
    );
    assert_eq!(block.feature_axes[1][0]["unit"], "nm");
}

fn file(name: &str, labels: &[&str], numbered: bool) -> InMemorySource {
    let columns = labels
        .iter()
        .zip([10, 20])
        .map(|(label, value)| {
            Column::from_cells(label, vec![Cell::Int(value), Cell::Int(value + 1)])
        })
        .collect();
    let mut frame = Frame::from_columns(columns, "text");
    frame.numbered = numbered;
    InMemorySource {
        name: name.into(),
        payload: SourcePayload::Frame(frame),
    }
}

#[test]
fn shared_keys_count_once_in_a_mixed_table() {
    let files = [
        file("first", &["0", "1"], true),
        file("named", &["0", "1100"], false),
        file("last", &["0", "1"], true),
    ];
    for merge in ["by_key", "concat_features"] {
        let spec = DatasetSpec::from_value(&json!({"sources": [
            {"id":"nir", "input":["first","named","last"], "role":"features", "key":"0", "merge":merge}
        ]})).unwrap();
        let data = assemble_in_memory(&spec, &files, &HashMap::new(), None).unwrap();
        assert_eq!(
            data.blocks["train"].feature_headers[0],
            ["column_1", "1100", "column_3"]
        );
    }
}

#[test]
fn separate_target_sources_share_one_set_of_names() {
    let files = [
        file("x", &["1100"], false),
        file("named", &["1"], false),
        file("bare", &["0"], true),
    ];
    let spec = DatasetSpec::from_value(&json!({"sources": [
        {"id":"x", "input":"x", "role":"features"},
        {"id":"a", "input":"named", "role":"targets", "join":{"to":"x","how":"1:1"}},
        {"id":"b", "input":"bare", "role":"targets", "join":{"to":"x","how":"1:1"}}
    ]}))
    .unwrap();
    let data = assemble_in_memory(&spec, &files, &HashMap::new(), None).unwrap();
    assert_eq!(data.blocks["train"].y_headers, ["1", "column_1"]);
}

#[test]
fn a_numbered_variation_follows_parent_positions() {
    let files = [
        file("parent", &["1", "0"], false),
        file("child", &["0", "1"], true),
    ];
    let spec = DatasetSpec::from_value(&json!({"sources": [
        {"id":"x", "input":"parent", "role":"features","variations":[{"name":"copy","input":"child"}]}
    ]})).unwrap();
    let data = assemble_in_memory(&spec, &files, &HashMap::new(), None).unwrap();
    assert_eq!(
        data.blocks["train"].processings[0][0].1.data,
        [10., 20., 11., 21.]
    );
}
