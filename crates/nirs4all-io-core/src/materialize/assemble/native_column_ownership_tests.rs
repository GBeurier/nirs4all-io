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
