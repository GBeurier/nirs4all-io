// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::super::testing::{codes, rows, target};
use super::*;

fn columns(columns: &[(&str, &[&str])]) -> IndexMap<String, Column> {
    let columns = columns.iter();
    columns
        .map(|(name, cells)| ((*name).to_owned(), Column::Text(codes(cells))))
        .collect()
}

#[test]
fn a_column_with_another_value_in_each_row_names_the_samples() {
    let mut metadata = columns(&[
        ("leaf", &["l1", "l1", "l2"]),
        ("empty", &["a", "", "b"]),
        ("partition", &["p", "q", "r"]),
        ("io.row", &["1", "2", "3"]),
        ("site", &["A", "B", "A"]),
    ]);
    let scans = [
        Cell::Number(1.0, true),
        Cell::Number(2.0, false),
        Cell::Text("x".into()),
    ];
    metadata.insert("scan".into(), Column::Mixed(scans.into()));
    let named = |identity: &[&str]| {
        let mut metadata = metadata.clone();
        let identity = identity.iter().map(|name| (*name).to_owned());
        let identity = identity.collect::<Vec<_>>();
        let (names, reserved) = name_samples(&mut metadata, &identity, 3);
        assert_eq!(reserved, ["partition", "io.row"]);
        let left = metadata.keys().collect::<Vec<_>>();
        assert_eq!(left, ["leaf", "empty", "site", "scan"]);
        names
    };
    let scans = named(&["other", "leaf", "empty", "scan"]);
    assert_eq!(scans.unwrap(), ["1", "2", "x"]);
    assert_eq!(named(&["partition"]).unwrap(), ["p", "q", "r"]);
    assert_eq!(named(&["leaf"]), None);
}

fn data() -> Dataset {
    let partitions = ["train", "train", "test", "test"];
    let mut data = rows(&["a", "b", "c", "d"], &partitions);
    let sites = Column::Numbers(vec![1.0, 2.0, 2.0, 2.0].into(), true);
    data.metadata = columns(&[("lot", &["l", "", "m", "l"])]);
    data.metadata.insert("site".into(), sites);
    data
}

#[test]
fn a_selector_combines_its_conditions_in_row_order() {
    let data = data();
    let found = |selector: Value| {
        let selector = Selector::read(&selector)?;
        data.rows_where(&selector)
    };
    let every = json!({"sample": ["d", "c", "b"], "site": 2, "partition": "test"});
    assert_eq!(found(every), Ok(vec![2, 3]));
    for (selector, rows) in [
        (json!({}), vec![0, 1, 2, 3]),
        (json!({"partition": "all", "sample": "b"}), vec![1]),
        (json!({"partition": ["train", "val"]}), vec![0, 1]),
        (json!({"site": ">= 2"}), vec![1, 2, 3]),
        (json!({"site": "<2"}), vec![0]),
        (json!({"site": "!=2"}), vec![0]),
        (json!({"site": "..1.5"}), vec![0]),
        (json!({"site": [1.0, 3]}), vec![0]),
        (json!({"lot": "l"}), vec![0, 3]),
        (json!({"lot": null}), vec![1]),
        (json!({"lot": ["m", null]}), vec![1, 2]),
        // A comparison is for numbers.
        (json!({"lot": ">=1"}), vec![]),
    ] {
        assert_eq!(found(selector.clone()), Ok(rows), "{selector}");
    }
    let unknown = found(json!({"absent": 1})).unwrap_err();
    assert!(unknown.starts_with("Unknown selector 'absent'."));
    let unknown = found(json!({"sample": ["a", "z"]})).unwrap_err();
    assert_eq!(unknown, "The dataset has no sample 'z'");
    assert!(found(json!("a")).is_err());
}

#[test]
fn a_summary_says_what_the_dataset_is() {
    let mut data = data();
    assert_eq!(data.summary()["targets"], Value::Null);
    data.target = target(vec![Column::of_numbers(vec![1.0; 4])]);
    let expected = json!({
        "name": "test", "samples": 4, "partitions": {"train": 2, "test": 2},
        "sources": [{"name": "x", "columns": 1}], "targets": ["y0"],
        "metadata": ["lot", "site"],
    });
    assert_eq!(data.summary(), expected);
    let row = data.metadata_row(1).collect::<Vec<_>>();
    assert_eq!(row, [("lot", None), ("site", Some("2".to_owned()))]);
}
