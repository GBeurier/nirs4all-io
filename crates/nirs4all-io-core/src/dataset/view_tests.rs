// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use dag_ml_data_core::frame::Frame;
use dag_ml_data_core::Matrix;
use serde_json::{json, Value};

use super::message::{column_of, read};
use super::*;
use crate::dataset::given::row_names;
use crate::dataset_item::rows_of_shapes;

/// The rows that a host declares in JSON, for matrices with these shapes.
pub(super) fn given(fields: Value, shapes: &[(usize, usize)]) -> GivenRows {
    let message = Message::from(fields);
    let columns = ["sources", "wavelengths", "feature_names", "unit"];
    let columns = columns.map(|key| (key.to_owned(), message[key].clone()));
    let sources = rows_of_shapes(columns.into_iter().collect(), shapes);
    let sources = sources.unwrap().sources.into_iter();
    let sources = sources.map(|about| GivenSource {
        about,
        numbers: None,
    });
    let labels = |name: &str| message.column(name).map(|cells| cells.texts());
    let list = |cells: &Value| column_of(cells.as_array().unwrap());
    let lists = |name: &str| message[name].as_array().cloned().unwrap_or_default();
    let folds = lists("folds").into_iter().map(|fold| GivenFold {
        id: None,
        train: list(&fold[0]),
        validation: list(&fold[1]),
        repetition: 0,
    });
    let metadata = message["metadata"].as_object().into_iter().flatten();
    let groups = match &message["groups"] {
        Value::Null => None,
        Value::String(name) => Some(GivenGroups::Column(name.clone())),
        cells => Some(GivenGroups::Rows(list(cells))),
    };
    GivenRows {
        name: message["name"].as_str().unwrap_or("array_dataset").into(),
        sources: sources.collect(),
        partitions: match &message["partitions"] {
            Value::Array(_) => GivenPartitions::Named(labels("partitions").unwrap()),
            Value::Null => GivenPartitions::default(),
            chosen => GivenPartitions::Chosen(read(chosen.clone()).unwrap()),
        },
        sample_ids: message
            .column("sample_ids")
            .map(|names| row_names(&names).unwrap()),
        numbered_rows: message["numbered_rows"] == true,
        origin_ids: labels("origin_ids"),
        unit_ids: labels("unit_ids"),
        repetition_ids: labels("repetition_ids"),
        fold_ids: labels("fold_ids"),
        targets: lists("targets").iter().map(list).collect(),
        metadata: metadata
            .map(|(name, cells)| (name.clone(), list(cells)))
            .collect(),
        copies: lists("copies")
            .iter()
            .map(|row| row.as_u64().unwrap() as u32)
            .collect(),
        folds: folds.collect(),
        task_type: message.read("task_type").unwrap(),
        identity: message
            .read::<Option<_>>("identity")
            .unwrap()
            .unwrap_or_default(),
        groups,
        independent_unit_ids: message.read("independent_unit_ids").unwrap(),
        repetition: message.read("repetition").unwrap(),
        aggregate: message.read("aggregate").unwrap(),
        ..GivenRows::default()
    }
}

pub(super) fn view_of(fields: Value, shapes: &[(usize, usize)]) -> DatasetView {
    DatasetView::new(given(fields, shapes)).unwrap().0
}

pub(super) fn change(view: &mut DatasetView, operation: &str, options: Value) -> Result<Message> {
    view.change(operation, &options.into())
}

pub(super) fn ask(view: &DatasetView, question: &str, options: Value) -> Result<Message> {
    view.ask(question, &options.into())
}

/// The cells of a list of a message.
pub(super) fn list(message: &Message, name: &str) -> Value {
    let cells = message.column(name);
    let cells = cells.unwrap_or_else(|| panic!("no list {name} in {message:?}"));
    cells.cells().map(|cell| cell.json()).collect()
}

fn indices(view: &DatasetView, kind: &str, options: Value) -> Result<Vec<usize>> {
    view.indices(kind, &options.into())
}

/// The rows of this selector.
fn chosen(view: &DatasetView, selector: Value) -> Vec<usize> {
    indices(view, "x", json!({ "selector": selector })).unwrap()
}

/// The samples of the declared repetition, with their rows.
pub(super) fn samples(view: &DatasetView) -> Value {
    let answer = ask(view, "repetitions", json!({})).unwrap();
    let group = answer.column("group").unwrap();
    let rows = |number: usize| {
        let rows =
            (0..group.len()).filter(|row| group.cell(*row) == Cell::Number(number as f64, true));
        rows.collect::<Vec<_>>()
    };
    let keys = answer.column("key").unwrap();
    let keys = keys.cells().enumerate();
    keys.map(|(number, key)| json!([key.json(), rows(number)]))
        .collect()
}

fn wheat() -> DatasetView {
    let mut d = DatasetView::default();
    for (operation, options) in [
        (
            "add_samples",
            json!({"shapes":[[4,3]],"sources":[{"headers":["1000","1010","1020"],"unit":"nm"}]}),
        ),
        ("add_samples", json!({"shapes":[[2,3]],"partition":"test"})),
        ("add_targets", json!({"target.0":[1.5,2.5,3.5,4.5,5.5,6.5]})),
        (
            "add_metadata",
            json!({"metadata.site":["A","A","B","B","A","C"],"metadata.scan":[1,2,1,2,1,null]}),
        ),
    ] {
        change(&mut d, operation, options).unwrap();
    }
    d
}

#[test]
fn copies_follow_the_selected_originals() {
    let mut data = DatasetView::default();
    let rows =
        json!({"shapes":[[3,2]],"partition":["train","test","train"],"sample":["a","b","c"]});
    change(&mut data, "add_samples", rows).unwrap();
    change(
        &mut data,
        "add_metadata",
        json!({"metadata.site":["A","B","A"]}),
    )
    .unwrap();
    let copies = json!({"shapes":[[2,2]], "selector":{"site":"A"}, "augmentation":"noise"});
    change(&mut data, "augment_samples", copies).unwrap();
    let rows = ask(&data, "rows", json!({"selector":{"sample":"c"}})).unwrap();
    assert_eq!(list(&rows, "position"), json!([2, 4]));
    assert_eq!(list(&rows, "origin"), json!(["c", "c"]));
    assert_eq!(list(&rows, "augmentation"), json!([null, "noise"]));
}

#[test]
fn selectors_intersect_in_row_order_but_requested_ids_keep_their_order() {
    let d = wheat();
    for (selector, expected) in [
        (json!({"site":"A"}), vec![0, 1, 4]),
        (json!({"site":["B","C"]}), vec![2, 3, 5]),
        (json!({"site":"A","partition":"train"}), vec![0, 1]),
        (json!({"sample":[4,1]}), vec![1, 4]),
        (json!({"partition":"all"}), vec![0, 1, 2, 3, 4, 5]),
        (json!({"partition":["test"]}), vec![4, 5]),
        (json!({"scan":null}), vec![5]),
    ] {
        assert_eq!(chosen(&d, selector.clone()), expected, "{selector}");
        // A long list is a column beside the record.
        let long = selector.as_object().unwrap().iter();
        let long = long.filter_map(|(name, cells)| Some((name, column_of(cells.as_array()?))));
        for (name, cells) in long {
            let options = Message::default().with(format!("selector.{name}"), cells);
            assert_eq!(d.indices("x", &options).unwrap(), expected, "{selector}");
        }
    }
    assert_eq!(
        indices(&d, "places", json!({"sample":[4,1]})).unwrap(),
        [4, 1]
    );
    let refused = indices(&d, "places", json!({"sample":[9]})).unwrap_err();
    assert_eq!(refused, "The dataset has no sample 9");
}

#[test]
fn compare_tags_and_metadata_but_keep_text_literal() {
    let mut d = wheat();
    let values = json!([-0.5, 0.3, 0.5, 0.7, 0.9, null]);
    let tag = json!({"name":"score","sample":[0,1,2,3,4,5],"values":values});
    change(&mut d, "set_tag", tag).unwrap();
    change(
        &mut d,
        "add_metadata_column",
        json!({"column":"size","values":values}),
    )
    .unwrap();
    for (wanted, expected) in [
        (json!("> 0.5"), vec![3, 4]),
        (json!(">=0.5"), vec![2, 3, 4]),
        (json!("< 0"), vec![0]),
        (json!("!= 0.5"), vec![0, 1, 3, 4]),
        (json!("0.3..0.7"), vec![1, 2, 3]),
        (json!("-1..0.3"), vec![0, 1]),
        (json!("0.7.."), vec![3, 4]),
        (json!("..-0.5"), vec![0]),
        (json!([0.5, 0.9]), vec![2, 4]),
    ] {
        for column in ["size", "score"] {
            assert_eq!(chosen(&d, json!({(column):wanted})), expected);
        }
    }
    let lots = json!({"column":"lot","values":["0..1","> 0.5","a","b","c","d"]});
    change(&mut d, "add_metadata_column", lots).unwrap();
    assert_eq!(chosen(&d, json!({"lot":"0..1"})), [0]);
    assert_eq!(chosen(&d, json!({"lot":"> 0.5"})), [1]);
}

#[test]
fn changes_to_tags_are_by_id_and_new_rows_are_unmarked() {
    let mut d = wheat();
    for tag in [
        json!({"name":"outlier","sample":[0,5],"values":true}),
        json!({"name":"grade","sample":[1,2],"values":["a","b"]}),
        json!({"name":"grade","sample":[],"values":true}),
    ] {
        change(&mut d, "set_tag", tag).unwrap();
    }
    assert_eq!(chosen(&d, json!({"outlier":true,"partition":"test"})), [5]);
    let tags = &ask(&d, "summary", json!({})).unwrap()["tags"];
    assert_eq!(tags, &json!(["outlier", "grade"]));
    for name in ["site", "sample", "grade"] {
        let tag = json!({"name":name,"sample":[0,1],"values":[1]});
        assert!(change(&mut d, "set_tag", tag).is_err());
    }
    change(&mut d, "add_samples", json!({"shapes":[[1,3]]})).unwrap();
    let grades = ask(&d, "get_tag", json!({"name":"grade"})).unwrap();
    assert_eq!(
        list(&grades, "values"),
        json!([null, "a", "b", null, null, null, null])
    );
    assert!(ask(&d, "get_tag", json!({"name":"absent"})).is_err());
}

#[test]
fn refused_rows_do_not_change_any_source() {
    let mut d = wheat();
    let before = d.write();
    for options in [
        json!({"shapes":[[1,3]],"group":[1]}),
        json!({"shapes":[[1,3]],"feature_names":["x","y","z"],"wavelengths":[1,2,3]}),
        json!({"shapes":[[1,4]]}),
        json!({"shapes":[[1,3],[1,2]]}),
        json!({"shapes":[[1,3]],"sample":[0]}),
        json!({"shapes":[[2,3]],"partition":["train"]}),
        json!({"shapes":[[1,3]],"sources":[{"headers":["1","2"]}]}),
        json!({"shapes":[[1,3]],"sources":[{"headers":["1020","1010","999"]}]}),
        json!({"shapes":[[1,3]],"sources":[{"unit":"inch"}]}),
    ] {
        assert!(change(&mut d, "add_samples", options).is_err());
        assert!(d.write() == before);
    }
    for options in [
        json!({"shapes":[[5,3]]}),
        json!({"shapes":[[6,2]]}),
        json!({"shapes":[[6,3]],"count":[1,1]}),
    ] {
        assert!(change(&mut d, "augment_samples", options).is_err());
        assert!(d.write() == before);
    }
}

#[test]
fn names_that_write_their_unit_need_no_other() {
    let shown = |options: Value| {
        let mut d = DatasetView::default();
        change(&mut d, "add_samples", options).unwrap();
        let bands = ask(&d, "bands", json!({"unit":"nm"}))?;
        Ok::<_, String>(list(&bands, "bands"))
    };
    let names = json!(["5000 cm-1", "4000 cm-1"]);
    let found = shown(json!({"shapes":[[1,2]],"feature_names":names}));
    assert_eq!(found.unwrap(), json!([2000., 2500.]));
    let two = json!({"shapes":[[1,2],[1,2]],"feature_names":[names,["fat","ash"]]});
    assert_eq!(shown(two).unwrap(), json!([2000., 2500.]));
    for names in [json!(["5000", "4000"]), json!(["5000 cm-1", "4000 nm"])] {
        assert!(shown(json!({"shapes":[[1,2]],"feature_names":names})).is_err());
    }
}

#[test]
fn the_bands_and_signal_belong_to_one_source() {
    let mut d = DatasetView::default();
    let rows = json!({"shapes":[[1,2],[1,2]],"sources":[{"headers":["1000","2000"]},{"headers":["fat","ash"]}]});
    change(&mut d, "add_samples", rows).unwrap();
    let bands =
        |d: &DatasetView, options| Ok::<_, String>(list(&ask(d, "bands", options)?, "bands"));
    assert_eq!(bands(&d, json!({})).unwrap(), json!([1000., 2000.]));
    assert!(bands(&d, json!({"unit":"nm"})).is_err());
    assert!(bands(&d, json!({"src":1})).is_err());
    change(
        &mut d,
        "declare",
        json!({"header_unit":"nm","signal_type":"%R"}),
    )
    .unwrap();
    assert_eq!(
        bands(&d, json!({"unit":"cm-1"})).unwrap(),
        json!([10000., 5000.])
    );
    let signal = ask(&d, "signal", json!({"detect":true})).unwrap();
    assert_eq!(signal["signal"], "reflectance%");
    assert_eq!(signal["detect"], false);
    let signal = ask(&d, "signal", json!({"redetect":true})).unwrap();
    assert_eq!(signal["detect"], true);
    assert_eq!(list(&signal, "position"), json!([0]));
    assert_eq!(list(&signal, "bands"), json!([1000., 2000.]));
    assert_eq!(ask(&d, "signal", json!({"src":1})).unwrap()["detect"], true);
}

#[test]
fn classes_of_test_rows_do_not_renumber_training_classes() {
    let mut d = DatasetView::default();
    for (operation, options) in [
        ("add_samples", json!({"shapes":[[3,1]]})),
        ("add_targets", json!({"target.0":["oat","barley","oat"]})),
        ("add_samples", json!({"shapes":[[2,1]],"partition":"test"})),
        ("add_targets", json!({"target.0":["barley","wheat"]})),
    ] {
        change(&mut d, operation, options).unwrap();
    }
    let y = ask(&d, "y", json!({})).unwrap();
    assert_eq!(list(&y, "target.0"), json!([1., 0., 1., 0., 2.]));
    let raw = ask(&d, "y", json!({"selector":{"y":"raw","partition":"test"}})).unwrap();
    assert_eq!(list(&raw, "target.0"), json!(["barley", "wheat"]));
    assert_eq!(ask(&d, "summary", json!({})).unwrap()["num_classes"], 3);
    assert!(change(&mut d, "declare", json!({"task_type":"regression"})).is_err());
    let summary = ask(&d, "summary", json!({})).unwrap();
    assert_eq!(summary["task_type_declared"], false);
}

#[test]
fn measured_targets_keep_their_values_beside_classes() {
    let view = view_of(
        json!({"targets":[[2.5,1.25,4.0],["z","a",null]]}),
        &[(3, 2)],
    );
    let y = ask(&view, "y", json!({})).unwrap();
    assert_eq!(list(&y, "target.0"), json!([2.5, 1.25, 4.0]));
    assert_eq!(list(&y, "target.1"), json!([1.0, 0.0, null]));
}

#[test]
fn task_and_class_count_follow_the_training_rows() {
    for (values, task) in [
        (json!([0.1, 0.25, 0.7, 0.9]), "regression"),
        (json!([0, 1, 0, 1]), "binary"),
        (json!([1, 2, 3, 1]), "multiclass"),
    ] {
        let mut d = DatasetView::default();
        change(&mut d, "add_samples", json!({"shapes":[[4,1]]})).unwrap();
        change(&mut d, "add_targets", json!({ "target.0": values })).unwrap();
        let shown = |d: &DatasetView| ask(d, "summary", json!({})).unwrap()["task_type"].clone();
        assert_eq!(shown(&d), task);
        if task != "regression" {
            change(&mut d, "declare", json!({"task_type":"classification"})).unwrap();
            assert_eq!(shown(&d), task);
        }
        change(&mut d, "declare", json!({"task_type":"regression"})).unwrap();
        assert_eq!(shown(&d), "regression");
        let two = json!({"target.0":[1],"target.1":[2]});
        assert!(change(&mut d, "add_targets", two).is_err());
    }
}

#[test]
fn targets_and_metadata_can_stop_between_partitions() {
    let mut d = DatasetView::default();
    change(&mut d, "add_samples", json!({"shapes":[[2,1]]})).unwrap();
    change(&mut d, "declare", json!({"task_type":"regression"})).unwrap();
    assert!(change(&mut d, "add_targets", json!({"target.0":["cat","dog"]})).is_err());
    change(&mut d, "add_targets", json!({"target.0":[1.5]})).unwrap();
    change(&mut d, "add_metadata", json!({"metadata.a":[1]})).unwrap();
    change(
        &mut d,
        "add_samples",
        json!({"shapes":[[2,1]],"partition":"test"}),
    )
    .unwrap();
    assert!(ask(&d, "check_row_counts", json!({})).is_err());
    let answer = change(&mut d, "add_targets", json!({"target.0":[2.5]})).unwrap();
    let told = answer["earlier"].as_str().unwrap();
    assert!(told.contains("partition 'train'"), "{told}");
    let answer = change(&mut d, "add_metadata", json!({"metadata.b":[2]})).unwrap();
    let told = answer["warning"].as_str().unwrap();
    assert!(told.contains("partition 'train'"), "{told}");
    ask(&d, "check_row_counts", json!({})).unwrap();
    let metadata = ask(&d, "metadata", json!({})).unwrap();
    assert_eq!(list(&metadata, "metadata.a"), json!([1, null, null, null]));
    assert_eq!(list(&metadata, "metadata.b"), json!([null, 2, null, null]));
    let y = ask(&d, "y", json!({"selector":{"partition":"test"}})).unwrap();
    assert_eq!(list(&y, "target.0"), json!([]));
}

#[test]
fn metadata_numbers_use_the_classes_of_the_whole_column() {
    let mut d = wheat();
    let numbers = |d: &DatasetView, options| ask(d, "metadata_numeric", options);
    let encoded = numbers(&d, json!({"column":"site"})).unwrap();
    assert_eq!(encoded["how"]["method"], "label");
    assert_eq!(list(&encoded, "values"), json!([0, 0, 1, 1, 0, 2]));
    assert_eq!(list(&encoded, "classes"), json!(["A", "B", "C"]));
    let options = json!({"column":"site","selector":{"partition":"test"},"method":"onehot"});
    let encoded = numbers(&d, options).unwrap();
    for (class, expected) in [[1, 0], [0, 0], [0, 1]].iter().enumerate() {
        assert_eq!(list(&encoded, &format!("values.{class}")), json!(expected));
    }
    let scans = numbers(&d, json!({"column":"scan"})).unwrap();
    assert_eq!(scans["how"]["method"], "numeric");
    assert_eq!(list(&scans, "values"), json!([1, 2, 1, 2, 1, null]));
    let scans = numbers(&d, json!({"column":"scan","method":"onehot"})).unwrap();
    assert_eq!(list(&scans, "classes"), json!([1, 2, null]));
    assert!(numbers(&d, json!({"column":"scan","method":"hash"})).is_err());
    for options in [
        json!({"column":"site","values":[0,0,0,0,0,0]}),
        json!({"column":"w","values":[0]}),
    ] {
        assert!(change(&mut d, "add_metadata_column", options).is_err());
    }
    assert!(change(
        &mut d,
        "update_metadata",
        json!({"column":"site","values":["X"]})
    )
    .is_err());
    let options = json!({"column":"site","values":["X","Y"],"selector":{"partition":"test"}});
    let answer = change(&mut d, "update_metadata", options).unwrap();
    assert_eq!(list(&answer, "position"), json!([4, 5]));
    assert_eq!(
        list(&answer, "metadata.site"),
        json!(["A", "A", "B", "B", "X", "Y"])
    );
}

#[test]
fn repetition_groups_identities_and_effective_columns() {
    let mut d = wheat();
    change(&mut d, "declare", json!({"repetition":"site"})).unwrap();
    assert_eq!(
        samples(&d),
        json!([["A", [0, 1, 4]], ["B", [2, 3]], ["C", [5]]])
    );
    let repetitions = ask(&d, "repetitions", json!({})).unwrap();
    assert_eq!(repetitions["stats"]["mean"], 2.);
    assert!((repetitions["stats"]["std"].as_f64().unwrap() - 0.8165).abs() < 0.0001);
    assert_eq!(ask(&d, "summary", json!({})).unwrap()["aggregate"], "site");
    let fields = json!({"repetition":false,"identity":{"sample_id":"site","group_id":"scan"}});
    change(&mut d, "declare", fields).unwrap();
    let summary = ask(&d, "summary", json!({})).unwrap();
    assert_eq!(summary["repetition"], "site");
    assert_eq!(summary["groups_column"], "scan");
    assert_eq!(summary["partitions"], json!({"train":4,"test":2}));
    for fields in [
        json!({"identity":{"group_id":"farm"}}),
        json!({"independent_unit_ids":"farm"}),
        json!({"aggregate":{"method":"sum"}}),
        json!({"aggregate":{"exclude_outliers":true,"threshold":0.5}}),
    ] {
        assert!(change(&mut d, "declare", fields).is_err());
    }
}

#[test]
fn folds_and_declarations_reach_the_dataset_but_tags_stay_local() {
    let mut d = wheat();
    let fields = json!({"aggregate":{"column":"site","method":"median","exclude_outliers":true},"independent_unit_ids":"site"});
    change(&mut d, "declare", fields).unwrap();
    let folds = json!({"folds":[null],"fold_repetitions":[1],"fold.0.train":[0,1],"fold.0.validation":[2,3]});
    change(&mut d, "set_folds", folds).unwrap();
    change(
        &mut d,
        "set_tag",
        json!({"name":"marked","sample":[0,1],"values":true}),
    )
    .unwrap();
    let data = d.dataset(vec![]).unwrap().dataset;
    assert_eq!(data.scans.repetition.as_deref(), Some("site"));
    assert_eq!(
        data.scans.aggregate.as_ref().unwrap().method,
        AggregateMethod::Median
    );
    assert_eq!(*data.listed_folds[0].validation, [2, 3]);
    assert_eq!(data.listed_folds[0].repetition, 1);
    assert!(!data.metadata.contains_key("marked"));
    let summary = ask(&d, "summary", json!({})).unwrap();
    assert_eq!(summary["folds"], json!([null]));
    assert_eq!(summary["fold_repetitions"], json!([1]));
    assert_eq!(list(&summary, "fold.0.train"), json!([0, 1]));
    // A saved dataset keeps its folds and how its scans are joined.
    let opened = DatasetView::open(&data).unwrap().dataset(vec![]).unwrap();
    assert_eq!(opened.dataset.listed_folds, data.listed_folds);
    assert_eq!(opened.dataset.scans, data.scans);
}

#[test]
fn an_empty_dataset_has_no_task_or_folds() {
    let d = DatasetView::default();
    let info = ask(&d, "summary", json!({})).unwrap();
    assert_eq!(info["num_samples"], 0);
    assert_eq!(info["n_sources"], 0);
    assert!(info["task_type"].is_null());
    assert_eq!(info["folds"], json!([]));
    assert!(ask(&d, "bands", json!({})).is_err());
    assert!(ask(&d, "index_column", json!({"name":"absent"})).is_err());
    assert!(indices(&d, "y", json!({"selector":{"y":"scaled"}})).is_err());
}

/// The frame of a host that keeps the view as a value.
fn request(view: &[u8], record: Value) -> Vec<u8> {
    let request = Message::from(record);
    let mut frame = request.frame();
    frame.files.push(("view".into(), view.into()));
    frame.write()
}

#[test]
fn a_host_can_keep_the_bytes_of_the_view() {
    for (fields, ids) in [
        (json!({}), json!(["s0", "s1"])),
        (
            json!({"metadata":{"sample_id":["oak","ash"]}}),
            json!(["oak", "ash"]),
        ),
    ] {
        let view = view_of(fields, &[(2, 1)]).write();
        let tag = json!({"change":"set_tag","record":true,"options":{"name":"keep","sample":ids,"values":true}});
        let changed = dataset_view(&request(&view, tag)).unwrap();
        let changed = Frame::read(&changed).unwrap();
        assert!(changed.record["error"].is_null());
        assert_eq!(changed.files[0].0, "view");
        let rows = json!({"ask":"rows","options":{"selector":{"keep":true}}});
        let rows = dataset_view(&request(&changed.files[0].1, rows)).unwrap();
        assert_eq!(list(&Message::read_from(&rows).unwrap(), "sample"), ids);
    }
    // Rows that wait for the rest of their targets are not a dataset yet.
    let view = view_of(json!({"targets":[[1.5,2.5]]}), &[(2, 1)]).write();
    let excess = json!({"change":"add_targets","record":true,"options":{"target.0":[3.5]}});
    let answer = dataset_view(&request(&view, excess)).unwrap();
    assert!(Message::read_from(&answer).unwrap()["error"].is_string());
    let summary = dataset_view(&request(&view, json!({"ask":"summary"}))).unwrap();
    let summary = Message::read_from(&summary).unwrap();
    assert_eq!(summary["repetitions"]["stats"]["n_groups"], 0);
    assert!(dataset_view(&request(&view, json!({}))).is_err());
    assert!(dataset_view(&Message::default().write()).is_err());
}

#[test]
fn a_change_to_one_aggregate_setting_keeps_the_others() {
    let mut d = wheat();
    for fields in [
        json!({"column":"site"}),
        json!({"method":"median"}),
        json!({"exclude_outliers":true}),
    ] {
        change(&mut d, "declare", json!({ "aggregate_fields": fields })).unwrap();
    }
    let summary = ask(&d, "summary", json!({})).unwrap();
    assert_eq!(
        summary["settings"]["aggregate"],
        json!({"column":"site","method":"median","exclude_outliers":true})
    );
    assert_eq!(summary["repetition"], "site");
    change(
        &mut d,
        "declare",
        json!({"aggregate_fields":{"method":null}}),
    )
    .unwrap();
    let summary = ask(&d, "summary", json!({})).unwrap();
    assert!(summary["settings"]["aggregate"]["method"].is_null());
    let refused = json!({"aggregate_fields":{"method":"sum"}});
    assert!(change(&mut d, "declare", refused).is_err());
    for (column, message) in [
        (json!(true), "the target does not name the samples"),
        (json!(1), "`aggregate` is a metadata column"),
        (json!(["site"]), "`aggregate` is a metadata column"),
    ] {
        let fields = json!({"aggregate_fields":{"column":column}});
        let refused = change(&mut d, "declare", fields).unwrap_err();
        assert!(refused.contains(message), "{refused}");
    }
    assert_eq!(ask(&d, "summary", json!({})).unwrap()["aggregate"], "site");
    let told = change(&mut d, "declare", json!({"repetition":"farm"})).unwrap();
    assert!(told["warning"].is_string());
}

#[test]
fn a_tag_can_be_removed() {
    let mut d = wheat();
    change(
        &mut d,
        "set_tag",
        json!({"name":"flag","sample":[0,1],"values":true}),
    )
    .unwrap();
    change(&mut d, "remove_tag", json!({"name":"flag"})).unwrap();
    assert_eq!(ask(&d, "summary", json!({})).unwrap()["tags"], json!([]));
    let refused = change(&mut d, "remove_tag", json!({"name":"flag"})).unwrap_err();
    assert_eq!(refused, "Unknown tag 'flag'");
}

#[test]
fn each_copy_has_its_own_marks_and_the_values_of_its_original() {
    let mut d = wheat();
    let copies =
        json!({"shapes":[[3,3]],"selector":{"sample":[0,1]},"augmentation":"noise","count":[1,2]});
    let made = change(&mut d, "augment_samples", copies).unwrap();
    assert_eq!(list(&made, "sample"), json!([6, 7, 8]));
    let copy = json!({"selector":{"sample":[7]}});
    assert_eq!(indices(&d, "x", copy.clone()).unwrap(), [7]);
    assert_eq!(indices(&d, "y", copy).unwrap(), [1]);
    assert_eq!(chosen(&d, json!({"sample":[0,6,7]})), [0, 6, 7]);
    change(
        &mut d,
        "set_tag",
        json!({"name":"marked","sample":[7],"values":true}),
    )
    .unwrap();
    let origin = json!({"name":"origin","selector":{"marked":true}});
    let origin = ask(&d, "index_column", origin).unwrap();
    assert_eq!(list(&origin, "values"), json!([1]));
    let train = indices(&d, "metadata", json!({"selector":{"partition":"train"}}));
    assert_eq!(train.unwrap(), [0, 1, 2, 3, 0, 1, 1]);
    let measured = indices(&d, "x", json!({"include_augmented":false}));
    assert_eq!(measured.unwrap(), [0, 1, 2, 3, 4, 5]);
    assert!(change(&mut d, "add_samples", json!({"shapes":[[1,3]]})).is_err());
    let data = d.dataset(vec![]).unwrap().dataset;
    let copied = (0..9).map(|row| data.rows.copied(row)).collect::<Vec<_>>();
    assert_eq!(copied[5..], [None, Some(0), Some(1), Some(1)]);
    let target = data.target.unwrap();
    assert_eq!(
        target.columns[0],
        Column::of_numbers(vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 1.5, 2.5, 2.5])
    );
}

#[test]
fn a_copy_has_one_name_in_the_table_and_in_the_dataset() {
    for own in [
        json!({"sample_ids":[1,2]}),
        json!({"metadata":{"sample_id":[1,2]}}),
    ] {
        let mut rows = json!({"name":"corn","partitions":["train","train"],"targets":[[1.5,2.5]]});
        rows.as_object_mut()
            .unwrap()
            .extend(own.as_object().unwrap().clone());
        let mut table = view_of(rows, &[(2, 1)]);
        for copies in [["1:copy0", "2:copy1"], ["1:copy2", "2:copy3"]] {
            let options =
                json!({"shapes":[[2,1]],"selector":{"sample":["1","2"]},"augmentation":"shift"});
            let made = change(&mut table, "augment_samples", options).unwrap();
            assert_eq!(list(&made, "sample"), json!(copies), "{own}");
        }
        let options = json!({"selector":{"sample":[2]},"include_augmented":false});
        assert_eq!(indices(&table, "x", options).unwrap(), [1], "{own}");
        let ids = ["1", "2", "1:copy0", "2:copy1", "1:copy2", "2:copy3"];
        let seen = ask(&table, "rows", json!({})).unwrap();
        assert_eq!(list(&seen, "sample"), json!(ids), "{own}");
        let names = table.dataset(vec![]).unwrap().dataset.rows.names;
        assert!(names.iter().map(SampleName::as_str).eq(ids), "{own}");
    }
}

#[test]
fn inferred_and_aggregate_groups_count_scans() {
    for name in ["sample_id", "leaf"] {
        let mut d = DatasetView::default();
        change(&mut d, "add_samples", json!({"shapes":[[4,1]]})).unwrap();
        let column = format!("metadata.{name}");
        change(&mut d, "add_metadata", json!({(column):["a","a","b","b"]})).unwrap();
        if name == "leaf" {
            change(&mut d, "declare", json!({"aggregate":{"column":"leaf"}})).unwrap();
        }
        assert_eq!(ask(&d, "summary", json!({})).unwrap()["repetition"], name);
        let repetitions = ask(&d, "repetitions", json!({})).unwrap();
        assert_eq!(repetitions["stats"]["n_groups"], 2);
        assert_eq!(samples(&d), json!([["a", [0, 1]], ["b", [2, 3]]]));
    }
}

#[test]
fn sources_and_bands_are_aligned_for_rows_and_copies() {
    let sources = json!({"sources":[{"name":"A","headers":[1000,1010]},{"name":"B"}]});
    let mut d = view_of(sources, &[(2, 2), (2, 1)]);
    for action in ["add_samples", "augment_samples"] {
        let options = json!({
            "shapes":[[1,1],[1,2]],
            "sources":[{"name":"B"},{"name":"A","headers":[1010,1000]}],
            "selector":{"sample":"s0"}
        });
        let answer = change(&mut d, action, options).unwrap();
        assert_eq!(
            answer["order"],
            json!([{"source":1,"columns":[1,0]},{"source":0,"columns":null}])
        );
    }
}

#[test]
fn a_source_keeps_its_absent_rows() {
    let sources =
        json!({"sources":[{"name":"A"},{"name":"B","absent":[1]}],"partitions":["test","train"]});
    let (mut d, order) = DatasetView::new(given(sources, &[(2, 1), (2, 1)])).unwrap();
    assert_eq!(order, None);
    let more = json!({"shapes":[[2,1],[2,1]],"sources":[{"name":"A"},{"name":"B","absent":[0]}]});
    change(&mut d, "add_samples", more).unwrap();
    let source = ask(&d, "source", json!({"src":1})).unwrap();
    assert_eq!(list(&source, "absent"), json!([1, 2]));
    let data = d.dataset(vec![]).unwrap().dataset;
    let absent = (0..4).filter(|row| data.sources[1].line(*row).is_none());
    assert_eq!(absent.collect::<Vec<_>>(), [1, 2]);
    let opened = DatasetView::open(&data).unwrap();
    assert_eq!(opened.declared().sources[1].about.absent, [1, 2]);
    // The rows of the sources follow the partitions.
    let sources = json!({"sources":[{"absent":[1]}],"partitions":{"train":[1],"test":[0]}});
    let (d, order) = DatasetView::new(given(sources, &[(2, 1)])).unwrap();
    assert_eq!(order, Some(vec![1, 0]));
    assert_eq!(d.declared().sources[0].about.absent, [0]);
}

#[test]
fn new_names_keep_the_names_of_the_first_rows() {
    let mut d = view_of(json!({"metadata":{"sample_id":["oak","ash"]}}), &[(2, 1)]);
    change(
        &mut d,
        "add_samples",
        json!({"shapes":[[1,1]],"sample":["elm"]}),
    )
    .unwrap();
    let rows = ask(&d, "rows", json!({})).unwrap();
    assert_eq!(list(&rows, "sample"), json!(["oak", "ash", "elm"]));
}

#[test]
fn metadata_ids_replace_positions() {
    let mut d = DatasetView::default();
    change(&mut d, "add_samples", json!({"shapes":[[12,1]]})).unwrap();
    let ids = (0..12).rev().collect::<Vec<_>>();
    change(&mut d, "add_metadata", json!({ "metadata.sample_id": ids })).unwrap();
    assert_eq!(chosen(&d, json!({"sample":2})), [9]);
}

#[test]
fn y_is_a_metadata_column() {
    let mut d = wheat();
    let values = json!(["A", "B", "A", "B", "A", "B"]);
    change(
        &mut d,
        "add_metadata_column",
        json!({"column":"y","values":values}),
    )
    .unwrap();
    for kind in ["x", "y"] {
        let found = indices(&d, kind, json!({"selector":{"y":"A"}}));
        assert_eq!(found.unwrap(), [0, 2, 4]);
    }
}

#[test]
fn a_selector_on_y_does_not_consume_the_read_options() {
    let mut d = wheat();
    let values = json!(["raw", "B", "A", "B", "A", "B"]);
    change(
        &mut d,
        "add_metadata_column",
        json!({"column":"y","values":values}),
    )
    .unwrap();
    assert_eq!(chosen(&d, json!({"y":"raw"})), [0]);
    let found = indices(&d, "y", json!({"selector":{"y":"raw"}}));
    assert_eq!(found.unwrap().len(), 6);
}

#[test]
fn excess_targets_are_not_truncated() {
    let mut d = wheat();
    change(&mut d, "add_targets", json!({"target.0":[7.5]})).unwrap();
    assert!(indices(&d, "y", json!({})).is_err());
}

#[test]
fn named_targets_follow_the_first_table() {
    let mut d = DatasetView::default();
    change(&mut d, "add_samples", json!({"shapes":[[2,1]]})).unwrap();
    for options in [
        json!({"target_names":["a","b"],"target.0":[1.25],"target.1":[101.25]}),
        json!({"target_names":["b","a"],"target.0":[102.25],"target.1":[2.25]}),
    ] {
        change(&mut d, "add_targets", options).unwrap();
    }
    assert_eq!(
        d.declared().targets[0],
        Column::of_numbers(vec![1.25, 2.25])
    );
    let other = json!({"target_names":["b","c"],"target.0":[3],"target.1":[4]});
    let error = change(&mut d, "add_targets", other).unwrap_err();
    assert!(error.contains('a') && error.contains('c'), "{error}");
}

#[test]
fn the_first_targets_follow_the_names_declared_beforehand() {
    let mut view = DatasetView::default();
    change(&mut view, "add_samples", json!({"shapes":[[1,2]]})).unwrap();
    change(&mut view, "declare", json!({"target_names":["a","b"]})).unwrap();
    let targets = json!({"target.0":[101.5],"target.1":[1.5],"target_names":["b","a"]});
    change(&mut view, "add_targets", targets).unwrap();
    assert_eq!(view.declared().targets[0], Column::of_numbers(vec![1.5]));
}

#[test]
fn a_class_label_that_64_bits_round_is_refused() {
    let mut d = wheat();
    let label = json!({"target.0":[9007199254740993_u64]});
    let refused = change(&mut d, "add_targets", label).unwrap_err();
    assert_eq!(refused, crate::dataset_rows::LARGE_LABEL);
}

#[test]
fn mismatched_names_list_both_tables() {
    for (key, first, second, words) in [
        ("name", json!("nir"), json!("mir"), ["mir", "nir"]),
        (
            "headers",
            json!(["low", "middle"]),
            json!(["low", "high"]),
            ["high", "middle"],
        ),
    ] {
        let mut d = DatasetView::default();
        let add = |value| json!({"shapes":[[1,2]],"sources":[{(key):value}]});
        change(&mut d, "add_samples", add(first)).unwrap();
        let error = change(&mut d, "add_samples", add(second)).unwrap_err();
        assert!(words.iter().all(|word| error.contains(word)), "{error}");
    }
}

#[test]
fn current_names_must_cover_the_sources() {
    let mut view = view_of(json!({}), &[(3, 2)]);
    let more = json!({"shapes":[[1,2]],"current_names":["left","right"]});
    let refused = change(&mut view, "add_samples", more).unwrap_err();
    assert!(refused.contains("one name"), "{refused}");
}

#[test]
fn selectors_give_a_callback_only_the_cells_with_values() {
    let mut d = wheat();
    let cells = |d: &DatasetView, name| ask(d, "selector_cells", json!({ "name": name })).unwrap();
    assert_eq!(list(&cells(&d, "scan"), "position"), json!([0, 1, 2, 3, 4]));
    let tag = json!({"name":"flag","sample":[0,1],"values":[true,false]});
    change(&mut d, "set_tag", tag).unwrap();
    assert_eq!(list(&cells(&d, "flag"), "values"), json!([true, false]));
    assert_eq!(list(&cells(&d, "partition"), "values")[4], "test");
}

#[test]
fn a_view_accepts_the_short_and_long_task_names() {
    for (alias, name) in [
        ("reg", "regression"),
        ("binary_classification", "binary"),
        ("multiclass_classification", "multiclass"),
    ] {
        let mut d = wheat();
        change(&mut d, "declare", json!({ "task_type": alias })).unwrap();
        assert_eq!(ask(&d, "summary", json!({})).unwrap()["task_type"], name);
    }
}

#[test]
fn signal_request_keeps_the_requested_confidence() {
    for (info, threshold) in [
        (json!({}), 0.7),
        (json!({"confidence_threshold":0.35}), 0.35),
    ] {
        let request = signal_request(&info.into());
        let params = &request["operation"]["params"];
        assert_eq!(params["confidence_threshold"], threshold);
    }
    let info = json!({"position":[0,2],"bands":[1000.,1010.],"cols":2,"unit":"nm"});
    let request = signal_request(&info.into());
    assert_eq!(list(&request, "sample_ids"), json!(["0", "2"]));
    assert_eq!(list(&request, "axis"), json!([1000., 1010.]));
}

#[test]
fn preprocessed_spectra_have_their_own_signal() {
    let answer = |reason: &str| {
        signal_result(&json!([
            {"name":"signal_type","value":0.0}, {"name":"confidence","value":0.9},
            {"name":"reason","values":[reason]},
        ]))
        .unwrap()["signal"]
            .take()
    };
    let centered = "Data appears preprocessed (centered/normalized)";
    assert_eq!(answer(centered), "preprocessed");
    assert_eq!(answer("All-NaN data"), "unknown");
}

#[test]
fn a_view_tells_the_training_rows_without_a_group() {
    let rows = json!({
        "partitions":["train","train","train","test"],
        "metadata":{"plot":["a",null,null,null]},"groups":"plot",
    });
    let mut view = view_of(rows, &[(4, 2)]);
    let told = |view: &DatasetView| {
        let warnings = view.dataset(vec![]).unwrap().warnings;
        let mut warnings = warnings.into_iter();
        warnings.find(|text| text.contains("have no label in 'plot'"))
    };
    let text = told(&view).unwrap();
    assert!(text.starts_with("2 of 3 training rows"), "{text}");
    let groups = json!({"column":"plot","values":["a","b","b",null]});
    change(&mut view, "update_metadata", groups).unwrap();
    assert_eq!(told(&view), None);
}

#[test]
fn measured_rows_have_the_names_of_the_dataset_without_copies() {
    let rows = json!({"partitions":["train","val","val","train"],"copies":[1],
        "sample_ids":["one","two","three","copy"]});
    let view = view_of(rows, &[(4, 2)]);
    let selected = ask(
        &view,
        "measured_rows",
        json!({"selector":{"partition":"val"}}),
    )
    .unwrap();
    assert_eq!(selected.record, json!({"numbered_rows":false}));
    assert_eq!(selected.columns.len(), 2);
    assert_eq!(list(&selected, "position"), json!([1, 2]));
    assert_eq!(list(&selected, "sample_ids"), json!(["two", "three"]));
}

#[test]
fn the_held_out_rows_can_name_their_columns() {
    let rows = json!({"partitions":["train","val","val"],
        "metadata":{"leaf":["a","b","c"],"plant":[1,2,2],"day":[3,4,5]}});
    let view = view_of(rows, &[(3, 2)]);
    let options = json!({"selector":{"partition":"val"},
        "sample_id_column":"leaf","group_column":"plant","metadata_columns":["day"]});
    let selected = ask(&view, "measured_rows", options.clone()).unwrap();
    assert_eq!(list(&selected, "sample_ids"), json!(["b", "c"]));
    assert_eq!(list(&selected, "groups"), json!([2, 2]));
    assert_eq!(list(&selected, "metadata.day"), json!([4, 5]));
    assert_eq!(selected["numbered_rows"], false);
    assert_eq!(list(&selected, "original_ids"), json!(["s1", "s2"]));
    let numbers = Matrix::new(vec![0., 0., 1., 2., 3., 4.], 3).unwrap();
    let data = view.dataset(vec![numbers.into()]).unwrap();
    let data = data.dataset.check().unwrap();
    let part = view.selected(&data, &options.into()).unwrap();
    assert!(part
        .rows
        .names
        .iter()
        .map(SampleName::as_str)
        .eq(["b", "c"]));
    assert_eq!(part.metadata.keys().collect::<Vec<_>>(), ["day"]);
    assert_eq!(
        (part.sources[0].line(0), part.rows.partition(1)),
        (Some(1), "val")
    );
}
