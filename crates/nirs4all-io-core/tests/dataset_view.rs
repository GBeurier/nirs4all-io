// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use nirs4all_io_core::dataset_item::rows_of_shapes;
use nirs4all_io_core::dataset_view::DatasetView;
use serde_json::{json, Value};

#[test]
fn dataset_view_copies_follow_the_selected_originals() {
    let mut data = DatasetView::default();
    data.change(
        "add_samples",
        json!({"shapes":[[3,2]],"partition":["train","test","train"],"sample":["a","b","c"]}),
    )
    .unwrap();
    data.change("add_metadata", json!({"columns":{"site":["A","B","A"]}}))
        .unwrap();
    data.change(
        "augment_samples",
        json!({"shapes":[[2,2]], "selector":{"site":"A"}, "augmentation":"noise"}),
    )
    .unwrap();
    let rows = data
        .ask("rows", &json!({"selector":{"sample":"c"}}))
        .unwrap();
    assert_eq!(rows["position"], json!([2, 4]));
    assert_eq!(rows["origin"], json!(["c", "c"]));
}

fn wheat() -> DatasetView {
    let mut d = DatasetView::default();
    d.change(
        "add_samples",
        json!({"shapes":[[4,3]],"sources":[{"headers":["1000","1010","1020"],"unit":"nm"}]}),
    )
    .unwrap();
    d.change("add_samples", json!({"shapes":[[2,3]],"partition":"test"}))
        .unwrap();
    d.change(
        "add_targets",
        json!({"columns":[[1.5,2.5,3.5,4.5,5.5,6.5]]}),
    )
    .unwrap();
    d.change(
        "add_metadata",
        json!({"columns":{"site":["A","A","B","B","A","C"],"scan":[1,2,1,2,1,null]}}),
    )
    .unwrap();
    d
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
        (json!({"site":"Z"}), vec![]),
        (json!({}), vec![0, 1, 2, 3, 4, 5]),
    ] {
        assert_eq!(d.positions(&selector, true, false).unwrap(), expected);
    }
    assert_eq!(
        d.indices("places", &json!({"sample":[4,1]})).unwrap(),
        [4, 1]
    );
    for selector in [json!({"farm":1}), json!({"sample":[9]})] {
        assert!(d.positions(&selector, true, false).is_err());
    }
}

#[test]
fn compare_tags_and_metadata_but_keep_text_literal() {
    let mut d = wheat();
    let values = json!([-0.5, 0.3, 0.5, 0.7, 0.9, null]);
    d.change(
        "set_tag",
        json!({"name":"score","sample":[0,1,2,3,4,5],"values":values}),
    )
    .unwrap();
    d.change(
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
        for col in ["size", "score"] {
            assert_eq!(
                d.positions(&json!({(col):wanted}), true, false).unwrap(),
                expected
            );
        }
    }
    d.change(
        "add_metadata_column",
        json!({"column":"lot","values":["0..1","> 0.5","a","b","c","d"]}),
    )
    .unwrap();
    assert_eq!(
        d.positions(&json!({"lot":"0..1"}), true, false).unwrap(),
        [0]
    );
    assert_eq!(
        d.positions(&json!({"lot":"> 0.5"}), true, false).unwrap(),
        [1]
    );
}

#[test]
fn changes_to_tags_are_by_id_and_new_rows_are_unmarked() {
    let mut d = wheat();
    d.change(
        "set_tag",
        json!({"name":"outlier","sample":[0,5],"values":true}),
    )
    .unwrap();
    d.change(
        "set_tag",
        json!({"name":"grade","sample":[1,2],"values":["a","b"]}),
    )
    .unwrap();
    d.change("set_tag", json!({"name":"grade","sample":[],"values":true}))
        .unwrap();
    assert_eq!(
        d.positions(&json!({"outlier":true,"partition":"test"}), true, false)
            .unwrap(),
        [5]
    );
    assert_eq!(
        d.ask("summary", &json!({})).unwrap()["tags"],
        json!(["outlier", "grade"])
    );
    for name in ["site", "sample", "grade"] {
        assert!(d
            .change("set_tag", json!({"name":name,"sample":[0,1],"values":[1]}))
            .is_err());
    }
    d.change("add_samples", json!({"shapes":[[1,3]]})).unwrap();
    assert_eq!(
        d.ask("get_tag", &json!({"name":"grade"})).unwrap(),
        json!([null, "a", "b", null, null, null, null])
    );
    assert!(d.ask("get_tag", &json!({"name":"absent"})).is_err());
}

#[test]
fn refused_rows_do_not_change_any_source() {
    let mut d = wheat();
    let before = json!(d);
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
        assert!(d.change("add_samples", options).is_err());
        assert_eq!(json!(d), before);
    }
    for options in [
        json!({"shapes":[[5,3]]}),
        json!({"shapes":[[6,2]]}),
        json!({"shapes":[[6,3]],"count":[1,1]}),
    ] {
        assert!(d.change("augment_samples", options).is_err());
        assert_eq!(json!(d), before);
    }
}

#[test]
fn names_that_write_their_unit_need_no_other() {
    let shown = |options: Value| {
        let mut d = DatasetView::default();
        d.change("add_samples", options).unwrap();
        d.ask("bands", &json!({"unit":"nm"}))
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
    d.change(
        "add_samples",
        json!({"shapes":[[1,2],[1,2]],"sources":[{"headers":["1000","2000"]},{"headers":["fat","ash"]}]}),
    )
    .unwrap();
    assert_eq!(d.ask("bands", &json!({})).unwrap(), json!([1000., 2000.]));
    assert!(d.ask("bands", &json!({"unit":"nm"})).is_err());
    assert!(d.ask("bands", &json!({"src":1})).is_err());
    d.change("declare", json!({"header_unit":"nm","signal_type":"%R"}))
        .unwrap();
    assert_eq!(
        d.ask("bands", &json!({"unit":"cm-1"})).unwrap(),
        json!([10000., 5000.])
    );
    let signal = d.ask("signal", &json!({"detect":true})).unwrap();
    assert_eq!(signal["signal"], "reflectance%");
    assert_eq!(signal["detect"], false);
    assert_eq!(
        d.ask("signal", &json!({"redetect":true})).unwrap()["detect"],
        true
    );
    assert_eq!(d.ask("signal", &json!({"src":1})).unwrap()["detect"], true);
}

#[test]
fn classes_of_test_rows_do_not_renumber_training_classes() {
    let mut d = DatasetView::default();
    d.change("add_samples", json!({"shapes":[[3,1]]})).unwrap();
    d.change("add_targets", json!({"columns":[["oat","barley","oat"]]}))
        .unwrap();
    d.change("add_samples", json!({"shapes":[[2,1]],"partition":"test"}))
        .unwrap();
    d.change("add_targets", json!({"columns":[["barley","wheat"]]}))
        .unwrap();
    assert_eq!(
        d.ask("y", &json!({})).unwrap(),
        json!([[1.], [0.], [1.], [0.], [2.]])
    );
    assert_eq!(
        d.ask("y", &json!({"selector":{"y":"raw","partition":"test"}}))
            .unwrap(),
        json!([["barley"], ["wheat"]])
    );
    assert_eq!(d.ask("summary", &json!({})).unwrap()["num_classes"], 3);
    assert!(d
        .change("declare", json!({"task_type":"regression"}))
        .is_err());
    assert!(!d.ask("summary", &json!({})).unwrap()["task_type_declared"]
        .as_bool()
        .unwrap());
}

#[test]
fn task_and_class_count_follow_the_training_rows() {
    for (values, task) in [
        (json!([0.1, 0.25, 0.7, 0.9]), "regression"),
        (json!([0, 1, 0, 1]), "binary"),
        (json!([1, 2, 3, 1]), "multiclass"),
    ] {
        let mut d = DatasetView::default();
        d.change("add_samples", json!({"shapes":[[4,1]]})).unwrap();
        d.change("add_targets", json!({"columns":[values]}))
            .unwrap();
        assert_eq!(d.ask("summary", &json!({})).unwrap()["task_type"], task);
        if task != "regression" {
            d.change("declare", json!({"task_type":"classification"}))
                .unwrap();
            assert_eq!(d.ask("summary", &json!({})).unwrap()["task_type"], task);
        }
        d.change("declare", json!({"task_type":"regression"}))
            .unwrap();
        assert_eq!(
            d.ask("summary", &json!({})).unwrap()["task_type"],
            "regression"
        );
        assert!(d
            .change("add_targets", json!({"columns":[[1],[2]]}))
            .is_err());
    }
}

#[test]
fn targets_and_metadata_can_stop_between_partitions() {
    let mut d = DatasetView::default();
    d.change("add_samples", json!({"shapes":[[2,1]]})).unwrap();
    d.change("declare", json!({"task_type":"regression"}))
        .unwrap();
    assert!(d
        .change("add_targets", json!({"columns":[["cat","dog"]]}))
        .is_err());
    d.change("add_targets", json!({"columns":[[1.5]]})).unwrap();
    d.change("add_metadata", json!({"columns":{"a":[1]}}))
        .unwrap();
    d.change("add_samples", json!({"shapes":[[2,1]],"partition":"test"}))
        .unwrap();
    assert!(d.ask("check_row_counts", &json!({})).is_err());
    let answer = d.change("add_targets", json!({"columns":[[2.5]]})).unwrap();
    assert!(answer["earlier"]
        .as_str()
        .unwrap()
        .contains("partition 'train'"));
    let answer = d
        .change("add_metadata", json!({"columns":{"b":[2]}}))
        .unwrap();
    assert!(answer["warning"]
        .as_str()
        .unwrap()
        .contains("partition 'train'"));
    d.ask("check_row_counts", &json!({})).unwrap();
    assert_eq!(
        d.ask("metadata", &json!({})).unwrap(),
        json!({"a":[1,null,null,null],"b":[null,2,null,null]})
    );
    assert_eq!(
        d.ask("y", &json!({"selector":{"partition":"test"}}))
            .unwrap(),
        json!([])
    );
}

#[test]
fn metadata_numbers_use_the_classes_of_the_whole_column() {
    let mut d = wheat();
    let encoded = d
        .ask("metadata_numeric", &json!({"column":"site"}))
        .unwrap();
    assert_eq!(
        encoded,
        json!({"values":[0,0,1,1,0,2],"how":{"method":"label","classes":["A","B","C"]}})
    );
    let encoded = d
        .ask(
            "metadata_numeric",
            &json!({"column":"site","selector":{"partition":"test"},"method":"onehot"}),
        )
        .unwrap();
    assert_eq!(encoded["values"], json!([[1, 0, 0], [0, 0, 1]]));
    assert_eq!(
        d.ask("metadata_numeric", &json!({"column":"scan"}))
            .unwrap()["how"]["method"],
        "numeric"
    );
    assert!(d
        .ask(
            "metadata_numeric",
            &json!({"column":"scan","method":"hash"})
        )
        .is_err());
    for options in [
        json!({"column":"site","values":[0,0,0,0,0,0]}),
        json!({"column":"w","values":[0]}),
    ] {
        assert!(d.change("add_metadata_column", options).is_err());
    }
    assert!(d
        .change("update_metadata", json!({"column":"site","values":["X"]}))
        .is_err());
    d.change(
        "update_metadata",
        json!({"column":"site","values":["X","Y"],"selector":{"partition":"test"}}),
    )
    .unwrap();
    assert_eq!(
        d.ask("metadata", &json!({})).unwrap()["site"],
        json!(["A", "A", "B", "B", "X", "Y"])
    );
}

#[test]
fn repetition_groups_identities_and_effective_columns() {
    let mut d = wheat();
    d.change("declare", json!({"repetition":"site"})).unwrap();
    let repetitions = d.ask("repetitions", &json!({})).unwrap();
    assert_eq!(
        repetitions["groups"],
        json!([["A", [0, 1, 4]], ["B", [2, 3]], ["C", [5]]])
    );
    assert_eq!(repetitions["stats"]["mean"], 2.);
    assert!((repetitions["stats"]["std"].as_f64().unwrap() - 0.8165).abs() < 0.0001);
    assert_eq!(d.ask("summary", &json!({})).unwrap()["aggregate"], "site");
    d.change(
        "declare",
        json!({"repetition":false,"identity":{"sample_id":"site","group_id":"scan"}}),
    )
    .unwrap();
    let summary = d.ask("summary", &json!({})).unwrap();
    assert_eq!(summary["repetition"], "site");
    assert_eq!(summary["groups_column"], "scan");
    assert_eq!(summary["partitions"], json!({"train":4,"test":2}));
    for fields in [
        json!({"identity":{"group_id":"farm"}}),
        json!({"independent_unit_ids":"farm"}),
        json!({"aggregate":{"method":"sum"}}),
        json!({"aggregate":{"exclude_outliers":true,"threshold":0.5}}),
    ] {
        assert!(d.change("declare", fields).is_err());
    }
}

#[test]
fn folds_and_declarations_reach_the_record_but_tags_stay_local() {
    let mut d = wheat();
    d.change("declare",json!({"aggregate":{"column":"site","method":"median","exclude_outliers":true},"independent_unit_ids":"site"})).unwrap();
    d.change("set_folds", json!({"folds":[[[0,1],[2,3]]]}))
        .unwrap();
    d.change(
        "set_tag",
        json!({"name":"marked","sample":[0,1],"values":true}),
    )
    .unwrap();
    let item = d.declared().clone().record().unwrap().item;
    assert_eq!(item["repetition"], "site");
    assert_eq!(item["aggregate"]["method"], "median");
    assert_eq!(
        item["folds"][0]["validation_sample_ids"],
        json!(["s2", "s3"])
    );
    assert!(item["dataset"]["dataset"]["metadata"]
        .get("marked")
        .is_none());
}

#[test]
fn an_empty_dataset_has_no_task_or_folds() {
    let d = DatasetView::default();
    let info = d.ask("summary", &json!({})).unwrap();
    assert_eq!(info["num_samples"], 0);
    assert_eq!(info["n_sources"], 0);
    assert!(info["task_type"].is_null());
    assert_eq!(info["folds"], json!([]));
    assert!(d.ask("bands", &json!({})).is_err());
    assert!(d.ask("index_column", &json!({"name":"absent"})).is_err());
    assert!(d.indices("y", &json!({"selector":{"y":"scaled"}})).is_err());
}

#[test]
fn host_ids_survive_an_edit_and_match_the_record() {
    use nirs4all_io_core::dataset_item::{declared_rows, editable_dataset};
    use nirs4all_io_core::dataset_view::dataset_view;
    for fields in [json!({}), json!({"metadata":{"sample_id":["oak","ash"]}})] {
        let read = declared_rows(
            fields.as_object().unwrap().clone(),
            vec![vec![vec![Some(1.)], vec![Some(2.)]]],
        )
        .unwrap();
        let item = editable_dataset(read).unwrap().item;
        let ids = &item["dataset"]["dataset"]["sample_ids"];
        let changed=dataset_view(json!({"view":item["view"],"change":"set_tag","options":{"name":"keep","sample":ids,"values":true}})).unwrap();
        let rows = dataset_view(
            json!({"view":changed["view"],"ask":"rows","options":{"selector":{"keep":true}}}),
        )
        .unwrap();
        assert_eq!(&rows["answer"]["sample"], ids);
        assert!(!changed["view"].as_str().unwrap().contains("matrices"));
    }
}

#[test]
fn a_change_to_one_aggregate_setting_keeps_the_others() {
    let mut d = wheat();
    for fields in [
        json!({"column":"site"}),
        json!({"method":"median"}),
        json!({"exclude_outliers":true}),
    ] {
        d.change("declare", json!({"aggregate_fields":fields}))
            .unwrap();
    }
    let summary = d.ask("summary", &json!({})).unwrap();
    assert_eq!(
        summary["settings"]["aggregate"],
        json!({"column":"site","method":"median","exclude_outliers":true})
    );
    assert_eq!(summary["repetition"], "site");
    d.change("declare", json!({"aggregate_fields":{"method":null}}))
        .unwrap();
    assert!(d.ask("summary", &json!({})).unwrap()["settings"]["aggregate"]["method"].is_null());
    assert!(d
        .change("declare", json!({"aggregate_fields":{"method":"sum"}}))
        .is_err());
    for (column, message) in [
        (json!(true), "the target does not name the samples"),
        (json!(1), "`aggregate` is a metadata column"),
        (json!(["site"]), "`aggregate` is a metadata column"),
    ] {
        let refused = d
            .change("declare", json!({"aggregate_fields":{"column":column}}))
            .unwrap_err();
        assert!(refused.contains(message), "{refused}");
    }
    assert_eq!(
        d.ask("summary", &json!({})).unwrap()["aggregate"],
        json!("site")
    );
    assert!(d.change("declare", json!({"repetition":"farm"})).unwrap()["warning"].is_string());
}

#[test]
fn a_tag_can_be_removed() {
    let mut d = wheat();
    d.change(
        "set_tag",
        json!({"name":"flag","sample":[0,1],"values":true}),
    )
    .unwrap();
    d.change("remove_tag", json!({"name":"flag"})).unwrap();
    assert_eq!(d.ask("summary", &json!({})).unwrap()["tags"], json!([]));
    let refused = d.change("remove_tag", json!({"name":"flag"})).unwrap_err();
    assert_eq!(refused, "Unknown tag 'flag'");
}

#[test]
fn each_copy_has_its_own_marks_and_the_values_of_its_original() {
    let mut d = wheat();
    let ids=d.change("augment_samples",json!({"shapes":[[3,3]],"selector":{"sample":[0,1]},"augmentation":"noise","count":[1,2]})).unwrap();
    assert_eq!(ids["sample"], json!([6, 7, 8]));
    let copy = json!({"selector":{"sample":[7]}});
    assert_eq!(d.indices("x", &copy).unwrap(), [7]);
    assert_eq!(d.indices("y", &copy).unwrap(), [1]);
    let both = json!({"selector":{"sample":[0,6,7]}});
    assert_eq!(d.indices("x", &both).unwrap(), [0, 6, 7]);
    d.change(
        "set_tag",
        json!({"name":"marked","sample":[7],"values":true}),
    )
    .unwrap();
    assert_eq!(
        d.ask(
            "index_column",
            &json!({"name":"origin","selector":{"marked":true}})
        )
        .unwrap(),
        json!([1])
    );
    assert_eq!(
        d.indices("metadata", &json!({"selector":{"partition":"train"}}))
            .unwrap(),
        [0, 1, 2, 3, 0, 1, 1]
    );
    assert_eq!(
        d.indices("x", &json!({"include_augmented":false})).unwrap(),
        [0, 1, 2, 3, 4, 5]
    );
    assert!(d.change("add_samples", json!({"shapes":[[1,3]]})).is_err());
    let record = d.declared().clone().record().unwrap().item;
    assert_eq!(
        record["dataset"]["copy_of"],
        json!([null, null, null, null, null, null, "s0", "s1", "s1"])
    );
    assert_eq!(
        record["dataset"]["dataset"]["y"]["values"],
        json!([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 1.5, 2.5, 2.5])
    );
}

#[test]
fn a_copy_has_one_name_in_the_table_and_in_the_record() {
    for own in [
        json!({"sample_ids": [1, 2]}),
        json!({"metadata": {"sample_id": [1, 2]}}),
    ] {
        let mut rows = json!({"name": "corn", "partitions": ["train", "train"],
            "sources": [{"shape": [2, 1]}], "targets": [[1.5, 2.5]]});
        rows.as_object_mut()
            .unwrap()
            .extend(own.as_object().unwrap().clone());
        let (mut table, _) = DatasetView::new(serde_json::from_value(rows).unwrap()).unwrap();
        for copies in [["1:copy0", "2:copy1"], ["1:copy2", "2:copy3"]] {
            let options = json!({"shapes": [[2, 1]], "selector": {"sample": ["1", "2"]}, "augmentation": "shift"});
            let made = table.change("augment_samples", options).unwrap();
            assert_eq!(made["sample"], json!(copies), "{own}");
        }
        let found = table.indices(
            "x",
            &json!({"selector": {"sample": [2]}, "include_augmented": false}),
        );
        assert_eq!(found.unwrap(), [1], "{own}");
        let ids = json!(["1", "2", "1:copy0", "2:copy1", "1:copy2", "2:copy3"]);
        let seen = table.ask("rows", &json!({})).unwrap();
        let seen = seen["sample"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.to_string().replace('"', ""));
        assert_eq!(json!(seen.collect::<Vec<_>>()), ids, "{own}");
    }
}

#[test]
fn dataset_view_inferred_and_aggregate_groups_count_scans() {
    for name in ["sample_id", "leaf"] {
        let mut d = DatasetView::default();
        d.change("add_samples", json!({"shapes":[[4,1]]})).unwrap();
        d.change(
            "add_metadata",
            json!({"columns":{(name):["a","a","b","b"]}}),
        )
        .unwrap();
        if name == "leaf" {
            d.change("declare", json!({"aggregate":{"column":"leaf"}}))
                .unwrap();
        }
        assert_eq!(d.ask("summary", &json!({})).unwrap()["repetition"], name);
        let rep = d.ask("repetitions", &json!({})).unwrap();
        assert_eq!(rep["stats"]["n_groups"], 2);
        assert_eq!(rep["groups"], json!([["a", [0, 1]], ["b", [2, 3]]]));
    }
}

#[test]
fn dataset_view_aligns_sources_and_bands_for_rows_and_copies() {
    let rows = rows_of_shapes(
        json!({"sources":[{"name":"A","headers":[1000,1010]},{"name":"B"}]})
            .as_object()
            .unwrap()
            .clone(),
        &[(2, 2), (2, 1)],
    )
    .unwrap();
    let mut d = DatasetView::new(rows).unwrap().0;
    for action in ["add_samples", "augment_samples"] {
        let answer = d
            .change(
                action,
                json!({
                    "shapes":[[1,1],[1,2]],
                    "sources":[{"name":"B"},{"name":"A","headers":[1010,1000]}],
                    "selector":{"sample":"s0"}
                }),
            )
            .unwrap();
        assert_eq!(
            answer["order"],
            json!([{"source":1,"columns":[1,0]},{"source":0,"columns":null}])
        );
    }
}

#[test]
fn dataset_view_records_match_a_single_declaration() {
    use proptest::prelude::RngCore;
    use proptest::test_runner::{RngAlgorithm, TestRng};
    use serde_json::Value;

    let sources =
        json!([{"name":"A","headers":[1000,1010],"unit":"nm"},{"name":"B","headers":["fat"]}]);
    for seed in 0..384u32 {
        let mut rng = TestRng::from_seed(RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(8));
        let mut pick = |limit: usize| rng.next_u32() as usize % limit;
        let n = 5 + pick(9);
        let train = 3 + pick(n - 2);
        let kind = pick(3);
        let copies = (0..pick(4)).map(|_| pick(train)).collect::<Vec<_>>();
        let ids = (0..n + copies.len())
            .map(|i| match kind {
                0 => json!(format!("s{i}")),
                1 => json!(format!("row{i}")),
                _ => json!(9007199254740993u64 + i as u64),
            })
            .collect::<Vec<_>>();
        let mut parts = vec!["train"; train];
        parts.resize(n, ["val", "test", "predict"][pick(3)]);
        parts.resize(n + copies.len(), "train");
        let labels = (0..n).map(|i| format!("leaf{}", i / 2)).collect::<Vec<_>>();
        let mut y = (0..n)
            .map(|i| {
                if i > 0 && pick(4) == 0 {
                    Value::Null
                } else {
                    json!(i as f64 + 0.25)
                }
            })
            .collect::<Vec<_>>();
        let target_rows = if pick(3) == 0 { train } else { n };
        y.truncate(target_rows);
        let first = json!({
            "sources":sources, "partitions":["train"], "sample_ids":(kind!=0).then_some(&ids[..2])
        });
        let first = rows_of_shapes(first.as_object().unwrap().clone(), &[(2, 2), (2, 1)]).unwrap();
        let mut d = DatasetView::new(first).unwrap().0;
        let mut start = 0;
        while start < n {
            let end = if start == 0 {
                2
            } else {
                start + 1 + pick(n - start)
            };
            if start > 0 {
                let k = end - start;
                let flip = pick(2) == 0;
                let mut more = json!({
                    "shapes":[[k,2],[k,1]], "sources":sources, "partition":parts[start..end],
                    "sample":(kind!=0).then_some(&ids[start..end])
                });
                if flip {
                    more["sources"][0]["headers"] = json!([1010, 1000]);
                }
                let swap = pick(2) == 0;
                if swap {
                    more["shapes"].as_array_mut().unwrap().reverse();
                    more["sources"].as_array_mut().unwrap().reverse();
                }
                let answer = d.change("add_samples", more).unwrap();
                assert_eq!(answer["order"][0]["source"], usize::from(swap));
                if flip {
                    assert_eq!(answer["order"][0]["columns"], json!([1, 0]));
                }
            }
            let metadata =
                json!({"columns":{"sample_id":labels[start..end],"lot":vec![1;end-start]}});
            let targets = json!({"columns":[y[start.min(target_rows)..end.min(target_rows)]]});
            let mut steps = [("add_targets", targets), ("add_metadata", metadata)];
            if pick(2) == 0 {
                steps.reverse();
            }
            for (step, options) in steps {
                if step != "add_targets" || start < target_rows {
                    d.change(step, options).unwrap();
                }
            }
            if start == 0 && kind == 0 {
                d.change("declare", json!({"identity":{"sample_id":"sample_id"}}))
                    .unwrap();
            }
            start = end;
        }
        let plot = (0..n).map(|_| pick(3)).collect::<Vec<_>>();
        d.change(
            "add_metadata_column",
            json!({"column":"plot","values":plot}),
        )
        .unwrap();
        let at = pick(train);
        d.change(
            "set_tag",
            json!({"name":"marked","sample":[ids[at]],"values":true}),
        )
        .unwrap();
        let mut lot = vec![1; n];
        if pick(2) == 0 {
            d.change(
                "update_metadata",
                json!({"column":"lot","selector":{"marked":true},"values":["pending"]}),
            )
            .unwrap();
        }
        for _ in 0..1 + pick(4) {
            lot[at] = 2 + pick(3);
            d.change(
                "update_metadata",
                json!({"column":"lot","selector":{"marked":true},"values":[lot[at]]}),
            )
            .unwrap();
        }
        if pick(2) == 0 {
            let scans = (0..n).map(|i| format!("scan{i}")).collect::<Vec<_>>();
            d.change(
                "update_metadata",
                json!({"column":"sample_id","values":scans}),
            )
            .unwrap();
            d.change(
                "update_metadata",
                json!({"column":"sample_id","values":labels}),
            )
            .unwrap();
        }
        let mut fields =
            json!({"independent_unit_ids":"plot","groups":"lot","task_type":"regression"});
        match pick(3) {
            0 => fields["repetition"] = json!("sample_id"),
            1 => fields["aggregate"] = json!({"column":"sample_id","method":"median"}),
            _ => (),
        }
        d.change("declare", fields.clone()).unwrap();
        let folds = json!([[ids[..2], ids[2..train]]]);
        d.change("set_folds", json!({"folds":folds})).unwrap();
        for &origin in &copies {
            d.change(
                "augment_samples",
                json!({
                    "shapes":[[1,2],[1,1]],"selector":{"sample":ids[origin]},"augmentation":"noise"
                }),
            )
            .unwrap();
        }
        let invalid = pick(6);
        match invalid {
            0 => {
                y.resize(n + 1, json!(1.5));
                d.change("add_targets", json!({"columns":[y[target_rows..]]}))
                    .unwrap();
            }
            1 => {
                fields["groups"] = json!(vec![1; n + 1]);
                d.change("declare", json!({"groups":fields["groups"]}))
                    .unwrap();
            }
            _ => (),
        }
        let count = ids.len();
        let mut final_rows = json!({"name":"array_dataset","sources":sources,"partitions":parts,
            "sample_ids":(kind!=0).then_some(ids),"targets":[y],"metadata":{"sample_id":labels,"lot":lot,"plot":plot},
            "folds":folds,"copies":copies});
        final_rows
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let once = rows_of_shapes(
            final_rows.as_object().unwrap().clone(),
            &[(count, 2), (count, 1)],
        )
        .unwrap();
        let expected = once.record();
        assert_eq!(expected.is_err(), invalid < 2, "seed {seed}: {expected:?}");
        assert_eq!(d.declared().clone().record(), expected, "seed {seed}");
    }
}

#[test]
fn dataset_view_appending_named_rows_keeps_the_names_of_the_first_rows() {
    let first = json!({"metadata":{"sample_id":["oak","ash"]}});
    let rows = rows_of_shapes(first.as_object().unwrap().clone(), &[(2, 1)]).unwrap();
    let mut d = DatasetView::new(rows).unwrap().0;
    d.change("add_samples", json!({"shapes":[[1,1]],"sample":["elm"]}))
        .unwrap();
    assert_eq!(
        d.ask("rows", &json!({})).unwrap()["sample"],
        json!(["oak", "ash", "elm"])
    );
}

#[test]
fn declaration_metadata_ids_replace_positions() {
    let mut d = DatasetView::default();
    d.change("add_samples", json!({"shapes":[[12,1]]})).unwrap();
    d.change(
        "add_metadata",
        json!({"columns":{"sample_id":(0..12).rev().collect::<Vec<_>>()}}),
    )
    .unwrap();
    assert_eq!(
        d.positions(&json!({"sample":2}), false, false).unwrap(),
        [9]
    );
}

#[test]
fn declaration_y_is_a_metadata_column() {
    let mut d = wheat();
    d.change(
        "add_metadata_column",
        json!({"column":"y","values":["A","B","A","B","A","B"]}),
    )
    .unwrap();
    let options = json!({"selector":{"y":"A"}});
    assert_eq!(d.indices("x", &options).unwrap(), [0, 2, 4]);
    assert_eq!(d.indices("y", &options).unwrap(), [0, 2, 4]);
}

#[test]
fn declaration_excess_targets_are_not_truncated() {
    let mut d = wheat();
    d.change("add_targets", json!({"columns":[[7.5]]})).unwrap();
    assert!(d.indices("y", &json!({})).is_err());
}

#[test]
fn declaration_named_targets_follow_the_first_table() {
    let mut d = DatasetView::default();
    d.change("add_samples", json!({"shapes":[[2,1]]})).unwrap();
    for (names, columns) in [
        (json!(["a", "b"]), json!([[1.25], [101.25]])),
        (json!(["b", "a"]), json!([[102.25], [2.25]])),
    ] {
        d.change(
            "add_targets",
            json!({"target_names":names,"columns":columns}),
        )
        .unwrap();
    }
    assert_eq!(d.declared().targets[0], [json!(1.25), json!(2.25)]);
    let error = d
        .change(
            "add_targets",
            json!({"target_names":["b","c"],"columns":[[3],[4]]}),
        )
        .unwrap_err();
    assert!(error.contains("a") && error.contains("c"), "{error}");
}

#[test]
fn declaration_folds_use_the_same_metadata_ids_as_selectors() {
    let rows = json!({"metadata":{"sample_id":[2,1,0]}, "folds":[[[0,1],[2]]]});
    let d = rows_of_shapes(rows.as_object().unwrap().clone(), &[(3, 1)]).unwrap();
    assert_eq!(
        d.record().unwrap().item["folds"][0]["validation_sample_ids"],
        json!(["2"])
    );
}

#[test]
fn declaration_selectors_on_y_do_not_consume_read_options() {
    let mut d = wheat();
    d.change(
        "add_metadata_column",
        json!({"column":"y","values":["raw","B","A","B","A","B"]}),
    )
    .unwrap();
    assert_eq!(d.positions(&json!({"y":"raw"}), false, false).unwrap(), [0]);
    assert_eq!(
        d.indices("y", &json!({"selector":{"y":"raw"}}))
            .unwrap()
            .len(),
        6
    );
}

#[test]
fn declaration_mismatched_names_list_both_tables() {
    for (key, first, second) in [
        ("name", json!("nir"), json!("mir")),
        ("headers", json!(["low", "middle"]), json!(["low", "high"])),
    ] {
        let mut d = DatasetView::default();
        let add = |value| json!({"shapes":[[1,2]],"sources":[{(key):value}]});
        d.change("add_samples", add(&first)).unwrap();
        let error = d.change("add_samples", add(&second)).unwrap_err();
        assert!(
            error.contains(if key == "name" { "mir" } else { "high" })
                && error.contains(if key == "name" { "nir" } else { "middle" }),
            "{error}"
        );
    }
}

#[test]
fn declaration_orders_the_first_targets_when_declared_beforehand() {
    let mut view = DatasetView::default();
    view.change("add_samples", json!({"shapes":[[1,2]]}))
        .unwrap();
    view.change("declare", json!({"target_names":["a","b"]}))
        .unwrap();
    view.change(
        "add_targets",
        json!({"columns":[[101.5],[1.5]],"target_names":["b","a"]}),
    )
    .unwrap();
    assert_eq!(view.declared().targets[0], [json!(1.5)]);
}

#[test]
fn declaration_folds_refuse_positions_when_the_rows_have_names() {
    let rows = json!({"metadata":{"sample_id":[20,21,22]}, "folds":[[[20,21],[2]]]});
    let view = rows_of_shapes(rows.as_object().unwrap().clone(), &[(3, 1)]).unwrap();
    assert!(view.record().err().is_some_and(|e| e.contains("2")));
}

#[test]
fn declaration_sources_match_even_when_their_names_are_numbered() {
    use nirs4all_io_core::dataset_item::{dataset_item, declared_rows};
    use nirs4all_io_core::training_record::append_rows;
    let record = |id: &str, names: [&str; 2], values: [f64; 2]| {
        let rows = json!({"sample_ids":[id], "sources":names.map(|name| json!({"name":name}))});
        let read = declared_rows(
            rows.as_object().unwrap().clone(),
            values.map(|v| vec![vec![Some(v)]]).into(),
        )
        .unwrap();
        dataset_item(read).unwrap().item["dataset"].take()
    };
    let mut train = record("a", ["source_0", "source_1"], [1., 2.]);
    let test = record("b", ["source_1", "source_0"], [20., 10.]);
    append_rows(&mut train, &test, "test", "test_data", &mut vec![]).unwrap();
    assert_eq!(
        train["dataset"]["sources"][0]["array"]["values"][1],
        json!([10.])
    );
}

#[test]
fn selectors_give_a_callback_only_the_cells_with_values() {
    let mut d = wheat();
    let cells = |d: &DatasetView, name| d.ask("selector_cells", &json!({"name":name})).unwrap();
    assert_eq!(cells(&d, "scan")["positions"], json!([0, 1, 2, 3, 4]));
    d.change(
        "set_tag",
        json!({"name":"flag","sample":[0,1],"values":[true,false]}),
    )
    .unwrap();
    assert_eq!(cells(&d, "flag")["values"], json!([true, false]));
    assert_eq!(cells(&d, "partition")["values"][4], "test");
}

#[test]
fn a_view_accepts_the_short_and_long_task_names() {
    for (alias, name) in [
        ("reg", "regression"),
        ("binary_classification", "binary"),
        ("multiclass_classification", "multiclass"),
    ] {
        let mut d = wheat();
        d.change("declare", json!({"task_type":alias})).unwrap();
        assert_eq!(d.ask("summary", &json!({})).unwrap()["task_type"], name);
    }
}

#[test]
fn signal_request_keeps_the_requested_confidence() {
    use nirs4all_io_core::dataset_view::signal_request;
    for (info, threshold) in [
        (json!({}), 0.7),
        (json!({"confidence_threshold":0.35}), 0.35),
    ] {
        assert_eq!(
            signal_request(&info)["operation"]["params"]["confidence_threshold"],
            threshold
        );
    }
}

#[test]
fn preprocessed_spectra_have_their_own_signal() {
    use nirs4all_io_core::dataset_view::signal_result;
    let answer = |reason: &str| {
        signal_result(&json!([
            {"name":"signal_type","value":0.0}, {"name":"confidence","value":0.9},
            {"name":"reason","values":[reason]},
        ]))
        .unwrap()["signal"]
            .take()
    };
    assert_eq!(
        answer("Data appears preprocessed (centered/normalized)"),
        "preprocessed"
    );
    assert_eq!(answer("All-NaN data"), "unknown");
}

#[test]
fn dataset_view_edits_keep_the_labels_of_existing_rows() {
    fn record(view: &DatasetView) -> Value {
        view.declared().clone().record().unwrap().item["dataset"].take()
    }
    fn with_values(record: &Value) -> Value {
        let mut full = record.clone();
        for source in full["dataset"]["sources"].as_array_mut().unwrap() {
            let [n, width]: [usize; 2] =
                serde_json::from_value(source["array"]["shape"].clone()).unwrap();
            source["array"]["values"] = json!(vec![vec![0.; width]; n]);
        }
        nirs4all_io_core::public_dataset::normalize_dataset(&full).unwrap()
    }
    fn reopen(record: &Value) -> DatasetView {
        let view = DatasetView::from_record(&with_values(record)).unwrap();
        serde_json::from_value(json!(view)).unwrap()
    }
    fn select(view: &DatasetView, order: &[usize]) -> DatasetView {
        let mut rows = view.declared().clone();
        let copies = rows
            .copies
            .iter()
            .enumerate()
            .filter(|(_, r)| order.contains(r))
            .map(|(i, _)| 8 + i);
        let train = order.iter().copied().chain(copies).collect::<Vec<_>>();
        rows.partitions = serde_json::from_value(json!({"train":train,"test":[]})).unwrap();
        DatasetView::new(rows).unwrap().0
    }

    let blank = rows_of_shapes(Default::default(), &[(2, 1)]).unwrap();
    let blank = DatasetView::new(blank).unwrap().0;
    let numbered = record(&blank);
    for mut view in [blank, reopen(&numbered)] {
        view.change("add_metadata", json!({"columns":{"sample_id":["a","a"]}}))
            .unwrap();
        // Rows without a name take the first one that they are given.
        assert_eq!(record(&view)["origin_ids"], json!(["a", "a"]));
    }
    let mut numeric = wheat();
    numeric
        .change("declare", json!({"repetition":"scan"}))
        .unwrap();
    let groups = numeric.ask("repetitions", &json!({})).unwrap()["groups"].clone();
    assert_eq!(groups[0], json!([1, [0, 2, 4]]));
    numeric
        .change(
            "update_metadata",
            json!({"column":"scan","selector":{"sample":2},"values":[9]}),
        )
        .unwrap();
    let corrected = numeric.ask("repetitions", &json!({})).unwrap()["groups"].clone();
    assert_eq!(corrected[0], json!([1, [0, 4]]));
    assert_eq!(corrected[2], json!([9, [2]]));
    // Later rows can turn whole numbers into decimal ones: 1 and 1.0 name one sample.
    let rows = |shapes: &[[usize; 2]]| json!({ "shapes": shapes });
    let mut counted = DatasetView::default();
    let mut scan = |rows: Value, ids: Value| {
        let told = counted.change("add_samples", rows).unwrap();
        counted
            .change("add_metadata", json!({"columns":{"sample_id":ids}}))
            .unwrap();
        told["warning"].clone()
    };
    scan(rows(&[[4, 2]]), json!([1, 2, 1, 2]));
    assert_eq!(scan(rows(&[[2, 2]]), json!([1.0, 2.5])), Value::Null);
    let groups = counted.ask("repetitions", &json!({})).unwrap()["groups"].clone();
    assert_eq!(groups, json!([[1.0, [0, 2, 4]], [2.0, [1, 3]], [2.5, [5]]]));
    // Without a declared column nobody knows the sample of a new scan.
    counted
        .change("declare", json!({"name":"counted"}))
        .unwrap();
    let made = record(&counted);
    let full = with_values(&made);
    let options = json!({"record":full,"metadata":{"pear":["a","b","a","b","a","c"]}});
    let mut lost = reopen(&counted.ask("selected_record", &options).unwrap());
    let told = lost.change("add_samples", rows(&[[1, 2]])).unwrap();
    let told = told["warning"].as_str().unwrap();
    assert!(told.contains("Declare `repetition`"), "{told}");
    let fruit = json!(["a", "b", "c", "d", "a", "b", "c", "d"]);
    let scans = json!(["A", "B", "C", "D", "E", "F", "G", "H"]);
    let lots = json!(["p", "p", "q", "q", "p", "p", "q", "q"]);
    let order = [1, 2, 0, 3, 5, 6, 4, 7];
    for mut fields in [
        json!({}),
        json!({"metadata":{"sample_id":scans}}),
        json!({"sample_ids":scans,"metadata":{"sample_id":scans}}),
        json!({"sample_ids":[10,20,30,40,50,60,70,80]}),
        json!({"sample_ids":["s0","s1","s2","s3","s4","s5","s6","s7"]}),
        json!({"identity":{"sample_id":"fruit","group_id":"barcode"}}),
        json!({"identity":{"sample_id":"fruit","observation_id":"scan"}}),
        json!({"identity":{"sample_id":"scan"}}),
        json!({"repetition":"fruit"}),
        json!({"groups":lots}),
        json!({"groups":"barcode","independent_unit_ids":"fruit"}),
        json!({"repetition":"fruit","independent_unit_ids":"fruit","groups":"barcode","copies":[0,1]}),
        json!({"repetition":"fruit","partitions":{"train":[0,1,4,5],"val":[2,3,6,7]}}),
        json!({"origin_ids":fruit,"unit_ids":fruit,"repetition_ids":scans,"fold_ids":lots,
               "numbered_rows":true,"sample_ids":["s0","s1","s2","s3","s4","s5","s6","s7"]}),
    ] {
        let mut metadata = json!({"fruit":fruit,"barcode":fruit,"lot":lots,"scan":scans});
        if let Some(extra) = fields["metadata"].as_object() {
            metadata.as_object_mut().unwrap().extend(extra.clone());
        }
        fields["metadata"] = metadata;
        if fields.get("origin_ids").is_some() {
            fields["metadata"]["sample_id"] = json!(["a", "a", "b", "b", "c", "c", "d", "d"]);
        }
        fields["targets"] = json!([[10, 20, 30, 40, 10, 20, 30, 40]]);
        fields["task_type"] = json!("regression");
        let n = 8 + fields["copies"].as_array().map_or(0, Vec::len);
        let rows = rows_of_shapes(fields.as_object().unwrap().clone(), &[(n, 2), (n, 1)]).unwrap();
        let fresh = DatasetView::new(rows).unwrap().0;
        let original = record(&fresh);
        if fields.get("origin_ids").is_some() {
            assert!(original.get("declared_columns").is_none());
            assert_eq!(original["origin_ids"], fruit);
        }
        let reordered = select(&fresh, &order);
        let chosen = record(&reordered);
        let ids = &original["dataset"]["sample_ids"];
        let old = &chosen["dataset"]["sample_ids"];
        for (i, &j) in order.iter().enumerate() {
            assert_eq!(old[i], ids[j]);
            assert_eq!(chosen["origin_ids"][i], original["origin_ids"][j]);
            assert_eq!(chosen["fold_ids"][i], original["fold_ids"][j]);
            for name in ["independent_unit_ids", "repetition_ids"] {
                assert_eq!(chosen["dataset"][name][i], original["dataset"][name][j]);
            }
            assert_eq!(
                chosen["dataset"]["groups"]["values"][i],
                original["dataset"]["groups"]["values"][j]
            );
        }
        if n > 8 {
            assert_eq!(chosen["copy_of"], original["copy_of"]);
        }
        for base in [fresh, reordered] {
            let before = record(&base);
            let once = reopen(&before);
            let twice = reopen(&record(&once));
            let ids = &before["dataset"]["sample_ids"];
            let edits = |view: &DatasetView| {
                assert_eq!(record(view), before);
                assert_eq!(
                    view.indices("places", &json!({"sample":ids})).unwrap(),
                    (0..n).collect::<Vec<_>>()
                );
                let mut results = Vec::new();
                let mut edit = |steps: &[(&str, Value)]| {
                    let mut changed = view.clone();
                    for (operation, options) in steps {
                        changed.change(operation, options.clone()).unwrap();
                    }
                    let made = changed.declared().clone().record().unwrap().item;
                    results.push(made.clone());
                    made["dataset"].clone()
                };
                let more = json!({"shapes":[[2,2],[2,1]]});
                let targets = ("add_targets", json!({"columns":[[10,20]]}));
                let metadata = (
                    "add_metadata",
                    json!({"columns":{"fruit":["a","b"],"barcode":["x","y"],"lot":["p","p"],"scan":["I","J"]}}),
                );
                if n == 8 {
                    let added = edit(&[
                        ("add_samples", more.clone()),
                        targets.clone(),
                        metadata.clone(),
                    ]);
                    assert_eq!(
                        &added["origin_ids"].as_array().unwrap()[..8],
                        before["origin_ids"].as_array().unwrap()
                    );
                    if fields["repetition"] == "fruit" || fields["identity"]["sample_id"] == "fruit"
                    {
                        assert_eq!(added["origin_ids"][8], "a");
                    }
                    if fields["identity"]["observation_id"] == "scan"
                        || fields["identity"]["sample_id"] == "scan"
                    {
                        assert_eq!(added["dataset"]["sample_ids"][8], "I");
                    }
                    edit(&[(
                        "add_samples",
                        json!({"shapes":[[2,2],[2,1]],"partition":"test"}),
                    )]);
                    let mut repeated = metadata.clone();
                    repeated.1["columns"]["scan"] = json!(["A", "B"]);
                    let again = edit(&[("add_samples", more.clone()), targets.clone(), repeated]);
                    if fields["identity"]["sample_id"] == "scan" {
                        assert_eq!(again["origin_ids"][8], "A");
                        assert_ne!(again["dataset"]["sample_ids"][8], "A");
                    }
                } else {
                    assert!(view.clone().change("add_samples", more.clone()).is_err());
                }
                let tag = (
                    "set_tag",
                    json!({"name":"keep","sample":ids[0],"values":true}),
                );
                assert_eq!(edit(&[tag]), before);
                let copies = edit(&[(
                    "augment_samples",
                    json!({"shapes":[[2,2],[2,1]],"selector":{"sample":[ids[0],ids[1]]}}),
                )]);
                assert_eq!(copies["copy_of"][n], ids[0]);
                let add = (
                    "add_metadata_column",
                    json!({"column":"site","values":lots}),
                );
                for column in fields["metadata"].as_object().unwrap().keys() {
                    let changed = edit(&[
                        add.clone(),
                        (
                            "update_metadata",
                            json!({"column":column,"values":lots,"include_augmented":false}),
                        ),
                    ]);
                    let mut expected = before.clone();
                    expected["dataset"]["metadata"] = changed["dataset"]["metadata"].clone();
                    // A corrected column names its samples, units and groups again.
                    let parent = |i: usize| {
                        let ids = ids.as_array().unwrap();
                        ids.iter().position(|id| before["copy_of"][i] == *id)
                    };
                    let labels = (0..n).map(|i| lots[parent(i).unwrap_or(i)].clone());
                    let labels = json!(labels.collect::<Vec<_>>());
                    let identity = &fields["identity"];
                    let scans_only = fields.get("sample_ids").is_none() && column == "sample_id";
                    if [&fields["repetition"], &identity["sample_id"]].contains(&&json!(column))
                        || scans_only
                    {
                        expected["origin_ids"] = labels.clone();
                    }
                    if fields["independent_unit_ids"] == *column {
                        expected["dataset"]["independent_unit_ids"] = labels.clone();
                    }
                    if [&fields["groups"], &identity["group_id"]].contains(&&json!(column)) {
                        expected["dataset"]["groups"]["values"] = labels;
                    }
                    assert_eq!(changed, expected, "{column} {fields}");
                }
                let changed = edit(&[("declare", json!({"repetition":"lot","groups":"lot"}))]);
                assert_eq!(changed["origin_ids"], before["dataset"]["metadata"]["lot"]);
                assert_eq!(
                    changed["dataset"]["groups"]["values"],
                    changed["origin_ids"]
                );
                let train = json!([ids[0], ids[1], ids[4], ids[5]]);
                let held = json!([ids[2], ids[3], ids[6], ids[7]]);
                let folds = edit(&[
                    ("set_folds", json!({"folds":[[train,held]]})),
                    ("set_folds", json!({"folds":[[held,train]]})),
                ]);
                assert_eq!(folds["fold_ids"], json!(vec![Value::Null; n]));
                let full = with_values(&before);
                let replaced = view
                    .ask(
                        "selected_record",
                        &json!({"record":full,"metadata":{"fruit":lots}}),
                    )
                    .unwrap();
                let updated = record(&reopen(&replaced));
                assert_eq!(updated["origin_ids"], replaced["origin_ids"]);
                results.push(updated);
                let renamed = view
                    .ask(
                        "selected_record",
                        &json!({"record":full,"sample_ids":scans}),
                    )
                    .unwrap();
                assert_eq!(record(&reopen(&renamed))["dataset"]["sample_ids"], scans);
                for keep in [json!(["fruit"]), json!(["lot"]), json!([])] {
                    let projected = view
                        .ask(
                            "selected_record",
                            &json!({"record":full,"metadata_columns":keep}),
                        )
                        .unwrap();
                    let mut changed = reopen(&projected);
                    if keep == json!([]) {
                        assert!(projected.get("declared_columns").is_none());
                        assert_eq!(record(&changed)["origin_ids"], projected["origin_ids"]);
                        changed
                            .change("add_metadata", json!({"columns":{"sample_id":lots}}))
                            .unwrap();
                        let updated = record(&changed);
                        // Only rows without a name take this one.
                        let expected = match projected["numbered_rows"] == true {
                            true => json!(&lots.as_array().unwrap()[..8]),
                            false => projected["origin_ids"].clone(),
                        };
                        assert_eq!(updated["origin_ids"], expected, "{fields}");
                        results.push(updated);
                        continue;
                    }
                    if fields["repetition"] == "fruit" && keep[0] == "fruit" {
                        assert_eq!(projected["declared_columns"]["repetition"], "fruit");
                    }
                    changed.change("add_samples", more.clone()).unwrap();
                    for (op, options) in [targets.clone(), metadata.clone()] {
                        changed.change(op, options).unwrap();
                    }
                    let appended = record(&changed);
                    if fields["repetition"] == "fruit" {
                        assert_eq!(
                            appended["origin_ids"][8],
                            if keep[0] == "fruit" { "a" } else { "s8" }
                        );
                    }
                    results.push(appended);
                }
                if n == 8 {
                    let mut rows = view.declared().clone();
                    rows.partitions = serde_json::from_value(
                        json!({"train":[0,1,4,5],"unused":[2,3,6,7],"test":[]}),
                    )
                    .unwrap();
                    results.push(rows.record().unwrap().item);
                }
                results.push(record(&select(view, &[0, 1, 3, 4, 5, 7])));
                results.push(record(&select(view, &order)));
                results
            };
            let expected = edits(&base);
            for view in [once, twice] {
                for (i, (left, right)) in edits(&view).iter().zip(&expected).enumerate() {
                    assert_eq!(left, right, "edit {i} {fields}");
                }
            }
        }
    }
}
