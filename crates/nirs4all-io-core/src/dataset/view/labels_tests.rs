// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Many edits give the dataset of one declaration, and keep the labels of the rows.
use dag_ml_data_core::Matrix;
use indexmap::IndexMap;
use proptest::prelude::RngCore;
use proptest::test_runner::{RngAlgorithm, TestRng};
use serde_json::{json, Value};

use super::super::tests::{change, given, samples, view_of};
use super::*;
use crate::dataset::check::CheckedDataset;
use crate::dataset::given::GivenPartitions;
use crate::dataset_rows::Chosen;

/// Everything that a dataset says of its rows and its columns.
fn shown(data: &Dataset) -> Value {
    let rows = &data.rows;
    let count = rows.len();
    let texts = |codes: &Option<Codes>| {
        let codes = codes.as_ref();
        codes.map(|codes| {
            (0..count)
                .map(|row| json!(codes.text(row)))
                .collect::<Value>()
        })
    };
    let cells = |column: &Column| column.cells().map(|cell| cell.json()).collect::<Value>();
    let copied = (0..count).map(|row| rows.copied(row));
    let sources = data.sources.iter().map(|source| {
        let axis = &source.axes[0];
        let features = source.features.as_ref();
        json!({
            "name": *source.name,
            "columns": axis.size,
            "unit": axis.unit.as_ref().map(|unit| unit.to_string()),
            "places": axis.places.as_ref().map(cells),
            "features": features.map(|names| names.iter().map(|name| name.to_string()).collect::<Vec<_>>()),
            "signal": source.signal.map(|signal| signal.value()),
        })
    });
    let folds = data.listed_folds.iter();
    let folds = folds.map(|fold| json!([*fold.id, fold.train.to_vec(), fold.validation.to_vec()]));
    let target = data.target.as_ref().map(|target| {
        let names = target.names.iter().map(|name| name.to_string());
        json!([
            names.collect::<Vec<_>>(),
            target.columns.iter().map(cells).collect::<Value>()
        ])
    });
    let metadata = data
        .metadata
        .iter()
        .map(|(name, column)| (name.clone(), cells(column)));
    let copies = copied.map(|copied| copied.map(|row| rows.names[row].to_string()));
    json!({
        "name": data.name,
        "names": rows.names.iter().map(|name| name.as_str()).collect::<Vec<_>>(),
        "numbered": rows.unnamed == Unnamed::All,
        "partitions": (0..count).map(|row| rows.partition(row)).collect::<Vec<_>>(),
        "origins": (0..count).map(|row| rows.origin(row)).collect::<Vec<_>>(),
        "folds": texts(&rows.folds),
        "groups": rows.groups.as_ref().map(cells),
        "units": texts(&rows.units),
        "repetitions": texts(&rows.repetitions),
        "copies": copies.collect::<Vec<_>>(),
        "sources": sources.collect::<Value>(),
        "target": target,
        "metadata": metadata.collect::<serde_json::Map<_, _>>(),
        "listed": folds.collect::<Value>(),
        "task": data.task.map(Task::text),
        "scans": format!("{:?}", data.scans),
        "declared": data.declared.given().collect::<IndexMap<_, _>>(),
        "domains": data.domains.keys().collect::<Vec<_>>(),
    })
}

fn built(view: &DatasetView) -> Dataset {
    view.dataset(vec![]).unwrap().dataset
}

fn record(view: &DatasetView) -> Value {
    shown(&built(view))
}

/// The view of a saved dataset, after its own bytes.
fn reopen(data: &Dataset) -> DatasetView {
    let view = DatasetView::open(data).unwrap();
    DatasetView::read_from(&view.write()).unwrap()
}

/// The dataset with numbers in its sources.
fn with_numbers(view: &DatasetView) -> CheckedDataset {
    let shapes = view
        .declared()
        .sources
        .iter()
        .map(|source| source.about.shape);
    let numbers = shapes.map(|(rows, width)| {
        let numbers = Matrix::new(vec![0.0; rows * width], rows);
        numbers.unwrap().into()
    });
    let built = view.dataset(numbers.collect()).unwrap();
    built.dataset.check().unwrap()
}

/// These rows of a view of eight measured rows, with their copies.
fn select(view: &DatasetView, order: &[usize]) -> DatasetView {
    let mut rows = view.declared().clone();
    let copies = rows.copies.iter().enumerate();
    let copies = copies.filter(|(_, row)| order.contains(&(**row as usize)));
    let train = order
        .iter()
        .copied()
        .chain(copies.map(|(copy, _)| 8 + copy));
    let train = Chosen::Rows(train.collect());
    let chosen = [
        ("train".into(), train),
        ("test".into(), Chosen::Rows(vec![])),
    ];
    rows.partitions = GivenPartitions::Chosen(chosen.into_iter().collect());
    DatasetView::new(rows).unwrap().0
}

#[test]
fn many_edits_give_the_dataset_of_one_declaration() {
    let sources =
        json!([{"name":"A","headers":[1000,1010],"unit":"nm"},{"name":"B","headers":["fat"]}]);
    for seed in 0..384_u32 {
        let mut rng = TestRng::from_seed(RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(8));
        let mut pick = |limit: usize| rng.next_u32() as usize % limit;
        let n = 5 + pick(9);
        let train = 3 + pick(n - 2);
        let kind = pick(3);
        let copies = (0..pick(4)).map(|_| pick(train)).collect::<Vec<_>>();
        let id = |row: usize| match kind {
            0 => json!(format!("s{row}")),
            1 => json!(format!("row{row}")),
            _ => json!(9007199254740993_u64 + row as u64),
        };
        let ids = (0..n + copies.len()).map(id).collect::<Vec<_>>();
        let mut parts = vec!["train"; train];
        parts.resize(n, ["val", "test", "predict"][pick(3)]);
        parts.resize(n + copies.len(), "train");
        let labels = (0..n)
            .map(|row| format!("leaf{}", row / 2))
            .collect::<Vec<_>>();
        let y = (0..n).map(|row| match row > 0 && pick(4) == 0 {
            true => Value::Null,
            false => json!(row as f64 + 0.25),
        });
        let mut y = y.collect::<Vec<_>>();
        let target_rows = if pick(3) == 0 { train } else { n };
        y.truncate(target_rows);
        let first = json!({
            "sources":sources,"partitions":["train"],"sample_ids":(kind!=0).then_some(&ids[..2])
        });
        let mut d = view_of(first, &[(2, 2), (2, 1)]);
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
                    "shapes":[[k,2],[k,1]],"sources":sources,"partition":parts[start..end],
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
                let answer = change(&mut d, "add_samples", more).unwrap();
                assert_eq!(answer["order"][0]["source"], usize::from(swap));
                if flip {
                    assert_eq!(answer["order"][0]["columns"], json!([1, 0]));
                }
            }
            let metadata = json!({
                "metadata.sample_id":labels[start..end],"metadata.lot":vec![1; end - start]
            });
            let targets = json!({"target.0":y[start.min(target_rows)..end.min(target_rows)]});
            let mut steps = [("add_targets", targets), ("add_metadata", metadata)];
            if pick(2) == 0 {
                steps.reverse();
            }
            for (step, options) in steps {
                if step != "add_targets" || start < target_rows {
                    change(&mut d, step, options).unwrap();
                }
            }
            if start == 0 && kind == 0 {
                let fields = json!({"identity":{"sample_id":"sample_id"}});
                change(&mut d, "declare", fields).unwrap();
            }
            start = end;
        }
        let plot = (0..n).map(|_| pick(3)).collect::<Vec<_>>();
        let column = json!({"column":"plot","values":plot});
        change(&mut d, "add_metadata_column", column).unwrap();
        let at = pick(train);
        let tag = json!({"name":"marked","sample":[ids[at]],"values":true});
        change(&mut d, "set_tag", tag).unwrap();
        let mark = |d: &mut DatasetView, lot: Value| {
            let options = json!({"column":"lot","selector":{"marked":true},"values":[lot]});
            change(d, "update_metadata", options).unwrap();
        };
        let mut lot = vec![1; n];
        if pick(2) == 0 {
            mark(&mut d, json!("pending"));
        }
        for _ in 0..1 + pick(4) {
            lot[at] = 2 + pick(3);
            mark(&mut d, json!(lot[at]));
        }
        if pick(2) == 0 {
            let scans = (0..n).map(|row| format!("scan{row}")).collect::<Vec<_>>();
            for values in [&scans, &labels] {
                let options = json!({"column":"sample_id","values":values});
                change(&mut d, "update_metadata", options).unwrap();
            }
        }
        let mut fields =
            json!({"independent_unit_ids":"plot","groups":"lot","task_type":"regression"});
        match pick(3) {
            0 => fields["repetition"] = json!("sample_id"),
            1 => fields["aggregate"] = json!({"column":"sample_id","method":"median"}),
            _ => (),
        }
        change(&mut d, "declare", fields.clone()).unwrap();
        let folds = json!({
            "folds":[null],"fold.0.train":ids[..2],"fold.0.validation":ids[2..train]
        });
        change(&mut d, "set_folds", folds).unwrap();
        for &origin in &copies {
            let options = json!({
                "shapes":[[1,2],[1,1]],"selector":{"sample":ids[origin]},"augmentation":"noise"
            });
            change(&mut d, "augment_samples", options).unwrap();
        }
        let invalid = pick(6);
        match invalid {
            0 => {
                y.resize(n + 1, json!(1.5));
                let excess = json!({"target.0":y[target_rows..]});
                change(&mut d, "add_targets", excess).unwrap();
            }
            1 => {
                fields["groups"] = json!(vec![1; n + 1]);
                let groups = json!({"groups":fields["groups"]});
                change(&mut d, "declare", groups).unwrap();
            }
            _ => (),
        }
        let count = ids.len();
        let mut rows = json!({"sources":sources,"partitions":parts,
            "sample_ids":(kind!=0).then_some(&ids),"targets":[y],
            "metadata":{"sample_id":labels,"lot":lot,"plot":plot},
            "folds":[[ids[..2],ids[2..train]]],"copies":copies});
        rows.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let once = given(rows, &[(count, 2), (count, 1)]).build();
        assert_eq!(once.is_err(), invalid < 2, "seed {seed}");
        let all = |built: Result<Built>| built.map(|built| (shown(&built.dataset), built.warnings));
        assert_eq!(all(d.dataset(vec![])), all(once), "seed {seed}");
    }
}

#[test]
fn rows_without_a_name_take_the_first_one() {
    let blank = view_of(json!({}), &[(2, 1)]);
    let saved = reopen(&built(&blank));
    for mut view in [blank, saved] {
        change(
            &mut view,
            "add_metadata",
            json!({"metadata.sample_id":["a","a"]}),
        )
        .unwrap();
        assert_eq!(record(&view)["origins"], json!(["a", "a"]));
    }
    for (names, expected) in [
        (Value::Null, ["3", "2", "1"]),
        (json!(["a", "b", "c"]), ["a", "b", "c"]),
    ] {
        let mut view = view_of(json!({ "sample_ids": names }), &[(3, 2)]);
        change(
            &mut view,
            "add_metadata",
            json!({"metadata.sample_id":[3,2,1]}),
        )
        .unwrap();
        let rows = view.declared();
        for labels in [&rows.sample_ids, &rows.origin_ids] {
            let labels = texts_of(labels.as_ref().unwrap());
            let labels = labels.iter().flatten().map(|label| &**label);
            assert!(labels.eq(expected));
        }
        assert!(!rows.numbered_rows);
    }
}

#[test]
fn an_unnamed_row_does_not_repeat_the_name_of_another_one() {
    let names = json!({"sample_ids":[9007199254740993_u64,2]});
    let mut view = view_of(names, &[(2, 1)]);
    let added = change(&mut view, "add_samples", json!({"shapes":[[1,1]]})).unwrap();
    assert_eq!(added.column("sample"), Some(Column::of_texts([Some("s2")])));
}

#[test]
fn whole_and_decimal_numbers_name_one_sample() {
    let scans = json!({"metadata":{"scan":[1,2,1,2,1,null]},"repetition":"scan",
        "partitions":["train","train","train","train","test","test"]});
    let mut view = view_of(scans, &[(6, 3)]);
    assert_eq!(samples(&view)[0], json!([1, [0, 2, 4]]));
    let correction = json!({"column":"scan","selector":{"sample":"s2"},"values":[9]});
    change(&mut view, "update_metadata", correction).unwrap();
    assert_eq!(samples(&view)[0], json!([1, [0, 4]]));
    assert_eq!(samples(&view)[2], json!([9, [2]]));
    // Later rows can turn whole numbers into decimal ones: 1 and 1.0 name one sample.
    let mut counted = DatasetView::default();
    let mut scan = |rows: usize, ids: Value| {
        let told = change(&mut counted, "add_samples", json!({"shapes":[[rows,2]]})).unwrap();
        change(
            &mut counted,
            "add_metadata",
            json!({ "metadata.sample_id": ids }),
        )
        .unwrap();
        told["warning"].clone()
    };
    scan(4, json!([1, 2, 1, 2]));
    assert_eq!(scan(2, json!([1.0, 2.5])), Value::Null);
    let expected = json!([[1.0, [0, 2, 4]], [2.0, [1, 3]], [2.5, [5]]]);
    assert_eq!(samples(&counted), expected);
    // Without a declared column nobody knows the sample of a new scan.
    change(&mut counted, "declare", json!({"name":"counted"})).unwrap();
    let options = json!({"metadata.pear":["a","b","a","b","a","c"]});
    let lost = counted.selected(&with_numbers(&counted), &options.into());
    let mut lost = reopen(&lost.unwrap());
    let told = change(&mut lost, "add_samples", json!({"shapes":[[1,2]]})).unwrap();
    let told = told["warning"].as_str().unwrap();
    assert!(told.contains("Declare `repetition`"), "{told}");
}

/// The rows of the next test, with these declarations.
fn orchard(mut fields: Value) -> Value {
    let fruit = json!(["a", "b", "c", "d", "a", "b", "c", "d"]);
    let scans = json!(["A", "B", "C", "D", "E", "F", "G", "H"]);
    let lots = json!(["p", "p", "q", "q", "p", "p", "q", "q"]);
    let mut metadata = json!({"fruit":fruit,"barcode":fruit,"lot":lots,"scan":scans});
    if let Some(extra) = fields["metadata"].as_object() {
        metadata.as_object_mut().unwrap().extend(extra.clone());
    }
    if fields.get("origin_ids").is_some() {
        metadata["sample_id"] = json!(["a", "a", "b", "b", "c", "c", "d", "d"]);
    }
    fields["metadata"] = metadata;
    fields["targets"] = json!([[10, 20, 30, 40, 10, 20, 30, 40]]);
    fields["task_type"] = json!("regression");
    fields
}

/// Edit a view of the orchard, and give the dataset after each edit. `before` is its dataset.
fn edits(view: &DatasetView, fields: &Value, before: &Value) -> Vec<Value> {
    let scans = json!(["A", "B", "C", "D", "E", "F", "G", "H"]);
    let lots = json!(["p", "p", "q", "q", "p", "p", "q", "q"]);
    let (ids, n) = (&before["names"], view.len());
    assert_eq!(record(view), *before);
    let places = view.indices("places", &json!({ "sample": ids }).into());
    assert_eq!(places.unwrap(), (0..n).collect::<Vec<_>>());
    let mut results = Vec::new();
    let mut edit = |steps: &[(&str, Value)]| {
        let mut changed = view.clone();
        for (operation, options) in steps {
            change(&mut changed, operation, options.clone()).unwrap();
        }
        let made = record(&changed);
        results.push(made.clone());
        made
    };
    let more = json!({"shapes":[[2,2],[2,1]]});
    let samples = ("add_samples", more.clone());
    let targets = ("add_targets", json!({"target.0":[10,20]}));
    let metadata = json!({"metadata.fruit":["a","b"],"metadata.barcode":["x","y"],
        "metadata.lot":["p","p"],"metadata.scan":["I","J"]});
    let metadata = ("add_metadata", metadata);
    let identity = &fields["identity"];
    if n == 8 {
        let added = edit(&[samples.clone(), targets.clone(), metadata.clone()]);
        let origins = added["origins"].as_array().unwrap();
        assert_eq!(&origins[..8], before["origins"].as_array().unwrap());
        if fields["repetition"] == "fruit" || identity["sample_id"] == "fruit" {
            assert_eq!(origins[8], "a");
        }
        if identity["observation_id"] == "scan" || identity["sample_id"] == "scan" {
            assert_eq!(added["names"][8], "I");
        }
        let test = json!({"shapes":[[2,2],[2,1]],"partition":"test"});
        edit(&[("add_samples", test)]);
        let mut repeated = metadata.clone();
        repeated.1["metadata.scan"] = json!(["A", "B"]);
        let again = edit(&[samples.clone(), targets.clone(), repeated]);
        if identity["sample_id"] == "scan" {
            assert_eq!(again["origins"][8], "A");
            assert_ne!(again["names"][8], "A");
        }
    } else {
        assert!(change(&mut view.clone(), "add_samples", more).is_err());
    }
    let tag = json!({"name":"keep","sample":ids[0],"values":true});
    assert_eq!(edit(&[("set_tag", tag)]), *before);
    let copies = json!({"shapes":[[2,2],[2,1]],"selector":{"sample":[ids[0],ids[1]]}});
    let copies = edit(&[("augment_samples", copies)]);
    assert_eq!(copies["copies"][n], ids[0]);
    for column in fields["metadata"].as_object().unwrap().keys() {
        let site = json!({"column":"site","values":lots});
        let correction = json!({"column":column,"values":lots,"include_augmented":false});
        let changed = edit(&[
            ("add_metadata_column", site),
            ("update_metadata", correction),
        ]);
        let mut expected = before.clone();
        expected["metadata"] = changed["metadata"].clone();
        // A corrected column names its samples, units and groups again.
        let original = |row: usize| {
            let ids = ids.as_array().unwrap();
            ids.iter().position(|id| before["copies"][row] == *id)
        };
        let labels = (0..n).map(|row| lots[original(row).unwrap_or(row)].clone());
        let labels = labels.collect::<Value>();
        let gives = |declared: &Value| *declared == *column.as_str();
        let names_scans = fields.get("sample_ids").is_none() && column == "sample_id";
        if gives(&fields["repetition"]) || gives(&identity["sample_id"]) || names_scans {
            expected["origins"] = labels.clone();
        }
        if names_scans || gives(&identity["sample_id"]) {
            // Names that come back name samples with several scans.
            let scans = Scans {
                repetition: Some(column.clone()),
                aggregate: None,
            };
            expected["scans"] = json!(format!("{scans:?}"));
        }
        if gives(&fields["independent_unit_ids"]) {
            expected["units"] = labels.clone();
        }
        if gives(&fields["groups"]) || gives(&identity["group_id"]) {
            expected["groups"] = labels;
        }
        assert_eq!(changed, expected, "{column} {fields}");
    }
    let changed = edit(&[("declare", json!({"repetition":"lot","groups":"lot"}))]);
    assert_eq!(changed["origins"], before["metadata"]["lot"]);
    assert_eq!(changed["groups"], changed["origins"]);
    let train = json!([ids[0], ids[1], ids[4], ids[5]]);
    let held = json!([ids[2], ids[3], ids[6], ids[7]]);
    let fold = |train: &Value, validation: &Value| {
        let fold = json!({"folds":[null],"fold.0.train":train,"fold.0.validation":validation});
        ("set_folds", fold)
    };
    let folds = edit(&[fold(&train, &held), fold(&held, &train)]);
    assert!(folds["folds"].is_null());

    let full = with_numbers(view);
    let replaced = json!({ "metadata.fruit": lots });
    let replaced = view.selected(&full, &replaced.into()).unwrap();
    let updated = record(&reopen(&replaced));
    assert_eq!(updated["origins"], shown(&replaced)["origins"]);
    results.push(updated);
    let renamed = json!({ "sample_ids": scans });
    let renamed = view.selected(&full, &renamed.into()).unwrap();
    assert_eq!(record(&reopen(&renamed))["names"], scans);
    for keep in ["fruit", "lot"] {
        let options = json!({"metadata_columns":[keep]});
        let projected = view.selected(&full, &options.into()).unwrap();
        if fields["repetition"] == "fruit" && keep == "fruit" {
            assert_eq!(projected.declared.repetition.as_deref(), Some("fruit"));
        }
        let mut changed = reopen(&projected);
        for (operation, options) in [samples.clone(), targets.clone(), metadata.clone()] {
            change(&mut changed, operation, options).unwrap();
        }
        let appended = record(&changed);
        if fields["repetition"] == "fruit" {
            let expected = if keep == "fruit" { "a" } else { "s8" };
            assert_eq!(appended["origins"][8], expected);
        }
        results.push(appended);
    }
    let options = json!({"metadata_columns":[]});
    let projected = view.selected(&full, &options.into()).unwrap();
    assert_eq!(projected.declared.given().count(), 0);
    let origins = shown(&projected)["origins"].clone();
    let mut changed = reopen(&projected);
    assert_eq!(record(&changed)["origins"], origins);
    change(
        &mut changed,
        "add_metadata",
        json!({ "metadata.sample_id": lots }),
    )
    .unwrap();
    let updated = record(&changed);
    // Only rows without a name take this one.
    let expected = match projected.rows.unnamed == Unnamed::All {
        true => lots,
        false => origins,
    };
    assert_eq!(updated["origins"], expected, "{fields}");
    results.push(updated);
    if n == 8 {
        let mut rows = view.declared().clone();
        let chosen = [
            ("train", vec![0, 1, 4, 5]),
            ("unused", vec![2, 3, 6, 7]),
            ("test", vec![]),
        ];
        let chosen = chosen.map(|(part, rows)| (part.to_owned(), Chosen::Rows(rows)));
        rows.partitions = GivenPartitions::Chosen(chosen.into_iter().collect());
        results.push(shown(&rows.build().unwrap().dataset));
    }
    results.push(record(&select(view, &[0, 1, 3, 4, 5, 7])));
    results.push(record(&select(view, &[1, 2, 0, 3, 5, 6, 4, 7])));
    results
}

#[test]
fn edits_keep_the_labels_of_existing_rows() {
    let fruit = json!(["a", "b", "c", "d", "a", "b", "c", "d"]);
    let scans = json!(["A", "B", "C", "D", "E", "F", "G", "H"]);
    let lots = json!(["p", "p", "q", "q", "p", "p", "q", "q"]);
    let order = [1, 2, 0, 3, 5, 6, 4, 7];
    for fields in [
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
        let fields = orchard(fields);
        let n = 8 + fields["copies"].as_array().map_or(0, Vec::len);
        let fresh = view_of(fields.clone(), &[(n, 2), (n, 1)]);
        let original = record(&fresh);
        if fields.get("origin_ids").is_some() {
            assert_eq!(original["declared"], json!({}));
            assert_eq!(original["origins"], fruit);
        }
        let reordered = select(&fresh, &order);
        let chosen = record(&reordered);
        for (new, old) in order.into_iter().enumerate() {
            for name in [
                "names",
                "origins",
                "folds",
                "units",
                "repetitions",
                "groups",
            ] {
                assert_eq!(chosen[name][new], original[name][old], "{name} {fields}");
            }
        }
        assert_eq!(chosen["copies"], original["copies"]);
        for base in [fresh, reordered] {
            let before = record(&base);
            let once = reopen(&built(&base));
            let twice = reopen(&built(&once));
            let expected = edits(&base, &fields, &before);
            for view in [once, twice] {
                let found = edits(&view, &fields, &before);
                assert_eq!(found.len(), expected.len());
                for (edit, (found, expected)) in found.iter().zip(&expected).enumerate() {
                    assert_eq!(found, expected, "edit {edit} {fields}");
                }
            }
        }
    }
}
