// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::path::Path;
use std::sync::Arc;

use dag_ml_data_core::frame::Frame;
use dag_ml_data_core::Matrix;
use serde_json::{from_str, json, Value};

use super::super::testing::{codes, rows, table};
use super::*;
use crate::dataset::CheckedDataset;

const NAN: f64 = f64::NAN;

/// The datasets that every language writes, with their digests.
fn fixtures() -> Vec<(String, Value)> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/dataset-v4");
    let files = std::fs::read_dir(folder).unwrap();
    let read = files.map(|file| {
        let path = file.unwrap().path();
        let text = std::fs::read_to_string(&path).unwrap();
        (path.display().to_string(), from_str(&text).unwrap())
    });
    read.collect()
}

fn example() -> Value {
    let mut every = fixtures().into_iter();
    let (_, mut example) = every
        .find(|(name, _)| name.ends_with("example.json"))
        .unwrap();
    example["record"].take()
}

fn checked(built: Result<Built>) -> CheckedDataset {
    built.unwrap().dataset.check().unwrap()
}

fn digests(data: &CheckedDataset) -> Value {
    let hex = |digest: Digest| digest.map(|byte| format!("{byte:02x}")).concat();
    let sources = data.sources.iter().enumerate();
    let sources = sources.map(|(at, source)| {
        let digest = json!(hex(data.source_digest(at)));
        (source.name.to_string(), digest)
    });
    json!({
        "sources": sources.collect::<serde_json::Map<_, _>>(),
        "numbers": hex(data.numbers_identity()),
        "dataset": hex(data.identity()),
    })
}

/// The dataset after it went through the text of its written form.
fn by_text(data: &CheckedDataset) -> Dataset {
    let text = data.item().to_string();
    Dataset::from_item(&from_str(&text).unwrap())
        .unwrap()
        .dataset
}

/// The dataset after it went through the bytes of a frame.
fn by_frame(data: &CheckedDataset) -> Dataset {
    let bytes = data.frame().frame().write();
    let frame = Frame::read(&bytes).unwrap();
    Dataset::from_frame(frame, Vec::new()).unwrap().dataset
}

#[test]
fn the_written_form_has_the_digests_of_the_other_languages() {
    let fixtures = fixtures();
    assert_eq!(fixtures.len(), 9);
    for (name, fixture) in fixtures {
        let same = fixture["same"].as_array().unwrap();
        for record in [&fixture["record"]].into_iter().chain(same) {
            let data = checked(Dataset::from_record(record));
            assert_eq!(digests(&data), fixture["digests"], "{name}");
            let record = checked(Dataset::from_record(&data.record()));
            assert_eq!(digests(&record), fixture["digests"], "{name}, written");
            let frame = by_frame(&data).check().unwrap();
            assert_eq!(digests(&frame), fixture["digests"], "{name}, in a frame");
        }
    }
}

fn axis(name: &str, size: usize, unit: Option<&str>, places: Option<Column>) -> Axis {
    Axis {
        unit: unit.map(Name::from),
        places,
        ..Axis::new(name, size)
    }
}

fn numbers(cells: &[f64], width: usize) -> Parts {
    let rows = cells.len() / width;
    Matrix::new(cells.to_vec(), rows).unwrap().into()
}

fn names(names: &[&str]) -> Option<Arc<[Name]>> {
    Some(names.iter().map(|name| Name::from(*name)).collect())
}

/// A column with each kind of cell.
fn every_kind() -> Column {
    let cells = [
        Cell::Number(1.0, true),
        Cell::Number(2.5, false),
        Cell::Number(-0.0, false),
        Cell::None,
        Cell::Bool(true),
        Cell::Text("x".into()),
    ];
    Column::Mixed(cells.into())
}

fn every_source() -> Vec<Source> {
    use Representation as Is;
    let bands = Column::of_numbers(vec![1000.0, 1002.5]);
    let spectra = numbers(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NAN, 9.0, 0.1], 2);
    let nir = Source {
        places: Places::At([4, 3, 2, 1, NONE, 0].into()),
        signal: Some(SignalType::Absorbance),
        ..Source::new(
            "nir",
            Is::Signal,
            Values::Numbers(spectra),
            [axis("wavelength", 2, Some("nm"), Some(bands))],
        )
    };
    let soil = Source {
        features: names(&["pH", "clay"]),
        ..table("soil", (0..12).map(f64::from).collect(), 2)
    };
    let counted = Source {
        counted: true,
        ..table("counted", (0..6).map(f64::from).collect(), 1)
    };
    let columns = [
        Column::Numbers(vec![1.0, 2.0, NAN, 4.0, 5.0, 6.0].into(), true),
        Column::of_bools([Some(true), None, Some(false), None, None, None]),
        Column::Text(codes(&["a", "", "b", "a", "c", "b"])),
        every_kind(),
    ];
    let mixed = Source {
        features: names(&["count", "ripe", "class", "other"]),
        ..Source::new(
            "mixed",
            Is::MixedTable,
            Values::Table(columns.into()),
            [Axis::new("column", 4)],
        )
    };
    let texts = Column::Text(codes(&["first", "second", "é"]));
    let notes = Source {
        places: Places::At([0, NONE, 1, 2, NONE, 1].into()),
        ..Source::new(
            "notes",
            Is::Text,
            Values::Table([texts].into()),
            Vec::<Axis>::new(),
        )
    };
    let colours = Column::Text(codes(&["r", "g", "b"]));
    let photo = Source::new(
        "photo",
        Is::RgbImage,
        Values::Numbers(numbers(&[0.5; 36], 6)),
        [
            Axis::new("height", 1),
            Axis::new("width", 2),
            axis("channel", 3, None, Some(colours)),
        ],
    );
    let series = Series {
        points: numbers(&[1.0, 2.0, 3.0, NAN, 5.0, 6.0], 2),
        offsets: [0, 2, 3].into(),
        times: Some(vec![0.0, 1.5, 4.0].into()),
    };
    let growth = Source {
        places: Places::At([0, 1, NONE, 0, 1, NONE].into()),
        features: names(&["height", "mass"]),
        ..Source::new(
            "growth",
            Is::Series,
            Values::Series(series),
            [axis("time", 0, Some("d"), None), Axis::new("variable", 2)],
        )
    };
    vec![nir, soil, counted, mixed, notes, photo, growth]
}

/// A dataset with each thing that one can hold.
fn whole() -> Dataset {
    let ids = ["a", "b", "c", "d", "s4", "c:copy0"];
    let partitions = ["train", "train", "train", "test", "predict", "train"];
    let mut data = rows(&ids, &partitions);
    data.name = "whole".into();
    data.rows = Rows {
        unnamed: Unnamed::Some([4].into()),
        origins: Some(codes(&["A", "B", "C", "D", "s4", "C"])),
        folds: Some(codes(&["f0", "f1", "f1", "", "", "f1"])),
        groups: Some(Column::Mixed(
            [
                Cell::Number(1.0, true),
                Cell::Text("x".into()),
                Cell::Text("x".into()),
                Cell::Number(2.5, false),
                Cell::Number(1.0, true),
                Cell::Text("x".into()),
            ]
            .into(),
        )),
        units: Some(codes(&["ua", "ub", "uc", "ud", "ue", "uc"])),
        repetitions: Some(codes(&["1", "1", "1", "1", "1", "2"])),
        copies: Some([NONE, NONE, NONE, NONE, NONE, 2].into()),
        ..data.rows
    };
    data.sources = every_source();
    data.target = Some(Target {
        columns: vec![
            Column::Numbers(vec![1.0, NAN, 3.0, 4.0, NAN, 3.0].into(), true),
            Column::Text(codes(&["u", "v", "", "u", "", ""])),
        ],
        names: vec!["y0".into(), "y1".into()],
        names_from: NamesFrom::Counted,
    });
    data.task = Some(Task::Classification);
    let lots = Column::Text(codes(&["A", "B", "C", "D", "", "C"]));
    let depths = Column::of_numbers(vec![1.0, 0.25, NAN, 4.0, 5.0, NAN]);
    let ripe = Column::of_bools([Some(false), Some(true), None, None, None, None]);
    data.metadata = IndexMap::from([
        ("lot".into(), lots),
        ("depth".into(), depths),
        ("ripe".into(), ripe),
        ("any".into(), every_kind()),
    ]);
    data.listed_folds = vec![ListedFold {
        id: "of the user".into(),
        train: [0].into(),
        validation: [2, 1].into(),
        repetition: 1,
    }];
    data.scans = Scans {
        repetition: Some("lot".into()),
        aggregate: Some(Aggregate {
            column: "lot".into(),
            method: AggregateMethod::Median,
            exclude_outliers: true,
        }),
    };
    data.declared = DeclaredColumns {
        repetition: Some("lot".into()),
        sample_id: Some("lot".into()),
        observation_id: Some("any".into()),
        groups: Some("depth".into()),
        independent_unit_ids: Some("ripe".into()),
    };
    let apart = |mode: DomainMode| {
        let table = table("soil", vec![0.5, 1.5, 2.5, NAN], 2);
        let growth = every_source().pop().unwrap();
        let growth = Source {
            places: Places::At([NONE, 1].into()),
            ..growth
        };
        Domain {
            mode,
            names: names(&["p0", "p1"]).unwrap(),
            origins: codes(&["A", "other"]),
            sources: vec![table, growth],
        }
    };
    data.domains = IndexMap::from([
        ("slave".into(), apart(DomainMode::Paired)),
        ("master".into(), apart(DomainMode::Independent)),
        ("part".into(), apart(DomainMode::Partition)),
    ]);
    data.parent = Some(Parent {
        numbers: [0xa7; 32],
        rows: (0..6)
            .map(|row| match row {
                1 => ParentRow::Name("part:0".into()),
                row => ParentRow::Place(10 + row),
            })
            .collect(),
    });
    data
}

fn shown(codes: &Option<Codes>) -> String {
    format!("{:?}", codes.clone().map(Column::Text))
}

/// All that a source says of the rows of the dataset. Where its lines are in memory does not count.
fn of_source(source: &Source) -> String {
    let Source {
        name,
        representation,
        values,
        places: _,
        axes,
        features,
        counted,
        signal,
    } = source;
    let axes = axes.iter().map(|axis| {
        let Axis {
            name,
            size,
            unit,
            places,
        } = axis;
        format!("{name} {size} {unit:?} {places:?}")
    });
    let axes = axes.collect::<Vec<_>>();
    let line = |line: usize| match values {
        Values::Numbers(parts) => format!("{:?}", parts.line(line)),
        Values::Series(series) => {
            let points = series.observations(line);
            let times = series.times.as_ref().map(|times| &times[points.clone()]);
            let points = points.map(|point| series.points.line(point));
            format!("{:?} at {times:?}", points.collect::<Vec<_>>())
        }
        Values::Table(columns) => {
            let cells = columns.iter().map(|cells| cells.cell(line));
            format!("{:?}", cells.collect::<Vec<_>>())
        }
    };
    let lines = (0..source.rows()).map(|row| source.line(row).map(line));
    let lines = lines.collect::<Vec<_>>();
    format!("{name} {representation:?} {axes:?} {features:?} {counted} {signal:?} {lines:#?}")
}

fn of_sources(sources: &[Source]) -> Vec<String> {
    sources.iter().map(of_source).collect()
}

/// All that a dataset says. A new field does not compile here until it is written and read.
fn everything(data: &Dataset) -> Vec<String> {
    let Dataset {
        name,
        rows,
        sources,
        target,
        task,
        metadata,
        listed_folds,
        scans,
        declared,
        domains,
        parent,
    } = data;
    let Rows {
        names,
        unnamed,
        origins,
        partitions,
        folds,
        groups,
        units,
        repetitions,
        copies,
    } = rows;
    let names = names.iter().map(SampleName::as_str).collect::<Vec<_>>();
    let mut told = vec![
        name.clone(),
        format!("{names:?} {unnamed:?} {groups:?} {copies:?}"),
        shown(origins),
        shown(&Some(partitions.clone())),
        shown(folds),
        shown(units),
        shown(repetitions),
        format!("{target:?} {task:?}"),
        format!("{metadata:?}"),
        format!("{listed_folds:?}"),
        format!("{scans:?} {declared:?}"),
        format!("{parent:?}"),
    ];
    told.extend(of_sources(sources));
    for (name, domain) in domains {
        let Domain {
            mode,
            names,
            origins,
            sources,
        } = domain;
        let origins = shown(&Some(origins.clone()));
        told.push(format!("{name} {mode:?} {names:?} {origins}"));
        told.extend(of_sources(sources));
    }
    told
}

#[test]
fn every_field_is_there_after_it_is_written_and_read() {
    let data = whole().check().unwrap();
    let given = everything(&data);
    for (way, read) in [("text", by_text(&data)), ("frame", by_frame(&data))] {
        for (given, read) in given.iter().zip(everything(&read)) {
            assert_eq!(*given, read, "{way}");
        }
        let read = read.check().unwrap();
        assert_eq!(read.identity(), data.identity(), "{way}");
        assert_eq!(everything(&read), given, "{way}");
    }
}

#[test]
fn a_dataset_without_settings_is_read_as_it_is() {
    let mut data = rows(&["s0", "s1"], &["train", "test"]);
    data.rows.unnamed = Unnamed::All;
    let data = data.check().unwrap();
    for read in [by_text(&data), by_frame(&data)] {
        assert_eq!(read.rows.unnamed, Unnamed::All);
        let read = read.check().unwrap();
        assert_eq!(everything(&read), everything(&data));
    }
}

#[test]
fn an_earlier_version_is_refused() {
    let read = |schema: &str| {
        let mut record = example();
        record["schema"] = json!(schema);
        Dataset::from_record(&record).unwrap_err()
    };
    for version in 1..=3 {
        assert_eq!(
            read(&format!("nirs4all.dataset.v{version}")),
            "This dataset was written by an earlier version of nirs4all: load the data again"
        );
    }
    assert_eq!(
        read("nirs4all.dataset.v5"),
        "Unsupported public dataset schema"
    );
}

#[test]
fn a_refusal_names_what_is_wrong() {
    type Change = fn(&mut Value);
    let changes: [(Change, &str); 11] = [
        (|all| all["colour"] = json!(1), "Invalid dataset fields"),
        (
            |all| {
                all["dataset"]["target_mask"] =
                    json!({"dtype": "bool", "shape": [2], "values": [true, true]})
            },
            "target_mask marks a missing or non-finite label as observed (True)",
        ),
        (
            |all| {
                all["dataset"]["target_mask"] =
                    json!({"dtype": "bool", "shape": [1], "values": [true]})
            },
            "Target mask mismatch",
        ),
        (
            |all| all["dataset"]["y"]["shape"] = json!([3]),
            "Array shape differs from values",
        ),
        (
            |all| {
                all["dataset"]["partitions"] =
                    json!({"dtype": "<U5", "shape": [1], "values": ["train"]})
            },
            "Partition shape mismatch",
        ),
        (
            |all| all["copy_of"] = json!([null, "z"]),
            "`b` is a copy of `z`, which is not a sample of the dataset",
        ),
        (
            |all| all["copy_of"] = json!([null]),
            "copy_of needs one sample ID or null for each sample",
        ),
        (
            |all| all["dataset"]["sources"][0]["sample_ids"] = json!(["a", "z"]),
            "Source identity alignment mismatch",
        ),
        (
            |all| all["dataset"]["sources"][0]["axes"] = json!(["sample", "feature"]),
            "signal_1d requires axes",
        ),
        (
            |all| all["dataset"]["sources"][0]["axis_units"] = json!({"time": "d"}),
            "Invalid axis unit",
        ),
        (
            |all| all["parent"] = json!({"dataset": "00", "rows": [0, 1]}),
            "The parent needs the 64 hexadecimal digits of a dataset",
        ),
    ];
    for (change, told) in changes {
        let mut record = example();
        change(&mut record);
        let refused = Dataset::from_record(&record).unwrap_err();
        assert!(refused.contains(told), "{refused}");
    }
}

#[test]
fn a_fold_has_rows_of_the_dataset() {
    let item = |validation: Value| {
        let fold = json!({"train_sample_ids": ["a"], "validation_sample_ids": validation, "metadata": {"repetition": 2}});
        Dataset::from_item(&json!({"dataset": example(), "folds": [fold]}))
    };
    let folds = item(json!(["b"])).unwrap().dataset.listed_folds;
    let expected = ListedFold {
        id: "fold0".into(),
        train: [0].into(),
        validation: [1].into(),
        repetition: 2,
    };
    assert_eq!(folds, [expected]);
    let refused = item(json!(["z"])).unwrap_err();
    let told = "The fold 0 attached to the dataset has 1 rows that the dataset does not have, as z";
    assert!(refused.starts_with(told), "{refused}");
}

/// A host can write the cells of each row apart under its name.
#[test]
fn the_rows_of_a_domain_can_be_lists_of_cells() {
    let read = |domain: Value| {
        let item = json!({"dataset": example(), "operands": {"domains": {"slave": domain}}});
        let built = Dataset::from_item(&item);
        built.map(|mut built| built.dataset.domains.swap_remove("slave").unwrap())
    };
    let rows = json!({"p0": [1, null], "p1": [3.5, 4]});
    let domain = read(json!({"mode": "paired", "rows": rows, "origins": {"p1": "a"}})).unwrap();
    assert_eq!(domain.mode, DomainMode::Paired);
    assert_eq!(
        [domain.origins.text(0), domain.origins.text(1)],
        [Some("p0"), Some("a")]
    );
    // The columns are those of the source of the dataset.
    assert_eq!(*domain.sources[0].name, *"nir");
    assert_eq!(domain.sources[0].axes[0].unit.as_deref(), Some("nm"));
    let cells = domain.sources[0].matrix(&[0, 1]).unwrap();
    assert!(cells[0][0] == 1.0 && cells[0][1].is_nan());
    assert_eq!(cells[1], [3.5, 4.0]);

    let named = read(json!({"rows": {"p0": [1]}, "feature_ids": ["pH"]})).unwrap();
    assert_eq!(named.mode, DomainMode::Independent);
    assert_eq!(named.sources[0].features, names(&["pH"]));
    let refused = read(json!({"rows": {"p0": [1]}})).unwrap_err();
    assert_eq!(refused, "invalid reference domain `slave`");
}

#[test]
fn the_scans_of_a_sample_are_joined() {
    let mut record = example();
    let raw = &mut record["dataset"];
    raw["repetitions"] = json!({"join": "mean"});
    let source = &mut raw["sources"][0];
    source["sample_ids"] = json!(["a", "b", "a"]);
    source["repetition_ids"] = json!(["10", "1", "2"]);
    source["array"] =
        json!({"dtype": "float64", "shape": [3, 2], "values": [[1, 2], [5, 6], [3, 8]]});
    let data = Dataset::from_record(&record).unwrap().dataset;
    let lines = data.sources[0].matrix(&[0, 1]).unwrap().to_rows();
    assert_eq!(lines, [[2.0, 5.0], [5.0, 6.0]]);
    // Only scans can have a sample on several rows.
    record["dataset"]["repetitions"] = Value::Null;
    assert!(Dataset::from_record(&record).is_err());
}
