// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use dag_ml_data_core::Matrix;
use serde_json::json;

use super::super::testing::{codes, rows, table, target};
use super::*;

/// Two samples: `a` with 2 scans by MIR and 3 by Raman, `b` with 1 and 2. The names of the
/// repetitions are not in order.
fn tables() -> Vec<ScanTable> {
    let mir = table("MIR", vec![1.0, 2.0, 5.0, 6.0, 3.0, 8.0], 2);
    let raman = table("RAMAN", vec![1.0, 2.0, 6.0, 7.0, 9.0], 1);
    vec![
        scans(mir, &["a", "b", "a"], Some(&["10", "1", "2"])),
        scans(raman, &["a", "a", "a", "b", "b"], None),
    ]
}

fn scans(source: Source, samples: &[&str], names: Option<&[&str]>) -> ScanTable {
    ScanTable {
        source,
        samples: codes(samples),
        names: names.map(codes),
    }
}

fn samples() -> Dataset {
    let mut data = rows(&["a", "b"], &["train", "test"]);
    data.sources.clear();
    data.target = target(vec![Column::of_numbers(vec![0.5, 1.5])]);
    let site = Column::Text(codes(&["n", "s"]));
    data.metadata = IndexMap::from([("site".to_string(), site)]);
    data
}

fn join(data: Dataset, how: Value, tables: &[ScanTable]) -> Result<Built> {
    data.join_scans(&Repetitions::read(&how)?, tables)
}

fn joined(how: Value) -> Dataset {
    join(samples(), how, &tables()).unwrap().dataset
}

fn refusal(how: Value, tables: &[ScanTable]) -> String {
    join(samples(), how, tables).unwrap_err()
}

/// The values of a source for all the rows.
fn values(data: &Dataset, source: usize) -> Matrix {
    let rows = (0..data.len() as u32).collect::<Vec<_>>();
    data.sources[source].matrix(&rows).unwrap()
}

fn names(data: &Dataset) -> Vec<&str> {
    data.rows.names.iter().map(SampleName::as_str).collect()
}

fn texts(codes: &Codes) -> Vec<&str> {
    let count = codes.rows().len();
    (0..count).filter_map(|row| codes.text(row)).collect()
}

/// Whether both sources read the same numbers in memory.
fn shares(one: &Source, other: &Source) -> bool {
    match (&one.values, &other.values) {
        (Values::Numbers(one), Values::Numbers(other)) => {
            std::ptr::eq(one.blocks()[0].values(), other.blocks()[0].values())
        }
        _ => false,
    }
}

#[test]
fn a_mean_and_a_median_give_one_row_to_each_sample() {
    let mean = joined(json!({"join": "mean"}));
    assert_eq!(names(&mean), ["a", "b"]);
    assert_eq!(values(&mean, 0), [[2.0, 5.0], [5.0, 6.0]]);
    assert_eq!(values(&mean, 1), [[3.0], [8.0]]);
    assert_eq!(mean.target.unwrap().columns[0].cell(1).json(), 1.5);
    assert!(mean.rows.units.is_none());
    let median = joined(json!({"join": "median"}));
    assert_eq!(values(&median, 1), [[2.0], [8.0]]);
}

#[test]
fn a_mean_of_a_missing_cell_is_missing() {
    let cells = vec![1.0, f64::NAN, 3.0, 4.0];
    let tables = [scans(table("x", cells, 1), &["a", "a", "b", "b"], None)];
    for how in ["mean", "median"] {
        let data = join(samples(), json!({"join": how}), &tables).unwrap();
        let values = values(&data.dataset, 0);
        assert!(values[0][0].is_nan());
        assert_eq!(values[1], [3.5]);
    }
}

#[test]
fn a_mean_reads_the_columns_of_a_table() {
    let source = |soil: Column| {
        let whole = Column::Numbers(vec![1.0, 2.0, 4.0].into(), true);
        let values = Values::Table([whole, soil].into());
        let axes = [Axis::new("column", 2)];
        let source = Source::new("field", Representation::MixedTable, values, axes);
        [scans(source, &["a", "a", "b"], None)]
    };
    let empty = source(Column::Text(codes(&["", "clay", "sand"])));
    let data = join(samples(), json!({"join": "mean"}), &empty).unwrap();
    let Values::Table(columns) = &data.dataset.sources[0].values else {
        panic!("a table");
    };
    assert_eq!(columns[0], Column::of_numbers(vec![1.5, 4.0]));
    assert_eq!(columns[1], Column::Text(codes(&["", "sand"])));
    let words = source(Column::Text(codes(&["clay", "clay", "sand"])));
    assert_eq!(refusal(json!({"join": "mean"}), &words), "`repetitions`: the source 'field': a text or a truth value has no mean and no median: write `join: columns`");
}

#[test]
fn columns_put_the_repetitions_side_by_side_in_the_order_of_their_names() {
    let tables = tables();
    let data = join(samples(), json!({"join": "columns"}), &tables);
    let data = data.unwrap().dataset;
    let sources = data.sources.iter().map(|source| &*source.name);
    assert_eq!(
        sources.collect::<Vec<_>>(),
        ["MIR_1", "MIR_2", "RAMAN_1", "RAMAN_2", "RAMAN_3"]
    );
    // The repetition 2 is before the repetition 10.
    assert_eq!(values(&data, 0), [[3.0, 8.0], [5.0, 6.0]]);
    // `b` has no second scan by MIR.
    assert_eq!(data.sources[1].absent_rows(), [1]);
    assert_eq!(values(&data, 1), [[1.0, 2.0], [0.0, 0.0]]);
    // Each scan reads the table of its source.
    for (source, table) in [(0, 0), (1, 0), (2, 1), (3, 1), (4, 1)] {
        assert!(shares(&data.sources[source], &tables[table].source));
    }
    let twice = [
        scans(table("x", vec![1.0; 4], 1), &["a", "a", "b", "b"], None),
        scans(table("x_1", vec![1.0; 2], 1), &["a", "b"], None),
    ];
    assert!(refusal(json!({"join": "columns"}), &twice)
        .contains("'x_1' is the name of a source and of a repetition of another one"));
}

#[test]
fn combinations_take_one_scan_of_each_source() {
    let data = joined(json!({"join": "combinations"}));
    let expected = [
        "a:MIR_2+RAMAN_1",
        "a:MIR_2+RAMAN_2",
        "a:MIR_2+RAMAN_3",
        "a:MIR_10+RAMAN_1",
        "a:MIR_10+RAMAN_2",
        "a:MIR_10+RAMAN_3",
        "b:MIR_1+RAMAN_1",
        "b:MIR_1+RAMAN_2",
    ];
    assert_eq!(names(&data), expected);
    let cells = [1.0, 2.0, 6.0, 1.0, 2.0, 6.0, 7.0, 9.0];
    assert_eq!(values(&data, 1).values(), cells);
    let samples = ["a", "a", "a", "a", "a", "a", "b", "b"];
    assert_eq!(texts(data.rows.units.as_ref().unwrap()), samples);
    assert_eq!(texts(&data.metadata["sample"].texts()), samples);
    assert_eq!(
        texts(&data.metadata["site"].texts()),
        ["n", "n", "n", "n", "n", "n", "s", "s"]
    );
    assert_eq!(data.target.unwrap().columns[0].len(), 8);
    let by_row = joined(json!({"join": "combinations", "weight": "row"}));
    assert!(by_row.rows.units.is_none());
    assert_eq!(texts(by_row.rows.origins.as_ref().unwrap()), samples);
}

#[test]
fn a_draw_depends_on_the_seed_and_on_the_name_of_the_sample() {
    let ids = |how: Value| names(&joined(how)).join(",");
    let one = ids(json!({"join": "combinations", "limit": 3, "seed": 1}));
    assert_eq!(one.split(',').count(), 5);
    assert_eq!(
        one,
        ids(json!({"join": "combinations", "limit": 3, "seed": 1}))
    );
    let seeds = (0..20).map(|seed| ids(json!({"join": "combinations", "limit": 3, "seed": seed})));
    assert!(seeds.collect::<BTreeSet<_>>().len() > 5);
    let drawn = |how: Value| join(samples(), how, &tables()).unwrap().warnings;
    let message = drawn(json!({"join": "combinations", "limit": 3, "seed": 1}));
    assert!(message[0].contains("The seed is 1"));
    assert!(drawn(json!({"join": "combinations"})).is_empty());

    // Each combination has the same chance: 3 of 6 is one half.
    let mut counts = [0; 6];
    for seed in 0..4000 {
        let own = draw(6, 3, seed, "a");
        assert_eq!(own.len(), 3);
        own.iter().for_each(|place| counts[*place] += 1);
    }
    assert!(
        counts.iter().all(|count| (1850..2150).contains(count)),
        "{counts:?}"
    );
}

#[test]
fn rows_keep_each_scan_with_its_own_source() {
    let tables = tables();
    let data = join(samples(), json!({"join": "rows"}), &tables);
    let data = data.unwrap().dataset;
    let expected = [
        "a:MIR_2",
        "a:MIR_10",
        "a:RAMAN_1",
        "a:RAMAN_2",
        "a:RAMAN_3",
        "b:MIR_1",
        "b:RAMAN_1",
        "b:RAMAN_2",
    ];
    assert_eq!(names(&data), expected);
    assert_eq!(data.sources[0].absent_rows(), [2, 3, 4, 6, 7]);
    assert_eq!(data.sources[1].absent_rows(), [0, 1, 5]);
    let mir = data.sources[0].matrix(&[0, 1, 5]).unwrap();
    assert_eq!(mir, [[3.0, 8.0], [1.0, 2.0], [5.0, 6.0]]);
    assert!(shares(&data.sources[0], &tables[0].source));
    assert_eq!(
        texts(data.rows.units.as_ref().unwrap()),
        ["a", "a", "a", "a", "a", "b", "b", "b"]
    );
}

/// Every way gives a dataset that the check accepts, with the sample as its origin.
#[test]
fn each_way_gives_an_ordinary_dataset() {
    for how in ["mean", "median", "columns", "combinations", "rows"] {
        let data = joined(json!({"join": how})).check();
        let data = data.unwrap_or_else(|error| panic!("{how}: {error}"));
        for row in 0..data.len() {
            let sample = data.rows.names[row].as_str().split(':').next();
            assert_eq!(Some(data.rows.origin(row)), sample, "{how}");
        }
    }
}

#[test]
fn the_rows_of_a_sample_have_its_labels() {
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.rows.origins = Some(codes(&["plant", ""]));
    data.rows.groups = Some(Column::Text(codes(&["g", "h"])));
    data.rows.units = Some(codes(&["u", "v"]));
    data.rows.unnamed = Unnamed::Some([1].into());
    data.listed_folds = vec![ListedFold {
        id: "f".into(),
        train: [0].into(),
        validation: [1].into(),
        repetition: 0,
    }];
    let how = json!({"join": "rows"});
    let made = join(data.clone(), how.clone(), &tables()).unwrap().dataset;
    assert_eq!(made.rows.origin(0), "plant");
    // A sample without a declared origin is its own.
    assert_eq!(made.rows.origin(7), "b");
    assert_eq!(
        texts(&made.rows.groups.as_ref().unwrap().texts())[4..6],
        ["g", "h"]
    );
    assert_eq!(texts(made.rows.units.as_ref().unwrap())[4..6], ["u", "v"]);
    assert_eq!(made.rows.unnamed, Unnamed::Some([5, 6, 7].into()));
    assert_eq!(*made.listed_folds[0].train, [0, 1, 2, 3, 4]);
    assert_eq!(*made.listed_folds[0].validation, [5, 6, 7]);
    made.check().unwrap();

    // The check still finds a fold with a sample that the dataset does not have.
    data.listed_folds[0].validation = [2].into();
    let lost = join(data.clone(), how, &tables()).unwrap().dataset;
    let lost = lost.check().unwrap_err();
    assert!(
        lost.contains("rows that the dataset does not have"),
        "{lost}"
    );
    let by_row = json!({"join": "combinations", "weight": "row"});
    assert!(join(data, by_row, &tables())
        .unwrap_err()
        .contains("`weight: row` and `independent_unit_ids` contradict each other"));
}

#[test]
fn a_refusal_names_the_sample_and_what_to_change() {
    let limited = json!({"join": "combinations", "limit": 3, "draw": false});
    assert!(refusal(limited, &tables())
        .contains("the sample 'a' has 6 combinations, more than the `limit` 3"));
    let complete = refusal(json!({"join": "columns", "complete": true}), &tables());
    assert!(
        complete.contains(
            "the sample 'b' has 1 scan(s) in the source 'MIR', and the dataset expects 2"
        ),
        "{complete}"
    );
    let counted = refusal(json!({"join": "mean", "counts": {"RAMAN": 2}}), &tables());
    assert!(
        counted.contains(
            "the sample 'a' has 3 scan(s) in the source 'RAMAN', and the dataset expects 2"
        ),
        "{counted}"
    );
    for (how, message) in [
        (
            json!({"join": "mean", "counts": {"NIR": 2}}),
            "`counts` names the source 'NIR'",
        ),
        (
            json!({"join": "mean", "seed": 2}),
            "write `join: combinations`",
        ),
        (json!({"join": "cartesian"}), "`join` is `mean`, `median`"),
    ] {
        let refused = refusal(how, &tables());
        assert!(refused.contains(message), "{refused}");
    }

    let how = || json!({"join": "mean"});
    let mut twice = tables();
    twice[0].names = Some(codes(&["1", "1", "1"]));
    assert!(refusal(how(), &twice).contains("two scans of the sample 'a' with the name '1'"));
    let mut unknown = tables();
    unknown[0].samples = codes(&["z", "b", "a"]);
    assert!(refusal(how(), &unknown)
        .contains("a scan of the sample 'z', which the dataset does not have"));
    let mut without = tables();
    without[0].samples = codes(&["a"; 3]);
    without[0].names = None;
    without[1].samples = codes(&["a"; 5]);
    assert!(refusal(how(), &without).contains("1 sample(s) have no scan in any source: b"));
    let mut absent = tables();
    absent[0].source.places = Places::of(vec![0, NONE, 1]);
    assert!(refusal(how(), &absent).contains("lists rows that it does not have"));
    let mut short = tables();
    short[1].samples = codes(&["a"]);
    assert!(refusal(how(), &short).contains("the source 'RAMAN' has 5 rows and 1 names of samples"));
    let mut taken = samples();
    let other = Column::Text(codes(&["x", "y"]));
    taken.metadata.insert(SAMPLE.into(), other);
    assert!(join(taken, json!({"join": "rows"}), &tables())
        .unwrap_err()
        .contains("the metadata has a column `sample` with other cells"));
}

/// 1 001 scans of a sample by each of two instruments.
#[test]
fn many_combinations_need_a_limit() {
    let one = sample_names(["a"]).unwrap();
    let cells = || table("MIR", vec![0.0; 1_001], 1);
    let tables = ["MIR", "RAMAN"].map(|name| {
        let source = Source {
            name: name.into(),
            ..cells()
        };
        scans(source, &["a"; 1_001], None)
    });
    let join = |how: Value| Repetitions::read(&how).unwrap().join(&one, &tables);
    let many = join(json!({"join": "combinations"})).err().unwrap();
    assert!(
        many.contains("have 1002001 combinations") && many.contains("without a `limit`: write one"),
        "{many}"
    );
    let limited = join(json!({"join": "combinations", "limit": 1_000_500})).ok();
    assert_eq!(limited.unwrap().samples.len(), 1_000_500);
}

/// The scans of two instruments in files: the names of the repetitions are not in order, and the
/// training and test rows come after each other.
#[test]
fn the_scans_of_files_follow_the_names_of_their_repetitions() {
    let data = || {
        let mut data = rows(&["S1", "S2", "S3"], &["train", "train", "test"]);
        data.target = target(vec![Column::of_numbers(vec![10.0, 20.0, 30.0])]);
        data
    };
    let mir = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2];
    let raman = vec![6.0, 4.0, 5.0, 1.0, 2.0, 9.0, 7.0, 8.0, 12.0];
    let tables = [
        scans(
            table("MIR", mir.to_vec(), 2),
            &["S1", "S1", "S2", "S2", "S3", "S3"],
            Some(&["1", "2", "1", "2", "1", "2"]),
        ),
        scans(
            table("RAMAN", raman, 1),
            &["S2", "S2", "S2", "S1", "S1", "S1", "S3", "S3", "S3"],
            Some(&["3", "1", "2", "1", "2", "3", "1", "2", "3"]),
        ),
    ];
    let joined = |how: &str| join(data(), json!({"join": how}), &tables).unwrap().dataset;
    let mean = joined("mean");
    let near = values(&mean, 0);
    let expected = [0.2, 0.3, 0.6, 0.7, 1.0, 1.1];
    let mut pairs = near.values().iter().zip(expected);
    assert!(pairs.all(|(a, b)| (a - b).abs() < 1e-12), "{near:?}");
    assert_eq!(values(&mean, 1), [[4.0], [5.0], [9.0]]);
    assert_eq!(values(&joined("median"), 1), [[2.0], [5.0], [8.0]]);
    let columns = joined("columns");
    assert_eq!(values(&columns, 2), [[1.0], [4.0], [7.0]]);
    assert_eq!(values(&columns, 4), [[9.0], [6.0], [12.0]]);
    let combinations = joined("combinations");
    assert_eq!(combinations.len(), 18);
    assert_eq!(
        values(&combinations, 1).values()[..7],
        [1.0, 2.0, 9.0, 1.0, 2.0, 9.0, 4.0]
    );
    let targets = &combinations.target.as_ref().unwrap().columns[0];
    assert_eq!(targets.cell(5), Cell::Number(10.0, false));
    let rows = joined("rows");
    assert_eq!(names(&rows)[..3], ["S1:MIR_1", "S1:MIR_2", "S1:RAMAN_1"]);
    assert_eq!(rows.sources[0].absent_rows()[..4], [2, 3, 4, 7]);
    assert_eq!(rows.sources[1].absent_rows(), [0, 1, 5, 6, 10, 11]);
}
