// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use crate::public_dataset::normalize_dataset;

/// Two samples: `a` with 2 scans by MIR and 3 by Raman, `b` with 1 and 2. The names of the
/// repetitions are not in order.
fn record(how: Value) -> Value {
    let source = |name: &str, samples: Value, values: Value| {
        let shape = [
            values.as_array().unwrap().len(),
            values[0].as_array().unwrap().len(),
        ];
        json!({
            "name": name, "sample_ids": samples, "representation_id": "tabular_numeric",
            "axes": ["sample", "feature"], "axis_units": {}, "axis_coordinates": {}, "feature_names": null,
            "array": {"dtype": "float64", "shape": shape, "values": values}
        })
    };
    let mut mir = source(
        "MIR",
        json!(["a", "b", "a"]),
        json!([[1.0, 2.0], [5.0, 6.0], [3.0, 8.0]]),
    );
    mir["repetition_ids"] = json!(["10", "1", "2"]);
    let raman = source(
        "RAMAN",
        json!(["a", "a", "a", "b", "b"]),
        json!([[1.0], [2.0], [6.0], [7.0], [9.0]]),
    );
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1,
            "name": "scans", "sample_ids": ["a", "b"], "repetitions": how, "sources": [mir, raman],
            "y": {"dtype": "float64", "shape": [2, 1], "values": [[0.5], [1.5]]},
            "groups": null,
            "partitions": {"dtype": "<U5", "shape": [2], "values": ["train", "test"]},
            "metadata": {"site": ["n", "s"]}
        },
        "origin_ids": ["a", "b"],
        "fold_ids": [null, null]
    })
}

fn joined(how: Value) -> Value {
    let mut record = record(how);
    join_record(&mut record).unwrap();
    record["dataset"].take()
}

fn refusal(record: &mut Value) -> String {
    join_record(record).unwrap_err()
}

fn values(data: &Value, source: usize) -> &Value {
    &data["sources"][source]["array"]["values"]
}

#[test]
fn a_mean_and_a_median_give_one_row_to_each_sample() {
    let mean = joined(json!({"join": "mean"}));
    assert_eq!(mean["sample_ids"], json!(["a", "b"]));
    assert_eq!(*values(&mean, 0), json!([[2.0, 5.0], [5.0, 6.0]]));
    assert_eq!(*values(&mean, 1), json!([[3.0], [8.0]]));
    assert_eq!(mean["y"]["values"], json!([[0.5], [1.5]]));
    assert!(mean.get("independent_unit_ids").is_none());
    let median = joined(json!({"join": "median"}));
    assert_eq!(*values(&median, 1), json!([[2.0], [8.0]]));
}

#[test]
fn columns_put_the_repetitions_side_by_side_in_the_order_of_their_names() {
    let data = joined(json!({"join": "columns"}));
    let names = data["sources"].as_array().unwrap().iter();
    let names = names.map(|source| source["name"].as_str().unwrap());
    assert_eq!(
        names.collect::<Vec<_>>(),
        ["MIR_1", "MIR_2", "RAMAN_1", "RAMAN_2", "RAMAN_3"]
    );
    // The repetition 2 is before the repetition 10.
    assert_eq!(*values(&data, 0), json!([[3.0, 8.0], [5.0, 6.0]]));
    // `b` has no second scan by MIR.
    assert_eq!(data["sources"][1]["sample_ids"], json!(["a"]));
    assert_eq!(*values(&data, 1), json!([[1.0, 2.0]]));
    assert_eq!(data["source_alignment"], "left");
}

#[test]
fn combinations_take_one_scan_of_each_source() {
    let data = joined(json!({"join": "combinations"}));
    let names = [
        "a:MIR_2+RAMAN_1",
        "a:MIR_2+RAMAN_2",
        "a:MIR_2+RAMAN_3",
        "a:MIR_10+RAMAN_1",
        "a:MIR_10+RAMAN_2",
        "a:MIR_10+RAMAN_3",
        "b:MIR_1+RAMAN_1",
        "b:MIR_1+RAMAN_2",
    ];
    assert_eq!(data["sample_ids"], json!(names));
    assert_eq!(
        *values(&data, 1),
        json!([[1.0], [2.0], [6.0], [1.0], [2.0], [6.0], [7.0], [9.0]])
    );
    let samples = json!(["a", "a", "a", "a", "a", "a", "b", "b"]);
    assert_eq!(data["independent_unit_ids"], samples);
    assert_eq!(data["metadata"]["sample"], samples);
    assert_eq!(
        data["metadata"]["site"],
        json!(["n", "n", "n", "n", "n", "n", "s", "s"])
    );
    assert_eq!(data["y"]["shape"], json!([8, 1]));
    let by_row = joined(json!({"join": "combinations", "weight": "row"}));
    assert!(by_row.get("independent_unit_ids").is_none());
}

#[test]
fn a_draw_depends_on_the_seed_and_on_the_name_of_the_sample() {
    let ids = |how: Value| joined(how)["sample_ids"].clone();
    let one = ids(json!({"join": "combinations", "limit": 3, "seed": 1}));
    assert_eq!(one.as_array().unwrap().len(), 5);
    assert_eq!(
        one,
        ids(json!({"join": "combinations", "limit": 3, "seed": 1}))
    );
    let seeds = (0..20)
        .map(|seed| ids(json!({"join": "combinations", "limit": 3, "seed": seed})).to_string());
    assert!(seeds.collect::<BTreeSet<_>>().len() > 5);
    let drawn = |how: Value| joined_record(&record(how)).unwrap().unwrap().1;
    let message = drawn(json!({"join": "combinations", "limit": 3, "seed": 1}));
    assert!(message.unwrap().contains("The seed is 1"));
    assert_eq!(drawn(json!({"join": "combinations"})), None);
    assert_eq!(joined_record(&record(Value::Null)), Ok(None));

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
    let data = joined(json!({"join": "rows"}));
    let names = [
        "a:MIR_2",
        "a:MIR_10",
        "a:RAMAN_1",
        "a:RAMAN_2",
        "a:RAMAN_3",
        "b:MIR_1",
        "b:RAMAN_1",
        "b:RAMAN_2",
    ];
    assert_eq!(data["sample_ids"], json!(names));
    assert_eq!(
        data["sources"][0]["sample_ids"],
        json!(["a:MIR_2", "a:MIR_10", "b:MIR_1"])
    );
    assert_eq!(
        *values(&data, 0),
        json!([[3.0, 8.0], [1.0, 2.0], [5.0, 6.0]])
    );
    assert_eq!(
        data["independent_unit_ids"],
        json!(["a", "a", "a", "a", "a", "b", "b", "b"])
    );
}

/// Every way gives a record that the ordinary reading accepts, with the sample as its origin.
#[test]
fn each_way_gives_an_ordinary_dataset() {
    for join in ["mean", "median", "columns", "combinations", "rows"] {
        let out = normalize_dataset(&record(json!({"join": join})))
            .unwrap_or_else(|e| panic!("{join}: {e}"));
        assert!(out["dataset"].get("repetitions").is_none());
        let rows = out["dataset"]["sample_ids"].as_array().unwrap();
        for (row, origin) in rows.iter().zip(out["origin_ids"].as_array().unwrap()) {
            let sample = row.as_str().unwrap().split(':').next().unwrap();
            assert_eq!(origin, sample, "{join}");
        }
        // A record that was joined once is read again.
        assert!(normalize_dataset(&out).is_ok(), "{join}");
    }
}

#[test]
fn a_refusal_names_the_sample_and_what_to_change() {
    let limited = json!({"join": "combinations", "limit": 3, "draw": false});
    assert!(refusal(&mut record(limited))
        .contains("the sample 'a' has 6 combinations, more than the `limit` 3"));
    let complete = refusal(&mut record(json!({"join": "columns", "complete": true})));
    assert!(
        complete.contains(
            "the sample 'b' has 1 scan(s) in the source 'MIR', and the dataset expects 2"
        ),
        "{complete}"
    );
    let counted = refusal(&mut record(json!({"join": "mean", "counts": {"RAMAN": 2}})));
    assert!(
        counted.contains(
            "the sample 'a' has 3 scan(s) in the source 'RAMAN', and the dataset expects 2"
        ),
        "{counted}"
    );
    assert!(
        refusal(&mut record(json!({"join": "mean", "counts": {"NIR": 2}})))
            .contains("`counts` names the source 'NIR'")
    );
    assert!(refusal(&mut record(json!({"join": "mean", "seed": 2})))
        .contains("write `join: combinations`"));
    assert!(
        refusal(&mut record(json!({"join": "cartesian"}))).contains("`join` is `mean`, `median`")
    );

    // 1 001 scans of a sample by each of two instruments.
    let samples = ["a".to_string()];
    let scans = vec!["a".to_string(); 1_001];
    let tables = ["MIR", "RAMAN"].map(|source| Scans {
        source,
        samples: &scans,
        names: None,
    });
    let join = |how: Value| Repetitions::read(&how).unwrap().join(&samples, &tables);
    let many = join(json!({"join": "combinations"})).unwrap_err();
    assert!(
        many.contains("have 1002001 combinations") && many.contains("without a `limit`: write one"),
        "{many}"
    );
    let limited = join(json!({"join": "combinations", "limit": 1_000_500})).unwrap();
    assert_eq!(limited.rows.len(), 1_000_500);

    let mut twice = record(json!({"join": "mean"}));
    twice["dataset"]["sources"][0]["repetition_ids"] = json!(["1", "1", "1"]);
    assert!(refusal(&mut twice).contains("two scans of the sample 'a' with the name '1'"));
    let mut unknown = record(json!({"join": "mean"}));
    unknown["dataset"]["sources"][0]["sample_ids"][0] = json!("z");
    assert!(
        refusal(&mut unknown).contains("a scan of the sample 'z', which the dataset does not have")
    );
    let mut without = record(json!({"join": "mean"}));
    without["dataset"]["sources"][0]["sample_ids"] = json!(["a", "a", "a"]);
    without["dataset"]["sources"][1]["sample_ids"] = json!(["a", "a", "a", "a", "a"]);
    without["dataset"]["sources"][0]["repetition_ids"].take();
    assert!(refusal(&mut without).contains("1 sample(s) have no scan in any source: b"));
}
