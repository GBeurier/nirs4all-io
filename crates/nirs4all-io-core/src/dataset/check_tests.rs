// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::super::testing::{codes, rows, table, target};
use super::*;

const NAN: f64 = f64::NAN;

/// Three training rows after a change, and what the check says.
fn refused(change: impl FnOnce(&mut Dataset)) -> String {
    let mut data = rows(&["a", "b", "c"], &["train"; 3]);
    change(&mut data);
    data.check().unwrap_err()
}

/// What the check says of a source of two rows.
fn refused_source(source: Source) -> String {
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.sources = vec![source];
    data.check().unwrap_err()
}

/// Two rows of numbers with these axes.
fn tensor(of: Representation, axes: Vec<Axis>) -> Source {
    let width = axes.iter().map(|axis| axis.size).product::<usize>();
    let values = Matrix::new(vec![1.0; 2 * width], 2).unwrap();
    Source::new("x", of, Values::Numbers(values.into()), axes)
}

fn spectra(places: Column) -> Source {
    let axis = Axis {
        places: Some(places),
        ..Axis::new("wavelength", 2)
    };
    tensor(Representation::Signal, vec![axis])
}

#[test]
fn a_dataset_and_its_sources_have_names() {
    let name = refused(|data| data.name = " ".into());
    assert_eq!(name, "Unsupported multimodal dataset schema/name");
    let none = refused(|data| data.sources.clear());
    assert_eq!(none, "Named sources required");
    let blank = refused(|data| data.sources[0].name = " ".into());
    assert_eq!(blank, "Source name required");
    let twice = refused(|data| data.sources.push(data.sources[0].clone()));
    assert_eq!(twice, "Duplicate source names");
}

#[test]
fn a_source_has_a_line_for_each_row() {
    let mismatch = "Source identity alignment mismatch";
    for places in [
        Places::of(vec![0, 1]),
        Places::of(vec![0, 1, 7]),
        Places::of(vec![1, 2, 3]),
    ] {
        assert_eq!(refused(|data| data.sources[0].places = places), mismatch);
    }
    assert_eq!(
        refused(|data| data.sources[0] = table("x", vec![1.0; 2], 1)),
        mismatch
    );
    let mut data = rows(&["a", "b", "c"], &["train"; 3]);
    data.sources[0].places = Places::of(vec![1, NONE, 0]);
    data.check().unwrap();
}

#[test]
fn rows_of_a_source_are_found_by_name() {
    let names = |names: &[&str]| sample_names(names.iter().copied()).unwrap();
    let rows = names(&["a", "b", "c"]);
    let place = |source: &[&str], strict| align(&names(source), &rows, strict);
    assert_eq!(place(&["a", "b", "c"], true), Ok(Places::Same));
    assert_eq!(
        place(&["c", "a", "b"], true),
        Ok(Places::At([1, 2, 0].into()))
    );
    assert_eq!(
        place(&["c", "a"], false),
        Ok(Places::At([1, NONE, 0].into()))
    );
    let error = |message: &str| Err(message.to_owned());
    assert_eq!(
        place(&["c", "a"], true),
        error("Source identity alignment mismatch: missing=[\"b\"], extra=[]")
    );
    assert_eq!(
        place(&["z", "c", "y"], false),
        error("Source identity alignment mismatch: missing=[\"a\", \"b\"], extra=[\"y\", \"z\"]")
    );
    assert_eq!(
        place(&["a", "a", "b"], false),
        error("Duplicate identities: 'a'")
    );
}

#[test]
fn a_missing_number_is_counted_and_an_infinite_one_is_refused() {
    let infinite = vec![1.0, f64::INFINITY, NAN, f64::NEG_INFINITY];
    assert_eq!(
        refused_source(table("x", infinite, 2)),
        "A source of the dataset has 2 infinite value(s). A missing value is null; replace the infinite ones"
    );

    let mut data = rows(&["a", "b", "c"], &["train"; 3]);
    let cells = vec![NAN, NAN, 1.0, NAN, 2.0, 3.0];
    data.sources.push(table("z", cells, 2));
    let data = data.check().unwrap();
    assert_eq!((data.missing(0), data.missing(1)), (0, 3));
    let mut part = (*data).clone();
    part.sources[1].places = Places::of(vec![1, NONE, 2]);
    assert_eq!(data.changed(part).unwrap().missing(1), 1);

    let mut other = (*data).clone();
    other.sources.push(table("i", vec![f64::INFINITY; 3], 1));
    assert!(data.changed(other).unwrap_err().contains("3 infinite"));
}

#[test]
fn a_change_reads_the_new_blocks_only() {
    let data = rows(&["a", "b"], &["train"; 2]).check().unwrap();
    let mut other = (*data).clone();
    other.sources.push(table("z", vec![NAN, 1.0], 1));
    let other = data.changed(other).unwrap();
    assert!(Arc::ptr_eq(
        &data.0.scans[0].missing,
        &other.0.scans[0].missing
    ));
    assert_eq!(other.missing(1), 1);
}

#[test]
fn a_representation_has_its_axes() {
    let axes = |names: &[(&str, usize)]| {
        let axes = names.iter().map(|(name, size)| Axis::new(*name, *size));
        axes.collect::<Vec<_>>()
    };
    let other = tensor(Representation::Signal, axes(&[("feature", 2)]));
    assert_eq!(
        refused_source(other),
        "signal_1d requires axes [\"sample\", \"wavelength\"]"
    );
    let picture = [("height", 1), ("width", 1), ("channel", 2)];
    let colours = tensor(Representation::RgbImage, axes(&picture));
    assert_eq!(refused_source(colours), "rgb_image requires rank 4 with non-empty axes and rgb_image requires exactly three channels");
    let empty = tensor(Representation::NumericTable, axes(&[("feature", 0)]));
    assert_eq!(refused_source(empty), "tabular_numeric requires rank 2 with non-empty axes and rgb_image requires exactly three channels");
    let mut shape = table("x", vec![1.0; 4], 2);
    shape.axes = axes(&[("feature", 3)]).into();
    assert_eq!(refused_source(shape), "Array shape differs from values");
}

#[test]
fn features_name_the_columns() {
    let features = |names: &[&str]| {
        let mut source = table("x", vec![1.0; 4], 2);
        source.features = Some(names.iter().map(|name| Name::from(*name)).collect());
        refused_source(source)
    };
    assert_eq!(features(&["p"]), "Feature names mismatch");
    assert_eq!(features(&["p", "p"]), "Duplicate identities: 'p'");
    assert_eq!(
        features(&["p", ""]),
        "Nonempty string identities required, got \"\""
    );
}

#[test]
fn coordinates_have_an_order_and_are_distinct() {
    let numbers = |cells: [f64; 2]| refused_source(spectra(Column::of_numbers(cells.to_vec())));
    assert_eq!(
        numbers([900.0, 900.0]),
        "two columns are at 900.0 on the axis `wavelength`: give each one its own position"
    );
    let whole = spectra(Column::Numbers(vec![900.0; 2].into(), true));
    assert_eq!(
        refused_source(whole),
        "two columns are at 900 on the axis `wavelength`: give each one its own position"
    );
    assert_eq!(
        numbers([9_007_199_254_740_992.0, 1.0]),
        "Axis coordinates must be exactly representable in JavaScript"
    );
    let length = "Coordinate values/length mismatch on axis wavelength";
    assert_eq!(numbers([NAN, 1.0]), length);
    assert_eq!(numbers([f64::INFINITY, 1.0]), length);
    assert_eq!(
        refused_source(spectra(Column::of_numbers(vec![1.0]))),
        length
    );
    assert_eq!(
        refused_source(spectra(Column::Text(codes(&["p", "q"])))),
        "Coordinates on time/wavelength axes must be numeric"
    );
    assert_eq!(
        refused_source(spectra(Column::of_bools([Some(true), Some(false)]))),
        "Coordinates cannot mix numeric and string labels"
    );
    let axis = Axis {
        places: Some(Column::of_numbers(vec![1.0, 3.0, 2.0])),
        ..Axis::new("wavelength", 3)
    };
    assert_eq!(
        refused_source(tensor(Representation::Signal, vec![axis])),
        "Coordinates must be strictly monotonic on axis wavelength"
    );
    let mut unit = spectra(Column::of_numbers(vec![2.0, 1.0]));
    unit.axes = [Axis {
        unit: Some(" ".into()),
        ..unit.axes[0].clone()
    }]
    .into();
    assert_eq!(refused_source(unit), "Invalid axis unit");

    // Wavelengths can go down, and the columns of a table have no order.
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.sources = vec![spectra(Column::of_numbers(vec![2.0, 1.0]))];
    data.check().unwrap();
}

/// Two series of one channel: two observations, then one.
fn series(change: impl FnOnce(&mut Series)) -> Source {
    let mut series = Series {
        points: Matrix::new(vec![1.0, 2.0, 3.0], 3).unwrap().into(),
        offsets: [0, 2, 3].into(),
        times: Some(vec![0.0, 1.0, 0.0].into()),
    };
    change(&mut series);
    let axes = [Axis::new("time", 0), Axis::new("variable", 1)];
    Source::new("s", Representation::Series, Values::Series(series), axes)
}

#[test]
fn a_series_has_observations_in_the_order_of_time() {
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.sources = vec![series(|_| {})];
    data.clone().check().unwrap();

    let refused = |change: fn(&mut Series)| refused_source(series(change));
    let offsets = "Ragged offsets must start at zero, increase and end at packed length";
    for wrong in [[1, 2, 3], [0, 2, 2], [0, 4, 3]] {
        let source = series(|series| series.offsets = wrong.into());
        assert_eq!(refused_source(source), offsets);
    }
    assert_eq!(
        refused(|series| series.offsets = [0, 3, 3].into()),
        "Each present series needs at least one point between its packed point offsets"
    );
    let finite = "Ragged time_coordinates must be finite and match packed length";
    assert_eq!(
        refused(|series| series.times = Some(vec![0.0].into())),
        finite
    );
    assert_eq!(
        refused(|series| series.times = Some(vec![0.0, NAN, 0.0].into())),
        finite
    );
    assert_eq!(
        refused(|series| series.times = Some(vec![1.0, 1.0, 0.0].into())),
        "Ragged time_coordinates must strictly increase within each sample"
    );

    let mut source = series(|_| {});
    source.axes = [Axis::new("time", 0), Axis::new("variable", 2)].into();
    assert_eq!(
        refused_source(source),
        "Ragged packed values require numeric matrix channels"
    );
    let mut source = series(|_| {});
    source.features = Some([Name::from("p"), Name::from("q")].into());
    assert_eq!(refused_source(source), "Ragged channel_names mismatch");
    let mut source = series(|_| {});
    let time = Axis {
        unit: Some("".into()),
        ..Axis::new("time", 0)
    };
    source.axes = [time, Axis::new("variable", 1)].into();
    assert_eq!(refused_source(source), "Invalid ragged time_unit");
    let mut source = series(|_| {});
    source.representation = Representation::Signal;
    source.axes = [Axis::new("wavelength", 1)].into();
    assert_eq!(
        refused_source(source),
        "Invalid ragged representation or axes"
    );
    // A row without a series needs no observation.
    data.sources = vec![series(|series| {
        series.offsets = [0, 3, 3].into();
        series.times = None;
    })];
    data.sources[0].places = Places::of(vec![0, NONE]);
    data.check().unwrap();
}

#[test]
fn a_table_has_columns_with_their_types() {
    let source = |of, columns: Vec<Column>| {
        let axes = match of {
            Representation::Text => vec![],
            _ => vec![Axis::new("column", columns.len())],
        };
        Source::new("x", of, Values::Table(columns.into()), axes)
    };
    let mixed = Representation::MixedTable;
    let short = vec![
        Column::of_numbers(vec![1.0, NAN]),
        Column::Text(codes(&["p"])),
    ];
    assert_eq!(
        refused_source(source(mixed, short)),
        "Array shape differs from values"
    );
    let infinite = vec![Column::of_numbers(vec![1.0, f64::INFINITY])];
    assert!(refused_source(source(mixed, infinite)).contains("1 infinite value(s)"));
    let numbers = vec![Column::of_numbers(vec![1.0, 2.0])];
    assert_eq!(
        refused_source(source(Representation::Text, numbers)),
        "Raw text requires a Unicode string vector"
    );

    let cells = [Cell::Text("p".into()), Cell::None];
    let columns = vec![
        Column::Mixed(cells.into()),
        Column::of_numbers(vec![1.0, NAN]),
    ];
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.sources = vec![source(mixed, columns)];
    assert_eq!(data.check().unwrap().missing(0), 2);
}

#[test]
fn targets_have_names_and_a_cell_for_each_row() {
    let numbers = || Column::of_numbers(vec![1.0, 2.0, 3.0]);
    let shape = "Target shape mismatch: y needs one row per sample and at least one target";
    let short = Column::of_numbers(vec![1.0]);
    assert_eq!(refused(|data| data.target = target(vec![short])), shape);
    assert_eq!(refused(|data| data.target = target(vec![])), shape);
    let names = |names: Vec<Name>| {
        refused(|data| {
            let target = target(vec![numbers(), numbers()]);
            data.target = target.map(|target| Target { names, ..target });
        })
    };
    assert_eq!(names(vec!["y".into()]), "target_names mismatch");
    assert_eq!(
        names(vec!["y".into(), "y".into()]),
        "target_names: Duplicate identities: 'y'"
    );
    assert_eq!(
        names(vec!["y".into(), "".into()]),
        "target_names: Nonempty string identities required, got \"\""
    );
}

#[test]
fn class_labels_are_texts_or_whole_numbers() {
    let refused = |cells: Column, task: Option<Task>| {
        refused(|data| {
            data.target = target(vec![cells]);
            data.task = task;
        })
    };
    let classes = Some(Task::Classification);
    assert_eq!(
        refused(
            Column::Text(codes(&["p", "q", "p"])),
            Some(Task::Regression)
        ),
        "Text targets need task_type: classification"
    );
    assert_eq!(
        refused(Column::Text(codes(&["p", " ", ""])), classes),
        "Row b has an empty class label. Set target_mask to false if the label is missing"
    );
    let labels = "Class labels are text or int64. Write true/false as text, or as 0 and 1";
    assert_eq!(refused(Column::of_bools([Some(true); 3]), classes), labels);
    assert_eq!(
        refused(Column::of_numbers(vec![1.5, 1.0, 0.0]), classes),
        labels
    );
    let large = vec![9_007_199_254_740_992.0, 1.0, NAN];
    assert_eq!(
        refused(Column::of_numbers(large.clone()), classes),
        "class label 9007199254740992 is not exact in every language: the largest is 9007199254740991"
    );
    assert_eq!(
        refused(Column::Numbers(large.into(), true), None),
        "The target values have integers above 2**53 - 1, which a number of 64 bits can round. Write names of classes, groups or samples as text"
    );
    assert_eq!(
        refused(Column::of_numbers(vec![f64::INFINITY, 1.0, 2.0]), None),
        "Public dataset transport requires finite target values"
    );
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.target = target(vec![Column::Text(codes(&["p", ""]))]);
    data.task = classes;
    data.check().unwrap();
}

#[test]
fn metadata_has_columns_of_known_cells() {
    let refused = |name: &str, cells: Column| {
        refused(|data| {
            data.metadata.insert(name.into(), cells);
        })
    };
    let texts = |cells: &[&str]| Column::Text(codes(cells));
    assert_eq!(
        refused(" ", texts(&["p", "q", "r"])),
        "metadata column names must be non-empty"
    );
    for name in ["partition", "io.note"] {
        assert_eq!(
            refused(name, texts(&["p", "q", "r"])),
            format!("metadata column '{name}' has a reserved name; rename the column")
        );
    }
    assert_eq!(
        refused("site", texts(&["p"])),
        "metadata column 'site' needs one value for each of the 3 samples"
    );
    let infinite = Cell::Number(f64::INFINITY, false);
    for cells in [
        texts(&["p", " ", "q"]),
        Column::of_numbers(vec![1.0, f64::INFINITY, NAN]),
        Column::Mixed([Cell::None, infinite, Cell::Bool(true)].into()),
    ] {
        assert_eq!(
            refused("site", cells),
            "metadata column 'site' accepts text, numbers, booleans or null; an empty text is null"
        );
    }
}

#[test]
fn declared_columns_are_in_the_metadata() {
    let error = refused(|data| data.declared.groups = Some("plot".into()));
    assert_eq!(error, "No metadata column \"plot\" in the dataset");
}

#[test]
fn a_domain_has_an_origin_for_each_of_its_rows() {
    let domain = |origins: Codes, cells: Vec<f64>| {
        let mut data = rows(&["a"], &["train"]);
        let domain = Domain {
            mode: DomainMode::Independent,
            names: ["m:0", "m:1"].map(Name::from).into(),
            origins,
            sources: vec![table("x", cells, 1)],
        };
        data.domains.insert("m".into(), domain);
        data.check()
    };
    let origins = codes(&["p", "q"]);
    domain(origins.clone(), vec![1.0, 2.0]).unwrap();
    for error in [
        domain(codes(&["p", ""]), vec![1.0, 2.0]),
        domain(origins.clone(), vec![1.0]),
    ] {
        assert_eq!(error.unwrap_err(), "invalid reference domain `m`");
    }
    let infinite = domain(origins, vec![1.0, f64::INFINITY]).unwrap_err();
    assert!(infinite.contains("1 infinite value(s)"), "{infinite}");
}
