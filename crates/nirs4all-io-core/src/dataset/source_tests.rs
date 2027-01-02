// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::super::testing::{codes, rows, table};
use super::*;

fn block(cells: &[f64], width: usize) -> Matrix {
    Matrix::new(cells.to_vec(), cells.len() / width).unwrap()
}

/// Four lines of two columns in two blocks: the cell of line `i` in column `j` is `10 i + j`.
fn two_blocks() -> Source {
    let parts = Parts::from(block(&[0.0, 1.0, 10.0, 11.0], 2));
    let parts = parts.with(block(&[20.0, 21.0, 30.0, 31.0], 2));
    Source {
        values: Values::Numbers(parts),
        ..table("x", vec![0.0; 8], 2)
    }
}

fn mixed(columns: Vec<Column>) -> Source {
    let axes = [Axis::new("column", columns.len())];
    let values = Values::Table(columns.into());
    Source::new("m", Representation::MixedTable, values, axes)
}

fn joined(sources: &[&Source], presence: bool) -> Result<Joined> {
    Joined::of(sources, presence, &IndexMap::new())
}

#[test]
fn rows_that_follow_each_other_in_a_block_are_shared() {
    let source = two_blocks();
    let Values::Numbers(parts) = &source.values else {
        panic!("numbers");
    };
    let blocks = parts.blocks();
    for (rows, block, first) in [
        (&[0, 1][..], 0, 0),
        (&[1], 0, 1),
        (&[2, 3], 1, 0),
        (&[3], 1, 1),
    ] {
        let made = source.matrix(rows).unwrap();
        assert!(std::ptr::eq(&made[0], &blocks[block][first]), "{rows:?}");
        assert_eq!(made.len(), rows.len());
    }
    // A range of the dataset that starts inside a block.
    let mut last = source.clone();
    last.places = Places::Range(2..4);
    let made = last.matrix(&[0, 1]).unwrap();
    assert!(std::ptr::eq(made.values(), blocks[1].values()));
    let one = matrix_of(&[&last], false, &[1]).unwrap();
    assert!(std::ptr::eq(&one[0], &blocks[1][1]));
}

#[test]
fn other_rows_are_copied_in_their_order() {
    let source = two_blocks();
    let read = |rows: &[u32]| source.matrix(rows).unwrap().to_rows();
    let line = |line: f64| vec![10.0 * line, 10.0 * line + 1.0];
    assert_eq!(read(&[1, 2]), [line(1.0), line(2.0)]);
    assert_eq!(read(&[0, 1, 2, 3]), [0.0, 1.0, 2.0, 3.0].map(line));
    assert_eq!(read(&[3, 0, 1, 1]), [3.0, 0.0, 1.0, 1.0].map(line));
    let none = source.matrix(&[]).unwrap();
    assert_eq!((none.len(), none.width()), (0, 2));
    // The cells are written once, in a vector that has their number from the start.
    let cells = source.matrix(&[3, 0, 1]).unwrap().into_vec();
    assert_eq!((cells.len(), cells.capacity()), (6, 6));
}

#[test]
fn an_absent_row_is_zero() {
    let mut source = two_blocks();
    source.places = Places::of(vec![NONE, 3, NONE, NONE, 0]);
    let made = source.matrix(&[0, 1, 2, 3, 4]).unwrap();
    let none = [0.0, 0.0];
    assert_eq!(made, [none, [30.0, 31.0], none, none, [0.0, 1.0]]);
    assert_eq!(source.absent_rows(), [0, 2, 3]);
    let names = sample_names(["a", "b", "c", "d", "e"]).unwrap();
    assert_eq!(source.incomplete(&names).unwrap(), "the source \"x\" has no row for 3 sample(s): a, c, d; leave these samples or this source out, or write `missing_source_policy: zero_with_indicator` in the merge of the sources");
    assert_eq!(two_blocks().incomplete(&names), None);
}

#[test]
#[should_panic(expected = "a row is after the last one of the source")]
fn a_row_after_the_last_one_is_not_read() {
    let mut source = two_blocks();
    source.places = Places::Range(0..2);
    let _ = source.matrix(&[2]);
}

#[test]
fn joined_sources_say_which_rows_they_have() {
    let mut first = two_blocks();
    first.places = Places::of(vec![2, NONE, 0]);
    let second = table("y", vec![5.0, 6.0, 7.0], 1);
    let both = [&first, &second];
    let made = matrix_of(&both, true, &[2, 1, 0]).unwrap();
    assert_eq!(
        made,
        [
            [0.0, 1.0, 1.0, 7.0, 1.0],
            [0.0, 0.0, 0.0, 6.0, 1.0],
            [20.0, 21.0, 1.0, 5.0, 1.0]
        ]
    );
    let columns = joined(&both, true).unwrap();
    let names = ["x:x0", "x:x1", "x:presence", "y:x0", "y:presence"];
    assert_eq!(columns.names, names.map(Name::from));
    assert_eq!(columns.starts, [0, 3]);
    let made = matrix_of(&both, false, &[0]).unwrap();
    assert_eq!(made, [[20.0, 21.0, 5.0]]);
    assert_eq!(joined(&both, false).unwrap().starts, [0, 2]);
    let none = matrix_of(&both, true, &[]).unwrap();
    assert_eq!((none.len(), none.width()), (0, 5));
    let one = matrix_of(&[&first], true, &[1, 2]).unwrap();
    assert_eq!(one, [[0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]);
}

#[test]
fn the_words_of_a_table_are_columns_apart() {
    let mut source = mixed(vec![
        Column::of_numbers(vec![1.0, 2.0]),
        Column::Text(codes(&["clay", "sand"])),
        Column::of_numbers(vec![3.0, f64::NAN]),
    ]);
    source.features = Some(["ph", "soil", "ash"].map(Name::from).into());
    source.places = Places::of(vec![1, NONE, 0]);
    let made = source.matrix(&[0, 2]).unwrap();
    assert_eq!(made[1], [1.0, 0.0, 3.0]);
    assert_eq!(made[0][..2], [2.0, 0.0]);
    assert!(made[0][2].is_nan());
    let columns = joined(&[&source], false).unwrap();
    let words = columns.words.keys().map(|name| &**name);
    assert_eq!(words.collect::<Vec<_>>(), ["m:soil", "m:ash"]);
    let soil = Column::Text(codes(&["sand", "", "clay"]));
    assert_eq!(columns.words["m:soil"], soil);

    let metadata = IndexMap::from([("m:soil".to_string(), soil)]);
    let refused = Joined::of(&[&source], false, &metadata).unwrap_err();
    assert_eq!(
        refused,
        "the metadata column 'm:soil' has the name of a column of a source; rename it"
    );
    // A text that no row reads is no word.
    source.places = Places::of(vec![NONE, NONE]);
    assert!(joined(&[&source], false).unwrap().words.is_empty());
}

#[test]
fn joined_columns_have_their_own_names() {
    let mut first = table("a", vec![1.0], 1);
    first.features = Some([Name::from("b:c")].into());
    let mut second = table("a:b", vec![1.0], 1);
    second.features = Some([Name::from("c")].into());
    let refused = joined(&[&first, &second], false).unwrap_err();
    assert!(refused.contains("repeats names"), "{refused}");
}

#[test]
fn other_numbers_keep_the_absent_rows() {
    let mut source = two_blocks();
    source.places = Places::of(vec![1, NONE, 0]);
    let read = |source: &Source| source.matrix(&[0, 1, 2]).unwrap();
    let expected = [[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]];
    // One line for each row, or for each row that the source has.
    for cells in [&[1.0, 2.0, 9.0, 9.0, 3.0, 4.0][..], &[1.0, 2.0, 3.0, 4.0]] {
        let made = source.with_numbers(block(cells, 2)).unwrap();
        assert_eq!(read(&made), expected);
        assert_eq!(made.absent_rows(), [1]);
    }
    assert!(source.with_numbers(block(&[1.0; 6], 3)).is_err());
    assert!(source.with_numbers(block(&[1.0; 2], 2)).is_err());
    let names = vec!["mean".into(), "slope".into()];
    let made = source.as_table(names, block(&[1.0, 2.0, 3.0, 4.0], 2));
    let made = made.unwrap();
    assert_eq!(read(&made), expected);
    assert_eq!(made.column_names().unwrap()[1], "slope".into());
}

#[test]
fn a_dataset_takes_another_source() {
    let data = rows(&["a", "b"], &["train"; 2]).check().unwrap();
    let other = data.sources[0].with_numbers(block(&[7.0, 8.0], 1)).unwrap();
    let made = data.with_source(0, other).unwrap();
    assert_eq!(made.sources[0].matrix(&[1]).unwrap(), [[8.0]]);
    assert_eq!(data.sources[0].matrix(&[1]).unwrap(), [[1.0]]);
    let more = vec![data.sources[0].clone(), table("y", vec![1.0, 2.0], 1)];
    assert_eq!(data.with_sources(more).unwrap().sources.len(), 2);
    let short = table("x", vec![1.0], 1);
    assert!(data.with_source(0, short).is_err());
}
