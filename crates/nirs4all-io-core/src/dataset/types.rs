// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What a dataset holds. Numbers are shared, and a text that repeats is there once.
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use dag_ml_data_core::{Codes, Matrix, NameList, Numbers, NONE};
use indexmap::IndexMap;
use serde_json::{json, Value};

pub use dag_ml_data_core::SampleId as SampleName;

pub use crate::spec::enums::{AggregateMethod, SignalType};

pub type Result<T> = std::result::Result<T, String>;
pub type Name = Arc<str>;
pub type FoldId = Name;
pub type Digest = [u8; 32];

/// Whether the user wrote whole numbers. A host then shows `2`, and not `2.0`.
pub type Whole = bool;

/// The largest whole number up to which 64 bits hold all of them, in every language.
pub const LARGEST_WHOLE: f64 = 9_007_199_254_740_991.0;

/// A cell without a value in [`Column::Bools`].
pub const NO_BOOL: u8 = 255;

/// Rows, their numbers and what the user said about them.
#[derive(Clone)]
pub struct Dataset {
    pub name: String,
    pub rows: Rows,
    pub sources: Vec<Source>,
    pub target: Option<Target>,
    /// Without it, the models decide.
    pub task: Option<Task>,
    /// In the order of the user.
    pub metadata: IndexMap<String, Column>,
    /// The folds that one label for each row cannot say.
    pub listed_folds: Vec<ListedFold>,
    pub scans: Scans,
    pub declared: DeclaredColumns,
    /// Rows apart, for transfer methods.
    pub domains: IndexMap<String, Domain>,
    /// The dataset that these rows come from.
    pub parent: Option<Parent>,
}

impl Dataset {
    /// A dataset without targets, metadata or settings.
    pub fn new(name: impl Into<String>, rows: Rows, sources: Vec<Source>) -> Self {
        Self {
            name: name.into(),
            rows,
            sources,
            target: None,
            task: None,
            metadata: IndexMap::new(),
            listed_folds: Vec::new(),
            scans: Scans::default(),
            declared: DeclaredColumns::default(),
            domains: IndexMap::new(),
            parent: None,
        }
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn source(&self, name: &str) -> Option<&Source> {
        self.sources.iter().find(|source| *source.name == *name)
    }
}

impl fmt::Debug for Dataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dataset")
            .field("name", &self.name)
            .field("rows", &self.len())
            .field("sources", &self.sources)
            .finish_non_exhaustive()
    }
}

/// What is known of each row, beside its numbers. Each column has one cell for each name.
#[derive(Clone)]
pub struct Rows {
    /// Unique.
    pub names: NameList<SampleName>,
    pub unnamed: Unnamed,
    /// The sample of each row. None: every row is its own origin.
    pub origins: Option<Codes>,
    /// `train`, `val`, `test` or `predict`.
    pub partitions: Codes,
    pub folds: Option<Codes>,
    /// Texts or numbers.
    pub groups: Option<Column>,
    /// The independent experimental units.
    pub units: Option<Codes>,
    pub repetitions: Option<Codes>,
    /// The row that each row copies, or [`NONE`].
    pub copies: Option<Arc<[u32]>>,
}

impl Rows {
    pub fn new(names: NameList<SampleName>, partitions: Codes) -> Self {
        Self {
            names,
            unnamed: Unnamed::None,
            origins: None,
            partitions,
            folds: None,
            groups: None,
            units: None,
            repetitions: None,
            copies: None,
        }
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn partition(&self, row: usize) -> &str {
        self.partitions.text(row).unwrap_or_default()
    }

    /// The name of the sample of a row.
    pub fn origin(&self, row: usize) -> &str {
        let declared = self.origins.as_ref().and_then(|codes| codes.text(row));
        declared.unwrap_or(self.names[row].as_str())
    }

    /// The row that this one copies.
    pub fn copied(&self, row: usize) -> Option<usize> {
        line(self.copies.as_ref()?[row])
    }
}

fn line(place: u32) -> Option<usize> {
    (place != NONE).then_some(place as usize)
}

/// The names of rows, as DMD accepts them. They can repeat: the check of the dataset refuses that.
///
/// # Errors
/// When a name is empty, has more than 128 characters or has a control character.
pub fn sample_names<S: Into<String>>(
    names: impl IntoIterator<Item = S>,
) -> Result<NameList<SampleName>> {
    let name = |name: S| {
        let name = name.into();
        check_name("sample id", &name)?;
        SampleName::new(name).map_err(|error| error.to_string())
    };
    names.into_iter().map(name).collect()
}

/// The rule of DMD for the names of rows, groups, units and repetitions.
///
/// # Errors
/// As [`sample_names`].
pub fn check_name(kind: &str, name: &str) -> Result<()> {
    if name.trim().is_empty() {
        return Err(format!("Nonempty string identities required, got {name:?}"));
    }
    if name.chars().count() > 128 || name.chars().any(char::is_control) {
        return Err(format!(
            "{kind} {name:?} is not a name of 1 to 128 characters without control characters"
        ));
    }
    Ok(())
}

/// The rows whose names nobody gave: their numbers `s0`, `s1`. They say nothing outside the dataset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Unnamed {
    #[default]
    None,
    All,
    Some(Arc<[u32]>),
}

impl Unnamed {
    pub fn has(&self, row: usize) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Some(rows) => rows.iter().any(|at| *at as usize == row),
        }
    }
}

/// One table of spectra, numbers, pictures, series or texts.
#[derive(Clone)]
pub struct Source {
    pub name: Name,
    pub representation: Representation,
    pub values: Values,
    /// Where the line of each row of the dataset is in `values`.
    pub places: Places,
    /// Without `sample`. Their sizes are the shape of one row.
    pub axes: Arc<[Axis]>,
    pub features: Option<Arc<[Name]>>,
    /// The features are known by their numbers only.
    pub counted: bool,
    pub signal: Option<SignalType>,
}

impl Source {
    /// A source with one line for each row of the dataset, in the same order.
    pub fn new(
        name: impl Into<Name>,
        representation: Representation,
        values: Values,
        axes: impl Into<Arc<[Axis]>>,
    ) -> Self {
        Self {
            name: name.into(),
            representation,
            values,
            places: Places::Same,
            axes: axes.into(),
            features: None,
            counted: false,
            signal: None,
        }
    }

    /// The number of cells of one line: of one observation for a series.
    pub fn width(&self) -> usize {
        self.values.width()
    }

    /// The number of lines in memory. It is not always the number of rows of the dataset.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of rows of the dataset.
    pub fn rows(&self) -> usize {
        match &self.places {
            Places::Same => self.len(),
            Places::Range(lines) => lines.len(),
            Places::At(lines) => lines.len(),
        }
    }

    /// The line of a row of the dataset, or none when the source has nothing for this row.
    pub fn line(&self, row: usize) -> Option<usize> {
        self.places.place(row)
    }
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Source")
            .field("name", &self.name)
            .field("representation", &self.representation)
            .field("shape", &(self.rows(), self.width()))
            .finish_non_exhaustive()
    }
}

/// What the cells of a source are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Representation {
    Signal,
    NumericTable,
    MixedTable,
    SampleMetadata,
    Text,
    GrayImage,
    RgbImage,
    ChannelImage,
    SpectralImage,
    Cube,
    Variants,
    Dosages,
    Series,
}

impl Representation {
    pub const ALL: [Self; 13] = [
        Self::Signal,
        Self::NumericTable,
        Self::MixedTable,
        Self::SampleMetadata,
        Self::Text,
        Self::GrayImage,
        Self::RgbImage,
        Self::ChannelImage,
        Self::SpectralImage,
        Self::Cube,
        Self::Variants,
        Self::Dosages,
        Self::Series,
    ];

    pub fn text(self) -> &'static str {
        match self {
            Self::Signal => "signal_1d",
            Self::NumericTable => "tabular_numeric",
            Self::MixedTable => "tabular_mixed",
            Self::SampleMetadata => "sample_metadata",
            Self::Text => "text_raw",
            Self::GrayImage => "gray_image",
            Self::RgbImage => "rgb_image",
            Self::ChannelImage => "mc_image",
            Self::SpectralImage => "multispectral_image",
            Self::Cube => "cube_hwb",
            Self::Variants => "variant_matrix",
            Self::Dosages => "dosage_matrix",
            Self::Series => "series_mv",
        }
    }

    /// # Errors
    /// When no representation has this name.
    pub fn parse(text: &str) -> Result<Self> {
        let known = Self::ALL.into_iter().find(|known| known.text() == text);
        known.ok_or_else(|| "Unsupported fixed-size representation".into())
    }

    /// The names of the axes, without `sample`.
    pub fn axes(self) -> &'static [&'static str] {
        match self {
            Self::Signal => &["wavelength"],
            Self::NumericTable => &["feature"],
            Self::MixedTable => &["column"],
            Self::SampleMetadata => &["field"],
            Self::Text => &[],
            Self::GrayImage => &["height", "width"],
            Self::RgbImage | Self::ChannelImage => &["height", "width", "channel"],
            Self::SpectralImage | Self::Cube => &["height", "width", "band"],
            Self::Variants | Self::Dosages => &["variant"],
            Self::Series => &["time", "variable"],
        }
    }
}

/// One dimension of a row.
#[derive(Clone, Debug)]
pub struct Axis {
    pub name: Name,
    /// 0 for the `time` of series, which each row has its own number of.
    pub size: usize,
    pub unit: Option<Name>,
    /// The coordinates: all numbers, or all texts.
    pub places: Option<Column>,
}

impl Axis {
    pub fn new(name: impl Into<Name>, size: usize) -> Self {
        Self {
            name: name.into(),
            size,
            unit: None,
            places: None,
        }
    }
}

#[derive(Clone)]
pub enum Values {
    /// Signal, numeric table, image or cube: one line for each row, the last axis first.
    Numbers(Parts),
    Series(Series),
    /// Columns with their own types, for mixed tables and texts.
    Table(Arc<[Column]>),
}

impl Values {
    /// The number of lines.
    pub fn len(&self) -> usize {
        match self {
            Self::Numbers(parts) => parts.len(),
            Self::Series(series) => series.len(),
            Self::Table(columns) => columns.first().map_or(0, Column::len),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of cells of one line: of one observation for a series.
    pub fn width(&self) -> usize {
        match self {
            Self::Numbers(parts) => parts.width(),
            Self::Series(series) => series.points.width(),
            Self::Table(columns) => columns.len(),
        }
    }
}

/// Blocks of lines of one width, one after the other. Added lines are a new block: the others are
/// not copied.
#[derive(Clone)]
pub struct Parts(Arc<[Matrix]>);

impl Parts {
    pub fn new(blocks: impl Into<Arc<[Matrix]>>) -> Self {
        Self(blocks.into())
    }

    pub fn blocks(&self) -> &[Matrix] {
        &self.0
    }

    /// The number of lines of all the blocks.
    pub fn len(&self) -> usize {
        self.0.iter().map(Matrix::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn width(&self) -> usize {
        self.0.first().map_or(0, Matrix::width)
    }

    /// The cells of a line, counted over all the blocks.
    pub fn line(&self, mut line: usize) -> &[f64] {
        for block in self.blocks() {
            if line < block.len() {
                return &block[line];
            }
            line -= block.len();
        }
        panic!("the line is after the last block");
    }

    /// These lines, then those of `block`.
    pub fn with(&self, block: Matrix) -> Self {
        Self(self.0.iter().cloned().chain([block]).collect())
    }
}

impl From<Matrix> for Parts {
    fn from(block: Matrix) -> Self {
        Self::new([block])
    }
}

/// Observations of several channels, as many as each line has.
#[derive(Clone)]
pub struct Series {
    /// One line of channels for each observation.
    pub points: Parts,
    /// Line `i` has the observations from `offsets[i]` to `offsets[i + 1]`.
    pub offsets: Arc<[u64]>,
    /// The time of each observation.
    pub times: Option<Numbers>,
}

impl Series {
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The places of the observations of a line.
    pub fn observations(&self, line: usize) -> Range<usize> {
        self.offsets[line] as usize..self.offsets[line + 1] as usize
    }
}

/// The line of each row of the dataset in the values of a source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Places {
    /// Row `i` has line `i`, up to the last line.
    Same,
    Range(Range<u32>),
    /// [`NONE`] for a row that the source does not have.
    At(Arc<[u32]>),
}

impl Places {
    /// Places that follow each other are a range.
    pub fn of(lines: Vec<u32>) -> Self {
        let first = lines.first().copied().unwrap_or(0);
        let follow = (first..NONE).zip(&lines).filter(|(next, at)| next == *at);
        match follow.count() == lines.len() {
            true => Self::Range(first..first + lines.len() as u32),
            false => Self::At(lines.into()),
        }
    }

    /// The line of a row, or none when the source does not have this row.
    pub fn place(&self, row: usize) -> Option<usize> {
        match self {
            Self::Same => Some(row),
            Self::Range(lines) => Some(lines.start as usize + row),
            Self::At(lines) => line(lines[row]),
        }
    }

    /// The places of these rows, in this order.
    pub fn at(&self, rows: &[u32]) -> Self {
        let place = |row: &u32| match self {
            Self::Same => *row,
            Self::Range(lines) => lines.start + row,
            Self::At(lines) => lines[*row as usize],
        };
        Self::of(rows.iter().map(place).collect())
    }
}

/// One cell for each row.
#[derive(Clone)]
pub enum Column {
    /// NaN is a cell without a value.
    Numbers(Numbers, Whole),
    /// 0, 1, or [`NO_BOOL`].
    Bools(Arc<[u8]>),
    Text(Codes),
    /// Cells of several kinds.
    Mixed(Arc<[Cell]>),
}

impl Column {
    /// Decimal numbers, where NaN is a cell without a value.
    pub fn of_numbers(cells: impl Into<Numbers>) -> Self {
        Self::Numbers(cells.into(), false)
    }

    pub fn of_texts<S: AsRef<str>>(cells: impl IntoIterator<Item = Option<S>>) -> Self {
        Self::Text(Codes::of(cells))
    }

    pub fn of_bools(cells: impl IntoIterator<Item = Option<bool>>) -> Self {
        let cells = cells.into_iter();
        Self::Bools(cells.map(|cell| cell.map_or(NO_BOOL, u8::from)).collect())
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Numbers(cells, _) => cells.len(),
            Self::Bools(cells) => cells.len(),
            Self::Text(cells) => cells.rows().len(),
            Self::Mixed(cells) => cells.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn cell(&self, row: usize) -> Cell {
        match self {
            Self::Numbers(cells, _) if cells[row].is_nan() => Cell::None,
            Self::Numbers(cells, whole) => Cell::Number(cells[row], *whole),
            Self::Bools(cells) if cells[row] == NO_BOOL => Cell::None,
            Self::Bools(cells) => Cell::Bool(cells[row] != 0),
            Self::Text(cells) => {
                let code = cells.rows()[row] as usize;
                let word = cells.words().get(code);
                word.map_or(Cell::None, |word| Cell::Text(Arc::clone(word)))
            }
            Self::Mixed(cells) => cells[row].clone(),
        }
    }

    /// The cells in their order.
    pub fn cells(&self) -> impl ExactSizeIterator<Item = Cell> + '_ {
        (0..self.len()).map(|row| self.cell(row))
    }

    /// Whether the row has a value.
    pub fn has(&self, row: usize) -> bool {
        match self {
            Self::Numbers(cells, _) => !cells[row].is_nan(),
            Self::Bools(cells) => cells[row] != NO_BOOL,
            Self::Text(cells) => cells.rows()[row] != NONE,
            Self::Mixed(cells) => cells[row] != Cell::None,
        }
    }

    /// The cells at these rows, in this order.
    pub fn at(&self, rows: &[u32]) -> Self {
        let rows_of = || rows.iter().map(|row| *row as usize);
        match self {
            Self::Numbers(cells, whole) => {
                let cells = rows_of().map(|row| cells[row]).collect::<Vec<_>>();
                Self::Numbers(cells.into(), *whole)
            }
            Self::Bools(cells) => Self::Bools(rows_of().map(|row| cells[row]).collect()),
            Self::Text(cells) => Self::Text(cells.at(rows)),
            Self::Mixed(cells) => Self::Mixed(rows_of().map(|row| cells[row].clone()).collect()),
        }
    }

    /// The numbers of a column that has nothing else.
    pub fn numbers(&self) -> Option<&Numbers> {
        match self {
            Self::Numbers(cells, _) => Some(cells),
            _ => None,
        }
    }

    /// The text of each cell, as [`Cell::text`] gives it: a label, when the column names something.
    pub fn texts(&self) -> Codes {
        match self {
            Self::Text(cells) => cells.clone(),
            _ => Codes::of(self.cells().map(|cell| cell.text())),
        }
    }
}

/// Columns with the same cells are equal, whatever holds them.
impl PartialEq for Column {
    fn eq(&self, other: &Self) -> bool {
        self.cells().eq(other.cells())
    }
}

impl fmt::Debug for Column {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.cells()).finish()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    None,
    Number(f64, Whole),
    Bool(bool),
    Text(Name),
}

impl Cell {
    pub fn json(&self) -> Value {
        match self {
            Self::None => Value::Null,
            Self::Number(number, true) => json!(*number as i64),
            Self::Number(number, false) => json!(number),
            Self::Bool(cell) => json!(cell),
            Self::Text(text) => json!(**text),
        }
    }

    /// The text that names a group or a sample. A number has the shortest text that gives it back,
    /// and `2` and `2.0` are one number: `2`.
    pub fn text(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::Text(text) => Some(text.to_string()),
            Self::Number(number, _) if number.fract() == 0.0 && number.abs() <= LARGEST_WHOLE => {
                Some((*number as i64).to_string())
            }
            cell => Some(cell.json().to_string()),
        }
    }
}

/// What a model learns: one column of numbers or of texts for each target. A cell without a value
/// was not measured.
#[derive(Clone, Debug)]
pub struct Target {
    pub columns: Vec<Column>,
    pub names: Vec<Name>,
    pub names_from: NamesFrom,
}

/// Who gave the names of the targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NamesFrom {
    #[default]
    User,
    /// They are `y`, or `y0`, `y1` and so on, for display.
    Nobody,
    /// As `Nobody`, and the user has the targets by their numbers.
    Counted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Task {
    Regression,
    Classification,
}

impl Task {
    pub fn text(self) -> &'static str {
        match self {
            Self::Regression => "regression",
            Self::Classification => "classification",
        }
    }

    /// # Errors
    /// When no task of a dataset has this name.
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "regression" => Ok(Self::Regression),
            "classification" => Ok(Self::Classification),
            _ => Err("Unsupported task_type".into()),
        }
    }
}

/// The dataset that some rows come from, and where they are in it. Two rows are the same when both
/// agree, or when the user gave them one name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parent {
    /// The identity of its numbers.
    pub numbers: Digest,
    pub rows: Arc<[ParentRow]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParentRow {
    Place(u32),
    /// A row that the parent leaves apart has its name for a place.
    Name(Name),
}

/// A fold by its rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedFold {
    pub id: FoldId,
    pub train: Arc<[u32]>,
    pub validation: Arc<[u32]>,
    /// The number of the cross-validation that the fold is a part of, from 0.
    pub repetition: u32,
}

/// The scans of one sample.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scans {
    /// The metadata column that names the sample of each row. The folds keep a sample whole.
    pub repetition: Option<String>,
    pub aggregate: Option<Aggregate>,
}

/// How the predictions of the rows with one value in `column` are joined.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aggregate {
    pub column: String,
    pub method: AggregateMethod,
    pub exclude_outliers: bool,
}

/// The metadata columns that gave the labels of the rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeclaredColumns {
    pub repetition: Option<String>,
    pub sample_id: Option<String>,
    pub observation_id: Option<String>,
    pub groups: Option<String>,
    pub independent_unit_ids: Option<String>,
}

impl DeclaredColumns {
    /// What each column declares, with its name.
    pub fn given(&self) -> impl Iterator<Item = (&'static str, &str)> {
        let columns = [
            ("repetition", &self.repetition),
            ("sample_id", &self.sample_id),
            ("observation_id", &self.observation_id),
            ("groups", &self.groups),
            ("independent_unit_ids", &self.independent_unit_ids),
        ];
        let columns = columns.into_iter();
        columns.filter_map(|(what, column)| Some((what, column.as_deref()?)))
    }
}

/// Rows that no fold and no score has.
#[derive(Debug, Clone)]
pub struct Domain {
    pub mode: DomainMode,
    pub names: Arc<[Name]>,
    /// The sample of each row.
    pub origins: Codes,
    pub sources: Vec<Source>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainMode {
    /// Each row was measured on the sample of the dataset with its name.
    Paired,
    Independent,
    /// The rows of a partition of the dataset.
    Partition,
}

impl DomainMode {
    pub fn text(self) -> &'static str {
        match self {
            Self::Paired => "paired",
            Self::Independent => "independent",
            Self::Partition => "partition",
        }
    }

    /// # Errors
    /// When no mode has this name.
    pub fn parse(text: &str) -> Result<Self> {
        let modes = [Self::Paired, Self::Independent, Self::Partition];
        let known = modes.into_iter().find(|mode| mode.text() == text);
        known.ok_or_else(|| {
            format!(
                "unknown mode `{text}` of a domain: write `paired`, `independent` or `partition`"
            )
        })
    }
}

/// What a reader of files, arrays or JSON gives: a dataset, and what to tell the user.
#[derive(Clone, Debug)]
pub struct Built {
    pub dataset: Dataset,
    pub warnings: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cells_of_a_column_are_the_same_in_any_storage() {
        let numbers = Column::of_numbers(vec![1.0, f64::NAN]);
        let mixed = Column::Mixed([Cell::Number(1.0, false), Cell::None].into());
        assert_eq!(numbers, mixed);
        assert_eq!((numbers.has(0), numbers.has(1)), (true, false));
        let bools = Column::of_bools([Some(true), None, Some(false)]);
        assert_eq!(bools.at(&[2, 0]).cell(0), Cell::Bool(false));
        let texts = Column::of_texts([Some("x"), None]);
        assert_eq!(texts.at(&[1, 0, 0]).cells().len(), 3);
        assert_eq!(texts.cell(0), Cell::Text("x".into()));
        assert_ne!(texts, numbers);
    }

    #[test]
    fn a_cell_has_one_text_whatever_the_user_wrote() {
        let text = |cell: Cell| cell.text().unwrap();
        for whole in [true, false] {
            assert_eq!(text(Cell::Number(2.0, whole)), "2");
            assert_eq!(text(Cell::Number(-0.0, whole)), "0");
        }
        assert_eq!(text(Cell::Number(0.1, false)), "0.1");
        assert_eq!(text(Cell::Bool(true)), "true");
        assert_eq!(Cell::None.text(), None);
        assert_eq!(Cell::Number(2.0, true).json().to_string(), "2");
        assert_eq!(Cell::Number(2.0, false).json().to_string(), "2.0");
    }

    #[test]
    fn places_that_follow_each_other_are_a_range() {
        assert_eq!(Places::Same.at(&[2, 3]), Places::Range(2..4));
        assert_eq!(Places::Range(2..4).at(&[1, 1]), Places::At([3, 3].into()));
        let some = Places::At([4, NONE, 5].into());
        assert_eq!((some.place(0), some.place(1)), (Some(4), None));
        assert_eq!(some.at(&[0, 2]), Places::Range(4..6));
        assert_eq!(Places::of(vec![NONE]), Places::At([NONE].into()));
        assert_eq!(Places::of(vec![]), Places::Range(0..0));
    }

    #[test]
    fn a_line_is_counted_over_the_blocks() {
        let block = |cells: &[f64]| Matrix::new(cells.to_vec(), cells.len() / 2).unwrap();
        let first = Parts::from(block(&[1.0, 2.0, 3.0, 4.0]));
        let both = first.with(block(&[5.0, 6.0]));
        assert_eq!((both.len(), both.width()), (3, 2));
        assert_eq!(
            (both.line(1), both.line(2)),
            (&[3.0, 4.0][..], &[5.0, 6.0][..])
        );
        let (old, new) = (&first.blocks()[0], &both.blocks()[0]);
        assert_eq!(old.values().as_ptr(), new.values().as_ptr());
    }

    #[test]
    fn names_have_one_text_form() {
        for known in Representation::ALL {
            assert_eq!(Representation::parse(known.text()), Ok(known));
        }
        assert!(Representation::parse("sound").is_err());
        assert_eq!(Task::parse("regression"), Ok(Task::Regression));
        assert!(Task::parse("binary").is_err());
        assert_eq!(DomainMode::parse("paired"), Ok(DomainMode::Paired));
    }

    #[test]
    fn a_name_has_1_to_128_characters() {
        let long = "x".repeat(129);
        for (name, told) in [
            (" ", "Nonempty string identities required, got \" \""),
            ("a\tb", "without control characters"),
            (long.as_str(), "1 to 128 characters"),
        ] {
            let refused = sample_names([name]).unwrap_err();
            assert!(refused.contains(told), "{refused}");
        }
        assert_eq!(sample_names(["é".repeat(128)]).unwrap().len(), 1);
    }
}
