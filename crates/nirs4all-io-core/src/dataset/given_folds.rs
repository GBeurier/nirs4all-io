// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The folds that a user attaches to a dataset, by the names of the rows or by their numbers.
use std::collections::{HashMap, HashSet};

use dag_ml_data_core::NONE;

use super::given::{GivenFold, GivenRows};
use super::types::*;

/// Where the rows of the folds are in the dataset.
struct FoldRows<'a> {
    /// The row of the dataset for each row of the matrices, when the folds can have their numbers.
    numbers: Option<Vec<u32>>,
    names: HashMap<&'a str, u32>,
}

impl FoldRows<'_> {
    fn numbered(&self, number: usize) -> Option<u32> {
        let row = *self.numbers.as_ref()?.get(number)?;
        (row != NONE).then_some(row)
    }

    fn named(&self, word: &str) -> u32 {
        let number = word.parse::<usize>().ok();
        // `01` is a name.
        let number = number.filter(|number| number.to_string() == word);
        let row = number.and_then(|number| self.numbered(number));
        row.or_else(|| self.names.get(word).copied())
            .unwrap_or(NONE)
    }

    /// The row of each cell, or [`NONE`].
    fn rows(&self, cells: &Column) -> Vec<u32> {
        if let (Column::Numbers(cells, _), true) = (cells, self.numbers.is_some()) {
            let row = |cell: &f64| {
                let whole = *cell >= 0.0 && cell.fract() == 0.0;
                whole.then(|| self.numbered(*cell as usize)).flatten()
            };
            return cells.iter().map(|cell| row(cell).unwrap_or(NONE)).collect();
        }
        let texts = cells.texts();
        let words = texts.words().iter().map(|word| self.named(word));
        let words = words.collect::<Vec<_>>();
        let row = |code: &u32| words.get(*code as usize).copied().unwrap_or(NONE);
        texts.rows().iter().map(row).collect()
    }
}

/// The cells of a fold without a row, as the user wrote them, in their order.
fn lost(fold: &GivenFold, train: &[u32], validation: &[u32]) -> Vec<String> {
    let sides = [(&fold.train, train), (&fold.validation, validation)];
    let lost = sides.into_iter().flat_map(|(cells, rows)| {
        let lost = (0..rows.len()).filter(|at| rows[*at] == NONE);
        lost.map(|at| cells.cell(at).text().unwrap_or_else(|| "None".into()))
    });
    lost.collect()
}

impl GivenRows {
    /// The declared folds by the rows of the dataset. A fold without validation rows is left out.
    /// `lines` has the row of the matrices of each row of the dataset, with the name of the row in
    /// `names`. `order` has the rows of the matrices that a partition has, when some have none.
    pub(super) fn listed_folds(
        &self,
        names: &[String],
        lines: &[u32],
        order: Option<&[u32]>,
        numbered: bool,
    ) -> Result<Vec<ListedFold>> {
        if self.folds.is_empty() {
            return Ok(Vec::new());
        }
        if self.folds.iter().all(|fold| fold.validation.is_empty()) {
            return Err(format!(
                "None of the {} folds attached to the dataset has validation rows.",
                self.folds.len()
            ));
        }
        let by_number = numbered || self.folds_by_row;
        let mut rows = FoldRows {
            numbers: by_number.then(|| {
                let count = lines.iter().max().map_or(0, |last| *last as usize + 1);
                let mut rows = vec![NONE; count];
                (0..)
                    .zip(lines)
                    .for_each(|(row, line)| rows[*line as usize] = row);
                rows
            }),
            names: HashMap::new(),
        };
        if !self.folds_by_row {
            rows.names.extend(names.iter().map(String::as_str).zip(0..));
        }
        let mut listed = Vec::with_capacity(self.folds.len());
        for (at, fold) in self.folds.iter().enumerate() {
            let sides = [&fold.train, &fold.validation].map(|cells| rows.rows(cells));
            let lost = lost(fold, &sides[0], &sides[1]);
            if let (Some(order), true) = (order, by_number) {
                let apart = lost.iter().find(|row| {
                    let line = row.parse::<u32>();
                    line.is_ok_and(|line| !order.contains(&line))
                });
                if let Some(row) = apart {
                    return Err(format!("The fold {at} attached to the dataset has the row {row}, which no partition has"));
                }
            }
            if fold.validation.is_empty() {
                continue;
            }
            let number = listed.len();
            if let Some(first) = lost.first() {
                let count = lost.iter().collect::<HashSet<_>>().len();
                return Err(format!("The fold {number} attached to the dataset has {count} rows that the dataset does not have, as {first}: write the names of its samples, or their numbers when they have no names."));
            }
            let [train, validation] = sides.map(Into::into);
            let id = fold.id.clone().unwrap_or_else(|| format!("fold{number}"));
            listed.push(ListedFold {
                id: id.into(),
                train,
                validation,
                repetition: fold.repetition,
            });
        }
        Ok(listed)
    }
}
