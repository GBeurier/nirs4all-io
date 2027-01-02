// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The options that say which lines, cells and columns of a file are the table: the ones of
//! `pandas.read_csv`, under its names.

use std::borrow::Cow;
use std::collections::HashSet;

use encoding_rs::{UTF_16BE, UTF_16LE};
use regex::Regex;
use serde_json::Value;

use crate::pyfmt::{py_repr, py_repr_str};
use crate::spec::dataset_spec::LoadingParams;
use crate::spec::SpecError;

use super::frame::numeric_view;
use super::loaders::{
    declared_text, delimiter, dialect_text, parse_float, refuse_binary_bytes, row_count,
    unclosed_quote, MissingMarkers, NA_TOKENS,
};

fn option<'a>(params: &'a LoadingParams, name: &str) -> Option<&'a Value> {
    params.format.values.get(name).filter(|v| !v.is_null())
}

/// The value of an option that is one character.
fn one_character(params: &LoadingParams, name: &str) -> Result<Option<char>, SpecError> {
    let Some(value) = option(params, name) else {
        return Ok(None);
    };
    let mut characters = value.as_str().unwrap_or_default().chars();
    match (characters.next(), characters.next()) {
        (Some(one), None) => Ok(Some(one)),
        _ => Err(SpecError::new(format!(
            "loading.format.{name} must be one character, got {}",
            py_repr(value)
        ))),
    }
}

/// The rows that `skiprows` leaves out: the first ones, or those of a list of positions.
pub(super) enum SkippedRows {
    First(usize),
    At(HashSet<usize>),
}

impl SkippedRows {
    pub(super) fn of(params: &LoadingParams) -> Result<Self, SpecError> {
        let Some(rows) = option(params, "skiprows").and_then(Value::as_array) else {
            let count = row_count(params, "skiprows")?;
            return Ok(Self::First(count.unwrap_or(0)));
        };
        let position = |row: &Value| usize::try_from(row.as_u64()?).ok();
        let positions = rows.iter().map(position).collect::<Option<_>>();
        positions.map(Self::At).ok_or_else(|| {
            SpecError::new(format!(
                "loading.format.skiprows must be a number of rows or a list of positions from 0, \
                 got {}",
                py_repr(&Value::from(rows.clone()))
            ))
        })
    }

    pub(super) fn contains(&self, row: usize) -> bool {
        match self {
            Self::First(count) => row < *count,
            Self::At(rows) => rows.contains(&row),
        }
    }
}

/// The rows above a `header` further down, among those that the other options keep.
pub(super) fn rows_above_header(params: &LoadingParams) -> usize {
    let row = option(params, "header").and_then(Value::as_u64);
    row.map_or(0, |row| row as usize)
}

/// The length of the first line, with its end.
fn line_length(bytes: &[u8]) -> usize {
    match bytes.iter().position(|byte| matches!(byte, b'\n' | b'\r')) {
        Some(end) if bytes[end..].starts_with(b"\r\n") => end + 2,
        Some(end) => end + 1,
        None => bytes.len(),
    }
}

/// Text without the lines of `skiprows`. A cell on two lines counts for two.
fn without_skipped_lines<'a>(
    text: Cow<'a, [u8]>,
    params: &LoadingParams,
) -> Result<Cow<'a, [u8]>, SpecError> {
    let skipped = SkippedRows::of(params)?;
    if let SkippedRows::First(count) = skipped {
        let mut start = 0;
        for _ in 0..count {
            if start == text.len() {
                break;
            }
            start += line_length(&text[start..]);
        }
        return Ok(match text {
            Cow::Borrowed(text) => Cow::Borrowed(&text[start..]),
            Cow::Owned(mut text) => {
                text.drain(..start);
                Cow::Owned(text)
            }
        });
    }
    let mut kept = Vec::with_capacity(text.len());
    let (mut start, mut line) = (0, 0);
    while start < text.len() {
        let end = start + line_length(&text[start..]);
        if !skipped.contains(line) {
            kept.extend_from_slice(&text[start..end]);
        }
        (start, line) = (end, line + 1);
    }
    Ok(Cow::Owned(kept))
}

/// In UTF-8, a text in UTF-16: one that begins with its byte order mark, or that `encoding`
/// declares. Every other content stays as it is.
pub(super) fn utf16_text<'a>(
    bytes: &'a [u8],
    encoding: Option<&str>,
) -> Result<Cow<'a, [u8]>, SpecError> {
    let (codec, text) = match bytes {
        [0xff, 0xfe, text @ ..] => (UTF_16LE, text),
        [0xfe, 0xff, text @ ..] => (UTF_16BE, text),
        _ => {
            let name = encoding.unwrap_or_default().trim().to_lowercase();
            match name.replace('_', "-").as_str() {
                "utf-16" | "utf16" | "utf-16-le" | "utf-16le" => (UTF_16LE, bytes),
                "utf-16-be" | "utf-16be" => (UTF_16BE, bytes),
                _ => return Ok(Cow::Borrowed(bytes)),
            }
        }
    };
    let (text, wrong) = codec.decode_without_bom_handling(text);
    if wrong {
        return Err(SpecError::new("the content is not a valid text in UTF-16"));
    }
    Ok(Cow::Owned(text.into_owned().into_bytes()))
}

/// The text of a file to describe it, whatever it holds.
pub fn lossy_text(bytes: &[u8]) -> String {
    let text = utf16_text(bytes, None).unwrap_or(Cow::Borrowed(bytes));
    String::from_utf8_lossy(&text).into_owned()
}

/// A delimiter of more than one character, which is a regular expression.
fn delimiter_expression(params: &LoadingParams) -> Result<Option<Regex>, SpecError> {
    let text = params.delimiter.as_deref().unwrap_or_default();
    if text.chars().count() < 2 {
        return Ok(None);
    }
    let expression = Regex::new(text).ok();
    let expression = expression.filter(|expression| !expression.is_match(""));
    expression.map(Some).ok_or_else(|| {
        SpecError::new(format!(
            "params.delimiter must be one ASCII character, such as ';', or a regular expression \
             that is never empty, such as '\\s+', without look-around; got {}",
            py_repr_str(text)
        ))
    })
}

struct Dialect {
    delimiter: char,
    expression: Option<Regex>,
    comment: Option<char>,
}

impl Dialect {
    /// The fields of the record at `start`, or `None` for a line that only holds a comment, and
    /// the place of the next record. A cell in quotes can hold any character. A missing-value word
    /// such as `#N/A` is no comment.
    fn record(&self, text: &str, start: usize) -> Result<(Option<Vec<String>>, usize), SpecError> {
        let line_end = |from: usize| {
            text[from..]
                .find(['\n', '\r'])
                .map_or(text.len(), |n| from + n)
        };
        let after = |end: usize| end + line_length(&text.as_bytes()[end..]);
        let mut end = line_end(start);
        let mut at = start;
        // As in pandas, spaces around a line are no fields of an expression such as `\s+`.
        let trimmed = self.expression.is_some();
        if trimmed {
            at = end - text[start..end].trim_start().len();
        }
        let mut fields = Vec::new();
        let mut after_space = false;
        loop {
            let mut field = String::new();
            let quoted = text[at..].starts_with('"');
            if quoted {
                let (inside, length) = quoted_cell(&text[at..])
                    .ok_or_else(|| unclosed_quote(&text.as_bytes()[..at]))?;
                field = inside;
                at += length;
                if at > end {
                    end = line_end(at);
                }
            }
            let stop = match trimmed {
                true => at + text[at..end].trim_end().len(),
                false => end,
            };
            let separator = match &self.expression {
                Some(expression) => expression.find_at(&text[..stop], at).map(|m| m.range()),
                None => text[at..stop]
                    .find(self.delimiter)
                    .map(|n| at + n..at + n + 1),
            };
            let cell = &text[at..separator.as_ref().map_or(stop, |found| found.start)];
            let missing = !quoted && NA_TOKENS.contains(&cell);
            let comment = self.comment.filter(|_| !missing);
            if let Some(cut) = comment.and_then(|mark| cell.find(mark)) {
                let cell = cell[..cut].trim_end();
                let empty = !quoted && cell.is_empty();
                if empty && fields.is_empty() {
                    return Ok((None, after(end)));
                }
                if !(empty && after_space) {
                    field.push_str(cell);
                    fields.push(field);
                }
                return Ok((Some(fields), after(end)));
            }
            field.push_str(cell);
            fields.push(field);
            let Some(separator) = separator else {
                return Ok((Some(fields), after(end)));
            };
            after_space = trimmed && text[separator.clone()].trim().is_empty();
            at = separator.end;
        }
    }
}

/// The text in the quotes that open `text`, and the place after them.
fn quoted_cell(text: &str) -> Option<(String, usize)> {
    let mut inside = String::new();
    let mut at = 1;
    loop {
        let end = at + text[at..].find('"')?;
        inside.push_str(&text[at..end]);
        if !text[end + 1..].starts_with('"') {
            return Some((inside, end + 1));
        }
        inside.push('"');
        at = end + 2;
    }
}

/// The table of a file as a text in UTF-8: without the lines and comments that `skiprows`,
/// `comment`, `header` and `skipfooter` leave out, and with `;` between the fields when the delimiter
/// is a regular expression. The parameters have lost the options that are applied.
pub(super) fn plain_text<'a>(
    bytes: &'a [u8],
    params: &LoadingParams,
) -> Result<(Cow<'a, [u8]>, LoadingParams), SpecError> {
    let expression = delimiter_expression(params)?;
    let separator = match expression {
        Some(_) => b';',
        None => delimiter(params)?,
    };
    let text = match utf16_text(bytes, params.encoding.as_deref())? {
        Cow::Borrowed(bytes) => {
            refuse_binary_bytes(bytes)?;
            declared_text(bytes, params)?
        }
        text => {
            refuse_binary_bytes(&text)?;
            text
        }
    };
    let text = without_skipped_lines(text, params)?;
    let comment = one_character(params, "comment")?;
    let footer = row_count(params, "skipfooter")?.unwrap_or(0);
    let above = rows_above_header(params);
    let mut plain = params.clone();
    plain.encoding = None;
    for name in ["skiprows", "comment", "header", "skipfooter"] {
        plain.format.values.remove(name);
    }
    if expression.is_none() && comment.is_none() && footer == 0 && above == 0 {
        return Ok((text, plain));
    }
    let dialect = Dialect {
        delimiter: char::from(separator),
        expression,
        comment,
    };
    let text = dialect_text(&text);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let mut records = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let (record, next) = dialect.record(text, at)?;
        records.push(record);
        at = next;
    }
    // As in pandas, a comment and an empty line count among the last lines.
    records.truncate(records.len().saturating_sub(footer));
    let mut table = String::with_capacity(text.len());
    for record in records.iter().flatten().skip(above) {
        for (place, field) in record.iter().enumerate() {
            if place > 0 {
                table.push(';');
            }
            if field.contains([';', '"', '\n', '\r']) {
                table.push('"');
                table.push_str(&field.replace('"', "\"\""));
                table.push('"');
            } else {
                table.push_str(field);
            }
        }
        table.push('\n');
    }
    let declared = plain.delimiter.filter(|text| !text.is_empty());
    plain.delimiter = declared.map(|_| ";".into());
    Ok((Cow::Owned(table.into_bytes()), plain))
}

/// The names of `names`, which take the place of the header row if there is one.
pub(super) fn given_names(
    params: &LoadingParams,
    columns: usize,
) -> Result<Option<Vec<String>>, SpecError> {
    let Some(value) = option(params, "names") else {
        return Ok(None);
    };
    let name = |name: &Value| match name {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    };
    let names = value.as_array().into_iter().flatten().map(name);
    let names = names.collect::<Option<Vec<_>>>().unwrap_or_default();
    if names.is_empty() {
        return Err(SpecError::new(format!(
            "loading.format.names must be a list of column names, got {}",
            py_repr(value)
        )));
    }
    if params.has_header.is_none() {
        return Err(SpecError::new(
            "loading.format.names: declare params.has_header too, true when the first row holds \
             names that these replace, and false when it is a sample",
        ));
    }
    if names.len() != columns {
        return Err(SpecError::new(format!(
            "loading.format.names gives {} names, and the table has {columns} columns",
            names.len()
        )));
    }
    Ok(Some(names))
}

/// What to do with a record that has more fields than the first one.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum BadLines {
    Error,
    Warn,
    Skip,
}

pub(super) fn bad_lines(params: &LoadingParams) -> Result<BadLines, SpecError> {
    let value = option(params, "on_bad_lines");
    match value.map(Value::as_str) {
        None | Some(Some("error")) => Ok(BadLines::Error),
        Some(Some("warn")) => Ok(BadLines::Warn),
        Some(Some("skip")) => Ok(BadLines::Skip),
        _ => Err(SpecError::new(format!(
            "loading.format.on_bad_lines must be 'error', 'warn' or 'skip', got {}",
            py_repr(value.unwrap_or(&Value::Null))
        ))),
    }
}

/// The mark of `thousands`, and the numbers that are written with it: `1,234.5`.
pub(super) struct Thousands {
    mark: char,
    decimal: char,
    grouped: Regex,
}

impl Thousands {
    pub(super) fn of(params: &LoadingParams, decimal: char) -> Result<Option<Self>, SpecError> {
        let Some(mark) = one_character(params, "thousands")? else {
            return Ok(None);
        };
        if mark == decimal {
            return Err(SpecError::new(format!(
                "loading.format.thousands and params.decimal_separator are both {}",
                py_repr_str(&mark.to_string())
            )));
        }
        let literal = |mark: char| regex::escape(&mark.to_string());
        let grouped = format!(
            r"^\s*[+-]?[0-9]{{1,3}}(?:{}[0-9]{{3}})+(?:{}[0-9]*)?(?:[eE][+-]?[0-9]+)?\s*$",
            literal(mark),
            literal(decimal)
        );
        Ok(Some(Self {
            mark,
            decimal,
            grouped: Regex::new(&grouped).expect("escaped marks are literals"),
        }))
    }

    /// The cells of a column without the marks, if they are numbers. A column of texts stays as
    /// it is.
    pub(super) fn removed(
        &self,
        name: &str,
        cells: Vec<String>,
        missing: &MissingMarkers,
    ) -> Result<Vec<String>, SpecError> {
        let mut numbers = Vec::with_capacity(cells.len());
        let mut wrong = None;
        for cell in &cells {
            if self.grouped.is_match(cell) {
                numbers.push(cell.replace(self.mark, ""));
            } else if missing.matches_text(cell, self.decimal) {
                numbers.push(cell.clone());
            } else if parse_float(&numeric_view(cell, self.decimal)).is_some() {
                // With `.` as the mark, `1.5` would be read as one and a half.
                if cell.contains(self.mark) {
                    wrong = wrong.or(Some(cell));
                }
                numbers.push(cell.clone());
            } else {
                return Ok(cells);
            }
        }
        match wrong {
            Some(cell) => Err(SpecError::new(format!(
                "column '{name}' holds {}, which has no groups of three digits between the marks {} \
                 of loading.format.thousands",
                py_repr_str(cell),
                py_repr_str(&self.mark.to_string())
            ))),
            None => Ok(numbers),
        }
    }
}

/// The positions of the columns that `usecols` names with the letters of a worksheet: `A:C,E`.
pub(super) fn lettered_columns(text: &str) -> Option<HashSet<usize>> {
    let position = |letters: &str| {
        let letters = letters.trim().to_ascii_uppercase();
        let valid =
            matches!(letters.len(), 1..=3) && letters.bytes().all(|b| b.is_ascii_uppercase());
        let number = |number: usize, letter: u8| number * 26 + usize::from(letter - b'A') + 1;
        valid.then(|| letters.bytes().fold(0, number) - 1)
    };
    let mut columns = HashSet::new();
    for part in text.split(',') {
        let (first, last) = part.split_once(':').unwrap_or((part, part));
        columns.extend(position(first)?..=position(last)?);
    }
    (!columns.is_empty()).then_some(columns)
}
