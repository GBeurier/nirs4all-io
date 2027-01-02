# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The options that say which lines, cells, columns and rows of a file are the table.

They have the names and the effect of ``pandas.read_csv``, and ``filters`` those of pyarrow. The Rust reader applies the
same rules with the same messages (``materialize/text_options.rs`` and ``materialize/filters.rs``); both run
``tests/fixtures/text_option_cases.json``.
"""

from __future__ import annotations

import codecs
import datetime
import json
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pandas as pd

from ..spec.dataset_spec import FormatParams, LoadingParams
from ..spec.enums import SpecError

#: Options of a text that :func:`plain_table` applies before pandas reads it.
TEXT_OPTIONS = {"skiprows", "comment", "skipfooter", "names", "thousands", "on_bad_lines"}
_MISSING_WORDS = {"#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "1.#IND", "1.#QNAN", "-NaN", "-nan", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}
_EOL = re.compile(r"[\r\n]")
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
_QUOTED = re.compile(r'"((?:[^"]|"")*)"')
Record = list[str]


def decoded(data: bytes, encoding: str | None, *, final: bool = True) -> str:
    """The text of a file: in UTF-16 when it begins with its byte order mark, else in the declared encoding or in UTF-8, then in Latin-1."""
    codec = "utf-16" if data[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else encoding or "utf-8"
    try:
        text = codecs.getincrementaldecoder(codec)().decode(data, final=final)
    except UnicodeDecodeError as error:
        if codec.lower().replace("_", "-").startswith(("utf-16", "utf16")):
            raise SpecError("the content is not a valid text in UTF-16") from error
        text = data.decode("latin-1")
    return text.removeprefix("\ufeff")


def _one_character(params: LoadingParams, name: str) -> str | None:
    value = params.format.values.get(name)
    if value is not None and not (isinstance(value, str) and len(value) == 1):
        raise SpecError(f"loading.format.{name} must be one character, got {value!r}")
    return value


def row_count(params: LoadingParams, name: str) -> int:
    """The value of an option that counts rows."""
    value = params.format.values.get(name)
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise SpecError(f"loading.format.{name} must be a number of rows, got {value!r}")
    return value


def skipped_rows(params: LoadingParams) -> Callable[[int], bool]:
    """Whether ``skiprows`` leaves a row out: one of the first ones, or of a list of positions."""
    value = params.format.values.get("skiprows")
    if not isinstance(value, list):
        count = row_count(params, "skiprows")
        return lambda row: row < count
    if any(type(row) is not int or row < 0 for row in value):
        raise SpecError(f"loading.format.skiprows must be a number of rows or a list of positions from 0, got {value!r}")
    return set(value).__contains__


def _expression(delimiter: str | None) -> re.Pattern[str] | None:
    """A delimiter of more than one character, which is a regular expression."""
    if not delimiter or len(delimiter) < 2:
        return None
    try:
        expression = None if re.search(r"\(\?<?[=!]|\\[1-9]", delimiter) else re.compile(delimiter)
    except re.error:
        expression = None
    if expression is None or expression.search(""):
        raise SpecError(
            f"params.delimiter must be one ASCII character, such as ';', or a regular expression that is never empty, such as '\\s+', without look-around; got {delimiter!r}"
        )
    return expression


def _record(text: str, start: int, delimiter: str, expression: re.Pattern[str] | None, comment: str | None) -> tuple[Record | None, int]:
    """The fields of the record at ``start``, or None for a line that only holds a comment, and the place of the next one.

    A cell in quotes can hold any character. A missing-value word such as ``#N/A`` is no comment.
    """

    def line_end(place: int) -> int:
        found = _EOL.search(text, place)
        return found.start() if found else len(text)

    def after(place: int) -> int:
        return place + (2 if text.startswith("\r\n", place) else 1 if place < len(text) else 0)

    end, at = line_end(start), start
    if expression:  # as in pandas, spaces around a line are no fields of an expression such as ``\s+``
        at = end - len(text[start:end].lstrip())
    fields: Record = []
    after_space = False
    while True:
        field = ""
        quoted = text.startswith('"', at)
        if quoted:
            inside = _QUOTED.match(text, at)
            if inside is None:
                line = 1 + text.count("\n", 0, at)
                raise SpecError(f'line {line} of the table opens a quote (") that the file never closes, so the next rows would be part of one cell: close the quote or remove it')
            field, at = inside[1].replace('""', '"'), inside.end()
            if at > end:
                end = line_end(at)
        stop = at + len(text[at:end].rstrip()) if expression else end
        if expression:
            found = expression.search(text, at, stop)
            separator = found.span() if found else None
        else:
            place = text.find(delimiter, at, stop)
            separator = (place, place + 1) if place >= 0 else None
        cell = text[at : separator[0] if separator else stop]
        cut = -1 if comment is None or (not quoted and cell in _MISSING_WORDS) else cell.find(comment)
        if cut >= 0:
            cell = cell[:cut].rstrip()
            empty = not quoted and not cell
            if empty and not fields:
                return None, after(end)
            if not (empty and after_space):
                fields.append(field + cell)
            return fields, after(end)
        fields.append(field + cell)
        if separator is None:
            return fields, after(end)
        after_space = expression is not None and not text[slice(*separator)].strip()
        at = separator[1]


def _records(text: str, delimiter: str, expression: re.Pattern[str] | None = None, comment: str | None = None) -> list[Record | None]:
    records: list[Record | None] = []
    at = 0
    while at < len(text):
        record, at = _record(text, at, delimiter, expression, comment)
        records.append(record)
    return records


def _written(records: list[Record]) -> str:
    """The records as a text with ``;`` between the fields."""

    def quoted(field: str) -> str:
        return '"' + field.replace('"', '""') + '"' if re.search(r'[;"\r\n]', field) else field

    return "".join(";".join(map(quoted, record)) + "\n" for record in records)


def _without(params: LoadingParams, *names: str, **changes: Any) -> LoadingParams:
    values = {name: value for name, value in params.format.values.items() if name not in names}
    return replace(params, format=FormatParams(values=values), **changes)


def plain_lines(text: str, params: LoadingParams) -> tuple[str, LoadingParams]:
    """The text without the lines and comments that ``skiprows``, ``comment`` and ``skipfooter`` leave out.

    A delimiter that is a regular expression gives ``;`` between the fields. The parameters have lost these options.
    """
    expression = _expression(params.delimiter)
    skipped = skipped_rows(params)
    comment, footer = _one_character(params, "comment"), row_count(params, "skipfooter")
    plain = _without(params, "skiprows", "comment", "skipfooter", encoding=None)
    if params.format.values.get("skiprows"):
        text = "".join(line for row, line in enumerate(_LINE.findall(text)) if not skipped(row))
    if expression is None and comment is None and not footer:
        return text, plain
    records = _records(text, params.delimiter or ";", expression, comment)
    records = records[: max(len(records) - footer, 0)]  # as in pandas, a comment and an empty line count
    plain.delimiter = ";" if params.delimiter else None
    return _written([record for record in records if record is not None]), plain


def given_names(params: LoadingParams, columns: int) -> list[str] | None:
    """The names of ``names``, which take the place of the header row if there is one."""
    value = params.format.values.get("names")
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(name, (str, int, float)) and not isinstance(name, bool) for name in value):
        raise SpecError(f"loading.format.names must be a list of column names, got {value!r}")
    if params.has_header is None:
        raise SpecError("loading.format.names: declare params.has_header too, true when the first row holds names that these replace, and false when it is a sample")
    if len(value) != columns:
        raise SpecError(f"loading.format.names gives {len(value)} names, and the table has {columns} columns")
    return [str(name) for name in value]


def plain_table(text: str, params: LoadingParams) -> tuple[str, LoadingParams, list[str]]:
    """The table of a text that pandas can read without the options of :data:`TEXT_OPTIONS`, and the warnings."""
    text, params = plain_lines(text, params)
    fmt = params.format.values
    warnings: list[str] = []
    bad_lines = fmt.get("on_bad_lines") or "error"
    if bad_lines not in ("error", "warn", "skip"):
        raise SpecError(f"loading.format.on_bad_lines must be 'error', 'warn' or 'skip', got {bad_lines!r}")
    mark, decimal = _one_character(params, "thousands"), (params.decimal_separator or ".")[0]
    if mark is not None and mark == decimal:
        raise SpecError(f"loading.format.thousands and params.decimal_separator are both {mark!r}")
    named = fmt.get("names") is not None
    has_header = params.has_header is not False
    if bad_lines == "error" and mark is None and not named:
        return text, _without(params, "on_bad_lines"), warnings

    records = [record or [""] for record in _records(text, params.delimiter or ";")]
    while has_header and records and records[0] == [""]:
        del records[0]
    first = 0 if has_header else next((row for row, record in enumerate(records) if record != [""]), 0)
    if records and bad_lines != "error":
        width = len(records[first])
        long = [str(row + 1) for row, record in enumerate(records) if row > first and len(record) > width]
        if long and bad_lines == "warn":
            warnings.append(f"{len(long)} records with more than {width} fields are left out: {', '.join(long[:20])}{', ...' if len(long) > 20 else ''}")
        records = [record for row, record in enumerate(records) if row <= first or len(record) <= width]
    names = given_names(params, max(map(len, records), default=0))
    if names is not None:
        records[: int(has_header)] = [names]
        params = replace(params, has_header=True)
    if mark is not None:
        _remove_thousands(records, 1 if params.has_header is not False else 0, mark, decimal, params)
    return _written(records), _without(params, "names", "thousands", "on_bad_lines", delimiter=";"), warnings


def _remove_thousands(records: list[Record], first: int, mark: str, decimal: str, params: LoadingParams) -> None:
    """Write the numbers such as ``1,234.5`` of each column of numbers without their marks."""
    grouped = re.compile(rf"\s*[+-]?[0-9]{{1,3}}(?:{re.escape(mark)}[0-9]{{3}})+(?:{re.escape(decimal)}[0-9]*)?(?:[eE][+-]?[0-9]+)?\s*")
    missing = {""} if params.keep_default_na is False else {"", *(word.lower() for word in _MISSING_WORDS)}
    missing |= set(params.na_values or [])

    def is_number(cell: str) -> bool:
        try:
            float(cell.replace(decimal, ".").replace("_", "?"))
        except ValueError:
            return False
        return True

    for column in range(max(map(len, records), default=0)):
        cells = {row: record[column] for row, record in enumerate(records) if row >= first and column < len(record)}
        numbers = {row: cell.replace(mark, "") for row, cell in cells.items() if grouped.fullmatch(cell)}
        others = [cell for row, cell in cells.items() if row not in numbers and cell not in missing and cell.lower() not in missing]
        if not all(map(is_number, others)):
            continue
        wrong = next((cell for cell in others if mark in cell), None)  # with ``.`` as the mark, ``1.5`` would be read as one and a half
        if wrong is not None:
            name = records[0][column] if first and column < len(records[0]) else str(column)
            raise SpecError(f"column '{name}' holds {wrong!r}, which has no groups of three digits between the marks {mark!r} of loading.format.thousands")
        for row, number in numbers.items():
            records[row][column] = number


def sheet_columns(params: LoadingParams, columns: list[str]) -> list[int] | None:
    """The positions of the columns of ``usecols`` in a worksheet: names, positions or the letters ``A:C,E``."""
    value = params.format.values.get("usecols")
    if value is None:
        return None
    if isinstance(value, str) and value not in columns:
        letters = _lettered_columns(value)
        if letters and max(letters) < len(columns):
            return sorted(letters)
    positions = []
    for entry in value if isinstance(value, list) else [value]:
        position = columns.index(entry) if isinstance(entry, str) and entry in columns else entry
        if type(position) is not int or not 0 <= position < len(columns):
            raise SpecError(f"loading.format.usecols: {entry!r} is not a column of the table, which has {len(columns)} columns: {json.dumps(columns[:10], ensure_ascii=False)}")
        positions.append(position)
    return sorted(set(positions))


def _lettered_columns(text: str) -> set[int]:
    columns: set[int] = set()
    for part in text.upper().split(","):
        ends = [end.strip() for end in part.split(":", 1)]
        if not all(re.fullmatch("[A-Z]{1,3}", end) for end in ends):
            return set()
        columns.update(range(_column_number(ends[0]) - 1, _column_number(ends[-1])))
    return columns


def _column_number(letters: str) -> int:
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - 64
    return number


def _filter_groups(params: LoadingParams) -> list[list[list[Any]]]:
    """The groups of conditions of ``filters``: a row is read when every condition of one group holds."""
    value = params.format.values.get("filters")
    if value is None:
        return []
    operators = {"=", "==", "!=", "<", "<=", ">", ">=", "in", "not in"}

    def valid(condition: Any) -> bool:
        if not isinstance(condition, (list, tuple)) or len(condition) != 3 or not isinstance(condition[0], str) or condition[1] not in operators or condition[2] is None:
            return False
        return isinstance(condition[2], list) == (condition[1] in ("in", "not in"))

    entries = value if isinstance(value, list) else []
    nested = all(isinstance(entry, list) and bool(entry) and isinstance(entry[0], list) for entry in entries)
    groups = entries if nested else [entries]
    if not groups or not all(valid(condition) for group in groups for condition in group):
        raise SpecError(
            "loading.format.filters must be a list of conditions such as ['site', '==', 'A'], which all hold, or a list of such lists, of which one holds; "
            f"the operators are =, ==, !=, <, <=, >, >=, in and not in; got {value!r}"
        )
    return groups


def filter_columns(params: LoadingParams) -> list[str]:
    """The columns that ``filters`` reads."""
    return [condition[0] for group in _filter_groups(params) for condition in group]


def _kind(value: Any) -> str:
    return "flag" if isinstance(value, bool) else "text" if isinstance(value, str) else "number"


def _holds(cell: Any, column: str, operator: str, value: Any) -> bool:
    """Whether a condition holds. As in pyarrow, a missing cell only meets ``not in``."""
    values = value if isinstance(value, list) else [value]
    if cell is None or pd.isna(cell):
        return operator == "not in"
    if isinstance(cell, datetime.date):  # a date is its text, as in the Rust reader
        cell = str(pd.Timestamp(cell))
    cell = cell.item() if hasattr(cell, "item") else cell
    if any(_kind(one) != _kind(cell) for one in values):
        raise SpecError(f"loading.format.filters compares the column {column!r} with {value!r}, which is of another type")
    if isinstance(value, list):
        return (cell in value) == (operator == "in")
    return {"!=": cell != value, "<": cell < value, "<=": cell <= value, ">": cell > value, ">=": cell >= value}.get(operator, cell == value)


def filtered_rows(df: pd.DataFrame, params: LoadingParams) -> pd.DataFrame:
    """The rows of a typed table that ``filters`` keeps."""
    groups = _filter_groups(params)
    if not groups:
        return df
    kept = pd.Series(False, index=df.index)
    for group in groups:
        rows = pd.Series(True, index=df.index)
        for column, operator, value in group:
            if column not in df.columns:
                raise SpecError(f"loading.format.filters: {column!r} is not a column of the table; available: {list(df.columns)!r}")
            rows &= pd.Series([_holds(cell, column, operator, value) for cell in df[column]], index=df.index, dtype=bool)
        kept |= rows
    return df[kept].reset_index(drop=True)
