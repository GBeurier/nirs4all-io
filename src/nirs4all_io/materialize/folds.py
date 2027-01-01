# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Fold-file parsing (Epic 4 / A.8).

Copied and re-orchestrated from ``nirs4all`` ``controllers/splitters/fold_file_loader.py``
(COPY_PROVENANCE #14). Supports csv-nirs4all (columns of TRAIN ids, val = complement),
csv-assignment (a ``fold`` column of VAL membership, train = complement; the other column names the
samples, or numbers the rows when it is ``index``), JSON/YAML
(``[{train, val|test}]``) and TXT (even lines, alternating train/val).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import yaml

from .. import strict_json
from ..spec.enums import SpecError

Fold = tuple[list[int], list[int]]


@dataclass
class FoldFile:
    """The folds of a file: numbers of rows, counted from 0, or places in ``samples`` when the file names the samples."""

    folds: list[Fold]
    column: str | None = None
    samples: list[str] | None = None

    def by_row_number(self) -> list[Fold]:
        """The same folds for a dataset that names no sample: the names are then numbers of rows."""
        if self.samples is None:
            return self.folds
        try:
            numbers = [int(name) for name in self.samples]
        except ValueError as error:
            raise SpecError(
                f"the fold file names its samples in the column '{self.column}', and the dataset has no names of samples; "
                "give the numbers of the rows, counted from 0, in a column 'index'"
            ) from error
        return self.numbered([[number] for number in numbers])

    def numbered(self, rows: list[list[int]]) -> list[Fold]:
        """The same folds with the ``rows`` of each name."""
        return [([row for place in train for row in rows[place]], [row for place in val for row in rows[place]]) for train, val in self.folds]


_EXT_FORMAT = {".csv": "csv", ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".txt": "txt"}


def parse_fold_file(path: str | Path, fmt: str = "auto") -> FoldFile:
    parsed = _parse_fold_file(Path(path), fmt)
    file = parsed if isinstance(parsed, FoldFile) else FoldFile(parsed)
    if not file.folds:
        raise SpecError("the fold file has no folds")
    return file


def _parse_fold_file(path: Path, fmt: str) -> FoldFile | list[Fold]:
    if not path.exists():
        raise SpecError(f"fold file not found: {path}")
    if fmt in (None, "auto"):
        fmt = _EXT_FORMAT.get(path.suffix.lower(), "")
        if not fmt:
            raise SpecError(f"cannot infer fold-file format from {path.suffix!r}; set folds.format")
    if fmt == "csv":
        return _parse_csv(path)
    if fmt == "json":
        return _parse_json(strict_json.loads(path.read_text(encoding="utf-8-sig")))
    if fmt in ("yaml", "yml"):
        return _parse_json(strict_json.check_numbers(yaml.safe_load(path.read_text(encoding="utf-8-sig"))))
    if fmt == "txt":
        return _parse_txt(path)
    raise SpecError(f"unsupported fold-file format: {fmt!r}")


_SAMPLE_COLUMNS = ("sample_id", "id", "index", "sample")


def _parse_csv(path: Path) -> FoldFile | list[Fold]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh, strict=True, skipinitialspace=True)
        headers = [name.strip() for name in next(reader, [])]
        rows = list(reader)
    for row in rows:
        if any(value.strip() for value in row[len(headers):]):
            raise SpecError(f"a row of the fold CSV has {len(row)} values for {len(headers)} columns: {','.join(row)}")
    lower = {h.lower() for h in headers}
    fold, sample = "fold" in lower, not lower.isdisjoint(_SAMPLE_COLUMNS)
    if fold != sample and len(headers) > 1:
        raise SpecError(f"a fold CSV with one row for each sample needs the columns fold and sample_id; it has {', '.join(headers)}")
    if fold:
        return _csv_assignment(headers, rows)
    if not all(h.lower().startswith("fold") for h in headers):  # `train,val` is not two folds
        raise SpecError(
            "a fold CSV has the columns fold and sample_id, or one column for each fold with its training rows, "
            f"named fold_0, fold_1 and so on; it has {', '.join(headers)}"
        )
    return _csv_nirs4all(headers, rows)


def _csv_nirs4all(headers: list[str], rows: list[list[str]]) -> list[Fold]:
    n_folds = len(headers)
    fold_train: list[list[int]] = [[] for _ in range(n_folds)]
    for row in rows:
        for i, value in enumerate(row):
            if value.strip():
                try:
                    fold_train[i].append(int(value.strip()))
                except ValueError as error:
                    raise SpecError(f"non-integer fold index: {value!r}") from error
    all_ids = sorted({sid for train in fold_train for sid in train})
    return [(list(train), sorted([s for s in all_ids if s not in set(train)])) for train in fold_train]


def _csv_assignment(headers: list[str], rows: list[list[str]]) -> FoldFile:
    lower = [h.lower() for h in headers]
    fold_col = lower.index("fold")
    sample_col = next((lower.index(c) for c in _SAMPLE_COLUMNS if c in lower), None)
    named = sample_col is not None and lower[sample_col] != "index"
    places: dict[str, int] = {}
    members: dict[int, list[int]] = {}
    for row_idx, row in enumerate(rows):
        fold = members.setdefault(int(row[fold_col].strip()), [])
        if sample_col is None:
            fold.append(row_idx)
            continue
        text = row[sample_col].strip()
        if not named:
            fold.append(int(text))
            continue
        if not text:
            raise SpecError(f"the row {row_idx + 1} of the fold CSV names no sample")
        place = places.setdefault(text, len(places))
        if place not in fold:  # each scan of a sample can have its own row
            fold.append(place)
    every = sorted({place for fold in members.values() for place in fold})
    folds = [([place for place in every if place not in set(members[f])], members[f]) for f in sorted(members)]
    return FoldFile(folds, headers[sample_col], list(places)) if named and sample_col is not None else FoldFile(folds)


def _parse_json(data: object) -> list[Fold]:
    if not isinstance(data, list):
        raise SpecError("fold JSON/YAML must be a list of {train, val} objects")
    folds: list[Fold] = []
    for obj in data:
        if not isinstance(obj, dict):
            raise SpecError("each fold entry must be a mapping with 'train' and 'val'/'test'")
        side = "val" if obj.get("val") or "test" not in obj else "test"
        if "train" not in obj or side not in obj:
            keys = ", ".join(f"'{key}'" for key in obj)
            raise SpecError(f"a fold needs 'train' and 'val' (or 'test'); this one has {keys}")
        def indices(value: object) -> list[int]:
            if not isinstance(value, list):
                raise SpecError("fold sides must be arrays of integer indices")
            if any(type(index) is not int for index in value):
                raise SpecError("fold indices must be integers (not bool, float or string)")
            return list(value)
        folds.append((indices(obj["train"]), indices(obj[side])))
    return folds


def _parse_txt(path: Path) -> list[Fold]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if len(lines) % 2 != 0:
        raise SpecError("TXT fold file must have an even number of non-empty lines (train/val pairs)")
    folds: list[Fold] = []
    for i in range(0, len(lines), 2):
        train = [int(x) for x in lines[i].split(",") if x.strip()]
        val = [int(x) for x in lines[i + 1].split(",") if x.strip()]
        folds.append((train, val))
    return folds
