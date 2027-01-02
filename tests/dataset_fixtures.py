# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Write the shared datasets of ``tests/fixtures/dataset-v4`` with their expected digests.

Python and Rust read the same files. Run ``python tests/dataset_fixtures.py`` to write them again.
Each file has a ``record`` in the form ``nirs4all.dataset.v4``, the ``digests`` of its sources, of its numbers and of
the whole dataset, and ``same``: other records with the same digests.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from random import Random
from typing import Any

from nirs4all_io.public_content import dataset_content_bytes, numbers_digest, source_digest
from nirs4all_io.public_dataset import dataset

FOLDER = Path(__file__).parent / "fixtures" / "dataset-v4"
SEEDS = range(1, 9)
WORDS = ("Site A", "é", "猫", "𐀀", "b", "1", "")


def array(dtype: str, shape: list[int], values: list[Any]) -> dict[str, Any]:
    return {"dtype": dtype, "shape": shape, "values": values}


def digests(record: dict[str, Any]) -> dict[str, Any]:
    """The digests of a record, as hexadecimal text."""
    value = dataset(record)
    return {
        "sources": {name: source_digest(source).hex() for name, source in value.multimodal.sources.items()},
        "numbers": numbers_digest(value).hex(),
        "dataset": hashlib.sha256(dataset_content_bytes(value)).hexdigest(),
    }


def as_v4(record: dict[str, Any]) -> dict[str, Any]:
    """A record of the older shared fixtures, which Rust still reads, in the form v4."""
    raw = {key: value for key, value in record["dataset"].items() if key not in ("schema", "schema_version")}
    return {**deepcopy(record), "schema": "nirs4all.dataset.v4", "schema_version": 4, "dataset": deepcopy(raw)}


def example() -> dict[str, Any]:
    """The example of the definition of the identity."""
    return {
        "schema": "nirs4all.dataset.v4", "schema_version": 4, "origin_ids": ["a", "b"], "fold_ids": [None, None],
        "dataset": {
            "name": "demo", "sample_ids": ["a", "b"],
            "sources": [{
                "name": "nir", "sample_ids": ["a", "b"], "representation_id": "signal_1d", "axes": ["sample", "wavelength"], "feature_names": None,
                "axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": [1000, 1002]}, "array": array("float64", [2, 2], [[1, -0.0], [None, 2.5]]),
            }],
            "y": array("float64", [2], [0.5, None]), "target_names": ["y"], "groups": None, "partitions": array("<U5", [2], ["train", "test"]),
            "metadata": {"site": ["x", 2]},
        },
    }


def same_example() -> dict[str, Any]:
    """The example with other storage types, source rows in another order, a target mask and notes."""
    record = example()
    raw = record["dataset"]
    record.update(numbered_rows=["b"], declared_columns={"sample_id": "site"}, parent={"dataset": "0" * 64, "rows": [4, "b"]})
    raw["sources"][0].update(sample_ids=["b", "a"], array=array("float32", [2, 2], [[None, 2.5], [1.0, 0]]), counted=True, axis_coordinates={"wavelength": [1000.0, 1002.0]},
                             presence_mask=array("bool", [2], [True, True]))
    raw.update(source_alignment="left", y=array("object", [2, 1], [[0.5], [7]]), target_mask=array("bool", [2, 1], [[True], [False]]), task_type=None,
               partitions=array("object", [2], ["train", "test"]), unnamed_targets=True, counted_targets=True)
    return record


class Cells:
    """Random cells, with a fair share of the values that are easy to get wrong."""

    def __init__(self, random: Random) -> None:
        self.random = random

    def number(self) -> float:
        return self.random.choice((
            lambda: -0.0, lambda: self.random.randint(-3, 9), lambda: 5e-324, lambda: 2.0**60,
            *[lambda: round(self.random.gauss(0, 2), 3)] * 8, *[lambda: self.random.gauss(0, 1)] * 2,
        ))()

    def table(self) -> Any:
        return self.random.choice((lambda: None, lambda: self.random.choice(WORDS), lambda: self.random.random() < 0.5, lambda: self.random.randint(-3, 9) / 2))()

    def holes(self, cell: Callable[[], Any], rate: float = 0.15) -> Callable[[], Any]:
        """The same cells with some that are missing."""
        return lambda: None if self.random.random() < rate else cell()

    def block(self, shape: list[int], cell: Callable[[], Any]) -> Any:
        return [self.block(shape[1:], cell) for _ in range(shape[0])] if shape else cell()


def dense(cells: Cells, name: str, representation: str, axes: list[str], ids: list[str], shape: list[int], dtype: str = "float64", **more: Any) -> dict[str, Any]:
    whole = {"int8": lambda: cells.random.randint(-128, 127), "uint8": lambda: cells.random.randint(0, 255), "int64": lambda: cells.random.randint(-(2**53), 2**53)}
    narrow = {"float32": lambda: cells.random.choice((0.1, -0.0, 16777217, round(cells.random.gauss(0, 1), 4)))}
    cell = {**whole, **narrow, "float64": cells.number, "object": cells.table}[dtype]
    shape = [len(ids), *shape]
    return {
        "name": name, "sample_ids": ids, "representation_id": representation, "axes": ["sample", *axes], "feature_names": None, "axis_units": {}, "axis_coordinates": {},
        "array": array(dtype, shape, cells.block(shape, cells.holes(cell))), **more,
    }


def table(cells: Cells, name: str, ids: list[str]) -> dict[str, Any]:
    """A mixed table with one column of each kind."""
    random = cells.random
    columns = {
        "number": cells.holes(lambda: random.choice((-0.0, 5e-324, 3, random.gauss(0, 1)))), "yes": cells.holes(lambda: random.random() < 0.5), "text": cells.holes(lambda: random.choice(WORDS)),
        "mixed": cells.table, "empty": lambda: None,
    }
    rows = [[cell() for cell in columns.values()] for _ in ids]
    return {
        "name": name, "sample_ids": ids, "representation_id": "tabular_mixed", "axes": ["sample", "column"], "feature_names": list(columns),
        "axis_units": {"column": None}, "axis_coordinates": {}, "array": array("object", [len(ids), len(columns)], rows),
    }


def series(cells: Cells, name: str, ids: list[str], times: bool) -> dict[str, Any]:
    """Series of several lengths. The first row is absent and keeps points that do not count."""
    random = cells.random
    lengths = [random.randint(1, 4) for _ in ids]
    offsets = [sum(lengths[:row]) for row in range(len(ids) + 1)]
    clock = [point for length in lengths for point in sorted(random.sample([0, 0.25, 0.5, 1, 3, 12], length))]
    points = offsets[-1]
    return {
        "source_kind": "ragged_series", "name": name, "sample_ids": ids, "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
        "array": array("float64", [points, 2], cells.block([points, 2], cells.holes(cells.number))), "offsets": array("int64", [len(offsets)], offsets),
        "time_coordinates": array("float64", [points], clock) if times else None, "channel_names": ["rain", "é"] if times else None, "time_unit": "h" if times else None,
        "presence_mask": array("bool", [len(ids)], [row > 0 for row in range(len(ids))]),
    }


def targets(random: Random, kind: str, rows: int) -> dict[str, Any]:
    """One number, several numbers, text classes, whole-number classes, or no target."""
    hole = [random.random() < 0.2 for _ in range(rows)]
    if kind == "none":
        return {"y": None, "target_names": random.choice((None, ["later"]))}
    if kind == "several":
        values = [[round(random.gauss(5, 1), 2), None if empty else -0.0] for empty in hole]
        return {"y": array("float64", [rows, 2], values), "target_names": ["protein", "é"], "task_type": "regression"}
    if kind == "words":
        return {"y": array("<U6", [rows], [None if empty else random.choice(("low", "high", "猫")) for empty in hole]), "target_names": ["grade"], "task_type": "classification"}
    if kind == "classes":
        return {"y": array("int64", [rows], [None if empty else random.randint(0, 2) for empty in hole]), "task_type": "classification"}
    return {"y": array("float32", [rows], [None if empty else round(random.gauss(5, 1), 2) for empty in hole])}


def random_dataset(seed: int) -> dict[str, Any]:
    """A random dataset. The seed also chooses which parts it has, so that a few files cover them all."""
    random = Random(seed)
    cells = Cells(random)
    rows = random.randint(5, 7)
    ids = [f"s{row}" if row else "é 0" for row in range(rows)]
    kind = ("one", "several", "words", "classes", "none")[seed % 5]
    partitions = ["predict"] * rows if kind == "none" else ["train"] * (rows - 2) + [random.choice(("val", "test")), "test"]
    folds = [f"f{row % 2}" if part == "train" and seed % 2 else None for row, part in enumerate(partitions)]
    # Rows 0 and 2 are in the same fold. They can share an origin, a group and a unit.
    record: dict[str, Any] = {"schema": "nirs4all.dataset.v4", "schema_version": 4, "origin_ids": list(ids), "fold_ids": folds}
    if seed % 3 == 0:
        record["origin_ids"][2] = ids[0]
    groups = [0 if row == 2 else row for row in range(rows)]
    raw: dict[str, Any] = {"name": f"random {seed}", "sample_ids": ids, "source_alignment": "left", "partitions": array("<U7", [rows], partitions)}
    raw["groups"] = (None, array("int64", [rows], groups), array("<U4", [rows], [f"g {group}" for group in groups]), array("object", [rows], [group if group % 2 else str(group) for group in groups]))[seed % 4]
    raw.update(targets(random, kind, rows))
    if seed % 3 == 1:
        raw["independent_unit_ids"] = [f"u{group}" for group in groups]
        raw["repetition_ids"] = ["2" if row == 2 else "1" for row in range(rows)]
    elif kind != "none":
        # Row 2 copies row 0.
        record["origin_ids"][2] = record["origin_ids"][0]
        record["copy_of"] = [ids[0] if row == 2 else None for row in range(rows)]
        raw["y"]["values"][2] = raw["y"]["values"][0]
    some = random.sample(ids, rows - 2)
    mixed = random.sample(ids, rows)
    size = random.randint(2, 4)
    choices = [
        dense(cells, "nir", "signal_1d", ["wavelength"], mixed, [size], axis_units={"wavelength": "cm-1"}, axis_coordinates={"wavelength": [9000.5 - 8 * place for place in range(size)]}),
        dense(cells, "lab", "tabular_numeric", ["feature"], some, [2], ("float32", "int64")[seed % 2], feature_names=["pH", "𐀀"]),
        table(cells, "metadata", some),
        series(cells, "weather", mixed[1:], bool(seed % 2)),
        dense(cells, "photo", "rgb_image", ["height", "width", "channel"], some, [2, 1, 3], "uint8", axis_coordinates={"channel": ["r", "g", "b"]}),
        dense(cells, "scan", "multispectral_image", ["height", "width", "band"], ids, [1, 2, 2], axis_units={"band": "nm"}, presence_mask=array("bool", [rows], [row != 1 for row in range(rows)])),
        dense(cells, "climate", "series_mv", ["time", "variable"], mixed, [2, 2], axis_units={"time": "d"}, axis_coordinates={"time": [-1, 0.5]}),
        dense(cells, "notes", "sample_metadata", ["field"], mixed, [1], "object"),
    ]
    first = seed % len(choices)
    raw["sources"] = [choices[(first + step) % len(choices)] for step in (0, 3, 5)][: 1 + seed % 3]
    if seed % 4:
        raw["metadata"] = {
            "é": [None] * rows, "site": [random.choice((None, "x", "y")) for _ in ids], "𐀀": [random.choice((None, True, False)) for _ in ids],
            "\uffff dose": [random.choice((None, -0.0, 3, 0.1)) for _ in ids], "any": [random.choice((None, "x", 2, 2.5, True)) for _ in ids],
        }
    record["dataset"] = raw
    return record


def fixtures() -> dict[str, dict[str, Any]]:
    """The content of each file."""
    files = {"example": {"record": example(), "digests": digests(example()), "same": [same_example()]}}
    for seed in SEEDS:
        record = random_dataset(seed)
        files[f"random-{seed}"] = {"record": record, "digests": digests(deepcopy(record)), "same": [dataset(record).to_dict()]}
    return files


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for name, content in fixtures().items():
        (FOLDER / f"{name}.json").write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
