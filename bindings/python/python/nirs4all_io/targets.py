# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""What the cells of a target are: measured numbers, classes or missing values."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ._native import is_missing_target
from ._native import read_targets as _read_targets
from .multimodal import metadata_cells


def target_cells(values: Any) -> np.ndarray:
    """The targets of rows as a table of numbers, or of numbers and text where None is a missing value.

    A truth value is 0 or 1. An empty text and the text `nan` are missing. A `datetime.date` names a class by its text.
    """
    table = np.asarray(values)
    table = table.reshape(-1, 1) if table.ndim == 1 else table
    if table.ndim != 2:
        raise ValueError(f"Targets have one row for each sample and one column for each target, and not {table.ndim} dimensions")
    if table.dtype.kind in "mM" or table.dtype == object and any(isinstance(cell, (datetime, timedelta, np.datetime64, np.timedelta64)) for cell in table.flat):
        raise ValueError("A date with a time and a duration are no target. Write numbers to measure them, or the names of the classes as text, such as y.astype(str).")
    if table.dtype.kind in "iu" and table.size and (int(table.max()) > 2**53 or int(table.min()) < -(2**53)):
        raise ValueError("The targets have integers above 2**53, which a number of 64 bits rounds. Write names of classes as text, and declare the classification.")
    if table.dtype.kind in "biuf":
        return table.astype(np.int64) if table.dtype.kind == "b" else table
    cells = metadata_cells([cell.decode("utf-8") if isinstance(cell, bytes) else cell for cell in table.flat])
    if not any(isinstance(cell, str) for cell in cells):
        return np.array([np.nan if cell is None else cell for cell in cells], dtype=float).reshape(table.shape)
    result = np.empty(table.size, dtype=object)
    result[:] = [None if isinstance(cell, str) and is_missing_target(cell) else int(cell) if isinstance(cell, bool) else cell for cell in cells]
    return result.reshape(table.shape)


def read_targets(values: Any, *, trained: Sequence[int] = (), task: str | None = None, refuse_missing: bool = False) -> tuple[np.ndarray, str, str | None]:
    """Read targets as numbers: the measured values, or the number of the class of each cell.

    Args:
        values: One row for each sample, and one column for each target.
        trained: The rows of the training. They decide the task, and their classes come first, in their order.
            Without a value in them, all the rows count.
        task: What the user declared, `regression`, `binary` or `multiclass`. Without it, the values decide.
        refuse_missing: Refuse a text among the numbers of a regression, instead of reading it as a missing value.

    Returns:
        The numbers with NaN for a missing value, the task, and a warning when a regression has cells that are no number.
    """
    columns = []
    for cells in target_cells(values).T:
        named = cells.dtype == object and any(isinstance(cell, str) for cell in cells)
        columns.append((None, [None if cell is None or cell != cell else str(cell) for cell in cells]) if named else (np.array(cells, dtype=float).tolist(), []))
    found, numbers, warning = _read_targets(columns, [int(row) for row in trained], task, refuse_missing)
    return np.array(numbers, dtype=float).T.reshape(-1, len(columns)), found, warning
