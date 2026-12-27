# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Verify or regenerate the wheel snapshots of the shared Python host modules."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("src/nirs4all_io")
WHEEL = Path("bindings/python/python/nirs4all_io")
# `multimodal.py` is no snapshot: the one of the wheel calls the Rust reader, the other one is the oracle.
MODULES = ("multimodal_runtime.py", "provider.py", "provider_adapters.py", "ragged.py")


def synchronize(root: Path, *, write: bool = False) -> list[Path]:
    """Return stale snapshot paths, or update those paths when requested."""
    stale = []
    for module in MODULES:
        source = (root / SOURCE / module).read_bytes()
        snapshot = root / WHEEL / module
        if snapshot.is_file() and snapshot.read_bytes() == source:
            continue
        if write:
            snapshot.write_bytes(source)
        else:
            stale.append(snapshot.relative_to(root))
    return stale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the committed wheel snapshots")
    args = parser.parse_args()
    stale = synchronize(ROOT, write=args.write)
    if stale:
        for path in stale:
            print(f"Stale Python host snapshot: {path}")
        print("Regenerate with python scripts/sync_python_host_modules.py --write")
        return 1
    print(f"Verified {len(MODULES)} shared Python host modules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
