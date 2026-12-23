# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Which entry of a ZIP archive a source reads.

``params.format.member`` names it. Without a name, the archive is read only when
one entry can be the data: a table must never be taken from another file of the
archive without a message. The Rust reader applies the same rule
(``crates/nirs4all-io/src/materialize/archive.rs``); both run
``tests/fixtures/zip_member_vectors.json``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..spec.enums import SpecError

# Extensions of the catalogue of nirs4all-formats 0.5 (docs/SUPPORTED_FORMATS.md). The registry itself has no list: it
# recognizes a file by its content. Names that end in digits only (``.0``, ``.001``) are Bruker OPUS files.
_DATA_EXTENSIONS = frozenset(
    """
    00d abs abs8 adf animl asc asd cal cdf cn csv da dat dpt drk dx eqa fsm h5 hdf5 hdr ill
    img irr irr8 jaz jazirrad jcamp jcm jdx jws l6m l6s lan lev10 lev15 lev20 mat msa
    mzml mzmlb nc nir npy npz out parquet pq pri pro procspec raw raw8 rda rdata rds ref
    rfl8 rir8 rmd8 rmn8 rod roh rwd8 sam sed sig sli sp spa spc spg spt spu srs srsx sur tat
    tit transmission trm trm8 trt tsv ttt tvf txt wdf wid wip xls xlsm xlsx
    """.split()
)
# Texts, pictures and descriptions that accompany the data. A few spectral formats use ``.json`` or ``.xml``; IO reads
# neither as a table.
_DOCUMENT_EXTENSIONS = frozenset("doc docx gif htm html ini jpeg jpg json md odt pdf png rst rtf svg toml xml yaml yml".split())
# Documentation files that are often written without an extension or in ``.txt``.
_DOCUMENT_NAMES = frozenset("authors changelog citation contributors copying licence license notice".split())
_TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
_SHOWN = 20


def refuse_tar(path: Path) -> None:
    """Tar archives are not read; say what to do instead."""
    if str(path).lower().endswith(_TAR_SUFFIXES):
        raise SpecError(f"tar archives are not supported: extract the data file from '{path}', or put it in a .zip archive")


def _parts(name: str) -> list[str]:
    return re.split(r"[/\\]", name)


def _is_directory(name: str) -> bool:
    return name.endswith(("/", "\\"))


def _is_hidden(name: str) -> bool:
    return any(part.startswith(".") or part == "__MACOSX" for part in _parts(name))


def _extension(name: str) -> str:
    _, dot, extension = _parts(name)[-1].rpartition(".")
    return extension.lower() if dot else ""


def _is_documentation(name: str) -> bool:
    words = re.sub(r"[^a-z0-9]", "", _parts(name)[-1].split(".")[0].lower())
    return words.startswith("readme") or words in _DOCUMENT_NAMES or _extension(name) in _DOCUMENT_EXTENSIONS


def _is_data(name: str) -> bool:
    extension = _extension(name)
    return extension in _DATA_EXTENSIONS or re.fullmatch(r"[0-9]+", extension) is not None


def _candidates(names: list[str]) -> list[int]:
    """The entries that can be the data, by position in the archive.

    The first file that is no documentation always counts: earlier versions read the first entry whatever its
    extension, so another one must not replace it without a message. The exception is a spectral file in ``.json`` or
    ``.xml``, whose name does not tell it from a description: the table beside it is read. An archive that holds only
    documentation keeps its files.
    """
    files = [index for index, name in enumerate(names) if not _is_directory(name)]
    data = [index for index in files if not _is_hidden(names[index]) and not _is_documentation(names[index])]
    if not data:
        return files
    return [index for index in data if index == data[0] or _is_data(names[index])]


def _listed(names: list[str], entries: list[int]) -> str:
    text = ", ".join(f"'{names[index]}'" for index in entries[:_SHOWN])
    return text if len(entries) <= _SHOWN else f"{text} and {len(entries) - _SHOWN} more"


def select_entry(path: Path, names: list[str], member: Any = None) -> int:
    """Position of the entry to read.

    It is the one that ``member`` names, by its full name in the archive or by its position, or else the only one that
    can be the data.
    """
    if member is None:
        entries = _candidates(names)
        if not entries:
            raise SpecError(f"'{path}' holds no file")
        if len(entries) > 1:
            raise SpecError(
                f"'{path}' holds {len(entries)} files that can be the data: {_listed(names, entries)}; name the one to read "
                f"with the loading parameter 'member', for example {{\"member\": \"{names[entries[0]]}\"}}"
            )
        return entries[0]
    index = -1
    if isinstance(member, str) and member in names:
        index = names.index(member)
    elif isinstance(member, int) and not isinstance(member, bool):
        index = member
    if not 0 <= index < len(names) or _is_directory(names[index]):
        files = [index for index, name in enumerate(names) if not _is_directory(name)]
        raise SpecError(f"'{path}' has no member {member!r}; it holds {_listed(names, files)}")
    return index
