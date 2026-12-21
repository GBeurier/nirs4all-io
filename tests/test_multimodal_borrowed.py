# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Borrow an immutable dense signal without changing its cohort contract."""

import mmap

import numpy as np
import pytest

from nirs4all_io import MultimodalDataset, RaggedSeriesSource, TensorSource, multimodal
from nirs4all_io.provider import _cohort_fingerprint


@pytest.fixture
def signal():
    ids = ("leaf-b", "leaf-a")
    values = np.array([[-0.0, 0.125], [1.5, 2.0]], dtype="<f8")
    cohort = MultimodalDataset(
        {"nir": TensorSource(
            values, ids, representation_id="signal_1d", feature_names=("a", "b"),
            axis_units={"wavelength": "nm"}, axis_coordinates={"wavelength": (1300, 1200)},
        )},
        sample_ids=ids, partitions=["predict", "predict"],
    )
    payload = cohort.to_dict()
    del payload["sources"][0]["array"]["values"]
    return cohort, payload, values


@pytest.mark.parametrize("frombuffer", [True, False])
def test_readonly_mapping_keeps_identity_fingerprint_and_buffer_lifetime(signal, tmp_path, frombuffer):
    ordinary, payload, values = signal
    path = tmp_path / "signal.f64"
    prefix = b"header00"
    path.write_bytes(prefix + values.tobytes())
    with path.open("rb") as stream:
        backing = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    with backing:
        if frombuffer:
            mapped = np.frombuffer(backing, dtype="<f8", offset=len(prefix)).reshape(values.shape)
        else:
            mapped = np.ndarray(values.shape, dtype="<f8", buffer=backing, offset=len(prefix))
        cohort = MultimodalDataset.from_dict(payload, borrowed_sources={"nir": mapped})
        borrowed, = cohort.source_values()
        assert borrowed is not mapped
        assert np.shares_memory(borrowed, mapped)
        assert borrowed.ctypes.data == mapped.ctypes.data
        assert cohort.descriptors() == ordinary.descriptors()
        assert cohort.sample_ids == ordinary.sample_ids
        assert _cohort_fingerprint(cohort) == _cohort_fingerprint(ordinary)
        np.testing.assert_array_equal(borrowed.view("<u8"), values.view("<u8"))
        with pytest.raises(ValueError, match="read-only"):
            borrowed[0, 0] = 3
        with pytest.raises(ValueError, match="WRITEABLE"):
            borrowed.setflags(write=True)
        with pytest.raises(TypeError, match="read.?only"):
            backing[0] = 0
        mapped.shape = (4,)
        del mapped, borrowed
        with pytest.raises(BufferError):
            backing.close()
        assert cohort.source_values()[0].shape == (2, 2)
        assert cohort.source_values()[0][1, 0] == 1.5
        del cohort


@pytest.mark.parametrize(
    "variant, error",
    [
        ("writable", "read-only backing"),
        ("readonly_owned", "read-only backing"),
        ("readonly_writable_exporter", "read-only backing"),
        ("masked", "plain array"),
        ("float32", "float64"),
        ("big_endian", "float64"),
        ("noncontiguous", "C-contiguous"),
        ("unaligned", "aligned"),
    ],
)
def test_refuses_unsupported_array_storage(signal, variant, error):
    _, payload, values = signal
    if variant == "readonly_owned":
        values.setflags(write=False)
    elif variant == "readonly_writable_exporter":
        values = np.frombuffer(memoryview(bytearray(values.tobytes())).toreadonly(), dtype="<f8").reshape(values.shape)
    elif variant == "masked":
        values = np.ma.array(values, mask=[[False, True], [False, False]])
    elif variant == "float32":
        values = values.astype("<f4")
    elif variant == "big_endian":
        values = values.astype(">f8")
    elif variant == "noncontiguous":
        values = values.T
    elif variant == "unaligned":
        values = np.ndarray(values.shape, dtype="<f8", buffer=b"\0" + values.tobytes(), offset=1)
    with pytest.raises(ValueError, match=error):
        MultimodalDataset.from_dict(payload, borrowed_sources={"nir": values})


@pytest.mark.parametrize(
    "variant, error",
    [
        ("shape", "shape"),
        ("dtype", "dtype"),
        ("values", "fields mismatch"),
        ("mask", "all rows present"),
        ("order", "in order"),
        ("axes", "requires axes"),
        ("representation", "signal_1d"),
        ("unmatched", "Unknown borrowed source names"),
        ("unprovided", "fields mismatch"),
    ],
)
def test_refuses_mismatched_declaration(signal, variant, error):
    ordinary, payload, values = signal
    source = payload["sources"][0]
    borrowed = np.frombuffer(values.tobytes(), dtype="<f8").reshape(values.shape)
    sources = {"nir": borrowed}
    if variant == "shape":
        source["array"]["shape"] = [1, 4]
    elif variant == "dtype":
        source["array"]["dtype"] = "float32"
    elif variant in ("values", "unmatched"):
        payload = ordinary.to_dict()
        if variant == "unmatched":
            sources = {"extra": borrowed}
    elif variant == "mask":
        source["presence_mask"]["values"][0] = False
    elif variant == "order":
        source["sample_ids"].reverse()
        payload["source_alignment"] = "left"
    elif variant == "axes":
        source["axes"].reverse()
    elif variant == "representation":
        source["representation_id"] = "tabular_numeric"
    elif variant == "unprovided":
        sources = {}
    with pytest.raises(ValueError, match=error):
        MultimodalDataset.from_dict(payload, borrowed_sources=sources)


def test_export_omits_only_selected_values_without_serializing_them(signal, monkeypatch):
    ordinary, _, values = signal
    metadata = TensorSource([[3], [4]], ordinary.sample_ids, representation_id="tabular_numeric")
    cohort = MultimodalDataset({"other": metadata, **ordinary.sources}, sample_ids=ordinary.sample_ids)
    expected = cohort.to_dict()
    assert cohort.to_dict(borrowed_sources=()) == expected
    original = multimodal._array_to_dict

    def serialize(array):
        assert array.shape != values.shape
        return original(array)

    with monkeypatch.context() as patch:
        patch.setattr(multimodal, "_array_to_dict", serialize)
        payload = cohort.to_dict(borrowed_sources=("nir",))

    selected = payload["sources"][1]
    assert selected["array"] == {"dtype": "float64", "shape": [2, 2]}
    borrowed = np.frombuffer(values.tobytes(), dtype="<f8").reshape(values.shape)
    restored = MultimodalDataset.from_dict(payload, borrowed_sources={"nir": borrowed})
    assert restored.to_dict() == expected
    assert np.shares_memory(restored.sources["nir"].values, borrowed)


@pytest.mark.parametrize(
    "variant, error",
    [
        ("duplicates", "duplicate source names"),
        ("unknown", "Unknown borrowed source names"),
        ("ragged", "signal_1d"),
        ("order", "in order"),
        ("presence", "all rows present"),
        ("masked", "plain NumPy array"),
        ("float32", "float64"),
        ("big_endian", "float64"),
        ("fortran", "C-contiguous"),
        ("writable", "read-only backing"),
    ],
)
def test_export_refuses_ineligible_sources(signal, variant, error):
    ordinary, _, values = signal
    names = ("nir",)
    cohort = ordinary
    if variant == "duplicates":
        names = ("nir", "nir")
    elif variant == "unknown":
        names = ("extra",)
    elif variant == "order":
        # Simulate divergence after the normal constructor aligned this cohort.
        object.__setattr__(ordinary.sources["nir"], "sample_ids", ordinary.sample_ids[::-1])
    elif variant == "writable":
        ordinary.sources["nir"].values.setflags(write=True)
    elif variant == "masked":
        masked = np.ma.array(values, mask=[[False, True], [False, False]])
        object.__setattr__(ordinary.sources["nir"], "values", masked)
    else:
        if variant == "ragged":
            source = RaggedSeriesSource(values, [0, 1, 2], ordinary.sample_ids)
        else:
            if variant == "float32":
                values = values.astype("<f4")
            elif variant == "big_endian":
                values = values.astype(">f8")
            elif variant == "fortran":
                values = np.asfortranarray(values)
            source = TensorSource(
                values, ordinary.sample_ids, representation_id="signal_1d",
                presence_mask=[False, True] if variant == "presence" else None,
            )
        cohort = MultimodalDataset({"nir": source}, sample_ids=ordinary.sample_ids)
    with pytest.raises(ValueError, match=error):
        cohort.to_dict(borrowed_sources=names)
