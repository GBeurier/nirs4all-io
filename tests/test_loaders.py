# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Tests for tabular loaders: per-format reads, NA policy, dtypes, param precedence."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nirs4all_io as nio
from nirs4all_io.materialize import (
    NAError,
    apply_na_policy,
    coerce_numeric,
    effective_params,
    encode_categorical,
    infer_dtypes,
    read_table,
)
from nirs4all_io.materialize.loaders import LoaderError, _read_vendor
from nirs4all_io.spec import LoadingParams
from nirs4all_io.spec.dataset_spec import NaConfig
from nirs4all_io.spec.enums import FillMethod, HeaderUnit, NaPolicy

_DEFAULT_SIGNALS = json.loads((Path(__file__).parent / "fixtures/default_signals.json").read_text(encoding="utf-8"))

# --------------------------------------------------------------------------- #
# Per-format reading                                                          #
# --------------------------------------------------------------------------- #
ENVI_HEADER = (
    "ENVI\nfile type = ENVI Standard\nsamples = 2\nlines = 1\nbands = 2\n"
    "interleave = bip\ndata type = 1\nbyte order = 0\n"
)


@pytest.mark.formats
def test_load_refuses_dat_with_uppercase_envi_header(tmp_path):
    pytest.importorskip("nirs4all_formats")
    (tmp_path / "scene.HDR").write_text(ENVI_HEADER, encoding="ascii")
    source = tmp_path / "scene.dat"
    source.write_bytes(b"1,2\n")
    with pytest.raises(LoaderError, match="ENVI Standard cube"):
        read_table(source, LoadingParams(has_header=False, delimiter=","))


@pytest.mark.formats
@pytest.mark.parametrize(("suffix", "payload"), [(".dat", b"1,2\n"), (".img", b"1,2\n"), (".hdr", b"1,2\n"), (".dat", b"3,4\n5,6\n")])
def test_load_refuses_envi_cube_before_tabular_fallback(tmp_path, suffix, payload):
    pytest.importorskip("nirs4all_formats")
    (tmp_path / "scene.hdr").write_text(ENVI_HEADER, encoding="ascii")
    (tmp_path / "scene.dat").write_bytes(payload)
    (tmp_path / "scene.img").write_bytes(payload)
    spec = {"name": "cube", "sources": [{"id": "x", "role": "features", "input": "scene" + suffix, "params": {"has_header": False, "delimiter": ","}}]}
    with pytest.raises(LoaderError, match="ENVI Standard cube .* unsupported as a tabular input"):
        nio.load(spec, target="package", base_dir=tmp_path)


def test_paired_envi_input_requires_formats_to_disambiguate(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "nirs4all_formats", None)
    (tmp_path / "scene.hdr").write_text(ENVI_HEADER, encoding="ascii")
    source = tmp_path / "scene.dat"
    source.write_bytes(b"1,2\n")
    with pytest.raises(LoaderError, match="probing ambiguous input .* requires 'nirs4all-formats'"):
        read_table(source)


@pytest.mark.formats
def test_non_envi_header_keeps_dat_tabular_fallback(tmp_path):
    pytest.importorskip("nirs4all_formats")
    (tmp_path / "table.hdr").write_text("columns\n1\n2\n", encoding="ascii")
    source = tmp_path / "table.dat"
    source.write_bytes(b"x,y\n1,2\n3,4\n")
    table = read_table(source, LoadingParams(has_header=True, delimiter=","))
    assert table.df.to_numpy().tolist() == [[1, 2], [3, 4]]


def test_unpaired_dat_keeps_tabular_fallback_without_formats(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "nirs4all_formats", None)
    source = tmp_path / "table.dat"
    source.write_bytes(b"x,y\n1,2\n3,4\n")
    table = read_table(source, LoadingParams(has_header=True, delimiter=","))
    assert table.df.to_numpy().tolist() == [[1, 2], [3, 4]]


@pytest.mark.formats
def test_formats_vendor_nirs_control():
    pytest.importorskip("nirs4all_formats")
    table = read_table(Path(__file__).parent / "fixtures" / "formats_vendor_nirs.dx")
    assert table.header_unit == "nm"
    assert table.df.to_numpy().tolist() == [[0.125, 0.25, 0.75]]


def _formats_sample(relative: str) -> Path:
    workspace_root = next(
        (
            parent
            for parent in Path(__file__).resolve().parents
            if (parent / "nirs4all-formats").is_dir()
        ),
        None,
    )
    if workspace_root is None:
        pytest.skip("nirs4all-formats sibling repository not available")
    sample = workspace_root / "nirs4all-formats" / relative
    if not sample.exists():
        pytest.skip(f"nirs4all-formats sample not available: {relative}")
    return sample


def test_read_csv_semicolon_with_header(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("400;401;y\n0.1;0.2;1.0\n0.3;0.4;2.0\n", encoding="utf-8")
    table = read_table(p, LoadingParams(delimiter=";"))
    assert table.headers == ["400", "401", "y"]
    assert table.df.shape == (2, 3)
    assert table.dtypes == ["numeric", "numeric", "numeric"]


def test_read_csv_comma_decimal(tmp_path):
    p = tmp_path / "fr.csv"
    p.write_text("a;b\n1,5;2,5\n", encoding="utf-8")
    table = read_table(p, LoadingParams(delimiter=";", decimal_separator=","))
    assert table.df.iloc[0, 0] == 1.5


def test_read_numpy_npy(tmp_path):
    p = tmp_path / "x.npy"
    np.save(p, np.arange(12, dtype=float).reshape(4, 3))
    table = read_table(p)
    assert table.df.shape == (4, 3)
    assert table.headers == ["0", "1", "2"]
    assert table.header_unit == "index"


def test_read_parquet(tmp_path):
    p = tmp_path / "t.parquet"
    pd.DataFrame({"400": [0.1, 0.2], "y": [1, 2]}).to_parquet(p)
    table = read_table(p)
    assert list(table.df.columns) == ["400", "y"]


def test_read_excel(tmp_path):
    p = tmp_path / "book.xlsx"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(p, index=False)
    table = read_table(p)
    assert table.df.shape == (2, 2)


@pytest.mark.formats
def test_read_vendor_formats_recordset_strips_provenance_metadata():
    pytest.importorskip("nirs4all_formats")
    sample = _formats_sample("samples/jcamp_dx/BRUKAFFN.DX")

    table = read_table(sample)

    assert table.df.shape[0] == 1
    assert table.df.shape[1] > 1000
    assert table.header_unit == "hz"  # an NMR spectrum
    assert "sample_id" not in table.headers
    assert not any(header.startswith("nirs4all_formats.") for header in table.headers)
    assert all(re.fullmatch(r"-?[0-9.]+", header) for header in table.headers)
    assert set(table.dtypes) == {"numeric"}


@pytest.mark.formats
def test_read_vendor_formats_preserves_explicit_header_unit():
    pytest.importorskip("nirs4all_formats")
    sample = _formats_sample("samples/jcamp_dx/BRUKAFFN.DX")

    table = read_table(sample, LoadingParams(header_unit=HeaderUnit.INDEX))

    assert table.header_unit == "index"


@pytest.mark.formats
def test_read_vendor_loads_the_spectrum_or_the_named_signal():
    pytest.importorskip("nirs4all_formats")
    sample = _formats_sample("samples/bruker_opus/test_spectra.0")

    def load(params):
        spec = {"sources": [{"id": "s", "role": "features", "input": str(sample), "params": params}]}
        return nio.load(spec, target="assembled").blocks["train"]

    block = load({})
    assert block.X[0].shape == (1, 4819)  # reflectance, not the instrument background of 4825 points
    assert block.header_units == ["cm-1"]
    assert (block.feature_axes[0][0]["name"], block.feature_axes[0][0]["unit"]) == ("wavenumber", "cm-1")
    assert load({"format": {"signal": "reference_spectrum"}}).X[0].shape == (1, 4825)
    message = "loading.format.signal 'reflectence' is not in test_spectra.0; its signals: ['reference_spectrum', 'reflectance', 'sample_spectrum']"
    with pytest.raises(LoaderError, match=re.escape(message)):
        load({"format": {"signal": "reflectence"}})


@pytest.mark.formats
def test_read_vendor_keeps_both_detectors_of_an_overlap():
    pytest.importorskip("nirs4all_formats")
    sample = _formats_sample("samples/svc_ger/BNL13001_000_laptop.sig")
    spec = {"sources": [{"id": "s", "role": "features", "input": str(sample)}]}

    block = nio.load(spec, target="assembled").blocks["train"]

    assert block.X[0].shape == (1, 1024)
    axis = block.feature_axes[0][0]["coordinates"]
    assert (axis[479], axis[513], axis[509], axis[523]) == (975.6, 975.6, 1013.9, 1013.9)
    assert block.feature_headers[0][513] == "975.6"


@pytest.mark.formats
@pytest.mark.parametrize("sample", _DEFAULT_SIGNALS)
def test_read_vendor_loads_the_default_signal_of_formats(sample):
    """The Rust and WASM tests check the same table with the types and roles of these files."""
    nfmt = pytest.importorskip("nirs4all_formats")
    path = _formats_sample(sample)
    expected = _DEFAULT_SIGNALS[sample]["expected"]
    records = {json.dumps({"signal_type": r.signal_type, "signals": {n: {"signal_type": s.signal_type, "role": s.role} for n, s in r.signals.items()}}, sort_keys=True) for r in nfmt.open_recordset(str(path))}
    assert records == {json.dumps(record, sort_keys=True) for record in _DEFAULT_SIGNALS[sample]["records"]}
    # Not read_table: it reads .txt and .asc files as tables.
    default, named = (_read_vendor(path, LoadingParams.from_dict(params)) for params in ({}, {"format": {"signal": expected}}))
    pd.testing.assert_frame_equal(default[0], named[0])
    assert default[1] == named[1]


# --------------------------------------------------------------------------- #
# NA policy                                                                   #
# --------------------------------------------------------------------------- #
def _na_df():
    return pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})


def test_na_abort_raises():
    with pytest.raises(NAError, match="abort"):
        apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.ABORT))


def test_na_auto_is_abort():
    with pytest.raises(NAError):
        apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.AUTO))


def test_na_remove_sample():
    out, report = apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.REMOVE_SAMPLE))
    assert len(out) == 2
    assert report["na_samples"] == 1


def test_na_remove_feature():
    out, report = apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.REMOVE_FEATURE))
    assert list(out.columns) == ["b"]
    assert report["removed_features"] == ["a"]


def test_na_replace_value_and_mean():
    out_v, _ = apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.REPLACE, fill_method=FillMethod.VALUE, fill_value=0.0))
    assert out_v.loc[1, "a"] == 0.0
    out_m, _ = apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.REPLACE, fill_method=FillMethod.MEAN, fill_per_column=True))
    assert out_m.loc[1, "a"] == 2.0  # mean of [1,3]


def test_na_ignore_preserves():
    out, report = apply_na_policy(_na_df(), NaConfig(policy=NaPolicy.IGNORE))
    assert out.isna().any().any()
    assert report["na_preserved"] is True


def test_na_csv_via_read_table_default_ignores_when_set(tmp_path):
    p = tmp_path / "na.csv"
    p.write_text("a;b\n1;\n2;3\n", encoding="utf-8")
    table = read_table(p, LoadingParams(delimiter=";", na=NaConfig(policy=NaPolicy.IGNORE)))
    assert table.na_report["na_detected"] is True


# --------------------------------------------------------------------------- #
# dtype inference, param precedence, coercion                                 #
# --------------------------------------------------------------------------- #
def test_infer_dtypes_mixed():
    df = pd.DataFrame({"num": [1.0, 2.0], "txt": ["a", "b"], "flag": [True, False]})
    assert infer_dtypes(df) == ["numeric", "string", "bool"]


def test_effective_params_source_wins():
    glob = LoadingParams(delimiter=";", encoding="utf-8", has_header=True)
    src = LoadingParams(delimiter=",")
    eff = effective_params(glob, src)
    assert eff.delimiter == ","  # source overrides
    assert eff.encoding == "utf-8"  # falls through from global
    assert eff.has_header is True


def test_coerce_numeric_is_exact_float64():
    df = pd.DataFrame({"a": ["1", "2"], "b": ["3.5", "x"]})
    arr = coerce_numeric(df)
    assert arr.dtype == np.float64
    assert np.isnan(arr[1, 1])  # "x" -> NaN


def test_encode_categorical_auto_factorizes_strings():
    codes, mapping = encode_categorical(pd.Series(["red", "green", "red"]), "auto")
    assert list(codes) == [0, 1, 0]
    assert mapping["categories"] == ["red", "green"]


def test_encode_categorical_numeric_passthrough():
    codes, mapping = encode_categorical(pd.Series([1.0, 2.0]), "auto")
    assert mapping is None
    assert list(codes) == [1.0, 2.0]


def test_a_null_header_declares_a_file_without_one():
    from nirs4all_io.spec.dataset_spec import LoadingParams

    assert LoadingParams.from_dict({"header": None}).has_header is False
    assert LoadingParams.from_dict({"format": {"header": None}}).has_header is False
    assert LoadingParams.from_dict({"has_header": None}).has_header is None
    assert LoadingParams.from_dict({"has_header": True, "header": None}).has_header is True


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_a_repeated_wavelength_is_a_second_point_and_takes_no_name_of_the_header(tmp_path, suffix):
    path = tmp_path / f"repeated.{suffix}"
    header, row = [1000, 1000, 1000.1, "site", "site"], [1.0, 2.0, 3.0, 4.0, 5.0]
    if suffix == "csv":
        path.write_text(";".join(map(str, header)) + "\n" + ";".join(map(str, row)) + "\n", encoding="utf-8")
    else:
        pytest.importorskip("openpyxl")
        pd.DataFrame([header, row]).to_excel(path, index=False, header=False)
    table = read_table(path, LoadingParams())
    assert list(table.df.columns) == ["1000", "1000#1", "1000.1", "site", "site.1"]
    assert table.df.iloc[0].tolist() == row
