# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""End-to-end load() tests: directory conventions, combined files, flagship lookup,
multi-source and in-memory."""

from __future__ import annotations

import json as _path_json
import os
from pathlib import Path as _Path

import numpy as np
import pandas as pd
import pytest

import nirs4all_io as nio


def _csv(path, df, sep=";"):
    df.to_csv(path, sep=sep, index=False)


# --------------------------------------------------------------------------- #
# Directory conventions (Xcal/Ycal/Xval/Yval)                                 #
# --------------------------------------------------------------------------- #
def test_load_classic_folder_to_assembled(tmp_path):
    _csv(tmp_path / "Xcal.csv", pd.DataFrame(np.random.rand(6, 4), columns=["400", "401", "402", "403"]))
    _csv(tmp_path / "Ycal.csv", pd.DataFrame({"y": np.arange(6.0)}))
    _csv(tmp_path / "Xval.csv", pd.DataFrame(np.random.rand(3, 4), columns=["400", "401", "402", "403"]))
    _csv(tmp_path / "Yval.csv", pd.DataFrame({"y": np.arange(3.0)}))
    asm = nio.load(tmp_path, target="assembled")
    assert set(asm.blocks) == {"train", "test"}
    assert asm.blocks["train"].X[0].shape == (6, 4)
    assert asm.blocks["test"].X[0].shape == (3, 4)
    assert asm.blocks["train"].y.shape == (6, 1)


# --------------------------------------------------------------------------- #
# Combined file + column roles + explicit row-index split                     #
# --------------------------------------------------------------------------- #
def test_load_combined_file_with_index_split(tmp_path):
    df = pd.DataFrame(np.random.rand(10, 3), columns=["400", "401", "402"])
    df["y"] = np.arange(10.0)
    _csv(tmp_path / "all.csv", df)
    spec = {
        "sources": [{"id": "data", "role": "mixed", "input": "all.csv", "columns": {"features": "0:3", "targets": ["y"]}}],
        "partitions": {"by": "index", "train": [0, 1, 2, 3, 4, 5, 6], "test": [7, 8, 9]},
    }
    asm = nio.load(spec, base_dir=tmp_path, target="assembled")
    assert asm.blocks["train"].X[0].shape == (7, 3)
    assert asm.blocks["test"].X[0].shape == (3, 3)


# --------------------------------------------------------------------------- #
# Flagship L.8: concat_samples + mixed columns + m:1 lookup broadcast          #
# --------------------------------------------------------------------------- #
def test_load_flagship_merged_with_lookup(tmp_path):
    for batch, sites in [("a", ["S1", "S2"]), ("b", ["S1", "S2"]), ("c", ["S2", "S2"])]:
        df = pd.DataFrame({"400": [0.1, 0.2], "401": [0.3, 0.4], "protein": [1.0, 2.0], "site_code": sites})
        _csv(tmp_path / f"batch_{batch}.csv", df)
    _csv(tmp_path / "sites.csv", pd.DataFrame({"site_code": ["S1", "S2"], "region": ["north", "south"]}))
    spec = {
        "name": "mango",
        "sample_index": {"by": "row"},
        "sources": [
            {
                "id": "measurements",
                "role": "mixed",
                "input": ["batch_a.csv", "batch_b.csv", "batch_c.csv"],
                "merge": "concat_samples",
                "columns": [
                    {"role": "features", "select": {"regex": r"^\d+$"}},
                    {"role": "targets", "select": ["protein"]},
                    {"role": "metadata", "select": ["site_code"]},
                ],
            },
            {
                "id": "sites",
                "kind": "lookup",
                "input": "sites.csv",
                "columns": [{"role": "metadata", "select": ["region"]}],
                "join": {"to": "measurements", "on": "site_code", "how": "m:1", "coverage": "complete"},
            },
        ],
    }
    asm = nio.load(spec, base_dir=tmp_path, target="assembled")
    block = asm.blocks["train"]
    assert block.X[0].shape == (6, 2)  # 3 batches x 2 rows, 2 wavelength cols
    assert block.y.shape == (6, 1)
    # the lookup's 'region' was broadcast (m:1) into metadata
    assert "region" in block.metadata.columns
    assert set(block.metadata["region"]) == {"north", "south"}


# --------------------------------------------------------------------------- #
# Multi-source features joined by key                                          #
# --------------------------------------------------------------------------- #
def test_load_multisource_by_key(tmp_path):
    _csv(tmp_path / "nir.csv", pd.DataFrame({"id": [1, 2, 3], "n1": [0.1, 0.2, 0.3], "n2": [0.4, 0.5, 0.6]}))
    _csv(tmp_path / "markers.csv", pd.DataFrame({"id": [1, 2, 3], "m1": [9.0, 8.0, 7.0]}))
    _csv(tmp_path / "y.csv", pd.DataFrame({"id": [1, 2, 3], "target": [1.0, 2.0, 3.0]}))
    spec = {
        "sample_index": {"by": "id", "key": "id"},
        "sources": [
            {"id": "nir", "role": "features", "modality": "spectroscopy", "input": "nir.csv", "key": "id"},
            {"id": "markers", "role": "features", "modality": "markers", "input": "markers.csv", "key": "id", "join": {"to": "nir", "on": "id", "how": "1:1"}},
            {"id": "y", "role": "targets", "input": "y.csv", "key": "id", "join": {"to": "nir", "on": "id", "how": "1:1", "coverage": "complete"}},
        ],
    }
    asm = nio.load(spec, base_dir=tmp_path, target="assembled")
    assert asm.n_sources == 2
    assert len(asm.blocks["train"].X) == 2  # multi-source: nir + markers
    assert asm.blocks["train"].y.shape == (3, 1)


# --------------------------------------------------------------------------- #
# In-memory                                                                    #
# --------------------------------------------------------------------------- #
def test_load_in_memory_xy():
    X = np.random.rand(8, 5).astype("float32")
    y = np.arange(8.0)
    asm = nio.load((X, y), target="assembled")
    assert asm.blocks["train"].X[0].shape == (8, 5)
    assert asm.blocks["train"].y.shape == (8, 1)


def test_load_in_memory_x_only_is_predict():
    asm = nio.load(np.random.rand(4, 3), target="assembled")
    assert "predict" in asm.blocks


def test_load_dag_ml_data_target_points_to_rust_bridge():
    with pytest.raises(NotImplementedError, match="nirs4all-io-dagml"):
        nio.load(np.random.rand(4, 3), target="dag-ml-data")




def test_delimited_identity_lexemes_survive_oracle_load(tmp_path):
    fixture = _path_json.loads((_Path(__file__).parent / "fixtures" / "delimited_identity_lexemes.json").read_text(encoding="utf-8"))
    for name, contents in fixture["files"].items():
        (tmp_path / name).write_text(contents, encoding="utf-8")
    result = nio.load(fixture["spec"], target="assembled", base_dir=tmp_path)
    train = result.to_full_dict()["blocks"]["train"]
    metadata = {column["name"]: column["values"] for column in train["metadata"]["columns"]}
    assert {name: metadata[name] for name in fixture["metadata"]} == fixture["metadata"]
    np.testing.assert_array_equal(result.blocks["train"].X[0], [[0.0, 1.0], [1.0, 2.0]])
    np.testing.assert_array_equal(result.blocks["train"].y, [[15.0], [20.0]])


_PATH_VECTORS = _path_json.loads((_Path(__file__).parent / "fixtures/path_reference_vectors.json").read_text())["rows"]


def _path_reference_case(tmp_path, case):
    if case.get("platform") == "unix" and os.name != "posix":
        pytest.skip("literal wildcard filenames require Unix")
    for name in case.get("directories", []):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    for name, text in case["files"].items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for name, target in case.get("links", {}).items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.symlink_to(tmp_path / target, target_is_directory=(tmp_path / target).is_dir())
        except OSError as error:
            pytest.skip(f"symlink creation unavailable: {error}")
    value = case["input"]
    return [str(tmp_path / x) for x in value] if isinstance(value, list) else str(tmp_path / value)


@pytest.mark.parametrize("case", [x for x in _PATH_VECTORS if x["operation"] == "load"], ids=lambda x: x["id"])
def test_path_reference_materialization_vectors(tmp_path, monkeypatch, case):
    import nirs4all_io as nio
    inp = _path_reference_case(tmp_path, case)
    base = tmp_path / case.get("base", ".")
    cwd = tmp_path / case.get("cwd", "elsewhere")
    cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(cwd)
    source = {"id": "data", "role": "mixed", "input": inp if "base" not in case else case["input"], "merge": "concat_samples", "columns": [{"role": "features", "select": ["x"]}, {"role": "targets", "select": ["y"]}]}
    if "variation" in case:
        source["variations"] = [{"name": "filtered", "input": str(tmp_path / case["variation"])}]
    spec = {"name": "path-case", "params": {"delimiter": ","}, "sources": [source]}
    assembled = nio.load(spec, base_dir=base, target="assembled")
    block = assembled.blocks["train"]
    expected = case["expected"]
    assert block.n_samples == expected["n_samples"]
    assert float(block.X[0][0, 0]) == expected["x00"]
    assert float(block.y[0, 0]) == expected["y0"]
    if "x_values" in expected:
        np.testing.assert_array_equal(block.X[0][:, 0], expected["x_values"])
        np.testing.assert_array_equal(block.y[:, 0], [1.5, 2.5] * (expected["n_samples"] // 2))
    assert block.source_ids == ["data"]
    assert block.feature_headers == [["x"]]
    if "processing_x00" in expected:
        assert block.processings[0][0][0] == "filtered"
        assert float(block.processings[0][0][1][0, 0]) == expected["processing_x00"]
    wire = assembled.to_full_dict()["blocks"]["train"]
    assert all(wire["x"][0]["validity"])
    assert all(wire["y"]["columns"][0]["block"]["validity"])


@pytest.mark.parametrize("cwd_decoy", [False, True], ids=["without-cwd-file", "with-cwd-csv"])
def test_path_reference_scoped_directory_preserves_vendor_refusal(tmp_path, monkeypatch, cwd_decoy):
    from nirs4all_io.materialize import loaders

    base = tmp_path / "base"
    directory = base / "dd"
    directory.mkdir(parents=True)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    if cwd_decoy:
        (cwd / "dd").write_text(",".join(str(1000 + 5 * i) for i in range(12)) + "\n" + ",".join(["9.9"] * 12) + "\n")
    monkeypatch.chdir(cwd)
    spec = {"params": {"delimiter": ","}, "sources": [{"id": "spectra", "role": "features", "input": "dd"}]}
    # The actual public route must refuse at the vendor reader, even with a valid CWD CSV.
    with pytest.raises(loaders.LoaderError, match="vendor|formats"):
        nio.load(spec, base_dir=base, target="assembled")
    calls = []

    def refuse_vendor(path, params):
        calls.append(path)
        raise loaders.LoaderError(f"vendor directory refused: {path}")

    # A controlled owner-boundary probe additionally pins the exact directory path.
    monkeypatch.setattr(loaders, "_read_vendor", refuse_vendor)
    with pytest.raises(loaders.LoaderError, match="vendor directory refused"):
        nio.load(spec, base_dir=base, target="assembled")
    assert calls == [directory]


@pytest.mark.parametrize("case", [x for x in _PATH_VECTORS if x["operation"] == "directory-refusal"], ids=lambda x: x["id"])
def test_path_reference_a1_literal_directory_preserves_vendor_path(tmp_path, monkeypatch, case):
    from nirs4all_io.materialize import loaders

    _path_reference_case(tmp_path, case)
    monkeypatch.chdir(tmp_path / case["cwd"])
    spec = {"params": {"delimiter": ","}, "sources": [{"id": "spectra", "role": "features", "input": case["input"]}]}
    with pytest.raises(loaders.LoaderError, match="vendor|formats"):
        nio.load(spec, base_dir=tmp_path / case["base"], target="assembled")
    calls = []

    def refuse_vendor(path, params):
        calls.append(path)
        raise loaders.LoaderError(f"vendor directory refused: {path}")

    monkeypatch.setattr(loaders, "_read_vendor", refuse_vendor)
    with pytest.raises(loaders.LoaderError, match="vendor directory refused"):
        nio.load(spec, base_dir=tmp_path / case["base"], target="assembled")
    assert calls == [tmp_path / case["expected"]["vendor_path"]]


_DELIMITER_VECTORS = _path_json.loads((_Path(__file__).parent / "fixtures/delimiter_resolution_vectors.json").read_text())["rows"]


def _delimiter_case(tmp_path, case):
    import gzip
    import zipfile

    for name, text in case["files"].items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    route = case["route"]
    spec = {"sources": [{"id": "train_x", "role": "features", "input": "Xcal.csv"}]}
    if case.get("params"):
        spec["params"] = case["params"]
    if route == "dir":
        return tmp_path
    if route == "list":
        return list(tmp_path.glob("*.csv"))
    if route == "file":
        return tmp_path / "data.csv"
    if route == "legacy":
        return {"train_x": "Xcal.csv"}
    if route == "spec":
        return nio.DatasetSpec.from_dict(spec)
    if route == "config":
        path = tmp_path / "config.json"
        path.write_text(_path_json.dumps(spec))
        return path
    if route == "variation":
        (tmp_path / "alternate.csv").write_text(case["files"]["Xcal.csv"])
        (tmp_path / "Xcal.csv").write_text(case["files"]["Xcal.csv"].replace(",", ";"))
        spec["sources"][0]["variations"] = [{"name": "alternate", "input": "alternate.csv"}]
    if route in {"gzip", "zip"}:
        name = "Xcal.csv" + (".gz" if route == "gzip" else ".zip")
        data = case["files"]["Xcal.csv"].encode()
        if route == "gzip":
            (tmp_path / name).write_bytes(gzip.compress(data, mtime=0))
        else:
            with zipfile.ZipFile(tmp_path / name, "w") as archive:
                archive.writestr("Xcal.csv", data)
        spec["sources"][0]["input"] = name
    return case.get("spec", spec)


@pytest.mark.parametrize("case", [row for row in _DELIMITER_VECTORS if row["operation"] == "load-assembled"], ids=lambda x: x["id"])
@pytest.mark.parametrize("target", ["assembled", "dataset_package"])
def test_delimiter_resolution_public(tmp_path, case, target):
    """Pin values and masks through the public owner, including caller-owned refusal."""
    from nirs4all_io.spec.enums import SpecError

    inp = _delimiter_case(tmp_path, case)
    expected = case["expected"]
    if "refuse" in expected:
        # to_spec stays byte-free for caller-owned declarations.
        if case["route"] not in {"dir", "list", "file"}:
            nio.to_spec(inp, base_dir=tmp_path)
        with pytest.raises(SpecError, match=expected["refuse"]) as error:
            nio.load(inp, base_dir=tmp_path, target=target)
        assert expected["file"] in str(error.value)
        assert expected.get("source", "train_x") in str(error.value)
        if expected.get("delimiter"):
            assert repr(expected["delimiter"]) in str(error.value)
        return
    spec, base = nio.to_spec(inp, base_dir=tmp_path)
    if case["route"] in {"dir", "list", "file"}:
        assert spec.sources[0].params.delimiter == expected.get("delimiter")
        if len(spec.sources) > 1:
            assert spec.sources[1].params.delimiter is None
    result = nio.load(spec, base_dir=base, target=target)
    block = (result.to_assembled() if target == "dataset_package" else result).blocks["train"]
    values = np.array(expected["x"], dtype=float)
    if "shape" in expected:
        values = values.reshape(expected["shape"])
    np.testing.assert_array_equal(block.X[0], values)
    np.testing.assert_array_equal(np.isfinite(block.X[0]), np.isfinite(values))
    assert block.feature_headers[0] == expected["headers"]
    if expected.get("y") is not None:
        np.testing.assert_array_equal(block.y, expected["y"])
    if "y_headers" in expected:
        assert block.y_headers == expected["y_headers"]


def test_delimiter_resolution_raw_reader_and_infer_keep_contracts(tmp_path):
    """Raw summaries remain permissive; inspection may declare its own dialect."""
    from nirs4all_io.materialize.loaders import read_table
    from nirs4all_io.spec.dataset_spec import LoadingParams

    case = _DELIMITER_VECTORS[0]
    _delimiter_case(tmp_path, case)
    table = read_table(tmp_path / "Xcal.csv", LoadingParams())
    assert table.df.shape == (3, 1)
    assert table.headers == [",".join(case["expected"]["headers"])]
    block = nio.load(nio.infer(tmp_path).accept(), target="assembled").blocks["train"]
    np.testing.assert_array_equal(block.X[0], case["expected"]["x"])


@pytest.mark.parametrize("encoding", ["utf-8-sig", "latin-1", "utf-16"])
def test_delimiter_resolution_encoding_and_quoted_records(tmp_path, encoding):
    """Use the existing reader's explicit encoding and multiline CSV quoting."""
    from nirs4all_io.spec.enums import SpecError

    path = tmp_path / "Xcal.csv"
    path.write_bytes('"café,\naxis";b\n1;2\n3;4\n'.encode(encoding))
    spec = {"params": {"encoding": encoding}, "sources": [{"id": "x", "input": path.name, "role": "features"}]}
    block = nio.load(spec, base_dir=tmp_path, target="assembled").blocks["train"]
    np.testing.assert_array_equal(block.X[0], [[1, 2], [3, 4]])
    assert block.feature_headers[0] == ["café,\naxis", "b"]
    path.write_bytes('"café,\naxis",b\n1,2\n3,4\n'.encode(encoding))
    with pytest.raises(SpecError, match="declare params.delimiter"):
        nio.load(spec, base_dir=tmp_path, target="assembled")
    spec["params"]["delimiter"] = ","
    np.testing.assert_array_equal(nio.load(spec, base_dir=tmp_path, target="assembled").blocks["train"].X[0], [[1, 2], [3, 4]])


def test_delimiter_resolution_bounded_prefix_preserves_later_reader_data(tmp_path):
    """The proposal is bounded; materialization still consumes every record."""
    from nirs4all_io.materialize.loaders import _DIALECT_SAMPLE_BYTES, _delimiter_sample
    from nirs4all_io.spec.dataset_spec import LoadingParams

    path = tmp_path / "data.csv"
    # Over 8 MiB of nonblank, quote-aware one-column text, with no alternate
    # candidate. A cap in the final quoted record must not create new evidence.
    path.write_text('"a,b"\n' + ('"Smith, J"\n' * 50) + ('"' + 'z' * _DIALECT_SAMPLE_BYTES + '"\n'))
    text, truncated, _ = _delimiter_sample(path, LoadingParams())
    assert len(text.encode()) == _DIALECT_SAMPLE_BYTES
    assert truncated
    # A source with more than 50 valid numeric rows still retains the tail.
    path.write_text("x,y\n" + "1.0,2.0\n" * 51 + "3.0,4.0\n")
    block = nio.load(path, target="assembled").blocks["train"]
    assert block.X[0].shape == (52, 2)
    np.testing.assert_array_equal(block.X[0][-1], [3, 4])


def test_delimiter_resolution_large_quoted_fields_do_not_change_parser_limits(tmp_path):
    """The 8 MiB sampler must not inherit csv.reader's smaller field limit."""
    import csv

    field_limit = csv.field_size_limit()
    header = "axis," * 40000
    (tmp_path / "data.csv").write_text(f'"{header}",y\n1.0,2.0\n3.0,4.0\n')
    block = nio.load(tmp_path / "data.csv", target="assembled").blocks["train"]
    np.testing.assert_array_equal(block.X[0], [[1, 2], [3, 4]])
    assert block.feature_headers[0] == [header, "y"]
    # The same quoted commas are one legitimate text column when no second
    # field exists, even beyond the standard csv module's field-size limit.
    (tmp_path / "data.csv").write_text(f'"{header}"\n1\n2\n')
    np.testing.assert_array_equal(nio.load(tmp_path / "data.csv", target="assembled").blocks["train"].X[0], [[1], [2]])
    assert csv.field_size_limit() == field_limit


def test_delimiter_resolution_cap_keeps_complete_evidence(tmp_path):
    """A partial whitespace tail must not erase a preceding complete record."""
    from nirs4all_io.materialize.loaders import _DIALECT_SAMPLE_BYTES, proposed_delimiter
    from nirs4all_io.spec.dataset_spec import LoadingParams

    path = tmp_path / "data.csv"
    path.write_text("x,y\n1.0,2.0\n" + " " * _DIALECT_SAMPLE_BYTES)
    assert proposed_delimiter(path, LoadingParams()) == ","


_DECIMAL_VECTORS = _path_json.loads((_Path(__file__).parent / "fixtures/decimal_inference_vectors.json").read_text())["rows"]
_DECIMAL_ROUTES = [(case, form, method, target) for case in _DECIMAL_VECTORS for form in case["forms"] for method in case["methods"] for target in ("assembled", "dataset_package")]


def _decimal_input(tmp_path, case, form):
    for name, text in case["files"].items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    if form == "dir":
        return tmp_path
    if form == "list":
        return [tmp_path / name for name in case["files"]]
    if form == "single":
        return tmp_path / next(iter(case["files"]))
    return case["spec"]


def _decimal_execute(tmp_path, case, form, method, target):
    inp = _decimal_input(tmp_path, case, form)
    plan = nio.infer(inp) if method == "infer" else None
    if plan is not None:
        spec, base = plan.accept(), tmp_path
    else:
        spec, base = nio.to_spec(inp, base_dir=tmp_path)
    for source in spec.sources:
        for key, value in case.get("declare_after_infer", {}).get(source.id, {}).items():
            setattr(source.params, key, value)
    if case.get("post_params"):
        from nirs4all_io.spec.dataset_spec import LoadingParams
        spec.params = LoadingParams.from_dict(case["post_params"])
    result = nio.load(spec, base_dir=base, target=target)
    assembled = result.to_assembled() if target == "dataset_package" else result
    block = assembled.blocks["train"]
    print(_path_json.dumps({"decimal_trace": case["id"], "method": method, "target": target, "shape": list(block.X[0].shape), "valid": int(np.isfinite(block.X[0]).sum()), "x_first": block.X[0][0].tolist(), "x_last": block.X[0][-1].tolist(), "headers": block.feature_headers, "y": None if block.y is None else block.y.tolist(), "y_headers": block.y_headers, "global_params": spec.params.to_dict(), "source_params": {source.id: source.params.to_dict() for source in spec.sources}}))
    return assembled, spec, plan


@pytest.mark.parametrize("case,form,method,target", _DECIMAL_ROUTES, ids=[f"{c['id']}-{f}-{m}-{t}" for c, f, m, t in _DECIMAL_ROUTES])
def test_decimal_inference_vectors(tmp_path, case, form, method, target):
    """Public values, masks and diagnostics from literal bytes, without fitting."""
    from nirs4all_io.materialize.join import JoinError
    from nirs4all_io.spec.enums import SpecError

    expected = case["expected"]
    if "refuse" in expected:
        error_type = JoinError if expected.get("error") == "JoinError" else SpecError
        with pytest.raises(error_type, match=expected["refuse"]) as error:
            _decimal_execute(tmp_path, case, form, method, target)
        print(_path_json.dumps({"decimal_trace": case["id"], "method": method, "target": target, "error": type(error.value).__name__, "message": str(error.value)}))
        for key in ("source", "file"):
            if key in expected:
                assert expected[key] in str(error.value)
        if method == "infer" and case.get("unresolved"):
            plan = nio.infer(_decimal_input(tmp_path, case, form))
            assert plan.params[case["unresolved"]]["delimiter"]["value"] is None
            assert any(case["unresolved"] in warning and expected["source"] in warning and "candidates" in warning for warning in plan.warnings)
        return
    assembled, spec, plan = _decimal_execute(tmp_path, case, form, method, target)
    if method != "explicit":
        assert spec.params.decimal_separator is None
        assert all(source.params.decimal_separator != "." for source in spec.sources)
    def check(block, exp):
        values = np.array(exp["x"], dtype=float)
        np.testing.assert_array_equal(block.X[0], values)
        np.testing.assert_array_equal(np.isfinite(block.X[0]), exp["x_mask"])
        assert block.feature_headers[0] == exp["headers"]
        if "y" in exp:
            np.testing.assert_array_equal(block.y, np.array(exp["y"], dtype=float))
            np.testing.assert_array_equal(np.isfinite(block.y), exp["y_mask"])
            assert block.y_headers == exp["y_headers"]
    check(assembled.blocks["train"], expected)
    if case.get("test_block"):
        check(assembled.blocks["test"], case["test_block"])
    for source_id, decimal in case.get("decimals", {}).items():
        source = next(s for s in spec.sources if s.id == source_id)
        assert source.params.decimal_separator == decimal
        if plan is not None and decimal == ",":
            assert plan.params[_Path(source.input).name]["decimal_separator"]["value"] == ","
    if case.get("ids"):
        assert spec.sample_index.key == "id"

@pytest.mark.parametrize("with_test", [False, True])
def test_array_validation_partition_keeps_aligned_reference_values(with_test):
    x = np.arange(10, dtype=np.float64).reshape(5, 2) / 7
    y = np.array([3.125, -0.0, 9.5, 7.25, 2.25])
    split = ["val", "train", "test" if with_test else "train", "val", "train"]

    blocks = nio.load((x, y, split), target="assembled").blocks

    assert list(blocks) == (["train", "test", "val"] if with_test else ["train", "val"])
    np.testing.assert_array_equal(blocks["val"].X[0], x[[0, 3]])
    np.testing.assert_array_equal(blocks["val"].y.ravel(), y[[0, 3]])
