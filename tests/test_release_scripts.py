# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Focused regression tests for release provenance and packaging helpers."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts.normalize_cyclonedx import canonicalize_arrays, validate_cyclonedx, verify_subject
from scripts.normalize_wheel import binding_pep440_version, normalize_wheel
from scripts.release_paths import CANONICAL_SOURCE, normalize_source_strings, refuse_source_path_leaks
from scripts.rust_reproducibility import reproducible_rust_env
from scripts.scan_artifact_paths import scan_paths
from scripts.stage_browser_release import RECEIPT_NAME, build_receipt, sha256, stage
from scripts.sync_python_host_modules import MODULES, SOURCE, WHEEL, synchronize
from scripts.verify_release_tag import verify
from scripts.write_deterministic_zip import write_zip
from scripts.write_release_receipt import reproducibility_covers, required_artifact_status, source_matches

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
BINDING_VERSION = binding_pep440_version(ROOT)


def test_python_wheel_snapshots_match_shared_host_sources() -> None:
    assert synchronize(ROOT) == []


def test_python_wheel_snapshot_sync_preserves_source_bytes(tmp_path: Path) -> None:
    (tmp_path / SOURCE).mkdir(parents=True)
    (tmp_path / WHEEL).mkdir(parents=True)
    for module in MODULES:
        (tmp_path / SOURCE / module).write_bytes(b"# Original source\r\n")
    assert synchronize(tmp_path) == [WHEEL / module for module in MODULES]
    assert synchronize(tmp_path, write=True) == []
    assert synchronize(tmp_path) == []
    for module in MODULES:
        assert (tmp_path / WHEEL / module).read_bytes() == b"# Original source\r\n"


def test_publication_waits_for_source_oracle_and_binding_validation() -> None:
    workflows = ROOT / ".github" / "workflows"

    def load(name: str) -> dict:
        return yaml.load((workflows / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    validation = load("release-validation.yml")
    assert "workflow_call" in validation["on"]
    assert {job["uses"] for job in validation["jobs"].values()} == {
        "./.github/workflows/ci.yml",
        "./.github/workflows/parity-oracle.yml",
        "./.github/workflows/cross-binding.yml",
    }
    for name in ("ci.yml", "parity-oracle.yml", "cross-binding.yml"):
        assert "workflow_call" in load(name)["on"]

    for name, publisher in (
        ("release.yml", "publish-pypi"),
        ("release-crates.yml", "publish-crates"),
        ("release-npm.yml", "build-and-publish"),
        ("release-r.yml", "publish-release-asset"),
        ("release-source.yml", "source-release"),
        ("release-matlab.yml", "matlab-package"),
        ("release-browser.yml", "browser-package"),
    ):
        jobs = load(name)["jobs"]
        assert jobs["release-validation"]["uses"] == "./.github/workflows/release-validation.yml"
        assert "release-validation" in jobs[publisher]["needs"]


def test_npm_publication_supports_oidc_and_qualifies_the_published_tarball() -> None:
    workflow = yaml.load((ROOT / ".github/workflows/release-npm.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert workflow["permissions"]["id-token"] == "write"
    steps = workflow["jobs"]["build-and-publish"]["steps"]
    node = next(step for step in steps if step.get("uses", "").startswith("actions/setup-node@"))
    assert node["with"]["node-version"] == "24"
    assert node["with"]["registry-url"] == "https://registry.npmjs.org"
    install = next(step for step in steps if step.get("name") == "Install npm with trusted publishing support")
    assert install["run"] == "npm install --global npm@11.19.1"
    publish = next(step for step in steps if step.get("name") == "Publish to npm (provenance)")
    assert publish["env"]["NODE_AUTH_TOKEN"] == "${{ github.event_name == 'push' && secrets.NPM_TOKEN || '' }}"
    recovery = publish["run"].split('if [ "$GITHUB_EVENT_NAME" = workflow_dispatch ]; then', 1)[1].split("fi\n", 1)[0]
    assert "7b60107d23abe9675c80e64c76fe399c1f784400a1d62c1c477cf3e1d708793e" in recovery
    assert "sha256sum --check" in recovery
    assert "unset NODE_AUTH_TOKEN" in recovery
    assert "export NPM_CONFIG_USERCONFIG=/dev/null" in recovery
    assert publish["run"].index('test "${PKG_NAME}" = "@nirs4all/io-wasm"') < publish["run"].index("if npm view")
    assert 'npm publish "./${PACKAGES[0]}" --access public' in publish["run"]
    qualify = next(step for step in steps if step.get("name") == "Smoke-test the exact retained npm tarball")
    assert steps.index(install) < steps.index(qualify) < steps.index(publish)
    assert 'tar -xzf "${PACKAGES[0]}" -C exact-npm' in qualify["run"]
    assert "node exact-npm/raw/tests/node_smoke.cjs" in qualify["run"]
    assert "node exact-npm/package/tests/idiomatic_smoke.mjs" in qualify["run"]


@pytest.mark.parametrize("changed_path, version, name, tag_state, accepted", [
    (None, "0.6.1", "@nirs4all/io-wasm", "original", True),
    (".github/workflows/release-npm.yml", "0.6.1", "@nirs4all/io-wasm", "original", True),
    ("tests/test_release_scripts.py", "0.6.1", "@nirs4all/io-wasm", "original", True),
    ("src/nirs4all_io/api.py", "0.6.1", "@nirs4all/io-wasm", "original", False),
    ("Cargo.toml", "0.6.1", "@nirs4all/io-wasm", "original", False),
    ("bindings/wasm/Cargo.lock", "0.6.1", "@nirs4all/io-wasm", "original", False),
    ("bindings/r/Cargo.lock.rust", "0.6.1", "@nirs4all/io-wasm", "original", False),
    ("scripts/stage_wasm_package.mjs", "0.6.1", "@nirs4all/io-wasm", "original", False),
    ("bindings/wasm/COPY_PROVENANCE.md", "0.6.1", "@nirs4all/io-wasm", "original", False),
    (".github/workflows/release-validation.yml", "0.6.1", "@nirs4all/io-wasm", "original", False),
    (None, "0.2.0", "@nirs4all/io-wasm", "original", False),
    (None, "0.2.3", "@nirs4all/io-wasm", "original", False),
    (None, "0.6.1", "@nirs4all/io", "original", False),
    (None, "0.6.1", "@nirs4all/io-wasm", "missing", False),
    (".github/workflows/release-npm.yml", "0.6.1", "@nirs4all/io-wasm", "moved", False),
    (None, "0.6.1", "@nirs4all/io-wasm", "unrelated", False),
])
def test_npm_manual_repair_requires_original_tag_and_product_sources(
    tmp_path: Path, changed_path: str | None, version: str, name: str, tag_state: str, accepted: bool,
) -> None:
    workflow = yaml.load((ROOT / ".github/workflows/release-npm.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["build-and-publish"]["steps"]
    checkout = next(step for step in steps if step.get("name") == "Build manual recovery from the original release commit")
    assert checkout["if"] == "github.event_name == 'workflow_dispatch' && inputs.publish"
    assert steps.index(checkout) < next(i for i, step in enumerate(steps) if "configure_release_env.py" in step.get("run", ""))
    gate = next(step["run"] for step in steps if step.get("id") == "gate")
    branch = 'elif [ "${{ github.event_name }}" = "workflow_dispatch" ] && [ "${{ inputs.publish }}" = "true" ]; then\n'
    identity_guard = checkout["run"] + gate.split(branch, 1)[1].split("for mirror", 1)[0]
    release_commit = "5e65d9886caa5703506d5b7238c415c9ed58b8b5"
    assert f'RELEASE_COMMIT="{release_commit}"' in identity_guard

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=Release gate test", "-c", "user.email=release-gate@example.invalid",
             "-c", "commit.gpgsign=false", *arguments],
            cwd=tmp_path, check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init")
    for relative in (".github/workflows/release-npm.yml", "tests/test_release_scripts.py", changed_path):
        if relative is not None:
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("original\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Original release fixture")
    fixture_commit = git("rev-parse", "HEAD")
    git("tag", "v0.6.1")
    if changed_path is not None:
        (tmp_path / changed_path).write_text("repair change\n", encoding="utf-8")
        git("add", ".")
        git("commit", "-m", "Repair fixture")
    if tag_state == "missing":
        git("tag", "-d", "v0.6.1")
    elif tag_state == "moved":
        git("tag", "-f", "v0.6.1")
    elif tag_state == "unrelated":
        git("checkout", "--orphan", "unrelated")
        git("commit", "-m", "Unrelated fixture")

    # Execute the workflow's identity guard against a miniature release history.
    # Substitute only its immutable release commit; stub Node's metadata read.
    identity_guard = identity_guard.replace(f'RELEASE_COMMIT="{release_commit}"', 'RELEASE_COMMIT="$1"')
    script = '''NPM_TEST_VERSION="$2"
NPM_TEST_NAME="$3"
node() {
  case "$*" in
    *.version*) echo "$NPM_TEST_VERSION" ;;
    *.name*) echo "$NPM_TEST_NAME" ;;
    *) return 1 ;;
  esac
}
''' + identity_guard
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script, "npm-repair-gate", fixture_commit, version, name],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    if accepted:
        assert git("rev-parse", "HEAD") == fixture_commit


def test_formats_python_oracle_uses_a_minor_level_range() -> None:
    # Cross-repository owners are declared at minor granularity (docs/VERSIONING.md).
    expected = "nirs4all-formats>=0.5,<0.6"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["optional-dependencies"]["formats"] == [expected]
    assert expected in project["optional-dependencies"]["dev"]


def test_formats_vendored_web_snapshot_retains_its_exact_version() -> None:
    # The committed Web reader is built from a published Formats release tag;
    # a rebuild from an unreleased checkout must not relabel its bytes.
    formats = ROOT / "web/pkg/formats"
    web_package = json.loads((formats / "package.json").read_text(encoding="utf-8"))
    receipt = json.loads((formats / "provenance.json").read_text(encoding="utf-8"))
    assert web_package["name"] == "nirs4all-formats-wasm"
    assert web_package["version"] == receipt["version"] == "0.4.1"
    assert receipt["source_tag"] == "v0.4.1"
    assert receipt["source_commit"] == "a2a6038d8842aee0c537945497f3a757a848fadc"
    for relative, payload in receipt["files"].items():
        file = formats / relative
        assert file.stat().st_size == payload["size"]
        assert sha256(file) == payload["sha256"]


def test_json_path_normalization_handles_escaped_windows_form() -> None:
    windows_root = str(ROOT).replace("/", "\\")
    document = json.loads(json.dumps({"nested": [f"{windows_root}\\crates\\core"]}))
    normalized = normalize_source_strings(document, ROOT)
    assert normalized == {"nested": [f"{CANONICAL_SOURCE}\\crates\\core"]}
    refuse_source_path_leaks(normalized, ROOT)
    refuse_source_path_leaks(
        {"bom-ref": f"path+file://{CANONICAL_SOURCE}/bindings/python#nirs4all-io-py@0.1.12"},
        ROOT,
    )


def _browser_pkg(root: Path, version: str = "1.2.3") -> Path:
    pkg = root / "pkg"
    (pkg / "snippets" / "dep-0123" / "wasm").mkdir(parents=True)
    for name in ("nirs4all_io_wasm.js", "nirs4all_io_wasm.d.ts", "nirs4all_io_wasm_bg.wasm", "nirs4all_io_wasm_bg.wasm.d.ts"):
        (pkg / name).write_bytes(name.encode())
    (pkg / "package.json").write_text(json.dumps({"name": "nirs4all-io-wasm", "version": version}), encoding="utf-8")
    (pkg / "snippets" / "dep-0123" / "wasm" / "inline.js").write_text("export {}", encoding="utf-8")
    for ignored in (".gitignore", "README.md", "LICENSE"):
        (pkg / ignored).write_text("ignored", encoding="utf-8")
    return pkg


def _browser_receipt(pkg: Path, version: str = "1.2.3") -> dict:
    return build_receipt(
        pkg=pkg,
        version=version,
        tag="v1.2.3",
        commit="c" * 40,
        tree="t" * 40,
        tool="wasm-pack 0.15.0",
        rustc="rustc 1.96.0",
        lock_sha256="0" * 64,
        host="Linux x86_64",
        run_url="https://github.com/GBeurier/nirs4all-io/actions/runs/1",
    )


def test_browser_release_keeps_the_pinned_asset_names_and_receipt_format(tmp_path: Path) -> None:
    pkg = _browser_pkg(tmp_path)
    receipt = _browser_receipt(pkg)
    # nirs4all-web pins these exact keys, asset names and URLs.
    assert list(receipt) == [
        "schema", "owner", "version", "source_tag", "source_commit", "source_tree",
        "operation", "build", "qualification", "provenance", "files",
    ]
    assert receipt["schema"] == "nirs4all.owner-browser-release.v1"
    assert receipt["build"]["command"] == "wasm-pack build bindings/wasm --target web --release -- --locked"
    assert list(receipt["build"]) == ["tool", "target", "profile", "cargo_locked", "lock_sha256", "command", "host"]
    assert list(receipt["files"]) == [
        "nirs4all_io_wasm.js", "nirs4all_io_wasm.d.ts", "nirs4all_io_wasm_bg.wasm",
        "nirs4all_io_wasm_bg.wasm.d.ts", "package.json", "snippets/dep-0123/wasm/inline.js",
    ]
    snippet = receipt["files"]["snippets/dep-0123/wasm/inline.js"]
    assert snippet["asset"] == "nirs4all-io-browser-web-snippets__dep-0123__wasm__inline.js"
    assert snippet["url"] == (
        "https://github.com/GBeurier/nirs4all-io/releases/download/v1.2.3/"
        "nirs4all-io-browser-web-snippets__dep-0123__wasm__inline.js"
    )
    out = tmp_path / "dist"
    stage(pkg, out, receipt)
    assert sorted(path.name for path in out.iterdir()) == sorted(
        [fact["asset"] for fact in receipt["files"].values()] + [RECEIPT_NAME]
    )
    for relative, fact in receipt["files"].items():
        assert (out / fact["asset"]).read_bytes() == (pkg / relative).read_bytes()
    text = (out / RECEIPT_NAME).read_text(encoding="utf-8")
    assert text.endswith("\n}\n") and json.loads(text) == receipt


def test_browser_release_refuses_unexpected_output_and_version_drift(tmp_path: Path) -> None:
    pkg = _browser_pkg(tmp_path)
    with pytest.raises(SystemExit, match="workspace version"):
        _browser_receipt(pkg, version="1.2.4")
    (pkg / "extra.js").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="unexpected wasm-pack output: extra.js"):
        _browser_receipt(pkg)
    (pkg / "extra.js").unlink()
    (pkg / "nirs4all_io_wasm_bg.wasm").unlink()
    with pytest.raises(SystemExit, match="missing nirs4all_io_wasm_bg.wasm"):
        _browser_receipt(pkg)


def test_rust_environment_remaps_ephemeral_build_root(tmp_path: Path) -> None:
    target = tmp_path / "ephemeral-build" / "target"
    env = reproducible_rust_env(ROOT, target, {}, extra_roots=(target.parent,))
    flags = env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
    assert f"--remap-path-prefix={target.parent.resolve()}=/usr/src/nirs4all-io/build-0" in flags


def test_path_leak_scanner_descends_into_zip(tmp_path: Path) -> None:
    archive = tmp_path / "leaky.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("native.bin", f"debug={ROOT}/target/release".encode())
    with pytest.raises(ValueError, match="path leak"):
        scan_paths([archive])


def test_committed_web_wasm_has_no_checkout_paths() -> None:
    bundles = sorted((ROOT / "web" / "pkg").glob("**/*.wasm"))
    assert bundles
    scan_paths(bundles)


def test_web_wasm_rebuilds_are_locked() -> None:
    source = (ROOT / "web" / "build-wasm.sh").read_text(encoding="utf-8")
    assert source.count("--locked") == 2


def test_rust_security_gate_audits_every_lockfile() -> None:
    source = (ROOT / "scripts" / "audit_rust_locks.sh").read_text(encoding="utf-8")
    for lock_file in (
        "Cargo.lock",
        "bindings/python/Cargo.lock",
        "bindings/wasm/Cargo.lock",
        "bindings/r/Cargo.lock.rust",
    ):
        assert f'"{lock_file}"' in source
    assert 'cargo audit --deny unsound --file "${repo_root}/${lock_file}"' in source

    for workflow in ("ci.yml", "release.yml"):
        workflow_source = (ROOT / ".github" / "workflows" / workflow).read_text(
            encoding="utf-8"
        )
        assert "bash scripts/audit_rust_locks.sh" in workflow_source


def test_rust_security_gate_keeps_no_per_advisory_exceptions() -> None:
    script = (ROOT / "scripts" / "audit_rust_locks.sh").read_text(encoding="utf-8")
    assert "--ignore" not in script
    assert "--deny warnings" not in script
    assert not (ROOT / ".cargo" / "audit.toml").exists()


def test_python_candidate_version_is_development_only(tmp_path: Path) -> None:
    files = (
        "Cargo.toml",
        "Cargo.lock",
        "scripts/bump_version.sh",
        "bindings/python/Cargo.lock",
        "bindings/wasm/Cargo.lock",
        "bindings/python/Cargo.toml",
        "bindings/wasm/Cargo.toml",
        "bindings/r/configure",
        "bindings/r/Cargo.lock.rust",
        "bindings/r/DESCRIPTION",
        "src/nirs4all_io/_version.py",
        *(f"crates/{name}/Cargo.toml" for name in (
            "nirs4all-io-core", "nirs4all-io", "nirs4all-io-capi",
            "nirs4all-io-cli", "nirs4all-io-dagml",
        )),
    )
    for relative in files:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    # The R closure is covered separately; isolate the candidate-version policy.
    (tmp_path / "scripts/check_r_reduced_workspace.py").write_text("", encoding="utf-8")

    major, minor, patch = map(int, WORKSPACE_VERSION.split("."))
    candidate = f"{major}.{minor}.{patch + 1}-dev.0"
    binding = tmp_path / "bindings/python/Cargo.toml"
    current_binding = tomllib.loads(binding.read_text(encoding="utf-8"))["package"]["version"]
    binding.write_text(binding.read_text(encoding="utf-8").replace(
        f'version = "{current_binding}"', f'version = "{candidate}"', 1,
    ), encoding="utf-8")
    lock = tmp_path / "bindings/python/Cargo.lock"
    lock.write_text(lock.read_text(encoding="utf-8").replace(
        f'name = "nirs4all-io-py"\nversion = "{current_binding}"',
        f'name = "nirs4all-io-py"\nversion = "{candidate}"', 1,
    ), encoding="utf-8")

    command = [str(tmp_path / "scripts/bump_version.sh")]
    accepted = subprocess.run([*command, "--check-candidate"], capture_output=True, text=True)
    assert accepted.returncode == 0, accepted.stderr
    assert subprocess.run([*command, "--check"], capture_output=True).returncode == 1

    lock.write_text(lock.read_text(encoding="utf-8").replace(candidate, WORKSPACE_VERSION), encoding="utf-8")
    assert subprocess.run([*command, "--check-candidate"], capture_output=True).returncode == 1

    binding.write_text(binding.read_text(encoding="utf-8").replace(candidate, f"{major}.{minor}.{patch + 2}-dev.0"), encoding="utf-8")
    assert subprocess.run([*command, "--check-candidate"], capture_output=True).returncode == 1

    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "rust-security:" in release
    assert "run: scripts/bump_version.sh --check" in release


def test_source_release_removes_sbom_staging_before_clean_tree_gate() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release-source.yml").read_text(
        encoding="utf-8"
    )
    remove_index = workflow.index("rm -rf sbom-root")
    normalize_index = workflow.index("python scripts/normalize_cyclonedx.py")
    assert remove_index < normalize_index


def test_dagml_release_gate_uses_identity_and_exact_sibling() -> None:
    source = (ROOT / "tests" / "dag_ml_data" / "verify_cross_cli.sh").read_text(
        encoding="utf-8"
    )
    assert "tests/cross_binding/corpus/identity.spec.json" in source
    assert "cargo update" in source and "--precise" in source and "--offline" in source
    assert "dag-ml-data patch was not selected" in source
    assert source.count("cargo build -q --locked") == 3


def test_cyclonedx_validation_and_array_canonicalization() -> None:
    document = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "components": [{"name": "z"}, {"name": "a"}],
    }
    canonical = canonicalize_arrays(document)
    assert [item["name"] for item in canonical["components"]] == ["a", "z"]
    assert validate_cyclonedx(canonical) is canonical
    with pytest.raises(ValueError, match="bomFormat"):
        validate_cyclonedx({"components": []})


def test_cyclonedx_subject_must_be_deterministic_head_archive(tmp_path: Path) -> None:
    subject = tmp_path / "nirs4all-io-0.1.12-src.tar.gz"
    raw = tmp_path / "source.tar"
    with raw.open("wb") as stream:
        subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "archive",
                "--format=tar",
                "--prefix=nirs4all-io-0.1.12/",
                "HEAD",
            ],
            stdout=stream,
            check=True,
        )
    with subject.open("wb") as stream:
        subprocess.run(["gzip", "-9", "-n", "-c", str(raw)], stdout=stream, check=True)
    assert verify_subject(ROOT, subject)
    subject.write_bytes(subject.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="deterministic source archive"):
        verify_subject(ROOT, subject)


def test_deterministic_zip_has_fixed_metadata(tmp_path: Path) -> None:
    source = tmp_path / "pkg"
    source.mkdir()
    (source / "b.txt").write_text("b", encoding="utf-8")
    (source / "a.txt").write_text("a", encoding="utf-8")
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    write_zip(source, first, 1_700_000_000)
    write_zip(source, second, 1_700_000_000)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == ["pkg/a.txt", "pkg/b.txt"]
        assert all(not info.extra for info in archive.infolist())


def _write_fake_wheel(path: Path, *, duplicate: bool = False, version: str = BINDING_VERSION) -> None:
    dist = f"nirs4all_io-{version}.dist-info"
    members = {
        "nirs4all_io/__init__.py": b"",
        f"{dist}/METADATA": f"Metadata-Version: 2.4\nName: nirs4all-io\nVersion: {version}\n".encode(),
        f"{dist}/sboms/nirs4all_io.cdx.json": json.dumps(
            {"bomFormat": "CycloneDX", "metadata": {"path": str(ROOT)}, "specVersion": "1.6", "version": 1}
        ).encode(),
    }
    record_name = f"{dist}/RECORD"
    rows = [[name, "", ""] for name in members] + [[record_name, "", ""]]
    record = io.StringIO(newline="")
    csv.writer(record, lineterminator="\n").writerows(rows)
    members[record_name] = record.getvalue().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        if duplicate:
            archive.writestr("nirs4all_io/__init__.py", b"duplicate")


def test_wheel_normalizer_sets_commit_serial_and_record(tmp_path: Path) -> None:
    wheel = tmp_path / f"nirs4all_io-{BINDING_VERSION}-py3-none-any.whl"
    _write_fake_wheel(wheel)
    normalize_wheel(wheel, ROOT, 1_700_000_000, "a" * 40)
    with zipfile.ZipFile(wheel) as archive:
        sbom_name = next(name for name in archive.namelist() if "/sboms/" in name)
        sbom = json.loads(archive.read(sbom_name))
        assert sbom["serialNumber"].startswith("urn:uuid:")
        assert CANONICAL_SOURCE in json.dumps(sbom)
        record_name = next(name for name in archive.namelist() if name.endswith("/RECORD"))
        record_names = [row[0] for row in csv.reader(io.StringIO(archive.read(record_name).decode()))]
        assert set(record_names) == set(archive.namelist())


def test_wheel_normalizer_refuses_duplicate_members(tmp_path: Path) -> None:
    wheel = tmp_path / f"nirs4all_io-{BINDING_VERSION}-py3-none-any.whl"
    _write_fake_wheel(wheel, duplicate=True)
    with pytest.raises(SystemExit, match="duplicate"):
        normalize_wheel(wheel, ROOT, 1_700_000_000, "a" * 40)


def test_wheel_normalizer_refuses_wrong_python_binding_version(tmp_path: Path) -> None:
    wheel = tmp_path / "nirs4all_io-999.0.0-py3-none-any.whl"
    _write_fake_wheel(wheel, version="999.0.0")
    with pytest.raises(SystemExit, match="Python binding manifest"):
        normalize_wheel(wheel, ROOT, 1_700_000_000, "a" * 40)


def test_release_tag_and_receipt_fail_closed_helpers() -> None:
    verify("workflow_dispatch", "", "0.1.12")
    verify("workflow_dispatch", "v0.1.12", "0.1.12", "tag")
    verify("push", "v0.1.12", "0.1.12")
    with pytest.raises(SystemExit, match="mismatch"):
        verify("push", "v0.1.13", "0.1.12")
    with pytest.raises(SystemExit, match="mismatch"):
        verify("workflow_dispatch", "v0.1.13", "0.1.12", "tag")
    assert source_matches(
        {"source": {"commit": "c", "tree": "t", "dirty": False}},
        "c",
        "t",
    )
    assert not source_matches({"source_commit": "c", "source_tree": "t"}, "c", "t")
    status = required_artifact_status(
        [
            "nirs4all_io-0.1.12-cp311-abi3-manylinux.whl",
            "nirs4all_io-0.1.12.tar.gz",
        ]
    )
    assert status["python_wheel"] and status["python_sdist"]
    assert not status["npm_tarball"]
    assert not reproducibility_covers(
        {"artifacts": [{"path": "nirs4all_io-0.1.12.tar.gz", "byte_identical": True}]},
        {"nirs4all_io-0.1.12.tar.gz": "abc"},
    )
