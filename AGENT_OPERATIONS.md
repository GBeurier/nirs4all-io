# Coding agent instructions for nirs4all-io

Use this runbook to implement the requested change and prepare its pull
request. Start from the public files linked below. A fresh clone provides
the required project context for a standalone contribution.

## Locate the change

1. Check the branch, remotes and worktree status. Preserve existing edits.
   Work on a focused topic branch based on the requested upstream branch.
   Use `main` when the request names no other base.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and [Development](docs/development.md).
   Reproduce the existing behavior through the public operation and identify
   the document, binding and profile. Use
   [Dataset exchange](docs/DATASET_EXCHANGE.md) for the entry points and
   [the compatibility matrix](COMPAT.md) for binding support.
3. Put pure inference, validation and assembly in
   [nirs4all-io-core](crates/nirs4all-io-core/src/). Use the
   [Rust facade](crates/nirs4all-io/src/) for filesystem access and calls to
   vendor decoders. Use the [DMD bridge](crates/nirs4all-io-dagml/) for
   adapting owner data into generic representations. Formats owns vendor
   decoding. DMD owns the generic projections. DAG schedules folds and
   applies training policy.

## Implement and verify

- Preserve exact sample, observation, group, repetition and origin semantics,
  source order, axes, units, dtypes and mask conventions. Keep absent sources,
  masked values and observed zero distinct. Exercise a reordered input,
  an expected output and an actionable refusal when those cases apply.
  Keep partition handling deterministic. Check
  [Versioning](docs/VERSIONING.md) before changing any shipped signature,
  accepted input, wire value or fingerprint.
- For a new [multimodal profile](docs/MULTIMODAL_IMPORT.md), add a small
  cookbook fixture and exercise the advertised entry points. Keep file roles,
  portable names and format selection in the manifest. Use its generic
  hyperspectral source and decoder interface for new readers. Preserve typed
  cube values and per-voxel validity through the DMD bridge.
- When matching the Python reference, keep the independent oracle in
  [src/nirs4all_io](src/nirs4all_io/) separate from the published PyO3 binding.
  Exercise the intended parity case and keep goldens tied to known results.
  Preserve the SDK import boundary.
- For browser changes, follow the [web guide](web/README.md) to select the
  main builder, table builder or saved-data page. Keep file selection,
  rendering and downloads in the host. Call IO for validation and
  materialization. For the main builder, edit the corresponding module under
  `web/main-page/` and verify both HTTP and standalone HTML. For replay,
  export the validated declaration and reopen it with the original named
  files. Keep host training eligibility separate from dataset validity.

Choose the closest test from the repository root:

```sh
cargo test --locked -p nirs4all-io-core --test multimodal_cookbook
cargo test --locked -p nirs4all-io-dagml --test file_manifest
node web/make-standalone.mjs
node web/tests/standalone-smoke.mjs
node web/tests/dataset-builder-smoke.mjs
IO_SAVED_DATA_EXTENSIONS=1 node web/tests/saved-data-smoke.mjs
```

Use the relevant browser command and setup in the web guide. For a served
main-page test, set `N4IO_PAGE_URL` to the running local server. Reuse the
vendored WASM for page-only changes. When owner code or exports change,
build and test the affected binding against that code. Run the workspace
gates and applicable binding checks in [Development](docs/development.md).
Record commands, results and unavailable checks.

## Prepare and open the PR

Review the complete diff and run `git diff --check`. Commit a focused
English change. Keep agent settings, credentials, generated builds,
restricted fixtures and private notes out of the commit.

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md). State the affected
entry point, profile and owner. Include the fixture's provenance, the observed
and expected results, and any schema, ABI, fingerprint or output change.
Include an interaction test or screenshot for browser changes. When the
request includes opening a PR, verify the authenticated account and writable
remote, push the topic branch to an authorized remote or fork, and open the PR
against the requested base in `GBeurier/nirs4all-io`. Return the PR URL and
verification results.
With GitHub CLI, set the repository, base and head explicitly in
`gh pr create`. Use `owner:branch` as the head for a fork and pass the
completed template with `--body-file`.

A PR request authorizes that proposal. Release and
deployment use their own workflow and authorization.
