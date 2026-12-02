# Coding agent instructions for nirs4all-io

Use this guide to take a contribution from a fresh clone to a pull request.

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

Review the complete diff and run `git diff --check`. Make a focused English
commit. Keep private notes, agent settings, credentials, restricted fixtures
and generated builds out of the commit. Record the checks you ran, their
results and any skipped checks.

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md). State the affected
entry point, profile and owner. Include the fixture's provenance, the observed
and expected results, and any schema, ABI, fingerprint or output change.
Include an interaction test or screenshot for browser changes.

When asked to open a PR, verify the authenticated account and writable remote.
Push the topic branch to the authorized remote or fork. Set the base branch,
head branch and completed template explicitly:

```sh
gh pr create --repo GBeurier/nirs4all-io --base "$base" --head "$head" --body-file "$body_file"
```

For a fork, use `owner:branch` as the head. Return the PR URL and verification
results. Releases and deployments have their own authorization.
