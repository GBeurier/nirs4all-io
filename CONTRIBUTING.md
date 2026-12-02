# Contributing to nirs4all-io

IO assigns dataset roles, interprets declared joins, binds named inputs, and
materializes axes, identities, values and masks. The Rust implementation is the
production owner. The Python implementation in `src/nirs4all_io` is an
independent reference for parity checks.

For an agent-assisted contribution, ask the agent to read the [coding agent instructions](AGENT_OPERATIONS.md).

## Where a change belongs

| Change | Entry point and evidence |
| --- | --- |
| Decode a new vendor file format | Add a reader and fixture to the Formats registry. Exercise the resulting records through IO with an axis, unit and observation ID. Record the tested Formats series. |
| Add an IO import profile | Define its accepted fields and output, then add a small example and refusal case in `crates/nirs4all-io-core/tests/multimodal_cookbook.rs`. Call the same owner operation from advertised bindings. |
| Add a representation projection | Register the adapter in DMD. The IO bridge in `crates/nirs4all-io-dagml` maps IO source semantics into DMD. Test a reordered view with a missing measurement and an observed zero. |
| Change the dataset page | Change a host component in `web/`, or the shared component in nirs4all-ui. Keep file access and downloads in the host and call IO for validation and materialization. Run the served builder smoke. |

## Verify a change

Run the tests for the changed layer, then the workspace suite before proposing a
release. Core development needs Rust and the dependencies in the checked-in
lockfile.

```sh
cargo fmt --all --check
cargo test --locked -p nirs4all-io-core --test multimodal_cookbook
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
```

For the Python oracle, install the development extras in a virtual environment,
then run a named test file such as `python -m pytest tests/test_loaders.py`. The reference-dataset
end-to-end test additionally uses the sibling nirs4all-datasets checkout.
The WASM binding guide covers the Node artifact; the page guide covers the
served browser test.

In the PR, give a minimal input, the expected data or refusal, and the commands
actually run. Identify changes to schemas, fingerprints, ABI, outputs or
accepted input. Include the license and provenance of contributed fixtures.
For browser interactions, include a screenshot or a reproducible browser test.
