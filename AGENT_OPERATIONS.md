# Developing nirs4all-io with a coding agent

This guide is for contributors using a coding agent in a local checkout. Give
the agent one materialization, binding or browser change, a small
redistributable or synthetic input and the results you expect. Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [Development](docs/development.md).
Tell the agent which hosts or profiles need to exercise the change.

## Give the agent the right context

- For dataset inference or materialization, include the relevant
  [DatasetSpec configurations](docs/DATASET_CONFIGURATIONS.md) or
  [multimodal manifest contract](docs/MULTIMODAL_IMPORT.md). Show the expected
  source order, identity, axes, units, target or validity masks, and one input
  that should produce a refusal. Keep the independent Python oracle available
  when checking Rust parity.
- For a browser change, name the affected page and interaction. Point to the
  [web guide](web/README.md) and ask the agent to trace the host component into
  IO's validation or materialization call. Keep network and local file
  access, presentation and downloads at the host. Include reopening a saved
  declaration with its named files when the change affects replay.
- For a vendor decoder or generic projection, direct the agent to the Formats
  reader or DMD adapter owner. Test the actual handoff in IO, including
  reordered observations or missing measurements where relevant.

A prompt for a builder contribution:

> Split the named interaction into a focused browser module. Follow the
> existing DatasetSpec and WASM calls. Preserve the order of file binding,
> validation and download, and keep the exported declaration byte-for-byte
> compatible. Run the served and standalone browser tests that exercise this
> path. Report the exact commands and any unavailable checks.

## Run and review the work

Use the smallest relevant test first. These examples run from the repository
root with the appropriate toolchain installed:

```sh
cargo test --locked -p nirs4all-io-core --test multimodal_cookbook
node web/make-standalone.mjs
node web/tests/standalone-smoke.mjs
```

For the served version, launch the local HTTP server and use
`N4IO_PAGE_URL` as described in the [web guide](web/README.md). Use the
workspace and binding checks in [Development](docs/development.md) when
those layers change. Review the diff and the actual test evidence before
opening the PR. Identify any changes to accepted data, schema, fingerprints
or binding contracts.

Keep personal agent instructions in ignored `AGENTS.md` or `CLAUDE.md`.
Store private plans and audit notes under ignored `docs/_private/`.
