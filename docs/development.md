# Development

Production assembly lives in Rust. The Python implementation in `src/nirs4all_io` is the parity oracle. Bindings adapt the owner contracts. The repository includes a contributor guide and a pull request template.

## Current references

| Subject | Reference |
| --- | --- |
| Integration seam and ownership | [API](API.md), [host adoption](REPLUG.md) |
| Dataset vocabulary and cookbook | [Dataset configurations](DATASET_CONFIGURATIONS.md) |
| Versioned wire contracts | [Versioning](VERSIONING.md) |
| Cross-language qualification | [Binding qualification](IO_XLG_QUALIFICATION.md) |
| Deferred work | [Roadmap](ROADMAP.md) |

Maintainers can find binding publication procedures in the repository at
`docs/dev/release_process.md`, and the binding capability matrix at `COMPAT.md`.
The current CI workflows and tests are the executable checks; historical green
gate notes do not certify a later release.

## Verification

Rust: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D
warnings`, `cargo test --workspace`, and `cargo build --workspace
--no-default-features`. Bindings have separate checks described in their READMEs.
Run the Python oracle with the project virtual environment; its tests must be
distinguished from tests of the published native Python binding.
