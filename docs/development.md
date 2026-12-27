# Development

Production assembly lives in Rust. Language bindings expose the supported
owner operations. The independent Python implementation in `src/nirs4all_io`
is an oracle for the values that both read. It gives an `AssembledDataset`
or a `DatasetPackage`. Only the wheel fills the `SpectroDataset` of the SDK.
Use pandas 3.0 or later for this oracle. pandas 2.3.3 changes temporal
units and numeric inference in the byte fixtures. The published Rust-backed
wheel keeps its own pandas requirements in `bindings/python/pyproject.toml`.

## Current references

| Subject | Reference |
| --- | --- |
| Public API and host responsibilities | [API](API.md), [host integration](HOST_INTEGRATION.md) |
| Dataset vocabulary and cookbook | [Dataset configurations](DATASET_CONFIGURATIONS.md) |
| Versioned wire contracts | [Versioning](VERSIONING.md) |
| Cross-language qualification | [Binding qualification](IO_XLG_QUALIFICATION.md) |
| Binding operation matrix | [Compatibility](https://github.com/GBeurier/nirs4all-io/blob/main/COMPAT.md) |

## Verification

Run the workspace gates from the repository root.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --workspace --no-default-features
```

For binding changes, also run the checks in that binding's README. Test the
Python oracle (`tests`) and the native Python binding (`bindings/python/tests`)
in separate virtual environments. The tests of the wheel that fill a real
`SpectroDataset` need the current `nirs4all`, and are skipped without it.
`tests/test_parity.py` compares the wheel with the file reader of `nirs4all`
1.10.0, and is skipped with any other version. The workflow
`parity-oracle.yml` installs that version.
For documentation changes, install `docs/requirements.txt` and run
`sphinx-build -n -W --keep-going -b html docs docs/_build/html`.
