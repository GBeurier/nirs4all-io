# Installation

`nirs4all-io` requires **Python 3.11+**.

## From PyPI

```bash
pip install nirs4all-io
```

The PyPI package is a native wheel built from the Rust core. It declares
NumPy and pandas as Python dependencies and can
resolve, infer, configure, assemble datasets, build `DatasetPackage` payload
summaries, and materialize `SpectroDataset` objects when `nirs4all` is installed.

```{note}
The wheel links the Rust Formats 0.7 registry for typed XLSX cells, ENVI
admission and native multimodal decoders. Use the separate
[`nirs4all-formats`](https://nirs4all-formats.readthedocs.io/en/latest/) Python
package to open vendor spectroscopy records directly. The development oracle's
`formats` extra installs that package for optional vendor reads and ENVI checks.
```

## Materializing a `SpectroDataset`

`nirs4all-io` has **no runtime dependency on `nirs4all`**. The only touch-point
is a lazy import of the `SpectroDataset` class when you call `load(...)` with
`target="spectrodataset"`. To get a real `SpectroDataset`, install
[`nirs4all`](https://nirs4all.readthedocs.io/en/latest/) alongside:

```bash
pip install nirs4all
```

The default `load(..., target="assembled")` returns the assembled structural
summary and needs no `nirs4all` install at all; `target="spectrodataset"` is the
only path that imports `nirs4all`.

## Development install

The repository includes an independent Python parity implementation in
`src/nirs4all_io/`. Its development distribution is `nirs4all-io-oracle`.
It shares the import name `nirs4all_io` with the native wheel. Use separate
virtual environments when testing the two distributions. Install the oracle
with development extras to run its test suite. It has no `spectrodataset`
target. Use the native wheel to fill a `SpectroDataset`.

```bash
git clone https://github.com/GBeurier/nirs4all-io
cd nirs4all-io
pip install -e ".[dev]"
```

The published Python wheel is built from `bindings/python` with
[maturin](https://www.maturin.rs/):

```bash
pip install maturin
maturin develop -m bindings/python/Cargo.toml
```
