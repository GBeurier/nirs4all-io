<!-- SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later -->
# Python wheel packaging

The published wheel links the Rust IO facade and the Formats 0.4 registry with
its default feature set disabled. The facade uses Formats for typed XLSX cells,
ENVI cube admission, and the declared multimodal decoders. Install the separate
Formats wheel to decode vendor spectroscopy records from Python. The development
oracle also uses that wheel through its `formats` extra.

`maturin build` from this directory produces an `abi3-py311` wheel. The Python
import is `nirs4all_io` and the binding crate is `nirs4all-io-py`. The development
oracle is the `nirs4all-io-oracle` distribution and uses the same Python import,
so install the two distributions in separate environments.

The SpectroDataset adapter imports the `nirs4all` SDK when called with
`load(..., target="spectrodataset")`. Importing `nirs4all_io` loads neither the
SDK nor the Formats Python module.
