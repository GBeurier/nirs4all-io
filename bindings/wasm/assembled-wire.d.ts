// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

/**
 * Adapt native `assembled_full` JSON text or a parsed value (pyo3, CLI or
 * C ABI; `assembled_schema_version` 3) to the JS shape returned by the WASM
 * `assembleDataset` export (see `AssembledDataset` in `./types/nirs4all-io`).
 *
 * Each X and processing packet keeps its exact fields and gains a logical
 * `data` Float64Array; `y` keeps its typed `columns` and gains a row-major
 * `data` Float64Array (class codes index `y_categorical[name].categories`);
 * `weights` becomes a Float64Array. Masked cells are NaN. Every other field is
 * cloned unchanged except metadata integers outside the safe Number range,
 * which become bigint. Use the original text to preserve integer digits.
 *
 * Throws TypeError on any other schema version, a malformed packet, a masked
 * placeholder other than positive zero, a nonfinite observed value, an unsafe
 * integer shape, a row-count mismatch, a label outside its vocabulary or an
 * unsafe integral Number in already-parsed metadata.
 * Decoding only: no assembly, encoding, imputation, filtering or reordering.
 */
export function decodeAssembledFull(value: unknown): unknown;
