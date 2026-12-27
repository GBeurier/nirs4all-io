// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
// The browser reads NumPy and MATLAB files from their bytes. The fixtures come from NumPy, SciPy
// and h5py: X is [[1, 2, 0.1], [4, 5, -0.5]] and y is [0.25, 3.5].
// Build first: wasm-pack build bindings/wasm --target nodejs --out-dir pkg
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";

const glue = process.env.IO_WASM_GLUE ?? new URL("../pkg/nirs4all_io_wasm.js", import.meta.url).pathname;
const io = createRequire(import.meta.url)(glue);
const file = (name) => ({ name, bytes: readFileSync(new URL(`./fixtures/array_files/${name}`, import.meta.url)) });
const source = (id, role, input, format) => ({ id, role, input, params: { format }, partition: "train" });
const assemble = (files, sources) => io.assembleDataset(files, [], JSON.stringify({ sources }));

for (const [name, option] of [["two.npz", "key"], ["v7.mat", "variable"], ["v73.mat", "variable"]]) {
  test(`${name} gives its two arrays`, () => {
    const targets = { ...source("y", "targets", name, { [option]: "y" }), join: { to: "x", how: "1:1" } };
    const { train } = assemble([file(name)], [source("x", "features", name, { [option]: "X" }), targets]).blocks;
    assert.deepStrictEqual([...train.x[0].data], [1, 2, 0.1, 4, 5, -0.5]);
    assert.deepStrictEqual([...train.y.data], [0.25, 3.5]);
    assert.throws(
      () => assemble([file(name)], [source("x", "features", name, {})]),
      new RegExp(`${name} holds several arrays: X, y.*'${option}'`),
    );
  });
}

test("an array of texts gives class names", () => {
  const header = "{'descr': '|S4', 'fortran_order': False, 'shape': (2,), }\n";
  const bytes = Buffer.concat([Buffer.from("\x93NUMPY\x01\x00", "latin1"), Buffer.from([header.length, 0]), Buffer.from(`${header}low\0high`)]);
  const targets = { ...source("y", "targets", "names.npy", {}), join: { to: "x", how: "1:1" } };
  const { train } = assemble([file("two.npz"), { name: "names.npy", bytes }], [source("x", "features", "two.npz", { key: "X" }), targets]).blocks;
  assert.deepStrictEqual([...train.y.data].map((code) => train.y_categorical[0].categories[code]), ["low", "high"]);
});

test("one file is a matrix of features", () => {
  const [data] = io.inferFiles([file("two.npz")], {}).resolved_spec.sources;
  assert.deepStrictEqual([data.role, data.input], ["features", "two.npz"]);
});

test("a damaged file is refused with its name", () => {
  const damaged = { name: "bad.npy", bytes: new Uint8Array([1, 2, 3]) };
  assert.throws(() => assemble([damaged], [source("x", "features", "bad.npy", {})]), /bad\.npy.*NumPy/);
});
