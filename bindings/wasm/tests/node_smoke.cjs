// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
// Node smoke test for the wasm binding. Build first:
//   wasm-pack build bindings/wasm --target nodejs --out-dir pkg
// then: node bindings/wasm/tests/node_smoke.cjs
const assert = require("node:assert");
const wasm = require("../pkg/nirs4all_io_wasm.js");

// to_spec: normalize a minimal config dict into a canonical DatasetSpec.
const specJson = wasm.to_spec(
  JSON.stringify({ name: "wasm-smoke", sources: [{ id: "x", role: "features", input: "x.csv" }] })
);
assert.ok(specJson.endsWith("\n"), "canonical JSON ends with a newline");
const spec = JSON.parse(specJson);
assert.strictEqual(spec.schema_version, 1, "schema_version is 1");

// validate: the produced spec passes; a bad partition mode throws.
wasm.validate(specJson);
assert.throws(() => wasm.validate(JSON.stringify({ partitions: { by: "random" } })));

assert.match(wasm.version(), /^\d+\.\d+\.\d+/, "version looks like semver");

{
  const fixture = require("../../../tests/fixtures/delimited_identity_lexemes.json");
  const files = Object.entries(fixture.files).map(([name, text]) => ({
    name, bytes: new TextEncoder().encode(text),
  }));
  const train = wasm.assembleDataset(files, [], JSON.stringify(fixture.spec)).blocks.train;
  const metadata = Object.fromEntries(train.metadata.columns.map((column) => [column.name, column.values]));
  for (const [name, expected] of Object.entries(fixture.metadata)) {
    assert.deepStrictEqual(metadata[name], expected, name);
  }
}

// The specification of a browser has the checks of the other hosts.
{
  const files = [{ name: "x.csv", bytes: new TextEncoder().encode("1000,1100\n0.1,0.2\n0.3,0.4\n") }];
  const config = { sources: [{ id: "x", role: "features", input: "x.csv", params: { delimiter: "," } }] };
  const load = (more) => wasm.assembleDataset(files, [], JSON.stringify({ ...config, ...more }));
  assert.strictEqual(load({}).blocks.train.n_samples, 2);
  const folds = { inline: [{ train: [0], val: [1] }], column: "fold" };
  assert.throws(() => load({ folds }), /folds/);
  assert.throws(() => load({ sources: [...config.sources, ...config.sources] }), /x/);
}

// Decoded records load the default signal of Formats, here for 55 of its sample
// files. The value of each signal is its position in the record.
{
  const samples = Object.entries(require("../../../tests/fixtures/default_signals.json"));
  assert.strictEqual(samples.length, 55);
  const spec = JSON.stringify({ sources: [{ id: "s", role: "features", input: "scan" }] });
  for (const [file, { expected, records }] of samples) {
    for (const record of records) {
      Object.values(record.signals).forEach((signal, index) => { signal.values = [index]; });
    }
    const { x } = wasm.assembleDataset([], [{ source: "scan", records }], spec).blocks.train;
    assert.strictEqual(x[0].data[0], records[0].signals[expected].values[0], file);
  }
}

// Named ENVI cube bytes cannot enter the delimited reader, even if the
// payload happens to be valid CSV. File paths scope companion association.
{
  const file = (name, text) => ({ name, bytes: new TextEncoder().encode(text) });
  const data = file("cube/scene.dat", "1,2\n");
  const header = file("cube/scene.hdr", "ENVI\nfile type = ENVI Standard\nsamples = 2\nlines = 1\nbands = 2\ninterleave = bip\ndata type = 1\nbyte order = 0\n");
  const control = file("table/scene.dat", "x,y\n1,2\n3,4\n");
  const spec = JSON.stringify({ name: "test", sources: [{
    id: "x", role: "features", input: data.name, params: { has_header: false, delimiter: "," },
  }] });
  for (const files of [[data, header], [header, data]]) {
    assert.throws(() => wasm.assembleDataset(files, [], spec), /ENVI Standard cube .* unsupported as a tabular input/);
    assert.throws(() => wasm.inferFiles(files, {}), /ENVI Standard cube/);
    assert.throws(() => wasm.proposeDataset(files, [], {}), /ENVI Standard cube/);
  }
  const descriptions = wasm.describeTables([data, header, control], { params: { [control.name]: {delimiter: ","} } });
  assert.deepStrictEqual(descriptions.map((item) => item.readable), [false, false, true]);
  assert.match(descriptions[0].refusal, /use nirs4all-formats/);
  assert.deepStrictEqual(Array.from(wasm.assembleDataset([data], [], spec).blocks.train.x[0].data), [1, 2]);
}

// Replay a serialized declaration for a shared metadata/measurement file.
{
  const files = [{ name: "combined.csv", bytes: new TextEncoder().encode("id,y,m\n001,1,2\n002,2,0\n") }];
  const manifest = {
    schema: "nirs4all.multimodal-import.v1", name: "combined", caseId: "genetics",
    metadata: { file: "combined.csv", sampleId: "id", target: "y", targetUnit: "a.u." },
    sources: [{ id: "markers", label: "Markers", file: "combined.csv", profile: "numeric_csv",
      modality: "genetics", sampleId: "id", features: ["m"] }],
  };
  const replay = () => wasm.assembleMultimodalFiles(JSON.stringify(manifest), files, () => {
    throw new Error("CSV replay unexpectedly requested a decoder");
  }, 4096);
  assert.deepStrictEqual(Array.from(replay().sources[0].data), [2, 0]);
  manifest.sources[0].features = ["y"];
  assert.throws(replay, /source 'markers' in 'combined.csv'.*column 'y'.*target/);
  manifest.sources[0].features = ["m"];
  manifest.sources[0].shape = [1];
  assert.throws(replay, /source 'markers' in 'combined.csv'.*'shape'.*'numeric_csv'/);
}

// describeTables: original bytes/columns remain inspectable when NA aborts
// assembly and, even with NA kept, incompatible identities refuse the join.
{
  const files = [
    { name: "inspect-x.csv", bytes: new TextEncoder().encode("sample_id;1000\ns1;1\ns2;\n") },
    { name: "inspect-y.csv", bytes: new TextEncoder().encode("sample_id;protein\ns9;9\ns8;8\n") },
    { name: "inspect-odd.csv", bytes: new TextEncoder().encode(";a;a;batch\ns1;1;2;train\n\ns3;3;4;test\n") },
    { name: "inspect-ambiguous.csv", bytes: new TextEncoder().encode("a,b\tc\n1,2\t3\n4,5\t6\n") },
  ];
  const originals = files.map((file) => Array.from(file.bytes));
  const descriptions = wasm.describeTables(files, {
    params: { "inspect-x.csv": { na: { policy: "remove_sample" } } },
    distinct: [["inspect-y.csv", "sample_id"]],
  });
  assert.deepStrictEqual(descriptions.map((item) => item.name), files.map((file) => file.name));
  assert.ok(descriptions.slice(0, 3).every((item) => item.readable));
  assert.strictEqual(descriptions[0].n_rows, 2, "inspection retains the NA-bearing row");
  assert.strictEqual(descriptions[0].params.na.policy, "ignore");
  assert.strictEqual(descriptions[0].ignored_input_na_report.na_count, 1);
  assert.ok(!("ignored_input_na_report" in descriptions[1]), "absent report stays absent");
  assert.deepStrictEqual(descriptions[1].distinct.sample_id, ["s9", "s8"]);
  assert.deepStrictEqual(descriptions[2].columns.map((column) => column.name), ["Unnamed: 0", "a", "a.1", "batch"]);
  assert.strictEqual(descriptions[2].n_rows, 3, "physically empty observation is retained");
  assert.strictEqual(descriptions[3].readable, false);
  assert.strictEqual(descriptions[3].n_rows, null);
  assert.ok(descriptions[3].delimiter_unresolved.candidates.includes(","));
  assert.ok(descriptions[3].delimiter_unresolved.candidates.includes("\t"));
  assert.deepStrictEqual(descriptions[3].columns, []);
  const resolved = wasm.describeTables([files[3]], {
    params: { "inspect-ambiguous.csv": { delimiter: "\t" } },
  })[0];
  assert.strictEqual(resolved.readable, true);
  assert.deepStrictEqual(resolved.columns.map((column) => column.name), ["a,b", "c"]);
  const inspectionSpec = {
    sample_index: { by: "id", key: "sample_id" },
    params: { na: { policy: "abort" } },
    sources: [
      { id: "x", role: "features", input: files[0].name, key: "sample_id" },
      { id: "y", role: "targets", input: files[1].name, join: {
        to: "x", left_on: "sample_id", right_on: "sample_id", cardinality: "1:1", coverage: "complete",
      } },
    ],
  };
  assert.throws(() => wasm.assembleDataset(files.slice(0, 2), [], JSON.stringify(inspectionSpec)), /NA values detected/);
  inspectionSpec.params.na.policy = "ignore";
  assert.throws(() => wasm.assembleDataset(files.slice(0, 2), [], JSON.stringify(inspectionSpec)), /coverage 'complete'/);
  assert.deepStrictEqual(files.map((file) => Array.from(file.bytes)), originals, "input byte arrays are unchanged");
  assert.throws(() => wasm.describeTables(files, { distinct: ["bad pair"] }), /invalid describe options/);
}

// inferFiles: browser/no-fs inference from named Uint8Array files.
const plan = wasm.inferFiles(
  [
    {
      name: "combined.csv",
      bytes: new TextEncoder().encode(
        "sample_id;1000;1005;protein;batch\ns1;0.10;0.20;11.2;A\ns2;0.30;0.40;12.5;B\n"
      ),
    },
  ],
  {}
);
assert.strictEqual(plan.structure.value, "single_combined");
assert.ok(plan.resolved_spec.sources.length >= 1, "resolved spec has sources");
assert.ok(plan.columns[0].column_roles.length >= 1, "column roles were inferred");

// inferDataset: browser orchestration is implemented in Rust, not in the page.
const browserPlan = wasm.inferDataset(
  [{ name: "scan.asd", bytes: new Uint8Array([0, 1, 2, 3]) }],
  [{
    source: "scan.asd",
    format: "asd-fieldspec",
    records: [{
      signals: {
        absorbance: {
          values: [0.1, 0.2, 0.3],
          axis: { values: [1000, 1005, 1010], unit: "nm" },
        },
      },
      targets: { protein: 12.4 },
      metadata: { sample_id: "s1" },
    }],
  }],
  {}
);
assert.strictEqual(browserPlan.input.selected_inference, "decoded_records");
assert.strictEqual(browserPlan.resolved_spec.sources[0].role, "mixed");

// assembleDataset: feed inferDataset(...).resolved_spec straight back into the
// fs-free assembler. A 700-wide galactic nir.spc record (signal + metadata, no
// targets) must materialize to X whose width == the signal width (no sample_id /
// metadata leak into the features). Codex #3 regression guard.
const SIGNAL_WIDTH = 700;
const wideRecord = (sampleId) => ({
  signals: {
    signal: {
      values: Array.from({ length: SIGNAL_WIDTH }, (_, i) => i * 0.001),
      axis: {
        values: Array.from({ length: SIGNAL_WIDTH }, (_, i) => 1000 + i),
        unit: "nm",
      },
    },
  },
  metadata: { sample_id: sampleId, galactic_spc: true, galactic_spc_log: "ok" },
});
const spcRecords = [wideRecord("s1"), wideRecord("s2"), wideRecord("s3")];
const spcPlan = wasm.inferDataset(
  [{ name: "nir.spc", bytes: new Uint8Array([0, 1, 2, 3]) }],
  [{ source: "nir.spc", format: "galactic-spc", records: spcRecords }],
  {}
);
const assembled = wasm.assembleDataset(
  [],
  [{ source: "nir.spc", records: spcRecords }],
  JSON.stringify(spcPlan.resolved_spec)
);
// assembleDataset returns the full-value shape: blocks[part].x = [{data, n_rows,
// n_cols}], metadata = {n_rows, columns: [{name, values}]}.
assert.strictEqual(assembled.assembled_schema_version, 3, "assembled wire is explicitly v3");
const block = assembled.blocks.train;
assert.strictEqual(block.n_samples, 3, "three assembled samples");
assert.strictEqual(
  block.x[0].n_cols,
  SIGNAL_WIDTH,
  "feature count equals the signal width (no metadata/id leak)"
);
assert.strictEqual(
  block.feature_headers[0].length,
  SIGNAL_WIDTH,
  "feature headers count equals the signal width"
);
assert.ok(
  !block.feature_headers[0].includes("sample_id"),
  "sample_id is identity, never a feature"
);
const metaCols = (block.metadata ? block.metadata.columns : []).map((c) => c.name);
assert.ok(metaCols.includes("galactic_spc"), "metadata frame is populated");
assert.ok(metaCols.includes("sample_id"), "sample_id identity is retained as metadata");
assert.ok(!block.y, "no targets => no y");

// CSV/tabular bytes path: assembleDataset applies the same native NA policy in
// the fs-free core as the native facade and Python binding.
const assembledCsv = wasm.assembleDataset(
  [{ name: "X.csv", bytes: new TextEncoder().encode("1000;1005\n1;\n2;3\n") }],
  [],
  JSON.stringify({
    sources: [{
      id: "x",
      role: "features",
      input: "X.csv",
      params: { na: { policy: "replace", fill: { method: "value", fill_value: 7.0 } } },
    }],
  })
);
const csvBlock = assembledCsv.blocks.train;
assert.strictEqual(csvBlock.x[0].n_rows, 2, "CSV NA rows preserved");
assert.ok(csvBlock.x[0].data instanceof Float64Array, "matrix data is a Float64Array");
assert.deepStrictEqual(Array.from(csvBlock.x[0].data), [1.0, 7.0, 2.0, 3.0], "CSV NA is replaced");

// Missing values: a blank line in a single-column target file is a missing
// value (never a skipped row), crosses to JS as NaN (never null), and keeps its
// sample under every policy but remove_sample (loading is lossless).
const xyFiles = (y) => [
  { name: "Xcal.csv", bytes: new TextEncoder().encode("a;b\n1;2\n3;4\n5;6\n7;8\n") },
  { name: "Ycal.csv", bytes: new TextEncoder().encode(y) },
];
const xySpec = (policy) => JSON.stringify({
  params: { na: { policy } },
  sources: [
    { id: "x", role: "features", input: "Xcal.csv" },
    { id: "y", role: "targets", input: "Ycal.csv" },
  ],
});
const kept = wasm.assembleDataset(xyFiles("y\n0.5\n\n1.5\n2\n"), [], xySpec("ignore"));
const keptY = kept.blocks.train.y.data;
assert.ok(keptY instanceof Float64Array, "y data is a Float64Array");
assert.deepStrictEqual(Array.from(keptY), [0.5, NaN, 1.5, 2], "blank target line is NaN, not a skipped row");
assert.deepStrictEqual(kept.warnings, [], "nothing excluded under ignore");
for (const policy of ["auto", "remove_feature", "replace"]) {
  const lossless = wasm.assembleDataset(xyFiles("y\n0.5\nNA\n1.5\n2\n"), [], xySpec(policy));
  const b = lossless.blocks.train;
  assert.deepStrictEqual(b.y_headers, ["y"], `${policy}: the target column is kept`);
  assert.deepStrictEqual(Array.from(b.y.data), [0.5, NaN, 1.5, 2], `${policy}: missing target kept as NaN`);
  assert.deepStrictEqual(Array.from(b.x[0].data), [1, 2, 3, 4, 5, 6, 7, 8], `${policy}: every sample kept`);
  assert.deepStrictEqual(lossless.warnings, [], `${policy}: nothing excluded`);
}
const removed = wasm.assembleDataset(xyFiles("y\n0.5\nNA\n1.5\n2\n"), [], xySpec("remove_sample"));
assert.deepStrictEqual(Array.from(removed.blocks.train.y.data), [0.5, 1.5, 2], "remove_sample removes the sample");
assert.deepStrictEqual(Array.from(removed.blocks.train.x[0].data), [1, 2, 5, 6, 7, 8], "remove_sample: X follows");
assert.throws(() => wasm.assembleDataset(xyFiles("y\n0.5\nNA\n1.5\n2\n"), [], xySpec("abort")), /na_policy is 'abort'/);
const summaryCsv = JSON.parse(wasm.loadSummary(
  [{ name: "X.csv", bytes: new TextEncoder().encode("1000;1005\n1;\n2;3\n") }],
  [],
  JSON.stringify({
    sources: [{
      id: "x",
      role: "features",
      input: "X.csv",
      params: { na: { policy: "replace", fill: { method: "value", fill_value: 7.0 } } },
    }],
  })
));
assert.strictEqual(summaryCsv.assembled_schema_version, 3, "summary wire is explicitly v3");
assert.deepStrictEqual(summaryCsv.blocks.train.source_ids, ["x"], "summary preserves source ids");

// proposeDataset: iterative builder surface. An X/y pair sharing sample_id ->
// the proposal layer surfaces a pairing decision; confirming it as a join writes
// a SourceSpec.join and suppresses the open proposal.
const xCsv = {
  name: "Xcal.csv",
  bytes: new TextEncoder().encode(
    "sample_id;1000;1005;1010\ns1;0.1;0.2;0.3\ns2;0.2;0.3;0.4\ns3;0.3;0.4;0.5\n"
  ),
};
const yCsv = {
  name: "Ycal.csv",
  bytes: new TextEncoder().encode("sample_id;protein\ns1;11\ns2;12\ns3;13\n"),
};
const proposed = wasm.proposeDataset([xCsv, yCsv], [], {});
assert.ok(Array.isArray(proposed.proposals), "proposals is an array");
assert.ok(proposed.spec.sources.length >= 2, "X and y are both sourced");
const pairing = proposed.proposals.find((p) => p.kind === "pairing");
assert.ok(pairing, "a pairing decision is proposed");
assert.strictEqual(pairing.value.mode, "join_id", "shared sample_id => join_id");

// Confirm the pairing -> the joined source carries a join, and the open pairing
// proposal is gone (it returns as a status:'confirmed' echo instead).
const confirmed = wasm.proposeDataset([xCsv, yCsv], [], {
  confirmed: [{ kind: "pairing", target: pairing.target, value: { mode: "join_id", on: "sample_id" } }],
});
const hasJoin = confirmed.spec.sources.some((s) => s.join);
assert.ok(hasJoin, "join_id lock writes a SourceSpec.join");
const stillOpen = confirmed.proposals.some(
  (p) => p.kind === "pairing" && p.target === pairing.target && p.status === "proposed"
);
assert.ok(!stillOpen, "the confirmed pairing proposal is suppressed");

// Explicit choices reach inference before its first read; no host parsing rule.
{
  const name = "myspectra.csv";
  const text = Array.from({ length: 20 }, (_, row) =>
    `0.${String(465041 + row * 10000).padStart(7, "0")};${Array(699).fill("0.2").join(";")}\n`
  ).join("");
  const files = [{ name, bytes: new TextEncoder().encode(text) }];
  const auto = wasm.inferDataset(files, [], {});
  assert.strictEqual(auto.params[name].header_ambiguous, true);
  assert.strictEqual(auto.resolved_spec.sources[0].params.has_header, true);
  const options = { params: { has_header: true }, file_params: { [name]: { has_header: false } } };
  for (const plan of [wasm.inferDataset(files, [], options), wasm.inferFiles(files, options)]) {
    assert.strictEqual(plan.resolved_spec.sources[0].params.has_header, false);
    assert.ok(!plan.warnings.some((warning) => warning.includes("header_ambiguous")));
    const result = wasm.assembleDataset(files, [], JSON.stringify(plan.resolved_spec));
    assert.strictEqual(result.blocks.train.n_samples, 20);
    assert.strictEqual(result.blocks.train.x[0].data[0], 0.0465041);
    assert.strictEqual(result.blocks.train.x[0].data[19 * 699], 0.0655041);
  }
  const proposal = wasm.proposeDataset(files, [], options);
  assert.strictEqual(proposal.spec.sources[0].params.has_header, false);
  assert.strictEqual(wasm.assembleDataset(files, [], JSON.stringify(proposal.spec)).blocks.train.n_samples, 20);
  assert.throws(() => wasm.inferDataset(files, [], { file_params: { missing: { has_header: false } } }));
}

console.log("wasm node smoke OK");
