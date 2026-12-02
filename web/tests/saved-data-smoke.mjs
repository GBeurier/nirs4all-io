import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { cp, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const source = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const root = resolve(process.env.IO_WEB_ROOT || source);
const samples = join(source, "samples/saved-data");
const ownerBinding = new URL("../../bindings/wasm/public-dataset.mjs", import.meta.url);
assert.deepEqual(await readFile(join(root, "vendor/io-public-dataset.mjs")), await readFile(ownerBinding));

const playwright = process.env.PLAYWRIGHT_MODULE || "playwright";
const { chromium } = await import(playwright.startsWith("/") ? pathToFileURL(playwright) : playwright);
const tmp = await mkdtemp(join(tmpdir(), "io-saved-data-"));
const mime = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json", ".svg": "image/svg+xml" };
const server = createServer(async (request, response) => {
  try {
    const url = new URL(request.url, "http://127.0.0.1");
    const target = resolve(root, "." + decodeURIComponent(url.pathname));
    if (!target.startsWith(root + sep)) throw new Error("Outside the web root");
    const bytes = await readFile(target);
    response.writeHead(200, { "content-type": mime[extname(target)] || "application/octet-stream" });
    response.end(bytes);
  } catch {
    response.writeHead(404);
    response.end();
  }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const url = "http://127.0.0.1:" + server.address().port + "/saved-data.html";
const errors = [];
let browser;

async function newPage() {
  const page = await browser.newPage();
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => {
    assert.equal(new URL(route.request().url()).origin, new URL(url).origin);
    assert.ok(["GET", "HEAD"].includes(route.request().method()));
    return route.continue();
  });
  await page.goto(url);
  return page;
}

const save = page => page.getByRole("button", { name: "Download validated JSON" });
const validate = page => page.getByRole("button", { name: "Validate document" });
const editor = page => page.getByLabel("Dataset JSON", { exact: true });
const memoryBudget = page => page.getByLabel("Memory budget (MiB)", { exact: true });

async function result(page) {
  await validate(page).click();
  await page.getByRole("status").filter({ hasText: "Validated." }).waitFor();
  await page.getByText("Inspect aligned values, identities and masks", { exact: true }).click();
  await page.waitForFunction(() => document.querySelector("#owner-result").textContent.length > 0);
  return JSON.parse(await page.locator("#owner-result").innerText());
}

async function download(page) {
  const [file] = await Promise.all([page.waitForEvent("download"), save(page).click()]);
  return readFile(await file.path());
}

async function loadExample(page, name) {
  await page.getByLabel("Example", { exact: true }).selectOption(name);
  await page.getByRole("button", { name: "Load example", exact: true }).click();
  await page.waitForFunction(() => !document.querySelector("#validate-document").disabled);
}

try {
  browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || "/usr/bin/google-chrome", headless: true });

  const packed = await newPage();
  await loadExample(packed, "packed");
  const edited = (await editor(packed).inputValue()).replace("Ragged readings and mixed field notes", "Reviewed ragged readings");
  await editor(packed).fill(edited);
  const first = await result(packed);
  assert.equal(await memoryBudget(packed).isVisible(), false);
  assert.equal(first.dataset.name, "Reviewed ragged readings");
  assert.deepEqual(first.dataset.sample_ids, ["a", "b", "c", "d"]);
  const [, series, observations] = first.dataset.sources;
  assert.deepEqual(series.offsets.values, [0, 1, 1, 3, 3]);
  assert.deepEqual(series.presence_mask.values, [false, false, true, false]);
  assert.deepEqual(series.time_coordinates.values, [10, 0, 1]);
  assert.equal(series.time_unit, "s");
  assert.deepEqual(series.array.values, [[1, 2], [3, 4], [5, 6]]);
  assert.deepEqual(observations.array.values, [["ash", 19, false], ["oak", 20.5, true], ["ash", null, false], ["oak", 21.5, true]]);
  assert.deepEqual(first.dataset.target_mask.values, [[true, false], [true, true], [true, true], [false, true]]);
  assert.deepEqual(await download(packed), Buffer.from(edited));
  await editor(packed).fill(edited.replace('"int64"', '"int8"'));
  assert.equal(await save(packed).isDisabled(), true);
  await validate(packed).click();
  await packed.getByRole("alert").filter({ hasText: "Ragged offsets must be an int64 sample boundary vector" }).waitFor();
  await packed.close();

  const packedReplay = await newPage();
  const original = Buffer.from("\uFEFF" + edited.replaceAll("\n", "\r\n"));
  await packedReplay.getByLabel("Open JSON").setInputFiles({ name: "packed.json", mimeType: "application/json", buffer: original });
  assert.deepEqual(await result(packedReplay), first);
  assert.deepEqual(await download(packedReplay), original);
  await packedReplay.close();

  const mixed = await newPage();
  await loadExample(mixed, "mixed");
  assert.equal(await memoryBudget(mixed).inputValue(), "64");
  const checked = await result(mixed);
  assert.deepEqual(checked.sampleIds, ["002", "001"]);
  assert.deepEqual(checked.partitions, ["test", "train"]);
  assert.deepEqual(checked.sources.map(source => source.modality), ["spectroscopy", "tabular"]);
  assert.deepEqual(checked.sources[0].axis, { kind: "wavelength", unit: "nm", values: [1100, 1000] });
  assert.deepEqual(checked.sources[0].data, [1, 3, 4, 2]);
  assert.deepEqual(checked.sources[1].data, [35, 25]);
  const manifest = await download(mixed);
  assert.deepEqual(manifest, await readFile(join(samples, "mixed/manifest.json")));
  for (const invalid of ["4096", "0", "1.5", ""]) {
    await memoryBudget(mixed).fill(invalid);
    assert.equal(await validate(mixed).isDisabled(), true);
    assert.equal(await save(mixed).isDisabled(), true);
    assert.match(await mixed.getByRole("status").innerText(), /whole number from 1 to 4095 MiB/);
  }
  await memoryBudget(mixed).fill("1");
  assert.deepEqual(await result(mixed), checked);
  assert.equal(await mixed.locator("#owner-summary").getByText("1 MiB", { exact: true }).count(), 1);
  assert.deepEqual(await download(mixed), manifest);
  await mixed.close();

  const mixedReplay = await newPage();
  await mixedReplay.getByLabel("Open JSON").setInputFiles({ name: "renamed.json", mimeType: "application/json", buffer: manifest });
  await mixedReplay.getByLabel("Bind spectra/readings.csv", { exact: true }).waitFor();
  await mixedReplay.getByLabel("Bind field/readings.csv", { exact: true }).waitFor();
  assert.equal(await validate(mixedReplay).isDisabled(), true);
  await cp(join(samples, "mixed"), join(tmp, "relocated"), { recursive: true });
  await mixedReplay.getByLabel("Add input folder", { exact: true }).setInputFiles(join(tmp, "relocated"));
  assert.deepEqual(await result(mixedReplay), checked);
  await mixedReplay.getByLabel("Bind field/readings.csv", { exact: true }).setInputFiles({
    name: "readings.csv", mimeType: "text/csv", buffer: Buffer.from("id,altitude\n001,25\n002,95\n"),
  });
  assert.equal(await save(mixedReplay).isDisabled(), true);
  const replacement = await result(mixedReplay);
  assert.deepEqual(replacement.sources[1].data, [95, 25]);
  assert.notEqual(replacement.fingerprint, checked.fingerprint);
  await mixedReplay.close();

  const envi = await newPage();
  const support = await envi.evaluate(async () => {
    const io = await import("/pkg/io/nirs4all_io_wasm.js");
    const formats = await import("/pkg/formats/nirs4all_formats_wasm.js");
    return {
      envi: typeof io.assembleEnviRegions === "function",
      masked: typeof io.normalizeMaskedRaggedDataset === "function",
      range: typeof io.assembleEnviRegionRanges === "function" && typeof formats.EnviRangeScene === "function",
      mixedFiles: typeof io.assembleFileManifest === "function",
    };
  });
  if (process.env.IO_SAVED_DATA_EXTENSIONS === "1") assert.deepEqual(support, { envi: true, masked: true, range: true, mixedFiles: true });
  await loadExample(envi, "envi");
  if (support.range) {
    const first = await result(envi);
    assert.deepEqual(first.regions.map(region => region.sampleId), ["east", "west"]);
    assert.deepEqual(first.regions[0].shape, [2, 2, 2]);
    assert.deepEqual(first.regions[0].origin, [0, 1]);
    const east = first.regions[0];
    assert.equal(east.dtype, "u16");
    const expected = Buffer.alloc(16);
    [101, 201, 102, 202, 111, 0, 112, 212].forEach((value, index) => expected.writeUInt16LE(value, index * 2));
    assert.deepEqual(east.values, [...expected]);
    assert.deepEqual(east.validity, [1, 1, 1, 1, 1, 0, 1, 1]);
    assert.deepEqual(east.rows.values, [0, 1]);
    assert.deepEqual(east.columns.values, [1, 2]);
    assert.deepEqual(east.bands.values, [450, 550]);
    assert.equal(east.bands.unit, "nm");
    const fileNames = ["example.hdr", "example.dat"];
    const fileHashes = await Promise.all(fileNames.map(async name => createHash("sha256").update(await readFile(join(samples, "envi", name))).digest("hex")));
    assert.deepEqual(east.provenance.sources.map(source => source.sha256), fileHashes);
    const declaration = await download(envi);
    assert.deepEqual(declaration, await readFile(join(samples, "envi/regions.json")));
    await envi.close();
    const replay = await newPage();
    await replay.getByLabel("Open JSON").setInputFiles({ name: "regions.json", mimeType: "application/json", buffer: declaration });
    await replay.getByLabel("Bind example.dat", { exact: true }).waitFor();
    await replay.getByLabel("Bind example.hdr", { exact: true }).setInputFiles(join(samples, "envi/example.hdr"));
    assert.equal(await validate(replay).isDisabled(), true);
    await replay.getByLabel("Bind example.dat", { exact: true }).setInputFiles(join(samples, "envi/example.dat"));
    assert.deepEqual(await result(replay), first);
    assert.deepEqual(await download(replay), declaration);
    await replay.close();

    const limited = await newPage();
    await loadExample(limited, "envi");
    const sceneRows = 131072;
    const header = (await readFile(join(samples, "envi/example.hdr"), "utf8"))
      .replace("samples = 3", "samples = 16").replace("lines = 2", `lines = ${sceneRows}`);
    const payload = Buffer.alloc(16 * sceneRows * 4);
    const original = await readFile(join(samples, "envi/example.dat"));
    original.copy(payload, 0, 0, 12);
    original.copy(payload, 16 * 4, 12);
    await limited.getByLabel("Bind example.hdr", { exact: true }).setInputFiles({
      name: "example.hdr", mimeType: "text/plain", buffer: Buffer.from(header),
    });
    await limited.getByLabel("Bind example.dat", { exact: true }).setInputFiles({
      name: "example.dat", mimeType: "application/octet-stream", buffer: payload,
    });
    await memoryBudget(limited).fill("1");
    await validate(limited).click();
    await limited.getByRole("alert").filter({
      hasText: "ENVI reader exceeds the memory budget",
    }).waitFor();
    assert.match(await limited.getByRole("status").innerText(), /failed with a 1 MiB memory budget/);
    assert.equal(await save(limited).isDisabled(), true);
    await memoryBudget(limited).fill("4");
    const expanded = await result(limited);
    assert.deepEqual(expanded.regions.map(region => region.values), first.regions.map(region => region.values));
    assert.equal(await limited.locator("#owner-summary").getByText("4 MiB", { exact: true }).count(), 1);
    assert.deepEqual(await download(limited), declaration);
    await limited.close();
  } else {
    await validate(envi).click();
    await envi.getByRole("alert").filter({ hasText: "does not provide ENVI range materialization" }).waitFor();
    assert.equal(await save(envi).isDisabled(), true);
    await envi.close();
  }

  if (support.mixedFiles) {
    const mixedFiles = await newPage();
    await loadExample(mixedFiles, "mixedFiles");
    const checked = await result(mixedFiles);
    assert.deepEqual(checked.cohort.sampleIds, ["west", "east"]);
    assert.deepEqual(checked.cohort.targets.map(({ values, validity }) => [values, validity]), [
      [[null, 12.5], [false, true]], [["low", null], [true, false]],
    ]);
    assert.deepEqual(checked.sources[0].payload.columns[0].values, ["9007199254740992", "9007199254740993"]);
    assert.deepEqual(checked.sources[1].payload.source.offsets.values, [0, 1, 4]);
    assert.deepEqual(checked.sources[1].payload.source.value_validity.values, [[true], [true], [true], [false]]);
    assert.deepEqual(checked.sources[2].presence, [false, true]);
    assert.equal(checked.sources[2].payload.kind, "hyperspectral");
    const [region] = checked.sources[2].payload.regions;
    assert.deepEqual(checked.cohort.sampleIds.filter((_, index) => checked.sources[2].presence[index]), ["east"]);
    assert.ok(!Object.hasOwn(region, "sampleId"));
    assert.equal(region.profile.dataIgnoreValue, 65535);
    assert.deepEqual(region.profile.calibration.wavelength, [450, 550]);
    assert.equal(await mixedFiles.getByText("envi/example.hdr (header)", { exact: true }).count(), 1);
    assert.equal(await mixedFiles.getByText("envi/example.dat (binary)", { exact: true }).count(), 1);
    const saved = await download(mixedFiles);
    assert.deepEqual(saved, await readFile(join(samples, "mixed-files/manifest.json")));
    await mixedFiles.close();

    const replay = await newPage();
    await replay.getByLabel("Open JSON").setInputFiles({ name: "field.json", mimeType: "application/json", buffer: saved });
    await replay.getByLabel("Bind mixed-files/cohort.csv", { exact: true }).waitFor();
    const root = join(tmp, "new-root");
    await cp(join(samples, "mixed-files"), join(root, "mixed-files"), { recursive: true });
    await cp(join(samples, "envi"), join(root, "envi"), { recursive: true });
    await replay.getByLabel("Add input folder", { exact: true }).setInputFiles(root);
    assert.deepEqual(await result(replay), checked);
    await replay.close();

    const unsupported = await newPage();
    const declared = JSON.parse(saved);
    declared.sources[2].format = "different-hyperspectral-format";
    const [declaration] = declared.sources[2].regions;
    declaration.files = { capture: declaration.files.binary, settings: declaration.files.header };
    delete declaration.window;
    await unsupported.getByLabel("Open JSON").setInputFiles({
      name: "field.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(declared)),
    });
    await unsupported.getByText("envi/example.dat (capture)", { exact: true }).waitFor();
    await unsupported.getByText("envi/example.hdr (settings)", { exact: true }).waitFor();
    await unsupported.getByLabel("Add input folder", { exact: true }).setInputFiles(root);
    await validate(unsupported).click();
    await unsupported.getByRole("alert").filter({ hasText: "Unsupported hyperspectral format" }).waitFor();
    assert.equal(await save(unsupported).isDisabled(), true);
    await unsupported.close();
  }

  const v3 = await newPage();
  const v3Path = fileURLToPath(new URL("../../tests/fixtures/public-dataset-v3-masked-ragged.json", import.meta.url));
  await v3.getByLabel("Open JSON").setInputFiles(v3Path);
  if (support.masked) {
    const checked = await result(v3);
    assert.equal(checked.schema, "nirs4all.dataset.v3");
    const [weather] = checked.dataset.sources;
    assert.deepEqual(weather.sample_ids, ["a", "b", "c"]);
    assert.deepEqual(weather.offsets.values, [0, 1, 1, 3]);
    assert.deepEqual(weather.time_coordinates.values, [12, 0.25, 1.5]);
    assert.deepEqual(weather.presence_mask.values, [true, false, true]);
    assert.deepEqual(weather.value_validity.values, [[true, false], [true, false], [false, true]]);
    assert.deepEqual(weather.array.values, [[0, 0], [3.5, 0], [0, 6.25]]);
    const v3Declaration = await download(v3);
    assert.deepEqual(v3Declaration, await readFile(v3Path));
    await v3.close();
    const v3Replay = await newPage();
    await v3Replay.getByLabel("Open JSON").setInputFiles({ name: "v3.json", mimeType: "application/json", buffer: v3Declaration });
    assert.deepEqual(await result(v3Replay), checked);
    await v3Replay.close();
  } else {
    await validate(v3).click();
    await v3.getByRole("alert").filter({ hasText: "does not provide the Dataset v3 packed-measurement validator" }).waitFor();
    assert.equal(await save(v3).isDisabled(), true);
  }
  assert.deepEqual(errors, []);
  console.log("Saved dataset document smoke passed.");
} finally {
  await browser?.close();
  await new Promise(resolve => server.close(resolve));
  await rm(tmp, { recursive: true, force: true });
}
