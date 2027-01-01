const BYTES_PER_MIB = 1024 * 1024;
const IMPORT = "nirs4all.multimodal-import.v1";
const FILE_IMPORT = "nirs4all.multimodal-import.v2";
const ENVI = "nirs4all.envi-regions.v1";
const examples = {
  packed: { document: "samples/saved-data/packed.json", files: [] },
  mixed: {
    document: "samples/saved-data/mixed/manifest.json",
    root: "samples/saved-data/mixed/",
    files: ["metadata.csv", "spectra/readings.csv", "field/readings.csv"],
  },
  mixedFiles: {
    document: "samples/saved-data/mixed-files/manifest.json",
    root: "samples/saved-data/",
    files: ["mixed-files/cohort.csv", "mixed-files/table.csv", "mixed-files/weather.csv", "envi/example.hdr", "envi/example.dat"],
  },
  envi: {
    document: "samples/saved-data/envi/regions.json",
    root: "samples/saved-data/envi/",
    files: ["example.hdr", "example.dat"],
  },
};

const byId = id => document.getElementById(id);
const editor = byId("document-text");
const openInput = byId("open-document");
const example = byId("example");
const bindings = byId("file-bindings");
const budgetOptions = byId("file-budget-options");
const budget = byId("file-budget");
const validate = byId("validate-document");
const download = byId("save-document");
const alert = byId("validation-error");
const status = byId("validation-status");
const details = byId("owner-details");
const resultPanel = byId("validation-result");
const resultText = byId("owner-result");
const summary = byId("owner-summary");
const files = new Map();
let revision = 0;
let declaration = null;
let original = null;
let accepted = null;
let owner = null;
let pendingWorker = null;

async function loadImportOwner() {
  owner ??= Promise.all([
    import("./pkg/io/nirs4all_io_wasm.js"),
    import("./pkg/formats/nirs4all_formats_wasm.js"),
  ]).then(async ([io, formats]) => {
    await Promise.all([io.default(), formats.default()]);
    return { io, formats };
  });
  return owner;
}

function documentProfile(text) {
  const parsed = JSON.parse(text);
  if (parsed?.schema === "nirs4all.dataset.v1" || parsed?.schema === "nirs4all.dataset.v2") {
    return { kind: "packed", references: [] };
  }
  if (parsed?.schema === "nirs4all.dataset.v3") {
    return { kind: "masked", references: [] };
  }
  if (parsed?.schema === ENVI) {
    const names = Array.isArray(parsed.regions) ? parsed.regions.flatMap(region => [region?.header, region?.payload]) : [];
    if (names.some(name => typeof name !== "string" || !name)) {
      throw new Error("Each ENVI region must name its header and payload.");
    }
    const references = [...new Set(names)];
    return { kind: "envi", references, hyperspectralFiles: references };
  }
  if (parsed?.schema === IMPORT) {
    // Read names for the picker. IO admits the manifest and materializes all sources.
    const names = [parsed.metadata?.file, ...(Array.isArray(parsed.sources) ? parsed.sources.map(source => source?.file) : [])];
    if (names.some(name => typeof name !== "string" || !name)) {
      throw new Error("The import manifest must name its metadata and source files.");
    }
    return { kind: "import", references: [...new Set(names)] };
  }
  if (parsed?.schema === FILE_IMPORT) {
    const sources = Array.isArray(parsed.sources) ? parsed.sources : [];
    const fileRoles = new Map();
    for (const source of sources.filter(source => source?.kind === "hyperspectral")) {
      for (const region of Array.isArray(source.regions) ? source.regions : []) {
        if (!region?.files || typeof region.files !== "object" || Array.isArray(region.files)) {
          throw new Error("Each hyperspectral region must name its files by role.");
        }
        for (const [role, name] of Object.entries(region.files)) {
          if (!fileRoles.has(name)) fileRoles.set(name, new Set());
          fileRoles.get(name).add(role);
        }
      }
    }
    const ordinary = [parsed.metadata?.file, ...sources.filter(source => source?.kind !== "hyperspectral")
      .map(source => source?.kind === "dense" ? source.declaration?.file : source?.file)];
    const names = [...ordinary, ...fileRoles.keys()];
    if (names.some(name => typeof name !== "string" || !name)) {
      throw new Error("The file-backed manifest must name its cohort and source files.");
    }
    const ordinaryNames = new Set(ordinary);
    return {
      kind: "fileImport",
      references: [...new Set(names)],
      hyperspectralFiles: [...fileRoles.keys()].filter(name => !ordinaryNames.has(name)),
      fileRoles,
    };
  }
  throw new Error("Choose a public Dataset record, an IO multimodal import manifest or an ENVI region declaration. DatasetSpec v1 opens in the named-table builder.");
}

function invalidate() {
  revision += 1;
  pendingWorker?.cancel();
  accepted = null;
  download.disabled = true;
  resultPanel.hidden = true;
  resultText.textContent = "";
  details.open = false;
  alert.hidden = true;
}

function showError(error) {
  alert.textContent = error.message || String(error);
  alert.hidden = false;
}

function refreshValidation() {
  const fileBacked = declaration?.kind === "import" || declaration?.kind === "envi"
    || declaration?.kind === "fileImport";
  const missing = declaration?.references.filter(name => !files.has(name)) ?? [];
  const invalidBudget = fileBacked && !budget.validity.valid;
  budgetOptions.hidden = !fileBacked;
  budget.setAttribute("aria-invalid", String(invalidBudget));
  validate.disabled = !declaration || missing.length > 0 || invalidBudget;
  if (!declaration) status.textContent = "Open or enter a supported JSON document.";
  else if (missing.length) status.textContent = `Bind the remaining ${missing.length} referenced file(s).`;
  else if (invalidBudget) status.textContent = `Enter a whole number from ${budget.min} to ${budget.max} MiB.`;
  else if (fileBacked) status.textContent = "Referenced files are bound. Validate them with the declaration.";
  else status.textContent = "This record embeds its values. Validate it to check alignment.";
}

function refreshBindings() {
  bindings.replaceChildren();
  for (const name of declaration?.references ?? []) {
    const line = document.createElement("li");
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "file";
    input.setAttribute("aria-label", `Bind ${name}`);
    input.addEventListener("change", () => {
      const selected = input.files[0];
      if (selected) files.set(name, selected);
      else files.delete(name);
      invalidate();
      refreshBindings();
    });
    const selected = document.createElement("span");
    selected.className = "bound-status";
    selected.textContent = files.has(name) ? `Selected: ${files.get(name).name}` : "File needed";
    const roles = declaration?.fileRoles?.get(name);
    label.append(roles?.size ? `${name} (${[...roles].join(", ")})` : name, input);
    line.append(label, selected);
    bindings.append(line);
  }
  refreshValidation();
}

function prepare() {
  invalidate();
  declaration = null;
  const text = original?.text ?? editor.value;
  if (text.trim()) {
    try { declaration = { ...documentProfile(text), text }; }
    catch (error) { showError(error); }
  }
  refreshBindings();
}

function assignSelection(input) {
  const selected = new Map();
  invalidate();
  try {
    for (const file of input.files) {
      const path = file.webkitRelativePath ? file.webkitRelativePath.slice(file.webkitRelativePath.indexOf("/") + 1) : file.name;
      if (selected.has(path)) throw new Error("Two selected files share a name. Add their folder to keep distinct relative paths.");
      selected.set(path, file);
    }
    for (const [path, file] of selected) files.set(path, file);
  } catch (error) { showError(error); }
  input.value = "";
  refreshBindings();
}

async function setDocument(readBytes, readFiles = async () => []) {
  invalidate();
  const current = revision;
  validate.disabled = true;
  status.textContent = "Opening document…";
  try {
    const [bytes, inputFiles] = await Promise.all([readBytes(), readFiles()]);
    if (current !== revision) return;
    original = { text: new TextDecoder("utf-8", { fatal: true }).decode(bytes), bytes };
    editor.value = original.text;
    files.clear();
    for (const [path, file] of inputFiles) files.set(path, file);
    prepare();
  } catch (error) {
    if (current !== revision) return;
    refreshBindings();
    showError(error);
  }
}

async function fetchExample(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`The example file "${path}" could not be opened.`);
  return response.arrayBuffer();
}

function showResult(value, version, budgetMiB) {
  summary.replaceChildren();
  const dataset = value.dataset ?? value;
  const sources = dataset.sources ?? [];
  const regions = value.regions ?? sources.flatMap(({ payload, presence }) => {
    if (payload?.kind !== "hyperspectral") return [];
    const sampleIds = dataset.cohort.sampleIds.filter((_, index) => presence[index]);
    return payload.regions.map((region, index) => ({ ...region, sampleId: sampleIds[index] }));
  });
  const counts = new Map();
  const partitionData = dataset.cohort?.partitions ?? dataset.partitions;
  const partitions = Array.isArray(partitionData) ? partitionData : partitionData?.values ?? [];
  for (const partition of partitions) {
    counts.set(partition, (counts.get(partition) ?? 0) + 1);
  }
  const rows = [
    ["Owner", version],
    ["Memory budget", budgetMiB === null ? null : `${budgetMiB} MiB`],
    ["Dataset", dataset.name ?? value.sourceId],
    ["Samples", dataset.cohort?.sampleIds.length ?? dataset.sample_ids?.length ?? dataset.sampleIds?.length ?? value.regions?.length],
    ["Partitions", [...counts].map(([name, count]) => `${name}: ${count}`).join(", ")],
    ["Sources", sources.map(source => {
      if (source.payload) {
        const label = { dense: source.payload.source?.representation, typed: "typed table",
          ragged: "variable-length time series", hyperspectral: "hyperspectral regions" }[source.payload.kind];
        return `${source.id} · ${label}`;
      }
      const shape = source.array?.shape ?? source.shape ?? [];
      const representation = source.source_kind === "ragged_series"
        ? "variable-length time series" : source.representation_id ?? source.representation;
      return `${source.name ?? source.label} · ${representation} · ${shape.join(" × ")}${source.time_unit ? ` · ${source.time_unit}` : ""}`;
    }).join(", ")],
    ["IO fingerprint", value.fingerprint],
    ["Regions", regions.map(region => `${region.sampleId} · ${region.dtype} · ${region.shape.join(" × ")}`).join(", ")],
  ];
  for (const [label, content] of rows) {
    if (content == null || content === "") continue;
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = content;
    summary.append(term, description);
  }
  resultPanel.hidden = false;
}

function validateFilesInWorker(snapshot, bound, budgetBytes) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./saved-data-worker.js", import.meta.url), { type: "module" });
    const finish = (error, value) => {
      if (pendingWorker !== task) return;
      worker.terminate();
      pendingWorker = null;
      if (error) reject(error);
      else resolve(value);
    };
    const task = { cancel: () => finish(new Error("Validation was replaced.")) };
    pendingWorker = task;
    worker.onmessage = ({ data }) => finish(data.error ? new Error(data.error) : null, data);
    worker.onerror = event => finish(new Error(event.message || "The dataset worker failed."));
    try { worker.postMessage({ ...snapshot, bound, budgetBytes }); }
    catch (error) { finish(error); }
  });
}

editor.addEventListener("input", () => { original = null; prepare(); });
budget.addEventListener("input", () => { invalidate(); refreshValidation(); });
openInput.addEventListener("change", () => {
  const selected = openInput.files[0];
  if (selected) void setDocument(() => selected.arrayBuffer());
  openInput.value = "";
});
for (const id of ["add-inputs", "add-folder"]) {
  const input = byId(id);
  input.addEventListener("change", () => assignSelection(input));
}
byId("load-example").addEventListener("click", () => {
  const selected = examples[example.value];
  void setDocument(() => fetchExample(selected.document), () => Promise.all(selected.files.map(async path => [
    path, new File([await fetchExample(selected.root + path)], path.split("/").at(-1)),
  ])));
});
validate.addEventListener("click", async () => {
  const snapshot = declaration;
  const budgetMiB = budgetOptions.hidden ? null : budget.valueAsNumber;
  const budgetBytes = budgetMiB === null ? null : budgetMiB * BYTES_PER_MIB;
  const bytes = original?.bytes ?? new TextEncoder().encode(snapshot.text);
  const bound = [...files];
  invalidate();
  const current = revision;
  validate.disabled = true;
  status.textContent = budgetMiB === null ? "Validating…" : `Validating with a ${budgetMiB} MiB memory budget…`;
  try {
    let value;
    let version;
    let ownerText;
    if (snapshot.kind === "fileImport" || snapshot.kind === "envi") {
      ({ value, version } = await validateFilesInWorker(snapshot, bound, budgetBytes));
    } else {
      const { io, formats } = await loadImportOwner();
      if (current !== revision) return;
      version = `IO ${io.version()} · Formats ${formats.version()}`;
      if (snapshot.kind === "packed") {
        if (typeof io.normalizeDataset !== "function") {
          throw new Error("This IO browser build does not provide the Dataset validator.");
        }
        value = JSON.parse(io.normalizeDataset(snapshot.text));
        version = `IO ${io.version()}`;
      } else if (snapshot.kind === "masked") {
        if (typeof io.normalizeMaskedRaggedDataset !== "function") {
          throw new Error("This IO browser build does not provide the Dataset v3 packed-measurement validator.");
        }
        ownerText = io.normalizeMaskedRaggedDataset(snapshot.text);
        value = JSON.parse(ownerText);
        version = `IO ${io.version()}`;
      } else {
        if (bound.reduce((sum, [, file]) => sum + file.size, 0) > budgetBytes) {
          throw new Error("Bound input files exceed the memory budget before decoding.");
        }
        const inputFiles = await Promise.all(bound.map(async ([name, file]) => ({
          name, bytes: new Uint8Array(await file.arrayBuffer()),
        })));
        if (current !== revision) return;
        value = io.assembleMultimodalFiles(snapshot.text, inputFiles, formats.decodeMultimodalBytes, budgetBytes);
      }
    }
    if (current !== revision) return;
    showResult(value, version, budgetMiB);
    accepted = { bytes, value, ownerText };
    status.textContent = "Validated. The download contains the exact accepted JSON.";
    download.disabled = false;
  } catch (error) {
    if (current !== revision) return;
    status.textContent = budgetMiB === null ? "Validation failed." : `Validation failed with a ${budgetMiB} MiB memory budget.`;
    showError(error);
  } finally {
    if (current === revision) validate.disabled = false;
  }
});
details.addEventListener("toggle", () => {
  if (!details.open || !accepted) return;
  resultText.textContent = accepted.ownerText ?? JSON.stringify(accepted.value, (_key, value) => {
    if (ArrayBuffer.isView(value)) return Array.from(value);
    return typeof value === "bigint" ? value.toString() : value;
  }, 2);
});
download.addEventListener("click", () => {
  if (!accepted) return;
  const url = URL.createObjectURL(new Blob([accepted.bytes], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "dataset.nirs4all.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
});
