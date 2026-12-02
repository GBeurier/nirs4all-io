// Rebind a saved DatasetSpec to local files without running inference.
export function mountSavedSpec(panel, getOwner, showResult) {
  const declaration = panel.querySelector("[data-declaration]");
  const bindings = panel.querySelector("[data-bindings]");
  const status = panel.querySelector("[role=status]");
  const pick = panel.querySelector("[data-inputs]");
  const folder = panel.querySelector("[data-folder]");
  const assemble = panel.querySelector("button");
  let revision = 0;
  let documentText = "";
  let slots = new Map();

  function invalidate() {
    revision += 1;
    showResult(null);
    assemble.disabled = !documentText || [...slots.values()].some(slot => !slot.file);
  }

  function bound() {
    invalidate();
    const missing = [...slots].filter(([, slot]) => !slot.file).map(([name]) => name);
    status.textContent = missing.length ? `Select the files for: ${missing.join(", ")}.`
      : "All inputs are bound. Assemble to check these files against the specification.";
  }

  function assign(name, file) {
    const slot = slots.get(name);
    slot.file = file;
    slot.label.textContent = file ? `Selected: ${file.name}` : "No file selected";
  }

  async function readDeclaration() {
    const selected = declaration.files[0];
    documentText = "";
    slots = new Map();
    bindings.replaceChildren();
    invalidate();
    pick.disabled = folder.disabled = true;
    const current = revision;
    if (!selected) return;
    try {
      const owner = await getOwner();
      const raw = await selected.text();
      if (current !== revision) return;
      const parsed = JSON.parse(raw);
      if (parsed?.schema_version !== 1 || !Array.isArray(parsed.sources) || !parsed.sources.length) {
        throw new Error("Choose an exported DatasetSpec with schema_version 1 and named table sources.");
      }
      owner.validate(raw);
      const names = new Set();
      for (const source of parsed.sources) {
        for (const entry of [source, ...(source.variations || [])]) {
          for (const name of Array.isArray(entry.input) ? entry.input : [entry.input]) {
            if (typeof name !== "string" || !name) throw new Error("This reader requires named table files.");
            names.add(name);
          }
        }
      }
      for (const [field, name] of Object.entries(parsed.partitions || {})) {
        if (field.endsWith("_file") && typeof name === "string") names.add(name);
      }
      if (parsed.folds?.file) names.add(parsed.folds.file);
      for (const name of names) {
        const row = document.createElement("label");
        const label = document.createElement("span");
        const fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.setAttribute("aria-label", `Bind ${name}`);
        row.append(name, " ", fileInput, " ", label);
        bindings.append(row);
        slots.set(name, { file: null, label, input: fileInput });
        assign(name, null);
        fileInput.addEventListener("change", () => { assign(name, fileInput.files[0]); bound(); });
      }
      // Preserve exact JSON numerics and owner semantics on every replay.
      documentText = raw;
      pick.disabled = folder.disabled = false;
      bound();
    } catch (error) {
      if (current === revision) status.textContent = String(error.message || error);
    }
  }

  function bindSelection(input) {
    if (!documentText) return;
    const candidates = new Map();
    for (const file of input.files) {
      const name = file.webkitRelativePath ? file.webkitRelativePath.split("/").slice(1).join("/") : file.name;
      if (slots.has(name)) candidates.set(name, candidates.has(name) ? null : file);
    }
    for (const [name, file] of candidates) {
      slots.get(name).input.value = "";
      assign(name, file);
    }
    input.value = "";
    bound();
  }

  declaration.addEventListener("change", readDeclaration);
  pick.addEventListener("change", () => bindSelection(pick));
  folder.addEventListener("change", () => bindSelection(folder));
  assemble.addEventListener("click", async () => {
    invalidate();
    const current = revision;
    assemble.disabled = true;
    try {
      const owner = await getOwner();
      const files = await Promise.all([...slots].map(async ([name, {file}]) => ({
        name, bytes: new Uint8Array(await file.arrayBuffer()),
      })));
      if (current !== revision) return;
      const dataset = owner.assembleDataset(files, [], documentText);
      showResult(dataset);
      const counts = Object.entries(dataset.blocks).map(([part, block]) => `${part}: ${block.n_samples} rows`);
      status.textContent = `Materialized ${dataset.name} (${counts.join(", ")}).`;
    } catch (error) {
      if (current === revision) status.textContent = `Assembly failed: ${error.message || error}`;
    } finally {
      if (current === revision) assemble.disabled = false;
    }
  });

  return () => {
    declaration.value = "";
    pick.value = folder.value = "";
    readDeclaration();
    status.textContent = "";
  };
}
