import { state } from "#main-page/state.js";
import { $, decisionLabel, esc, fmtInt, roleLabel, valueText } from "#main-page/display.js";
import { asInputList, baseName } from "#main-page/file-input.js";
import { specEditorJson } from "#main-page/spec-json.js";

export const SOURCE_ROLES = ["features", "targets", "metadata", "weights", "ignore", "mixed"];

const SOURCE_KINDS = ["table", "lookup"];

const SOURCE_MODALITIES = ["", "spectroscopy", "markers", "metadata", "image"];

const MERGE_MODES = ["", "concat_samples", "concat_features", "by_key", "none"];

export const PARTITIONS = ["", "train", "test", "val", "predict", "auto"];

const PARTITION_BY = ["", "files", "column", "index", "index_file"];

const UNKNOWN_POLICIES = ["train", "test", "drop", "error"];

const JOIN_CARDINALITIES = ["1:1", "m:1", "1:m"];

const JOIN_COVERAGE = ["complete", "warn", "drop", "error"];

export const SIGNAL_TYPES = ["auto", "absorbance", "reflectance", "reflectance%", "transmittance", "transmittance%", "log(1/R)", "log(1/T)", "kubelka-munk", "preprocessed", "unknown"];

const HEADER_UNITS = ["", "nm", "cm-1", "none", "text", "index"];

const AGGREGATE_METHODS = ["", "mean", "median", "vote", "robust_mean"];

const FOLD_FORMATS = ["auto", "csv", "json", "yaml", "txt"];

const NA_POLICIES = ["auto", "abort", "remove_sample", "remove_feature", "replace", "ignore"];

const CATEGORICAL_MODES = ["", "auto", "preserve", "none"];

const SPEC_ACCENTS = ["var(--teal)", "var(--cyan)", "var(--indigo)", "var(--amber)", "var(--green)"];

export function renderSpecForm() {
  const spec = state.spec;
  const host = $("#specForm");
  if (!spec) {
    host.innerHTML = `<div class="empty">Dataset properties appear after inference.</div>`;
    $("#validationBadge").textContent = "not validated";
    $("#validationBadge").className = "pill";
    return;
  }
  const task = spec.task_type || state.plan?.task_type?.value || "auto";
  const rawSignal = spec.signal_type || (spec.params && spec.params.signal_type) || state.plan?.signal_type?.value || "auto";
  const signal = SIGNAL_TYPES.includes(rawSignal) ? rawSignal : "auto";
  const sampleIndex = spec.sample_index || {};
  const aggregate = spec.aggregate || {};
  const partitions = spec.partitions || {};
  const folds = spec.folds || {};
  host.innerHTML = `
    <div class="spec-overview">${specOverviewItems(spec).map((item, i) => `
      <div class="spec-stat" style="--accent:${SPEC_ACCENTS[i % SPEC_ACCENTS.length]}">
        <span>${esc(item.label)}</span>
        <strong>${esc(item.value)}</strong>
        <small>${esc(item.detail)}</small>
      </div>`).join("")}
    </div>

    <section class="spec-section">
      <div class="section-title">
        <div><p class="eyebrow">DatasetSpec</p><h4>Identity</h4></div>
      </div>
      <div class="form-grid">
      ${field("Schema version", `<input name="schema_version" type="text" value="${esc(spec.schema_version ?? 1)}" />`)}
      ${field("Dataset name", `<input name="name" type="text" value="${esc(spec.name || "")}" />`)}
      ${field("Description", `<input name="description" type="text" value="${esc(spec.description || "")}" />`)}
      ${field("Task type", select("task_type", ["auto", "regression", "binary", "multiclass"], task))}
      ${field("Signal type", select("signal_type", SIGNAL_TYPES, signal))}
      ${field("Sample index", select("sample_index_by", ["row", "id"], sampleIndex.by || "row"))}
      ${field("Sample key", `<input name="sample_index_key" type="text" value="${esc(valueText(sampleIndex.key))}" />`)}
      ${field("Observation ID", `<input name="sample_observation_id" type="text" value="${esc(sampleIndex.observation_id || "")}" />`)}
      ${field("Repetition ID", `<input name="sample_repetition_id" type="text" value="${esc(sampleIndex.repetition_id || "")}" />`)}
      ${field("Group ID", `<input name="sample_group_id" type="text" value="${esc(sampleIndex.group_id || "")}" />`)}
      ${field("Derive from", `<input name="sample_derive_from" type="text" value="${esc(sampleIndex.derive?.from || "")}" />`)}
      ${field("Strip suffix", `<input name="sample_derive_pattern" type="text" value="${esc(sampleIndex.derive?.strip_suffix || "")}" />`)}
      ${field("Repetition", `<input name="repetition" type="text" value="${esc(spec.repetition || "")}" />`)}
      ${field("Aggregate method", select("aggregate_method", AGGREGATE_METHODS, aggregate.method || ""))}
      ${field("Aggregate by", `<input name="aggregate_by" type="text" value="${esc(aggregate.by || "")}" />`)}
      ${field("Exclude outliers", select("aggregate_exclude_outliers", ["false", "true"], String(Boolean(aggregate.exclude_outliers))))}
      ${field("Outlier threshold", `<input name="aggregate_outlier_threshold" type="text" value="${esc(aggregate.outlier_threshold ?? "")}" />`)}
      </div>
    </section>

    <section class="spec-section">
      <div class="section-title">
        <div><p class="eyebrow">DatasetSpec</p><h4>Partitions & folds</h4></div>
      </div>
      <div class="form-grid">
        ${field("Partition mode", select("partitions_by", PARTITION_BY, partitions.by || ""))}
        ${field("Partition column", `<input name="partitions_column" type="text" value="${esc(partitions.column || "")}" />`)}
        ${field("Unknown policy", select("partitions_unknown_policy", UNKNOWN_POLICIES, partitions.unknown_policy || "train"))}
        ${field("Train values", `<input name="partitions_train_values" type="text" value="${esc(joinValueList(partitions.train_values))}" />`)}
        ${field("Test values", `<input name="partitions_test_values" type="text" value="${esc(joinValueList(partitions.test_values))}" />`)}
        ${field("Predict values", `<input name="partitions_predict_values" type="text" value="${esc(joinValueList(partitions.predict_values))}" />`)}
        ${field("Train index/file", `<input name="partitions_train" type="text" value="${esc(valueText(partitions.train ?? partitions.train_file))}" />`)}
        ${field("Test index/file", `<input name="partitions_test" type="text" value="${esc(valueText(partitions.test ?? partitions.test_file))}" />`)}
        ${field("Predict index/file", `<input name="partitions_predict" type="text" value="${esc(valueText(partitions.predict ?? partitions.predict_file))}" />`)}
        ${field("Folds file", `<input name="folds_file" type="text" value="${esc(folds.file || "")}" />`)}
        ${field("Folds format", select("folds_format", FOLD_FORMATS, folds.format || "auto"))}
        ${field("Folds column", `<input name="folds_column" type="text" value="${esc(folds.column || "")}" />`)}
      </div>
      <div class="field wide-field">
        <label>Folds inline</label>
        <textarea name="folds_inline" spellcheck="false">${esc(jsonText(folds.inline, ""))}</textarea>
      </div>
    </section>

    <section class="spec-section">
      <div class="section-title">
        <div><p class="eyebrow">DatasetSpec</p><h4>Global loading & validation</h4></div>
      </div>
      <div class="form-grid">
        ${field("Check files", select("validation_check_file_existence", ["true", "false"], String(spec.validation?.check_file_existence !== false)))}
        ${field("Allow train only", select("validation_allow_train_only", ["true", "false"], String(spec.validation?.allow_train_only !== false)))}
        ${field("Allow test only", select("validation_allow_test_only", ["true", "false"], String(spec.validation?.allow_test_only !== false)))}
      </div>
      <div class="advanced-grid">
        <div class="field wide-field">
          <label>Conventions</label>
          <textarea name="conventions_json" spellcheck="false">${esc(jsonText(spec.conventions, ""))}</textarea>
        </div>
        <div class="field wide-field">
          <label>Global params</label>
          <textarea name="global_params_json" spellcheck="false">${esc(jsonText(spec.params, ""))}</textarea>
        </div>
      </div>
    </section>

    <section class="spec-section">
      <div class="section-title">
        <div><p class="eyebrow">DatasetSpec</p><h4>Sources</h4></div>
        <button class="secondary compact" type="button" data-add-source>Add source</button>
      </div>
      <div class="source-list" id="sourceList">${(spec.sources || []).map(sourceRow).join("")}</div>
    </section>

    <div class="field">
      <label>Canonical JSON</label>
      <textarea class="json-editor" name="json" spellcheck="false">${esc(specEditorJson(spec))}</textarea>
    </div>`;
  renderValidationBadge();
}

function sourceRow(src, i) {
  const params = src.params || {};
  return `<div class="source-row" data-source="${i}">
    <div class="source-title">
      <div>
        <strong>${esc(src.id || `source_${i + 1}`)}</strong>
        <span>${esc(roleLabel(src.role || "features"))}</span>
      </div>
      <button class="icon-btn source-remove" type="button" data-remove-source="${i}" title="Remove source" aria-label="Remove source">
        <svg viewBox="0 0 24 24"><path d="M5 12h14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
      </button>
    </div>
    <div class="source-chips">${sourceChips(src).map((chip) => `<span>${esc(chip)}</span>`).join("")}</div>
    <div class="source-fields">
      ${field("ID", `<input name="source_id" type="text" value="${esc(src.id || "")}" />`)}
      ${field("Role", select("source_role", SOURCE_ROLES, src.role || "features"))}
      ${field("Kind", select("source_kind", SOURCE_KINDS, src.kind || "table"))}
      ${field("Partition", select("source_partition", PARTITIONS, src.partition || ""))}
      ${field("Input", `<input class="wide" name="source_input" type="text" value="${esc(inputText(src.input))}" />`)}
      ${field("Key", `<input name="source_key" type="text" value="${esc(valueText(src.key))}" />`)}
      ${field("Merge", select("source_merge", MERGE_MODES, src.merge && src.merge !== "none" ? src.merge : ""))}
      ${field("Modality", select("source_modality", SOURCE_MODALITIES, src.modality || ""))}
    </div>
    <details class="source-advanced">
      <summary>Columns, joins & loading</summary>
      <div class="advanced-grid">
        ${field("Delimiter", `<input name="source_delimiter" type="text" value="${esc(params.delimiter || "")}" />`)}
        ${field("Decimal", `<input name="source_decimal" type="text" value="${esc(params.decimal_separator || params.decimal || "")}" />`)}
        ${field("Header", select("source_header", ["", "true", "false"], params.has_header == null ? "" : String(params.has_header)))}
        ${field("Header unit", select("source_header_unit", HEADER_UNITS, params.header_unit || ""))}
        ${field("Signal", select("source_signal_type", SIGNAL_TYPES, params.signal_type || ""))}
        ${field("Encoding", `<input name="source_encoding" type="text" value="${esc(params.encoding || "")}" />`)}
        ${field("NA policy", select("source_na_policy", NA_POLICIES, params.na?.policy || "auto"))}
        ${field("Categorical", select("source_categorical", CATEGORICAL_MODES, params.categorical || ""))}
        ${field("Strict columns", select("source_strict_columns", ["true", "false"], String(src.strict_columns !== false)))}
        ${field("Join left", `<input name="source_join_left" type="text" value="${esc(src.join?.left || "")}" />`)}
        ${field("Join right", `<input name="source_join_right" type="text" value="${esc(src.join?.right || "")}" />`)}
        ${field("Cardinality", select("source_join_cardinality", JOIN_CARDINALITIES, src.join?.cardinality || src.join?.how || "1:1"))}
        ${field("Coverage", select("source_join_coverage", JOIN_COVERAGE, src.join?.coverage || "complete"))}
        ${field("Left on", `<input name="source_join_left_on" type="text" value="${esc(valueText(src.join?.left_on ?? src.join?.on))}" />`)}
        ${field("Right on", `<input name="source_join_right_on" type="text" value="${esc(valueText(src.join?.right_on ?? src.join?.on))}" />`)}
        <div class="field wide-field">
          <label>Columns</label>
          <textarea name="source_columns" spellcheck="false">${esc(jsonText(src.columns, ""))}</textarea>
        </div>
        <div class="field wide-field">
          <label>Format params</label>
          <textarea name="source_format_json" spellcheck="false">${esc(jsonText(params.format, ""))}</textarea>
        </div>
        <div class="field wide-field">
          <label>Variations</label>
          <textarea name="source_variations" spellcheck="false">${esc(jsonText(src.variations, ""))}</textarea>
        </div>
      </div>
    </details>
  </div>`;
}

function field(label, control) {
  return `<div class="field"><label>${esc(label)}</label>${control}</div>`;
}

function select(name, options, value) {
  return `<select name="${name}">${options.map((opt) => `<option value="${esc(opt)}" ${String(value) === String(opt) ? "selected" : ""}>${esc(opt || "-")}</option>`).join("")}</select>`;
}

function specOverviewItems(spec) {
  const sources = spec.sources || [];
  const countRole = (role) => sources.filter((src) => src.role === role || (role === "features" && src.role === "mixed")).length;
  const partitions = [...new Set(sources.map((src) => src.partition).filter(Boolean))];
  const joins = sources.filter((src) => src.join?.right).length;
  const targetCols = sources.flatMap((src) => sourceColumnsByRole(src, "targets"));
  return [
    {
      label: "Structure",
      value: decisionLabel(state.plan?.structure?.value || "manual"),
      detail: `${fmtInt(sources.length)} sources${joins ? `, ${fmtInt(joins)} joins` : ""}`,
    },
    {
      label: "X",
      value: countRole("features") || "-",
      detail: sourceInputsForRole(sources, "features").slice(0, 2).join(", ") || "not mapped",
    },
    {
      label: "Y",
      value: countRole("targets") || targetCols.length || "-",
      detail: targetCols.slice(0, 3).join(", ") || sourceInputsForRole(sources, "targets").slice(0, 2).join(", ") || "not mapped",
    },
    {
      label: "Identity",
      value: spec.sample_index?.by || "row",
      detail: [valueText(spec.sample_index?.key), spec.sample_index?.repetition_id].filter(Boolean).join(" / ") || "row order",
    },
    {
      label: "Split",
      value: partitions.length ? partitions.join("/") : spec.partitions?.by || "-",
      detail: spec.folds ? "folds configured" : "no folds",
    },
  ];
}

function sourceInputsForRole(sources, role) {
  return sources
    .filter((src) => src.role === role || (role === "features" && src.role === "mixed"))
    .flatMap((src) => asInputList(src.input).map(baseName));
}

function sourceChips(src) {
  const chips = [];
  const inputs = asInputList(src.input).map(baseName);
  if (inputs.length) chips.push(inputs.length === 1 ? inputs[0] : `${inputs.length} files`);
  if (src.partition) chips.push(src.partition);
  if (src.key != null && valueText(src.key)) chips.push(`key ${valueText(src.key)}`);
  if (src.merge && src.merge !== "none") chips.push(src.merge);
  if (src.join?.right) chips.push(`join ${src.join.right}`);
  if (src.repetition) chips.push(`rep ${src.repetition}`);
  for (const role of ["features", "targets", "metadata", "weights"]) {
    const cols = sourceColumnsByRole(src, role);
    if (cols.length) chips.push(`${role}:${cols.slice(0, 3).join("|")}${cols.length > 3 ? "+" : ""}`);
  }
  for (const hint of sourceInferenceHint(src)) chips.push(hint);
  return chips.slice(0, 8);
}

function sourceInferenceHint(src) {
  const refs = asInputList(src.input).map((name) => new Set([name, baseName(name)]));
  const id = src.id || "";
  const hit = (state.plan?.columns || []).find((entry) => {
    const ref = String(entry.ref || "");
    return ref === id || refs.some((names) => names.has(ref) || names.has(baseName(ref)));
  });
  if (!hit) return [];
  if (hit.record_roles) {
    return Object.entries(hit.record_roles)
      .filter(([, values]) => Array.isArray(values) && values.length)
      .map(([role, values]) => `${role}:${values.slice(0, 3).join("|")}${values.length > 3 ? "+" : ""}`);
  }
  if (Array.isArray(hit.column_roles)) {
    const counts = {};
    for (const col of hit.column_roles) counts[col.role || "unknown"] = (counts[col.role || "unknown"] || 0) + 1;
    return Object.entries(counts).map(([role, count]) => `${role}:${count}`);
  }
  return [];
}

function sourceColumnsByRole(src, role) {
  const columns = src.columns;
  if (!columns) return [];
  if (Array.isArray(columns)) {
    return columns
      .filter((col) => col?.role === role)
      .flatMap((col) => selectorLabels(col.select));
  }
  if (columns && typeof columns === "object" && columns[role] != null) {
    return selectorLabels(columns[role]);
  }
  return [];
}

function selectorLabels(select) {
  if (Array.isArray(select)) return select.map((v) => String(v));
  if (typeof select === "string" || typeof select === "number") return [String(select)];
  if (select && typeof select === "object") return [JSON.stringify(select)];
  return [];
}

function inputText(input) {
  if (Array.isArray(input)) return input.join(", ");
  return valueText(input);
}

function jsonText(value, fallback = "") {
  if (value == null) return fallback;
  if (Array.isArray(value) && !value.length) return fallback;
  if (typeof value === "object" && !Array.isArray(value) && !Object.keys(value).length) return fallback;
  return JSON.stringify(value, null, 2);
}

function joinValueList(values) {
  return Array.isArray(values) ? values.map(valueText).join(", ") : "";
}

export function renderValidationBadge() {
  const badge = $("#validationBadge");
  badge.title = state.validation?.message || "";
  if (!state.validation) {
    badge.textContent = "not validated";
    badge.className = "pill";
  } else if (state.validation.ok) {
    badge.textContent = state.validation.message;
    badge.className = "pill ok";
  } else {
    badge.textContent = "invalid";
    badge.title = state.validation.message;
    badge.className = "pill err";
  }
}
