import { state } from "#main-page/state.js";
import { $$, valueText } from "#main-page/display.js";
import { defaultSpec } from "#main-page/ingest.js";

function setString(obj, key, value) {
  const text = String(value ?? "").trim();
  if (text) obj[key] = text;
  else delete obj[key];
}

function parseOptionalJson(text, label) {
  const raw = String(text || "").trim();
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch (err) {
    throw new Error(`${label}: invalid JSON (${err.message})`);
  }
}

function parseLooseValue(text) {
  const raw = String(text || "").trim();
  if (!raw) return "";
  if (/^[\[{"]/.test(raw) || /^(true|false|null|-?\d+(\.\d+)?([eE][+-]?\d+)?)$/.test(raw)) {
    try {
      return JSON.parse(raw);
    } catch (_) {
      return raw;
    }
  }
  return raw;
}

function parseValueList(text) {
  const raw = String(text || "").trim();
  if (!raw) return [];
  const parsed = raw.startsWith("[") ? parseLooseValue(raw) : null;
  if (Array.isArray(parsed)) return parsed;
  return raw.split(",").map((part) => parseLooseValue(part)).filter((v) => valueText(v) !== "");
}

export function nextSourceId(spec) {
  const ids = new Set((spec.sources || []).map((src) => src.id));
  let i = (spec.sources || []).length + 1;
  while (ids.has(`source_${i}`)) i++;
  return `source_${i}`;
}

export function specFromForm(form) {
  const spec = structuredClone(state.spec || defaultSpec());
  const schemaVersion = Number(form.elements.schema_version?.value || 1);
  if (!Number.isInteger(schemaVersion) || schemaVersion < 1) throw new Error("schema_version must be a positive integer");
  spec.schema_version = schemaVersion;
  spec.name = form.elements.name?.value || "dataset";
  setString(spec, "description", form.elements.description?.value);

  const task = form.elements.task_type?.value || "auto";
  if (task === "auto") delete spec.task_type; else spec.task_type = task;

  const signal = form.elements.signal_type?.value || "auto";
  if (signal === "auto") {
    delete spec.signal_type;
    if (spec.params) delete spec.params.signal_type;
  } else {
    spec.signal_type = signal;
  }

  spec.sample_index = sampleIndexFromForm(form);
  setString(spec, "repetition", form.elements.repetition?.value);
  applyAggregateFromForm(spec, form);
  applyPartitionsFromForm(spec, form);
  applyFoldsFromForm(spec, form);
  applyGlobalSpecFieldsFromForm(spec, form);
  spec.sources = $$(".source-row", form).map(sourceFromRow);
  return spec;
}

function sampleIndexFromForm(form) {
  const si = {};
  si.by = form.elements.sample_index_by?.value || "row";
  const keyText = form.elements.sample_index_key?.value || "";
  if (keyText.trim()) si.key = parseLooseValue(keyText);
  setString(si, "observation_id", form.elements.sample_observation_id?.value);
  setString(si, "repetition_id", form.elements.sample_repetition_id?.value);
  setString(si, "group_id", form.elements.sample_group_id?.value);
  const deriveFrom = String(form.elements.sample_derive_from?.value || "").trim();
  const derivePattern = String(form.elements.sample_derive_pattern?.value || "").trim();
  if (deriveFrom) {
    si.derive = { from: deriveFrom };
    if (derivePattern) si.derive.strip_suffix = derivePattern;
  }
  if (si.by === "id" && si.key == null) si.key = "";
  return si;
}

function applyAggregateFromForm(spec, form) {
  const method = form.elements.aggregate_method?.value || "";
  if (!method) {
    delete spec.aggregate;
    return;
  }
  const aggregate = { method };
  setString(aggregate, "by", form.elements.aggregate_by?.value);
  const exclude = form.elements.aggregate_exclude_outliers?.value === "true";
  if (exclude) {
    aggregate.exclude_outliers = true;
    const threshold = Number(form.elements.aggregate_outlier_threshold?.value);
    aggregate.outlier_threshold = Number.isFinite(threshold) ? threshold : 0.95;
  }
  spec.aggregate = aggregate;
}

function applyPartitionsFromForm(spec, form) {
  const p = {};
  setString(p, "by", form.elements.partitions_by?.value);
  setString(p, "column", form.elements.partitions_column?.value);
  const trainValues = parseValueList(form.elements.partitions_train_values?.value);
  const testValues = parseValueList(form.elements.partitions_test_values?.value);
  const predictValues = parseValueList(form.elements.partitions_predict_values?.value);
  if (trainValues.length) p.train_values = trainValues;
  if (testValues.length) p.test_values = testValues;
  if (predictValues.length) p.predict_values = predictValues;
  const unknown = form.elements.partitions_unknown_policy?.value || "train";
  if (unknown !== "train") p.unknown_policy = unknown;
  applyPartitionTarget(p, "train", form.elements.partitions_train?.value);
  applyPartitionTarget(p, "test", form.elements.partitions_test?.value);
  applyPartitionTarget(p, "predict", form.elements.partitions_predict?.value);
  if (Object.keys(p).length) spec.partitions = p; else delete spec.partitions;
}

function applyPartitionTarget(p, key, raw) {
  const text = String(raw || "").trim();
  if (!text) return;
  if (/\.([a-z0-9]+)$/i.test(text) && !text.startsWith("[") && !text.startsWith("{")) {
    p[`${key}_file`] = text;
  } else {
    p[key] = parseLooseValue(text);
  }
}

function applyFoldsFromForm(spec, form) {
  const folds = {};
  setString(folds, "file", form.elements.folds_file?.value);
  setString(folds, "column", form.elements.folds_column?.value);
  if (folds.file) folds.format = form.elements.folds_format?.value || "auto";
  const inline = parseOptionalJson(form.elements.folds_inline?.value, "folds.inline");
  if (inline != null) {
    if (!Array.isArray(inline)) throw new Error("folds.inline must be a JSON array");
    folds.inline = inline;
  }
  if (Object.keys(folds).length) spec.folds = folds; else delete spec.folds;
}

function applyGlobalSpecFieldsFromForm(spec, form) {
  const conventions = parseOptionalJson(form.elements.conventions_json?.value, "conventions");
  if (conventions != null) {
    if (!Array.isArray(conventions)) throw new Error("conventions must be a JSON array");
    spec.conventions = conventions;
  } else {
    delete spec.conventions;
  }

  const params = parseOptionalJson(form.elements.global_params_json?.value, "global params");
  if (params != null) {
    if (!params || Array.isArray(params) || typeof params !== "object") throw new Error("global params must be a JSON object");
    spec.params = params;
  } else {
    delete spec.params;
  }

  const validation = {};
  if (form.elements.validation_check_file_existence?.value === "false") validation.check_file_existence = false;
  if (form.elements.validation_allow_train_only?.value === "false") validation.allow_train_only = false;
  if (form.elements.validation_allow_test_only?.value === "false") validation.allow_test_only = false;
  if (Object.keys(validation).length) spec.validation = validation; else delete spec.validation;
}

function sourceFromRow(row, index) {
  const get = (name) => row.querySelector(`[name="${name}"]`)?.value || "";
  const src = structuredClone(state.spec?.sources?.[index] || {});
  src.id = get("source_id") || `source_${index + 1}`;
  src.role = get("source_role") || "features";
  const kind = get("source_kind") || "table";
  if (kind !== "table") src.kind = kind; else delete src.kind;
  setString(src, "modality", get("source_modality"));
  const input = parseInputList(get("source_input"));
  if (input) src.input = input; else delete src.input;
  const merge = get("source_merge");
  if (merge) src.merge = merge; else delete src.merge;
  setString(src, "partition", get("source_partition"));
  const key = get("source_key").trim();
  if (key) src.key = parseLooseValue(key); else delete src.key;
  if (get("source_strict_columns") === "false") src.strict_columns = false; else delete src.strict_columns;

  const params = sourceParamsFromRow(row, src.params);
  if (Object.keys(params).length) src.params = params; else delete src.params;

  const columns = parseOptionalJson(get("source_columns"), `source '${src.id}' columns`);
  if (columns != null) src.columns = columns; else delete src.columns;

  const join = sourceJoinFromRow(row, src.id);
  if (join) src.join = join; else delete src.join;

  const variations = parseOptionalJson(get("source_variations"), `source '${src.id}' variations`);
  if (variations != null) {
    if (!Array.isArray(variations)) throw new Error(`source '${src.id}' variations must be a JSON array`);
    src.variations = variations;
  } else delete src.variations;
  return src;
}

function sourceParamsFromRow(row, previous = {}) {
  const get = (name) => row.querySelector(`[name="${name}"]`)?.value || "";
  const params = structuredClone(previous);
  setString(params, "delimiter", get("source_delimiter"));
  setString(params, "decimal_separator", get("source_decimal"));
  const header = get("source_header");
  if (header) params.has_header = header === "true"; else delete params.has_header;
  setString(params, "header_unit", get("source_header_unit"));
  setString(params, "signal_type", get("source_signal_type"));
  setString(params, "encoding", get("source_encoding"));
  const naPolicy = get("source_na_policy");
  if (naPolicy) params.na = { ...params.na, policy: naPolicy }; else delete params.na;
  setString(params, "categorical", get("source_categorical"));
  const format = parseOptionalJson(get("source_format_json"), "params.format");
  if (format != null) {
    if (!format || Array.isArray(format) || typeof format !== "object") throw new Error("params.format must be a JSON object");
    params.format = format;
  } else delete params.format;
  return params;
}

function sourceJoinFromRow(row, sourceId) {
  const get = (name) => row.querySelector(`[name="${name}"]`)?.value || "";
  const right = get("source_join_right").trim();
  const left = get("source_join_left").trim();
  const leftOn = get("source_join_left_on").trim();
  const rightOn = get("source_join_right_on").trim();
  const any = right || left || leftOn || rightOn;
  if (!any) return null;
  if (!right) throw new Error(`source '${sourceId}' join.right is required`);
  const join = { right };
  if (left) join.left = left;
  if (leftOn) join.left_on = parseLooseValue(leftOn);
  if (rightOn) join.right_on = parseLooseValue(rightOn);
  join.cardinality = get("source_join_cardinality") || "1:1";
  join.coverage = get("source_join_coverage") || "complete";
  return join;
}

function parseInputList(text) {
  const raw = String(text || "").trim();
  if (!raw) return "";
  if (raw.startsWith("[")) return parseLooseValue(raw);
  const parts = raw.split(",").map((s) => s.trim()).filter(Boolean);
  return parts.length > 1 ? parts : parts[0] || "";
}
