// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
// The dataset record of IO. Its rules are in Rust: this module only passes the values of JavaScript.
// In a browser, initialize `nirs4all_io_wasm.js` first.
import * as wasm from './pkg/nirs4all_io_wasm.js';

const finite = (_, value) => {
  if (typeof value === 'number' && !Number.isFinite(value)) throw new TypeError('The numbers of a dataset must be finite');
  return value;
};
const text = value => JSON.stringify(value instanceof Dataset ? value.toJSON() : value ?? null, finite);

/** Lengths of nested arrays. They must be rectangular. */
function shapeOf(values, shape = []) {
  if (!Array.isArray(values)) return shape;
  const inner = values.map(value => JSON.stringify(shapeOf(value)));
  if (new Set(inner).size > 1) throw new TypeError('Array shape differs from nested values');
  return [values.length, ...(inner.length ? JSON.parse(inner[0]) : [])];
}
const array = (dtype, values) => ({ dtype, shape: shapeOf(values), values });
const textType = values => `<U${Math.max(1, ...values.map(value => [...String(value)].length))}`;

export const normalizeDataset = record => JSON.parse(wasm.normalizeDataset(text(record)));

export class Dataset {
  #record;
  constructor(record) { this.#record = normalizeDataset(record); }
  get record() { return structuredClone(this.#record); }
  get sampleIds() { return [...this.#record.dataset.sample_ids]; }
  toJSON() { return this.record; }

  static fromSources(sources, options) {
    const samples = options.sampleIds ?? options.sample_ids, y = options.y ?? null;
    const request = { names: Object.keys(sources), rows: samples.length, labelled: y !== null, representations: options.representations };
    const { representations, axes, partitions: assigned } = JSON.parse(wasm.sourceDefaults(text(request)));
    const types = { tabular_mixed: 'object', sample_metadata: 'object', variant_matrix: 'int8', dosage_matrix: 'float32' };
    const records = Object.entries(sources).map(([name, values]) => {
      if (values?.source_kind === 'ragged_series') return { ...values, name };
      const representation = representations[name];
      const dtype = representation === 'text_raw' ? textType(values) : types[representation] ?? 'float64';
      return {
        name, sample_ids: samples, representation_id: representation, axes: axes[name],
        feature_names: options.featureNames?.[name] ?? null, axis_units: options.axisUnits?.[name] ?? {},
        axis_coordinates: options.axisCoordinates?.[name] ?? {}, array: array(dtype, values),
      };
    });
    // IO sorts the names of the classes, never the host.
    const classes = y === null ? [] : y.flat().filter(cell => typeof cell === 'string');
    const target = y && array(classes.length ? textType(classes) : options.taskType === 'classification' ? 'int64' : 'float64', y);
    const partitions = options.partitions ?? assigned;
    const version = options.targetMask || records.some(source => source.source_kind === 'ragged_series') ? 2 : 1;
    const dataset = {
      schema: 'nirs4all.multimodal-dataset', schema_version: 1, name: options.name ?? 'multimodal', sample_ids: samples,
      source_alignment: options.sourceAlignment ?? 'strict', sources: records, y: target, target_names: options.targetNames,
      target_mask: options.targetMask ? array('bool', options.targetMask) : null, task_type: options.taskType ?? null,
      groups: options.groups ? array('object', options.groups) : null, partitions: array(textType(partitions), partitions),
      independent_unit_ids: options.independentUnitIds, repetition_ids: options.repetitionIds, metadata: options.metadata,
    };
    return new Dataset({
      schema: `nirs4all.dataset.v${version}`, schema_version: version, dataset,
      origin_ids: options.originIds ?? samples, fold_ids: options.foldIds ?? samples.map(() => null),
    });
  }

  #arrays(source, vector, masked) {
    const { origin_ids, fold_ids } = this.record;
    return { ...JSON.parse(wasm.matrixArrays(text(this.#record), source, vector, masked)), origin_ids, fold_ids };
  }
  toMatrixRegression(source) { return this.#arrays(source, false, false); }
  toMaskedMatrixRegression(source) { return this.#arrays(source, false, true); }
  toDenseRegression(source) { return this.#arrays(source, true, false); }
}

export const dataset = (value, options = {}) => value instanceof Dataset ? value
  : options.sampleIds || options.sample_ids ? Dataset.fromSources(value, options) : new Dataset(value);

export const publicSourceSchema = (value, source) => JSON.parse(wasm.publicSourceSchema(text(value), source));
export const canonicalSourceSchema = schema => JSON.parse(wasm.canonicalSourceSchema(text(schema)));
export const compatibleSchemas = (current, saved) => JSON.parse(wasm.compatibleSourceSchemas(text(current), text(saved)));
export const u07Sources = value => JSON.parse(wasm.u07Sources(text(value)));
export const multimodalRuntimeInput = value => JSON.parse(wasm.multimodalRuntimeInput(text(value)));
export const projectedMatrixDataset = (value, projections) =>
  JSON.parse(wasm.projectedMatrixDataset(text(value), text(projections)));
export const datasetContentBytes = value => wasm.datasetContentBytes(text(value));
export const canonicalContentBytes = value => wasm.canonicalContentBytes(text(value));
export const metadataNumber = value => wasm.metadataNumber(text(value));
