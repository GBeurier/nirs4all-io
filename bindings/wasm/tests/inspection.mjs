import assert from 'node:assert/strict';
import test from 'node:test';
import { Dataset } from '../public-dataset.mjs';
import { inspectDatasetRecord } from '../inspection.mjs';
const encode = value => new TextEncoder().encode(JSON.stringify(value));
const descriptor = record => ({ id: 'data', content_type: { id: record.schema, version: record.schema_version } });

test('signal preview preserves owner alignment, axes, masks, target masks and row counts', () => {
  const original = Dataset.fromSources({ nir: [[1, 2, 3], [4, 5, 6]], metadata: [[10], [20]] }, {
    sampleIds: ['b', 'a'], representations: { nir: 'signal_1d', metadata: 'tabular_numeric' },
    axisCoordinates: { nir: { wavelength: [1000, 1200, 1400] } }, axisUnits: { nir: { wavelength: 'nm' } },
    y: [5, 999], targetMask: [true, false], targetNames: ['protein'], partitions: ['train', 'test'],
  }).record;
  original.dataset.sources[0].presence_mask.values[1] = false;
  const preview = inspectDatasetRecord(encode(original), descriptor(original), { maxRows: 2 });
  assert.equal(preview.status, 'validated');
  assert.equal(preview.spectra[0].axisUnit, 'nm');
  assert.deepEqual(preview.spectra[0].axis, [1000, 1200, 1400]);
  assert.deepEqual(preview.spectra[0].series.map(row => row.id), ['b', 'a']);
  assert.deepEqual(preview.spectra[0].series[1].values, [null, null, null]);
  assert.equal(preview.tables[0].rows[1].at(-1), null);
  assert.equal(preview.spectra.length, 1, 'generic numeric tables are not relabelled as spectra');
  const limited = inspectDatasetRecord(encode(original), descriptor(original), { maxRows: 1 });
  assert.equal(limited.tables[0].rows.length, 1); assert.equal(limited.tables[0].totalRows, 2);
});
test('missing coordinates remain channel indices; invalid payloads and declared versions refuse', () => {
  const record = Dataset.fromSources({ nir: [[1, 2]] }, { sampleIds: ['x'], representations: { nir: 'signal_1d' } }).record;
  const preview = inspectDatasetRecord(encode(record), descriptor(record));
  assert.deepEqual(preview.spectra[0].axis, [0, 1]); assert.equal(preview.spectra[0].axisUnit, '');
  assert.match(preview.spectra[0].axisLabel, /Channel index/);
  assert.throws(() => inspectDatasetRecord(encode(record), { id: 'x', content_type: { id: record.schema, version: 99 } }), /differs/);
  record.dataset.sample_ids.push('duplicate-shape');
  assert.throws(() => inspectDatasetRecord(encode(record), descriptor(record)));
});
