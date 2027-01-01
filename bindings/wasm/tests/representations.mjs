// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
// The Dataset of JavaScript takes the representations that Rust takes.
import assert from 'node:assert/strict';
import test from 'node:test';
import {Dataset, datasetContentBytes, publicSourceSchema} from '../public-dataset.mjs';

const sampleIds = ['a', 'b'];
const cube = [[[[0.1, 0.2]]], [[[0.3, 0.4]]]];
const one = (values, representation, more = {}) =>
  Dataset.fromSources({x: values}, {sampleIds, representations: {x: representation}, ...more});

test('each representation has its axes and its dtype', () => {
  const cases = [
    [['sweet', 'sour é'], 'text_raw', '<U6', ['sample']],
    [cube, 'cube_hwb', 'float64', ['sample', 'height', 'width', 'band']],
    [[[0, 1], [2, -1]], 'variant_matrix', 'int8', ['sample', 'variant']],
    [[[0.5, 1], [2, 0]], 'dosage_matrix', 'float32', ['sample', 'variant']],
  ];
  for (const [values, representation, dtype, axes] of cases) {
    const dataset = one(values, representation);
    const schema = publicSourceSchema(dataset, 'x');
    assert.deepEqual([schema.representation_id, schema.dtype, schema.axes], [representation, dtype, axes]);
    assert.deepEqual(datasetContentBytes(new Dataset(dataset.toJSON())), datasetContentBytes(dataset));
  }
});

test('the refusals are those of Rust', () => {
  assert.throws(() => one([1, 2], 'text_raw'), /dtype/);
  assert.throws(() => one([[0.5], [1]], 'variant_matrix'), /incompatible with dtype/);
  const record = one([[0], [1]], 'variant_matrix').toJSON();
  record.dataset.sources[0].array.dtype = 'float64';
  assert.throws(() => new Dataset(record), /Marker calls require int8/);
  const bands = coordinates => one(cube, 'cube_hwb', {axisCoordinates: {x: {band: coordinates}}});
  assert.equal(bands([900, 800]).record.dataset.sources[0].axis_coordinates.band[1], 800);
  assert.throws(() => bands(['red', 'nir']), /must be numeric/);
});
