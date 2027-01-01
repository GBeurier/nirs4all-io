// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const ownerModule = await import(process.argv[2] ? pathToFileURL(resolve(process.argv[2])) : new URL('../pkg/nirs4all_io_wasm.js', import.meta.url))
const io = typeof ownerModule.assembleEnviRegions === 'function' ? ownerModule : ownerModule.default
const formatsGlue = process.env.IO_FORMATS_BROWSER
  ? pathToFileURL(resolve(process.env.IO_FORMATS_BROWSER))
  : new URL('../../../web/pkg/formats/nirs4all_formats_wasm.js', import.meta.url)
const formats = await import(formatsGlue)
const wasm = readFileSync(new URL('nirs4all_formats_wasm_bg.wasm', formatsGlue))
await formats.default({ module_or_path: wasm })

const files = ['scene_a.hdr', 'scene_a.dat', 'scene_b.hdr', 'scene_b.dat'].map(name => ({
  name: `lab/${name}`,
  bytes: readFileSync(new URL(`../../../crates/nirs4all-io-dagml/tests/fixtures/cube_region/${name}`, import.meta.url)),
}))
const window = {rowStart: 1, rowEnd: 2, colStart: 1, colEnd: 3}
const recipe = {
  schema: 'nirs4all.envi-regions.v1',
  sourceId: 'cubes',
  regions: [
    {sampleId: '002', header: 'lab/scene_b.hdr', payload: 'lab/scene_b.dat', window},
    {sampleId: '001', header: 'lab/scene_a.hdr', payload: 'lab/scene_a.dat', window},
  ],
  cohort: {
    schema: 'nirs4all.dataset.v2', schema_version: 2,
    origin_ids: ['001', '002'], fold_ids: [null, null],
    dataset: {
      schema: 'nirs4all.multimodal-dataset', schema_version: 1, name: 'cubes and QA',
      sample_ids: ['001', '002'],
      sources: [{
        name: 'quality', sample_ids: ['002', '001'], representation_id: 'tabular_numeric',
        axes: ['sample', 'feature'], feature_names: ['temperature'], axis_units: {}, axis_coordinates: {},
        array: {dtype: 'float64', shape: [2, 1], values: [[17], [23]]},
      }],
      y: null, groups: null, partitions: {dtype: '<U7', shape: [2], values: ['predict', 'predict']},
    },
  },
}
const budget = 64 * 1024
const replay = (document, inputs = files, open = formats.openWithSidecars) =>
  io.assembleEnviRegions(document, inputs, open, budget)
const result = replay(JSON.stringify(recipe))
assert.equal(result.sourceId, 'cubes')
assert.equal(result.recipeJson, io.normalizeEnviRegionRecipe(result.recipeJson))
assert.deepEqual(JSON.parse(result.recipeJson).cohort.dataset.sources[0].array.values, [[23], [17]])
assert.deepEqual(result.regions.map(region => region.sampleId), ['001', '002'])
const first = result.regions[0]
assert.equal(first.dtype, 'f32')
assert.deepEqual(first.shape, [1, 2, 2])
assert.deepEqual(first.origin, [1, 1])
assert.deepEqual(first.bands.values, [710, 700])
assert.equal(first.bands.unit, 'nm')
assert.equal(first.bands.order, 'descending')
assert.deepEqual([...first.validity], [1, 0, 1, 1])
const view = new DataView(first.values.buffer, first.values.byteOffset, first.values.byteLength)
assert.equal(view.getUint32(0, true), 0)
assert.equal(view.getUint32(4, true), 0)
assert.equal(view.getUint32(8, true), 0x80000000)
assert.equal(view.getFloat32(12, true), 2.5)
assert.deepEqual(replay(result.recipeJson, [...files].reverse()), result)
assert.throws(() => replay(result.recipeJson, files.slice(1)), /missing declared file/)
const noGeometry = (name, bytes, sidecars) => formats.openWithSidecars(name, bytes, sidecars, {single_record: true})
assert.throws(() => replay(result.recipeJson, files, noGeometry), /different from the declared ENVI window/)
const wrongPair = (...args) => {
  const records = formats.openWithSidecars(...args)
  records[0].provenance.sources[1].sha256 = 'f'.repeat(64)
  return records
}
assert.throws(() => replay(result.recipeJson, files, wrongPair), /provenance does not match/)

const integerRecipe = {
  schema: 'nirs4all.envi-regions.v1',
  sourceId: 'integer_cube',
  regions: [{
    sampleId: 's1', header: 'ignored.hdr', payload: 'ignored.dat',
    window: {rowStart: 0, rowEnd: 1, colStart: 0, colEnd: 2},
  }],
}
const integerHeader = readFileSync(new URL('../../../crates/nirs4all-io/tests/fixtures/envi-integer-ignore.hdr', import.meta.url))
const [integerRegion] = replay(JSON.stringify(integerRecipe), [
  {name: 'ignored.hdr', bytes: integerHeader},
  {name: 'ignored.dat', bytes: Uint8Array.of(0, 255, 42, 7)},
]).regions
assert.equal(integerRegion.dtype, 'u8')
assert.deepEqual(integerRegion.shape, [1, 2, 2])
assert.deepEqual([...integerRegion.values], [0, 0, 42, 7])
assert.deepEqual([...integerRegion.validity], [1, 0, 1, 1])
assert.equal(integerRegion.metadata.envi.data_ignore_value, 255)
assert.deepEqual(integerRegion.metadata.envi.bbl, [1, 0])

const packed = readFileSync(new URL('../../../tests/fixtures/public-dataset-v3-masked-ragged.json', import.meta.url), 'utf8')
const normalizedPacked = io.normalizeMaskedRaggedDataset(packed)
assert.equal(io.normalizeMaskedRaggedDataset(normalizedPacked), normalizedPacked)
const series = JSON.parse(normalizedPacked).dataset.sources[0]
assert.deepEqual(series.offsets.values, [0, 1, 1, 3])
assert.deepEqual(series.value_validity.values, [[true, false], [true, false], [false, true]])
const packedComposition = replay(JSON.stringify({
  ...recipe,
  cohort: JSON.parse(packed),
  regions: [
    {...recipe.regions[1], sampleId: 'c'},
    {...recipe.regions[0], sampleId: 'a'},
    {...recipe.regions[1], sampleId: 'b'},
  ],
}))
assert.deepEqual(packedComposition.regions.map(region => region.sampleId), ['a', 'b', 'c'])
assert.deepEqual(JSON.parse(packedComposition.recipeJson).cohort, JSON.parse(normalizedPacked))
const fileManifest = (source, ids = ['001', '002']) => [{
  schema: 'nirs4all.multimodal-import.v2',
  name: 'hyperspectral bindings',
  metadata: { file: 'cohort.csv', sampleId: 'id' },
  sources: [source],
}, [{ name: 'cohort.csv', bytes: Buffer.from(['id', ...ids, ''].join('\n')) }]]

if (typeof formats.EnviRangeScene === 'function') {
  const inputs = new Map(files.map(file => [file.name, file.bytes]))
  const readEnvi = (header, payload, window, maxVoxels) => {
    const bytes = inputs.get(payload)
    const scene = new formats.EnviRangeScene(header, inputs.get(header), payload, bytes.length,
      (offset, length) => bytes.subarray(offset, offset + length))
    try {
      const bounds = [window.rowStart, window.rowEnd, window.colStart, window.colEnd]
      assert.ok(scene.windowShape(...bounds).reduce((a, b) => a * b, 1) <= maxVoxels)
      return { record: scene.readWindow(...bounds), calibration: scene.calibration() }
    } finally { scene.free() }
  }
  const ranged = io.assembleEnviRegionRanges(JSON.stringify(recipe), readEnvi, budget)
  assert.equal(ranged.recipeJson, result.recipeJson)
  for (const [region, expected] of ranged.regions.map((region, index) => [region, result.regions[index]])) {
    assert.deepEqual(region.shape, expected.shape)
    assert.deepEqual(region.values, expected.values)
    assert.deepEqual(region.validity, expected.validity)
    assert.deepEqual(region.bands, expected.bands)
    assert.equal(ranged.fileSha256[region.provenance.sources[1].path], expected.provenance.sources[1].sha256)
  }

  const [manifest, cohort] = fileManifest({
    kind: 'hyperspectral', id: 'camera', format: 'envi-standard-cube',
    regions: recipe.regions.map(({ sampleId, header, payload, window }) => ({
      sampleId, files: { header, binary: payload }, window,
    })),
  })
  const build = () => io.assembleFileManifest(JSON.stringify(manifest), cohort, formats.decodeMultimodalBytes,
    ({ format, sampleId, files, window }, maxVoxels) => {
      assert.equal(format, 'envi-standard-cube')
      assert.equal(files.header, recipe.regions.find(region => region.sampleId === sampleId).header)
      return readEnvi(files.header, files.binary, window, maxVoxels)
    }, budget)
  const built = build()
  const { presence, payload } = built.sources[0]
  assert.equal(payload.kind, 'hyperspectral')
  assert.deepEqual(built.cohort.sampleIds.filter((_, index) => presence[index]), ['001', '002'])
  assert.deepEqual(payload.regions.map(({ values }) => values), ranged.regions.map(({ values }) => values))
  assert.ok(payload.regions.every(region => !Object.hasOwn(region, 'sampleId')))
  assert.deepEqual(payload.regions[0].values, first.values)
  assert.deepEqual(payload.regions[0].profile.calibration.wavelength, [710, 700])
  assert.equal(payload.regions[0].profile.dataIgnoreValue, -9999)
  assert.ok(!Object.hasOwn(payload.regions[0], 'calibration'))
  inputs.set('lab/scene_b.dat', inputs.get('lab/scene_a.dat'))
  assert.throws(build, /repeats a binary payload/)
}

{
  const fileBindings = { capture: 'lab/measurement.bin', settings: 'lab/settings.json' }
  const inputFiles = new Map([
    [fileBindings.capture, Uint8Array.of(0xff, 0xff, 0, 0, 42, 0, 16, 0)],
    [fileBindings.settings, Buffer.from('{"unit":"reflectance"}')],
  ])
  const [manifest, cohort] = fileManifest({
    kind: 'hyperspectral', id: 'camera', format: 'synthetic-hsi',
    regions: [{ sampleId: 'plot', files: fileBindings }],
  }, ['plot'])
  const text = JSON.stringify(manifest)
  assert.deepEqual(JSON.parse(io.normalizeFileManifest(text)).sources[0].regions[0].files, fileBindings)
  const axis = (values, unit, kind) => ({ values, unit, kind, order: 'ascending' })
  const decode = (request, maxVoxels) => {
    assert.deepEqual(request, { format: 'synthetic-hsi', sampleId: 'plot', files: fileBindings })
    assert.ok(maxVoxels >= 4)
    return { region: {
      sampleId: request.sampleId,
      shape: [1, 2, 2], origin: [0, 0], dtype: 'u16',
      values: inputFiles.get(request.files.capture), validity: Uint8Array.of(1, 0, 1, 1),
      rows: axis([0], 'pixel', 'index'), columns: axis([0, 1], 'pixel', 'index'),
      bands: axis([450, 550], 'nm', 'wavelength'), metadata: {},
      profile: { calibration: { dataUnits: 'reflectance' }, dataIgnoreValue: null },
      provenance: {
        format: request.format, reader: 'synthetic-test-decoder', reader_version: '1',
        record_schema_version: '0.2.0', parsed_at_utc: null, warnings: [],
        sources: Object.entries(request.files).map(([role, path]) => ({
          role, path, archive: null, sha256: createHash('sha256').update(inputFiles.get(path)).digest('hex'),
        })),
      },
    } }
  }
  const build = (read) => io.assembleFileManifest(text, cohort, formats.decodeMultimodalBytes, read, budget)
  const result = build(decode)
  const { kind, regions: [region] } = result.sources[0].payload
  assert.equal(kind, 'hyperspectral')
  assert.ok(!Object.hasOwn(region, 'sampleId'))
  assert.deepEqual(region.values, inputFiles.get(fileBindings.capture))
  assert.deepEqual(region.validity, Uint8Array.of(1, 0, 1, 1))
  assert.equal(new DataView(region.values.buffer, region.values.byteOffset).getUint16(0, true), 65535)
  assert.deepEqual(region.profile, { calibration: { dataUnits: 'reflectance' }, dataIgnoreValue: null })
  assert.equal(result.fileSha256[fileBindings.settings], createHash('sha256').update(inputFiles.get(fileBindings.settings)).digest('hex'))
  assert.throws(() => build((...args) => {
    const result = decode(...args)
    result.region.provenance.sources[0].role = 'different_role'
    return result
  }), /provenance does not match/)
  assert.throws(() => build((...args) => {
    const result = decode(...args)
    result.region.values = Uint8Array.of(1)
    return result
  }), /length|size|shape/)
  assert.throws(() => build(() => { throw new Error('Unsupported hyperspectral format') }),
    /Unsupported hyperspectral format/)
}
console.log(`Portable ENVI source and masked ragged cohort passed with Formats ${formats.version()}`)
