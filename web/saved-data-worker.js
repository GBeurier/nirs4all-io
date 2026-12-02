// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
const HASH_SPAN_BYTES = 1024 * 1024;
const VOXEL_WORK_BYTES = 32;
const ENVI_CUBE_FORMAT = "envi-standard-cube";

const owners = Promise.all([
  import("./pkg/io/nirs4all_io_wasm.js"),
  import("./pkg/formats/nirs4all_formats_wasm.js"),
]).then(async ([io, formats]) => {
  await Promise.all([io.default(), formats.default()]);
  return { io, formats };
});

self.onmessage = async ({ data }) => {
  try {
    const { io, formats } = await owners;
    const value = await materialize(io, formats, data);
    self.postMessage({ value, version: `IO ${io.version()} · Formats ${formats.version()}` },
      measurementBuffers(value));
  } catch (error) {
    self.postMessage({ error: error?.message ?? String(error) });
  }
};

async function materialize(io, formats, { kind, text, bound, references, hyperspectralFiles, budgetBytes }) {
  if (kind === "envi" && typeof io.assembleEnviRegionRanges !== "function") {
    throw new Error("This browser build does not provide ENVI range materialization.");
  }
  if (kind === "fileImport" && typeof io.assembleFileManifest !== "function") {
    throw new Error("This browser build does not provide file-backed multimodal v2 materialization.");
  }
  const files = new Map(bound);
  const decoderFiles = new Set(hyperspectralFiles);
  const ordinary = references.filter(name => !decoderFiles.has(name))
    .map(name => [name, files.get(name)]);
  const ordinaryBytes = ordinary.reduce((total, [, file]) => total + file.size, 0);
  if (ordinaryBytes >= budgetBytes) throw new Error("Bound input files exceed the memory budget before decoding.");
  const inputFiles = await Promise.all(ordinary.map(async ([name, file]) => ({
    name, bytes: new Uint8Array(await file.arrayBuffer()),
  })));
  const maxBytes = budgetBytes - ordinaryBytes;
  let reader;
  const scenes = new Map();

  function readEnviWindow(header, payload, window, maxVoxels) {
    if (typeof formats.EnviRangeScene !== "function") {
      throw new Error("This browser build does not provide ENVI range materialization.");
    }
    const headerFile = files.get(header);
    const payloadFile = files.get(payload);
    if (!headerFile || !payloadFile) throw new Error("Bind the declared ENVI header and binary companion.");
    const scratch = Math.min(payloadFile.size, HASH_SPAN_BYTES) * 2 + headerFile.size * 3;
    const workLimit = BigInt(maxVoxels) * BigInt(VOXEL_WORK_BYTES) - BigInt(scratch);
    if (workLimit <= 0n) throw new Error("The ENVI reader exceeds the memory budget before decoding.");
    const key = JSON.stringify([header, payload]);
    let scene = scenes.get(key);
    if (!scene) {
      reader ??= new FileReaderSync();
      const headerBytes = new Uint8Array(reader.readAsArrayBuffer(headerFile));
      const companion = formats.sidecarRequirements(header, headerBytes)
        .find(requirement => requirement.format === ENVI_CUBE_FORMAT && requirement.role === "binary");
      const binaryName = payload.split("/").at(-1);
      if (!companion || ![companion.path, ...companion.alternatives].includes(binaryName)) {
        throw new Error(`The companion '${payload}' does not match the Formats declaration in '${header}'.`);
      }
      scene = new formats.EnviRangeScene(
        header, headerBytes, payload, payloadFile.size,
        (offset, length) => new Uint8Array(reader.readAsArrayBuffer(payloadFile.slice(offset, offset + length))),
      );
      scenes.set(key, scene);
    }
    const { rowStart, rowEnd, colStart, colEnd } = window;
    const shape = scene.windowShape(rowStart, rowEnd, colStart, colEnd);
    const work = shape.reduce((count, axis) => count * BigInt(axis), BigInt(VOXEL_WORK_BYTES));
    if (work > workLimit) throw new Error("The requested ENVI window exceeds the memory budget before decoding.");
    return {
      calibration: scene.calibration(),
      record: scene.readWindow(rowStart, rowEnd, colStart, colEnd),
    };
  }

  function readHyperspectral({ format, files: bindings, window }, maxVoxels) {
    switch (format) {
      case ENVI_CUBE_FORMAT:
        return readEnviWindow(bindings.header, bindings.binary, window, maxVoxels);
      default:
        throw new Error(`Unsupported hyperspectral format '${format}'.`);
    }
  }

  try {
    if (kind === "envi") return io.assembleEnviRegionRanges(text, readEnviWindow, maxBytes);
    return io.assembleFileManifest(text, inputFiles, formats.decodeMultimodalBytes, readHyperspectral, maxBytes);
  } finally {
    for (const scene of scenes.values()) scene.free();
  }
}

function measurementBuffers(value) {
  const regions = value.regions ?? value.sources.flatMap(({ payload }) => payload.regions ?? []);
  const dense = value.sources?.flatMap(({ payload }) => payload.kind === "dense" ? [payload.source] : []) ?? [];
  return [
    ...regions.flatMap(region => [region.values.buffer, region.validity.buffer]),
    ...dense.flatMap(source => [source.data.buffer, source.validity.buffer]),
  ];
}
