import { $ } from "#main-page/display.js";

export const baseName = (name) => String(name || "").replace(/\\/g, "/").split("/").pop();

export const dirName = (name) => {
  const s = String(name || "").replace(/\\/g, "/");
  const i = s.lastIndexOf("/");
  return i >= 0 ? s.slice(0, i + 1) : "";
};

export const extOf = (name) => {
  const m = /\.([^.\\/]+)$/.exec(String(name || ""));
  return m ? m[1].toLowerCase() : "";
};

export function clearDrag() {
  $(".drag-veil")?.remove();
  $("#drop").classList.remove("drag");
}

export function hasDataTransferFiles(dataTransfer) {
  if (!dataTransfer) return false;
  const types = listFrom(dataTransfer.types).map((type) => String(type).toLowerCase());
  if (types.includes("files") || types.includes("application/x-moz-file")) return true;
  const items = listFrom(dataTransfer.items);
  if (items.some((item) => item?.kind === "file" || typeof item?.webkitGetAsEntry === "function")) return true;
  return listFrom(dataTransfer.files).length > 0;
}

function listFrom(value) {
  if (!value) return [];
  try {
    return Array.from(value);
  } catch (_) {
    const out = [];
    for (let i = 0; i < (value.length || 0); i++) out.push(value[i]);
    return out;
  }
}

export function browserFileName(file) {
  return String(file.relativePath || file.webkitRelativePath || file.name || "file")
    .replace(/\\/g, "/")
    .replace(/^\/+/, "");
}

export async function filesFromDataTransfer(dataTransfer) {
  const items = [...(dataTransfer?.items || [])];
  const entries = items
    .map((item) => typeof item.webkitGetAsEntry === "function" ? item.webkitGetAsEntry() : null)
    .filter(Boolean);
  if (entries.length) {
    const files = (await Promise.all(entries.map((entry) => filesFromEntry(entry)))).flat();
    if (files.length) return files;
  }
  return [...(dataTransfer?.files || [])];
}

async function filesFromEntry(entry) {
  const path = String(entry.fullPath || entry.name || "").replace(/^\/+/, "");
  if (entry.isFile) {
    return new Promise((resolve, reject) => {
      entry.file(
        (file) => resolve([withRelativePath(file, path || file.name)]),
        (err) => reject(err)
      );
    });
  }
  if (!entry.isDirectory) return [];
  const children = await readAllDirectoryEntries(entry.createReader());
  return (await Promise.all(children.map((child) => filesFromEntry(child)))).flat();
}

async function readAllDirectoryEntries(reader) {
  const out = [];
  while (true) {
    const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) return out;
    out.push(...batch);
  }
}

function withRelativePath(file, relativePath) {
  try {
    Object.defineProperty(file, "relativePath", { value: relativePath, configurable: true });
    return file;
  } catch (_) {
    return {
      name: file.name,
      size: file.size,
      lastModified: file.lastModified,
      relativePath,
      arrayBuffer: () => file.arrayBuffer(),
    };
  }
}

export async function loadSampleFiles() {
  if (typeof window !== "undefined" && window.NIRS4ALL_STANDALONE?.sampleFiles) {
    return window.NIRS4ALL_STANDALONE.sampleFiles().map((file) => ({
      name: file.name,
      size: file.bytes.byteLength,
      lastModified: 0,
      bytes: file.bytes,
    }));
  }
  const manifest = await (await fetch("./samples/manifest.json")).json();
  return Promise.all(manifest.files.map(async (entry) => {
    const bytes = new Uint8Array(await (await fetch(`./samples/${entry.name}`)).arrayBuffer());
    return { name: entry.name, size: bytes.byteLength, lastModified: 0, bytes };
  }));
}

export function asInputList(input) {
  if (Array.isArray(input)) return input.filter(Boolean);
  return input ? [input] : [];
}
