// GGUF weight decoding adapted from Ollama TypeScript. See NOTICE.
import { openSync, closeSync, statSync } from 'node:fs';
import { endianness } from 'node:os';
import { allocateWeights, decode, layouts } from './weights.js';
import { inspectGGUF, readInto, type Header } from './gguf.js';
import { inspectSafeTensors } from './safetensors.js';

export function inspectModel(path: string): Header {
  return path.endsWith('.safetensors') || statSync(path).isDirectory()
    ? inspectSafeTensors(path)
    : inspectGGUF(path);
}

export function loadWeights(
  path: string,
  maxBytes: number,
  shared = false,
  groups?: (names: IterableIterator<string>) => Iterable<string[]>,
) {
  let fd: number | undefined;
  let current: string | undefined;
  try {
    const { metadata, tensors, parameters } = inspectModel(path);
    if (parameters * 4 > maxBytes) throw Error('Model exceeds the decoded weight memory limit');
    const weights = new Map<string, Float32Array>();
    // Decode each group straight into one backing store, in logical row
    // order even when the source tensors use different quantization formats.
    const packed = new Map<string, Float32Array>();
    for (const names of groups?.(tensors.keys()) ?? []) {
      const lengths = names.map((name) => {
        const tensor = tensors.get(name);
        if (!tensor) throw Error('Missing or incompatible tensor ' + name);
        return tensor.shape.reduce((a, b) => a * b, 1);
      });
      const buffer = allocateWeights(
        lengths.reduce((a, b) => a + b, 0),
        shared,
      );
      packed.set(names[0], buffer);
      let offset = 0;
      for (const [i, name] of names.entries()) {
        weights.set(name, buffer.subarray(offset, offset + lengths[i]));
        offset += lengths[i];
      }
    }
    // Reuse one staging buffer across tensors. Each chunk ends on a GGML
    // block boundary, even for formats with a non-power-of-two stride.
    const scratch = Buffer.allocUnsafe(Math.min(1024 ** 2, parameters * 4));
    for (const t of tensors.values()) {
      const file = t.file ?? path;
      if (fd === undefined || file !== current) {
        if (fd !== undefined) closeSync(fd);
        fd = undefined;
        fd = openSync(file, 'r');
        current = file;
      }
      const [block, stride] = layouts.get(t.type)!;
      const output = weights.get(t.name) ?? allocateWeights((t.bytes / stride) * block, shared);
      if (t.type === 0 && endianness() === 'LE') {
        readInto(fd, t.offset, Buffer.from(output.buffer, output.byteOffset, output.byteLength));
      } else {
        const chunk = Math.floor(scratch.length / stride) * stride;
        for (let at = 0; at < t.bytes; at += chunk) {
          const bytes = Math.min(chunk, t.bytes - at);
          const data = readInto(fd, t.offset + at, scratch.subarray(0, bytes));
          const first = (at / stride) * block;
          decode(data, t.type, output.subarray(first, first + (bytes / stride) * block));
        }
      }
      weights.set(t.name, output);
    }
    function get(name: string, cols: number, rows = 1) {
      const t = tensors.get(name);
      if (!t || t.shape[0] !== cols || (t.shape[1] ?? 1) !== rows || t.shape.length > 2) {
        throw Error('Missing or incompatible tensor ' + name);
      }
      return weights.get(name)!;
    }
    return { metadata, weights, packed, get, has: (name: string) => weights.has(name) };
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}
