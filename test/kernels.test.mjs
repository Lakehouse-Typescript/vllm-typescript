// CPU kernel reference checks adapted from Ollama TypeScript. See NOTICE.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { projectBatch } from '../dist/model/math.js';
import { createProjector } from '../dist/model/parallel.js';
import { decode } from '../dist/model/weights.js';

function shared(length) {
  const data = new Float32Array(new SharedArrayBuffer(length * 4));
  for (let i = 0; i < length; i++) data[i] = Math.sin(i * 0.01);
  return data;
}

test('shared projections preserve row order, bias, tails and previous results', (t) => {
  const w = shared(513 * 577),
    bias = shared(577);
  const other = shared(577 * 513);
  const pool = createProjector([w, bias, other], 4);
  t.after(() => pool.close());
  const saved = [];
  for (const batch of [16, 7, 1, 2, 9, 4, 3, 1]) {
    const xs = Array.from({ length: batch }, (_, i) =>
      Float32Array.from({ length: 513 }, (_, j) => Math.cos(i + j)),
    );
    const result = pool.project(w, xs, bias);
    const reference = projectBatch(w, xs, bias);
    saved.push([result, reference]);
    assert.deepEqual(pool.project(other, result), projectBatch(other, reference));
  }
  for (const [actual, expected] of saved) assert.deepEqual(actual, expected);
  pool.close();
  pool.close();
  assert.deepEqual(pool.project(w, [shared(513)]), projectBatch(w, [shared(513)]));
});

test('dense weights decode unaligned input into private or shared buffers', () => {
  for (const [type, hex] of [
    [1, '003c00c00100007c017c'],
    [0, '0000803f000000c000000080'],
  ]) {
    const bytes = Buffer.from('ff' + hex, 'hex').subarray(1);
    const data = decode(bytes, type, true);
    assert.ok(data.buffer instanceof SharedArrayBuffer);
    assert.deepEqual(data, decode(bytes, type));
    assert.deepEqual([...data], type === 1 ? [1, -2, 2 ** -24, Infinity, NaN] : [1, -2, -0]);
  }
});

import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fixture, fileFor } from './fixture.mjs';
import { inspectGGUF, LLM } from '../dist/index.js';
import { PagedAttention } from '../dist/model/pages.js';
import { attention } from '../dist/model/math.js';
// Four blocks per type, independently decoded with gguf 0.19.0.
const vectors = JSON.parse(readFileSync(new URL('./quant-vectors.json', import.meta.url)));
for (const [type, [hex, digest]] of Object.entries(vectors)) {
  test('GGML decoder ' + type, () => {
    const data = decode(Buffer.from(hex, 'hex'), Number(type));
    assert.equal(createHash('sha256').update(data).digest('hex'), digest);
  });
}
test('F16 handles normal, subnormal and special values', () => {
  const f = decode(Buffer.from('003c00c00100007c017c', 'hex'), 1);
  assert.deepEqual([...f], [1, -2, 2 ** -24, Infinity, NaN]);
  assert.throws(() => decode(Buffer.alloc(2), 2));
});
test('GGUF metadata, byte limits, truncation and architecture checks', async (t) => {
  const model = await fileFor(t);
  assert.equal(inspectGGUF(model).tensors.size, 12);
  await assert.rejects(LLM.load({ model, maxWeightBytes: 32 }), /memory limit/);
  for (const bytes of [
    Buffer.from('bad!'),
    fixture().subarray(0, 32),
    fixture().subarray(0, -33),
  ]) {
    writeFileSync(model, bytes);
    assert.throws(() => inspectGGUF(model), /GGUF/);
  }
  writeFileSync(model, fixture('unknown'));
  await assert.rejects(LLM.load({ model }), /Unsupported model/);
});

test('paged grouped-query attention matches a dense reference on noncontiguous blocks', () => {
  const pages = new PagedAttention(3, 2, 8, 4);
  const table = [4, 1, 3, 0, 2];
  for (const layer of [0, 1]) {
    const keys = [],
      values = [];
    for (let pos = 0; pos < 15; pos++) {
      const key = Float32Array.from({ length: 8 }, (_, i) => Math.sin(i + pos + layer));
      const value = Float32Array.from({ length: 8 }, (_, i) => Math.cos(i * pos - layer));
      keys.push(key);
      values.push(value);
      pages.write(table, layer, pos, key, value);
    }
    for (let length = 1; length <= 15; length++) {
      const q = Float32Array.from({ length: 24 }, (_, i) => Math.sin(3 * i + 0.5 * length));
      const ref = attention(q, keys.slice(0, length), values.slice(0, length), 4);
      assert.deepEqual(pages.attend(table, layer, length, q), ref);
    }
  }
});
