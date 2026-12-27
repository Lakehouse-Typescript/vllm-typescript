import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dirname, join } from 'node:path';
import { readFile, writeFile } from 'node:fs/promises';
import { LLM, inspectGGUF, inspectModel } from '../dist/index.js';
import { fileFor } from './fixture.mjs';

function checkpoint(entries) {
  const header = {};
  let offset = 0;
  for (const [name, t, bytes] of entries) {
    header[name] = {
      shape: [...t.shape].reverse(),
      dtype: 'F32',
      data_offsets: [offset, offset + bytes.length],
    };
    offset += bytes.length;
  }
  const data = Buffer.from(JSON.stringify(header));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(data.length));
  return Buffer.concat([prefix, data, ...entries.map((e) => e[2])]);
}

async function build(t, shards) {
  const gguf = await fileFor(t),
    dir = dirname(gguf);
  const { metadata, tensors } = inspectGGUF(gguf);
  const bytes = await readFile(gguf);
  const tokens = metadata['tokenizer.ggml.tokens'];
  const json = (name, v) => writeFile(join(dir, name), JSON.stringify(v));
  await json('config.json', {
    model_type: 'llama',
    hidden_size: 4,
    num_hidden_layers: 1,
    max_position_embeddings: 128,
    vocab_size: tokens.length,
    num_attention_heads: 1,
    intermediate_size: 4,
    bos_token_id: 256,
    eos_token_id: 257,
  });
  await json('tokenizer.json', {
    model: { type: 'BPE', vocab: Object.fromEntries(tokens.map((s, id) => [s, id])), merges: [] },
    added_tokens: [256, 257].map((id) => ({ id, content: tokens[id], special: true })),
  });
  const names = [
    'model.embed_tokens',
    'lm_head',
    'model.norm',
    'model.layers.0.input_layernorm',
    'model.layers.0.post_attention_layernorm',
    ...['q', 'k', 'v', 'o'].map((x) => 'model.layers.0.self_attn.' + x + '_proj'),
    ...['up', 'down', 'gate'].map((x) => 'model.layers.0.mlp.' + x + '_proj'),
  ];
  const all = [...tensors.values()].map((tensor, i) => [
    names[i] + '.weight',
    tensor,
    bytes.subarray(tensor.offset, tensor.offset + tensor.bytes),
  ]);
  const weight_map = {};
  for (let i = 0; i < shards; i++) {
    const file = shards === 1 ? 'model.safetensors' : 'shard-' + i + '.safetensors';
    const entries = all.filter((_, j) => j % shards === i);
    for (const [name] of entries) weight_map[name] = file;
    await writeFile(join(dir, file), checkpoint(entries));
  }
  if (shards > 1) await json('model.safetensors.index.json', { weight_map });
  return { dir, gguf };
}

for (const shards of [1, 3])
  test('load local SafeTensors across ' + shards + ' file(s)', async (t) => {
    const { dir, gguf } = await build(t, shards);
    assert.equal(inspectModel(dir).parameters, inspectGGUF(gguf).parameters);
    const llm = await LLM.load({ model: dir, threads: 1 });
    t.after(() => llm.close());
    const result = await llm.chat([{ role: 'user', content: 'Hi' }], {
      temperature: 0,
      maxTokens: 3,
    });
    assert.equal(result.outputs[0].text, 'aaa');
  });

test('SafeTensors rejects ambiguous headers, gaps and invalid shard names', async (t) => {
  const { dir } = await build(t, 1);
  const file = join(dir, 'model.safetensors');
  for (const header of [
    '{"a":{},"a":{}}',
    '{"lm_head.weight":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}',
  ]) {
    const bytes = Buffer.alloc(8 + header.length + 8);
    bytes.writeBigUInt64LE(BigInt(header.length));
    bytes.write(header, 8);
    await writeFile(file, bytes);
    assert.throws(() => inspectModel(dir), /Duplicate SafeTensors|data layout/);
  }
  await writeFile(
    join(dir, 'model.safetensors.index.json'),
    JSON.stringify({ weight_map: { x: '../other.safetensors' } }),
  );
  assert.throws(() => inspectModel(dir), /Invalid shard/);
});
