// Tiny GGUF writer adapted from Ollama TypeScript. See NOTICE.
import { LLM, startServer, VLLMClient } from '../dist/index.js';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

function u32(n) {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n);
  return b;
}
function u64(n) {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n));
  return b;
}
function str(s) {
  return Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]);
}
function align(b) {
  return Buffer.concat([b, Buffer.alloc((32 - (b.length % 32)) % 32)]);
}

// A one-layer transformer with a dominant output row. Zero projections make
// the residual path deterministic. The default preferred token is "a".
export function fixture(arch = 'llama', context = 128, preferred = 'a', random = false) {
  let n = 256;
  const tokens = Array.from({ length: 256 }, (_, i) =>
    String.fromCharCode((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : n++),
  );
  tokens.push('<|im_start|>', '<|im_end|>');
  const fields = {
    'general.architecture': arch,
    'general.file_type': 0,
    [arch + '.block_count']: 1,
    [arch + '.context_length']: context,
    [arch + '.embedding_length']: 4,
    [arch + '.feed_forward_length']: 4,
    [arch + '.attention.head_count']: 1,
    'tokenizer.ggml.model': 'gpt2',
    'tokenizer.ggml.tokens': tokens,
    'tokenizer.ggml.merges': [],
    'tokenizer.ggml.token_type': tokens.map((_, i) => (i >= 256 ? 3 : 1)),
    'tokenizer.ggml.eos_token_id': 257,
  };
  const metadata = Object.entries(fields).flatMap(([k, v]) => {
    if (Array.isArray(v))
      return [
        str(k),
        u32(9),
        u32(typeof v[0] === 'number' ? 4 : 8),
        u64(v.length),
        ...v.map((x) => (typeof x === 'number' ? u32(x) : str(x))),
      ];
    return [str(k), ...(typeof v === 'number' ? [u32(4), u32(v)] : [u32(8), str(v)])];
  });
  const tensors = [],
    payload = [];
  let offset = 0;
  function tensor(name, shape, fill) {
    tensors.push(
      Buffer.concat([
        str(name + '.weight'),
        u32(shape.length),
        ...shape.map(u64),
        u32(0),
        u64(offset),
      ]),
    );
    const values = new Float32Array(shape.reduce((a, b) => a * b)).fill(fill);
    if (random && !name.includes('norm'))
      for (let i = 0; i < values.length; i++)
        values[i] = Math.sin(0.774 * i * i + 0.11 * i + offset) * 0.39;
    if (!random && name === 'output')
      values.fill(1, preferred.charCodeAt(0) * 4, (preferred.charCodeAt(0) + 1) * 4);
    const buf = align(Buffer.from(values.buffer));
    payload.push(buf);
    offset += buf.length;
  }
  tensor('token_embd', [4, tokens.length], 1);
  tensor('output', [4, tokens.length], 0);
  for (const key of ['output_norm', 'blk.0.attn_norm', 'blk.0.ffn_norm']) tensor(key, [4], 1);
  for (const key of ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_up', 'ffn_down', 'ffn_gate'])
    tensor('blk.0.' + key, [4, 4], 0);
  return Buffer.concat([
    align(
      Buffer.concat([
        Buffer.from('GGUF'),
        u32(3),
        u64(tensors.length),
        u64(Object.keys(fields).length),
        ...metadata,
        ...tensors,
      ]),
    ),
    ...payload,
  ]);
}

export async function fileFor(t, bytes = fixture()) {
  const dir = await mkdtemp(join(tmpdir(), 'vllm-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const model = join(dir, 'tiny.gguf');
  await writeFile(model, bytes);
  return model;
}
export async function load(t, opts = {}, bytes) {
  const llm = await LLM.load({
    model: opts.model ?? (await fileFor(t, bytes)),
    threads: 1,
    blockSize: 4,
    ...opts,
  });
  t.after(() => llm.close());
  return llm;
}
export async function serve(t, config = {}, engine = {}) {
  const llm = await load(t, engine);
  const server = await startServer(llm, { port: 0, ...config });
  t.after(() => server.close());
  const client = new VLLMClient({ baseURL: server.url + '/v1/', apiKey: config.apiKey });
  return { server, client, llm };
}
