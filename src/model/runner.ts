// GGUF tensor binding, RoPE and BERT pooling adapted from Ollama TypeScript.
// See NOTICE. Decoder state belongs to the page pool shared across requests.
import { loadWeights } from './checkpoint.js';
import { allocateWeights } from './weights.js';
import { attention, norm, normalize, residual, type Vector } from './math.js';
import { createProjector } from './parallel.js';
import { createGPU } from './webgpu.js';
import { PagedAttention } from './pages.js';

export interface LoadOptions {
  model: string;
  blockSize: number;
  maxWeightBytes: number;
  threads: number;
  device: 'cpu' | 'webgpu';
  adapter?: string;
}

export interface BatchItem {
  ids: number[];
  offset: number;
  blocks: number[];
  output: 'logits' | 'embedding' | 'none';
}
export type Row = Float32Array | null;

function rotation(size: number, pos: number, base: number, factors?: Vector) {
  // Every layer uses the same angles for this position. Retain double
  // precision until the rotated query and key are stored as float32.
  const angles = new Float64Array(size);
  for (let i = 0; i < size / 2; i++) {
    const angle = (pos * base ** ((-2 * i) / size)) / (factors?.[i] ?? 1);
    angles[2 * i] = Math.cos(angle);
    angles[2 * i + 1] = Math.sin(angle);
  }
  return angles;
}

function rotary(x: Vector, angles: Float64Array, interleaved: boolean) {
  const size = angles.length,
    delta = interleaved ? 1 : size / 2;
  for (let i = 0; i < size / 2; i++) {
    const cos = angles[2 * i],
      sin = angles[2 * i + 1];
    for (let j = interleaved ? 2 * i : i; j < x.length; j += size) {
      const a = x[j],
        b = x[j + delta];
      x[j] = a * cos - b * sin;
      x[j + delta] = a * sin + b * cos;
    }
  }
}

const attentionNames = ['attn_q', 'attn_k', 'attn_v'];
const feedForwardNames = ['ffn_up', 'ffn_gate'];

function* projectionGroups(names: IterableIterator<string>) {
  for (const name of names) {
    const match = /^(blk\.\d+\.)(attn_q|ffn_gate)\.weight$/.exec(name);
    if (!match) continue;
    const parts = match[2] === 'attn_q' ? attentionNames : feedForwardNames;
    yield parts.map((part) => match[1] + part + '.weight');
  }
}

export async function loadRunner(options: LoadOptions) {
  const { model: path, maxWeightBytes: maxBytes, threads, blockSize } = options;
  const {
    metadata: m,
    get,
    has,
    packed,
  } = loadWeights(path, maxBytes, threads > 1, projectionGroups);
  const arch = String(m['general.architecture']);
  if (!['llama', 'qwen2', 'qwen3', 'bert'].includes(arch))
    throw Error('Unsupported model architecture ' + arch);
  const bert = arch === 'bert';
  const num = (name: string, fallback?: number) => Number(m[arch + '.' + name] ?? fallback);
  const dim = num('embedding_length'),
    ff = num('feed_forward_length'),
    layers = num('block_count');
  const heads = num('attention.head_count'),
    kvHeads = num('attention.head_count_kv', heads);
  const size = num('attention.key_length', dim / heads),
    kv = kvHeads * size,
    qdim = heads * size;
  const context = num('context_length'),
    eps = num(bert ? 'attention.layer_norm_epsilon' : 'attention.layer_norm_rms_epsilon', 1e-5);
  const base = num('rope.freq_base', 10000);
  if (
    ![dim, ff, layers, heads, kvHeads, size, context].every(
      (x) => Number.isSafeInteger(x) && x > 0,
    ) ||
    layers > 512 ||
    heads % kvHeads ||
    size % 2 ||
    num('rope.dimension_count', size) !== size ||
    num('attention.value_length', size) !== size ||
    bert !== (m['tokenizer.ggml.model'] === 'bert') ||
    !(eps > 0) ||
    !(base > 0)
  )
    throw Error('Unsupported model dimensions');
  const tokens = (m['tokenizer.ggml.tokens'] as string[]).length;
  const table = get('token_embd.weight', dim, tokens);
  const row = (id: number) => {
    if (!Number.isInteger(id) || id < 0 || id >= tokens) throw Error('Invalid token id');
    return table.slice(id * dim, (id + 1) * dim);
  };
  const matrices: Vector[] = [];
  function bind(w: Vector, bias?: Vector) {
    matrices.push(w);
    if (bias) matrices.push(bias);
    return (x: Vector[], tails?: Uint8Array) => project(w, x, bias, tails);
  }
  function projection(name: string, cols: number, rows: number) {
    return bind(
      get(name + '.weight', cols, rows),
      has(name + '.bias') ? get(name + '.bias', rows) : undefined,
    );
  }
  function combined(prefix: string, names: string[], widths: number[]) {
    const rows = widths.reduce((a, b) => a + b, 0);
    let bias: Vector | undefined;
    let offset = 0;
    for (const [i, part] of names.entries()) {
      const name = prefix + part;
      get(name + '.weight', dim, widths[i]);
      if (has(name + '.bias')) {
        bias ??= allocateWeights(rows, threads > 1);
        bias.set(get(name + '.bias', widths[i]), offset);
      }
      offset += widths[i];
    }
    return bind(packed.get(prefix + names[0] + '.weight')!, bias);
  }
  function normalization(name: string, width = dim) {
    const w = get(name + '.weight', width),
      b = bert ? get(name + '.bias', width) : undefined;
    return (x: Vector) => norm(x, w, eps, b);
  }
  const blocks = Array.from({ length: layers }, (_, i) => {
    const prefix = 'blk.' + i + '.';
    const proj = (name: string, cols: number, rows: number) =>
      projection(prefix + name, cols, rows);
    function headNorm(name: string) {
      if (!has(prefix + name + '.weight')) return (x: Vector) => x;
      const scale = normalization(prefix + name, size);
      return (x: Vector) => {
        for (let j = 0; j < x.length; j += size) x.set(scale(x.subarray(j, j + size)), j);
        return x;
      };
    }
    const qkv = combined(prefix, attentionNames, [qdim, kv, kv]);
    const qNorm = headNorm('attn_q_norm'),
      kNorm = headNorm('attn_k_norm');
    return {
      async attentionInputs(x: Vector[], tails?: Uint8Array) {
        const projected = await qkv(x, tails);
        const queries: Vector[] = [],
          keys: Vector[] = [],
          values: Vector[] = [];
        for (const vec of projected) {
          queries.push(qNorm(vec.subarray(0, qdim)));
          const cache = vec.subarray(qdim);
          keys.push(kNorm(cache.subarray(0, kv)));
          values.push(cache.subarray(kv));
        }
        return { queries, keys, values };
      },
      output: proj('attn_output', qdim, dim),
      before: normalization(prefix + (bert ? 'attn_output_norm' : 'attn_norm')),
      after: normalization(prefix + (bert ? 'layer_output_norm' : 'ffn_norm')),
      up: bert ? proj('ffn_up', dim, ff) : combined(prefix, feedForwardNames, [ff, ff]),
      down: proj('ffn_down', ff, dim),
    };
  });
  const positions = bert ? get('position_embd.weight', dim, context) : undefined;
  const types = bert
    ? get('token_types.weight', dim, Number(m['tokenizer.ggml.token_type_count'] ?? 2))
    : undefined;
  const embedNorm = bert ? normalization('token_embd_norm') : undefined;
  const outputNorm = bert ? undefined : normalization('output_norm');
  const output = has('output.weight') ? get('output.weight', dim, tokens) : table;
  const factors = has('rope_freqs.weight')
    ? get('rope_freqs.weight', size / 2)
    : Array.isArray(m['model.rope_factors'])
      ? Float32Array.from(m['model.rope_factors'] as number[])
      : undefined;
  const interleaved = arch === 'llama' && !m['model.split_half_rope'];
  if (!bert) matrices.push(output);
  const backend =
    options.device === 'webgpu'
      ? await createGPU(matrices, options.adapter)
      : createProjector(matrices, threads);
  const { project, close } = backend;
  const pages = new PagedAttention(blockSize, layers, kv, size);
  async function encodeBert(sequences: number[][]) {
    // Share only the matrix projections. Positions, attention and pooling
    // each start over at the beginning of every input.
    let hidden: Vector[] = [];
    const ranges = sequences.map((ids) => {
      const start = hidden.length;
      for (let i = 0; i < ids.length; i++) {
        const x = row(ids[i]);
        for (let j = 0; j < dim; j++) x[j] += positions![i * dim + j] + types![j];
        hidden.push(embedNorm!(x));
      }
      return { start, end: hidden.length };
    });
    const tails = sequences.length > 1 ? new Uint8Array(hidden.length) : undefined;
    if (tails) for (const { start, end } of ranges) tails.fill(1, end - ((end - start) % 4), end);
    for (const b of blocks) {
      const { queries, keys, values } = await b.attentionInputs(hidden, tails);
      for (const { start, end } of ranges) {
        const k = keys.slice(start, end),
          v = values.slice(start, end);
        for (let i = start; i < end; i++) queries[i] = attention(queries[i], k, v, size);
      }
      const out = await b.output(queries, tails);
      const mid = hidden.map((x, i) => b.before(residual(x, out[i])));
      const up = await b.up(mid, tails);
      for (const vec of up)
        for (let j = 0; j < ff; j++) {
          const v = vec[j];
          vec[j] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
        }
      const down = await b.down(up, tails);
      hidden = mid.map((x, i) => b.after(residual(x, down[i])));
    }
    return ranges.map(({ start, end }) => {
      const pooled = new Float32Array(dim);
      for (let i = start; i < end; i++) residual(pooled, hidden[i]);
      return Float32Array.from(normalize(pooled));
    });
  }

  async function forward(items: BatchItem[]): Promise<Row[]> {
    if (bert) return encodeBert(items.map((item) => item.ids));
    const hidden: Vector[] = [],
      angles: Float64Array[] = [];
    const last: number[] = [];
    for (const item of items) {
      for (let i = 0; i < item.ids.length; i++) {
        hidden.push(row(item.ids[i]));
        angles.push(rotation(size, item.offset + i, base, factors));
      }
      last.push(hidden.length - 1);
    }
    // Flatten independent requests for the expensive matrix multiplications.
    // Position, causal visibility and the page table remain sequence-local.
    for (const [layer, b] of blocks.entries()) {
      const { queries, keys, values } = await b.attentionInputs(hidden.map(b.before));
      const attended: Vector[] = [];
      const indices: number[] = [];
      let t = 0;
      for (const item of items) {
        for (let j = 0; j < item.ids.length; j++, t++) {
          const pos = item.offset + j;
          rotary(keys[t], angles[t], interleaved);
          pages.write(item.blocks, layer, pos, keys[t], values[t]);
          // The last layer only needs to populate the cache for prompt interiors.
          if (layer === layers - 1 && (j + 1 !== item.ids.length || item.output === 'none'))
            continue;
          rotary(queries[t], angles[t], interleaved);
          attended.push(pages.attend(item.blocks, layer, pos + 1, queries[t]));
          indices.push(t);
        }
      }
      if (!attended.length) break;
      const out = await b.output(attended);
      const mid = out.map((x, i) => b.after(residual(hidden[indices[i]], x)));
      const up = await b.up(mid);
      for (let i = 0; i < up.length; i++) {
        const u = up[i];
        for (let j = 0; j < ff; j++) {
          const gate = u[ff + j];
          u[j] *= gate / (1 + Math.exp(-gate));
        }
        up[i] = u.subarray(0, ff);
      }
      const down = await b.down(up);
      down.forEach((x, i) => residual(hidden[indices[i]], x));
    }
    const result: Row[] = items.map(() => null);
    const logits: Vector[] = [],
      targets: number[] = [];
    for (const [i, item] of items.entries()) {
      if (item.output === 'none') continue;
      const vector = outputNorm!(hidden[last[i]]);
      if (item.output === 'embedding') result[i] = Float32Array.from(normalize(vector));
      else {
        logits.push(vector);
        targets.push(i);
      }
    }
    if (logits.length) (await project(output, logits)).forEach((x, i) => (result[targets[i]] = x));
    return result;
  }
  return {
    forward,
    close,
    info: {
      architecture: arch,
      dimension: dim,
      context,
      kvBytesPerToken: bert ? 0 : 8 * kv * layers,
      adapter: 'adapter' in backend ? backend.adapter : undefined,
    },
  };
}
