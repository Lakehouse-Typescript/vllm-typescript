// Header key validation adapted from PyTorch TypeScript. See NOTICE.
import { closeSync, existsSync, fstatSync, openSync, readFileSync, statSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { bounds, check, object } from '../errors.js';
import { readInto, type Header, type Metadata, type Tensor } from './gguf.js';

function json(path: string) {
  check(statSync(path).size <= 64 * 1024 ** 2, 'Oversized configuration file');
  const value: unknown = JSON.parse(readFileSync(path, 'utf8'));
  check(object(value), 'Expected a JSON object in ' + basename(path));
  return value;
}

// Map Hugging Face checkpoint names to the runner's canonical matrix names.
// The payload stays in row-major order. Only the shape convention changes.
const names = new Map(
  Object.entries({
    'model.embed_tokens': 'token_embd',
    'model.norm': 'output_norm',
    lm_head: 'output',
    input_layernorm: 'attn_norm',
    post_attention_layernorm: 'ffn_norm',
    'self_attn.q_proj': 'attn_q',
    'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v',
    'self_attn.q_norm': 'attn_q_norm',
    'self_attn.k_norm': 'attn_k_norm',
    'self_attn.o_proj': 'attn_output',
    'mlp.up_proj': 'ffn_up',
    'mlp.down_proj': 'ffn_down',
    'mlp.gate_proj': 'ffn_gate',
  }),
);
function canonical(name: string) {
  const m = /^(?:model\.layers\.(\d+)\.)?(.+)\.(weight|bias)$/.exec(name);
  const mapped = m && names.get(m[2]);
  check(m && mapped, 'Unsupported SafeTensors tensor ' + name);
  return (m[1] === undefined ? '' : 'blk.' + m[1] + '.') + mapped + '.' + m[3];
}

function inspectShard(file: string, tensors: Map<string, Tensor>, index?: Record<string, unknown>) {
  const fd = openSync(file, 'r');
  try {
    const size = fstatSync(fd).size;
    const prefix = readInto(fd, 0, Buffer.alloc(8));
    const length = bounds(
      Number(prefix.readBigUInt64LE()),
      'SafeTensors header size',
      2,
      Math.min(size - 8, 100_000_000),
    );
    const raw = new TextDecoder('utf-8', { fatal: true }).decode(
      readInto(fd, 8, Buffer.allocUnsafe(length)),
    );
    check(raw.startsWith('{'), 'Expected a SafeTensors header');
    const header: unknown = JSON.parse(raw);
    check(object(header), 'Invalid SafeTensors header');
    // Reject ambiguous keys before trusting offsets retained by JSON.parse.
    const stack: Set<string>[] = [];
    for (const [lexeme] of raw.matchAll(/"(?:[^"\\]|\\.)*"\s*:?|[{}]/g)) {
      if (lexeme === '{') stack.push(new Set());
      else if (lexeme === '}') stack.pop();
      else if (lexeme.endsWith(':')) {
        const key = JSON.parse(lexeme.slice(0, -1)) as string;
        const keys = stack.at(-1)!;
        check(!keys.has(key), 'Duplicate SafeTensors key');
        keys.add(key);
      }
    }
    const payload = length + 8;
    let parameters = 0;
    const entries: Tensor[] = [];
    for (const [source, entry] of Object.entries(header)) {
      check(object(entry), 'Invalid SafeTensors record');
      if (source === '__metadata__') {
        check(
          Object.values(entry).every((v) => typeof v === 'string'),
          'Expected string metadata',
        );
        continue;
      }
      if (index) check(index[source] === basename(file), 'Shard index mismatch for ' + source);
      const name = canonical(source);
      check(!tensors.has(name), 'Duplicate tensor ' + name);
      const { dtype, shape, data_offsets: offsets } = entry;
      const type = dtype === 'BF16' ? 30 : dtype === 'F16' ? 1 : dtype === 'F32' ? 0 : undefined;
      check(type !== undefined, 'Expected BF16, F16 or F32 weights for ' + name);
      check(
        Array.isArray(shape) &&
          shape.length >= 1 &&
          shape.length <= 2 &&
          shape.every((d) => Number.isSafeInteger(d) && d > 0),
        'Invalid shape for ' + name,
      );
      const n = shape.reduce((a, b) => a * b, 1);
      const bytes = n * (type === 0 ? 4 : 2);
      check(
        Array.isArray(offsets) &&
          offsets.length === 2 &&
          offsets.every(Number.isSafeInteger) &&
          offsets[0] >= 0 &&
          offsets[1] <= size - payload &&
          offsets[1] - offsets[0] === bytes,
        'Invalid SafeTensors offsets for ' + name,
      );
      const tensor = {
        name,
        shape: shape.reverse(),
        type,
        bytes,
        offset: payload + offsets[0],
        file,
      };
      tensors.set(name, tensor);
      entries.push(tensor);
      parameters += n;
    }
    let end = payload;
    for (const t of entries.sort((a, b) => a.offset - b.offset)) {
      check(t.offset === end, 'Invalid SafeTensors data layout');
      end += t.bytes;
    }
    check(end === size, 'SafeTensors payload size mismatch');
    return parameters;
  } finally {
    closeSync(fd);
  }
}

function number(value: unknown, name: string) {
  check(
    typeof value === 'number' && Number.isFinite(value) && value > 0,
    'Expected positive ' + name,
  );
  return value;
}

function metadata(dir: string): Metadata {
  const c = json(join(dir, 'config.json'));
  const a = c.model_type;
  check(
    a === 'llama' || a === 'qwen2' || a === 'qwen3',
    'Unsupported Hugging Face model architecture',
  );
  check(
    (c.hidden_act ?? 'silu') === 'silu' &&
      !c.use_sliding_window &&
      !c.quantization_config &&
      !c.rope_interleaved &&
      !c.head_dim_scale,
    'Expected a dense SiLU decoder with full attention and split-half RoPE',
  );
  const v = bounds(number(c.vocab_size, 'vocab_size'), 'vocab_size', 1, 1000000);
  const tokenizer = json(join(dir, 'tokenizer.json'));
  const model = tokenizer.model;
  check(
    object(model) && model.type === 'BPE' && object(model.vocab) && Array.isArray(model.merges),
    'Expected a byte-level BPE tokenizer.json',
  );
  const tokens = Array<string>(v).fill('');
  const types = Array<number>(v).fill(1);
  function add(id: unknown, value: unknown, special: boolean) {
    check(
      typeof id === 'number' &&
        Number.isInteger(id) &&
        id >= 0 &&
        id < v &&
        typeof value === 'string' &&
        value &&
        (!tokens[id] || tokens[id] === value),
      'Invalid vocabulary entry',
    );
    tokens[id] = value;
    if (special) types[id] = 3;
  }
  for (const [token, id] of Object.entries(model.vocab)) add(id, token, false);
  if (Array.isArray(tokenizer.added_tokens))
    for (const token of tokenizer.added_tokens) {
      check(object(token), 'Invalid added token');
      add(token.id, token.content, !!token.special);
    }
  const merges = model.merges.map((pair) => {
    if (typeof pair === 'string') return pair;
    check(
      Array.isArray(pair) && pair.length === 2 && pair.every((x) => typeof x === 'string'),
      'Invalid merge rule',
    );
    return pair.join(' ');
  });
  const configFile = join(dir, 'tokenizer_config.json');
  const config = existsSync(configFile) ? json(configFile) : {};
  const pretokenizer = JSON.stringify(tokenizer.pre_tokenizer ?? {});
  const pre = a.startsWith('qwen')
    ? 'qwen2'
    : pretokenizer.includes('"Digits"')
      ? 'smollm'
      : tokens.includes('<|start_header_id|>')
        ? 'llama-bpe'
        : 'gpt-2';
  const hidden = number(c.hidden_size, 'hidden_size');
  const heads = number(c.num_attention_heads, 'num_attention_heads');
  const eos = Array.isArray(c.eos_token_id) ? c.eos_token_id : [c.eos_token_id];
  check(
    eos.length && eos.every((id) => Number.isInteger(id) && id >= 0 && id < v),
    'Invalid end token IDs',
  );
  const result: Metadata = {
    'general.name': basename(dir),
    'general.architecture': a,
    [a + '.embedding_length']: hidden,
    [a + '.block_count']: number(c.num_hidden_layers, 'num_hidden_layers'),
    [a + '.feed_forward_length']: number(c.intermediate_size, 'intermediate_size'),
    [a + '.attention.head_count']: heads,
    [a + '.attention.head_count_kv']: number(c.num_key_value_heads ?? heads, 'num_key_value_heads'),
    [a + '.attention.key_length']: number(c.head_dim ?? hidden / heads, 'head_dim'),
    [a + '.context_length']: number(c.max_position_embeddings, 'max_position_embeddings'),
    [a + '.attention.layer_norm_rms_epsilon']: number(c.rms_norm_eps ?? 1e-5, 'rms_norm_eps'),
    [a + '.rope.freq_base']: number(c.rope_theta ?? 10000, 'rope_theta'),
    'tokenizer.ggml.model': 'gpt2',
    'tokenizer.ggml.pre': pre,
    'tokenizer.ggml.tokens': tokens,
    'tokenizer.ggml.token_type': types,
    'tokenizer.ggml.merges': merges,
    'tokenizer.ggml.eos_token_id': eos[0],
    'tokenizer.ggml.eos_token_ids': eos,
    'tokenizer.ggml.add_bos_token':
      config.add_bos_token === true || (pre === 'llama-bpe' && config.add_bos_token !== false),
    'tokenizer.ggml.bos_token_id': Number(c.bos_token_id ?? eos[0]),
    'model.split_half_rope': true,
    'model.tied': c.tie_word_embeddings === true,
  };
  const rope = c.rope_scaling;
  if (rope && !(object(rope) && rope.rope_type === 'default')) {
    check(object(rope) && (rope.rope_type ?? rope.type) === 'llama3', 'Unsupported RoPE scaling');
    const scale = number(rope.factor, 'factor'),
      original = number(rope.original_max_position_embeddings, 'original length');
    const low = number(rope.low_freq_factor, 'low frequency'),
      high = number(rope.high_freq_factor, 'high frequency');
    check(high > low, 'Invalid RoPE frequency range');
    const size = Number(result[a + '.attention.key_length']);
    bounds(size, 'head_dim', 2, 65536);
    result['model.rope_factors'] = Array.from({ length: size / 2 }, (_, i) => {
      const freq = Number(result[a + '.rope.freq_base']) ** ((-2 * i) / size);
      const blend = Math.max(
        0,
        Math.min(1, ((original * freq) / (2 * Math.PI) - low) / (high - low)),
      );
      return 1 / (blend + (1 - blend) / scale);
    });
  }
  return result;
}

export function inspectSafeTensors(path: string): Header {
  const folder = statSync(path).isDirectory();
  const dir = folder ? path : dirname(path);
  const meta = metadata(dir);
  const tensors = new Map<string, Tensor>();
  const indexFile = join(dir, 'model.safetensors.index.json');
  let parameters = 0;
  if (folder && existsSync(indexFile)) {
    const index = json(indexFile).weight_map;
    check(object(index), 'Missing SafeTensors weight map');
    const files = new Set(Object.values(index));
    check(files.size > 0 && files.size <= 1024, 'Invalid shard count');
    for (const file of files) {
      check(
        typeof file === 'string' && /^[a-zA-Z0-9_.-]+\.safetensors$/.test(file),
        'Invalid shard filename',
      );
      parameters += inspectShard(join(dir, file), tensors, index);
    }
    check(tensors.size === Object.keys(index).length, 'Incomplete SafeTensors shard set');
  } else parameters = inspectShard(folder ? join(dir, 'model.safetensors') : path, tensors);
  check(meta['model.tied'] || tensors.has('output.weight'), 'Model requires lm_head.weight');
  return { metadata: meta, tensors, parameters };
}
