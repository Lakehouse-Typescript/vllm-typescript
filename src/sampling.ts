// Ranking, byte constraints and stop matching adapted from Ollama TypeScript.
// See NOTICE. All mutable sampling state is private to one output sequence.
import { bounds, check, messageOf, object, VLLMError } from './errors.js';
import { JsonConstraint } from './model/grammar.js';
import type { Tokenizer } from './model/tokenizer.js';
import type { Delta, Logprob, SamplingParams } from './types.js';

function random(seed?: number) {
  if (seed === undefined) return Math.random;
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = Math.imul(state ^ (state >>> 15), 1 | state);
    z ^= z + Math.imul(z ^ (z >>> 7), 61 | z);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

type Selection = number[] | ((id: number) => boolean);

function allowedTokens(tokenizer: Tokenizer, constraint: JsonConstraint): Selection {
  const { first, groups } = tokenizer.tokenPrefixes();
  function allowed(id: number) {
    const byte = first[id];
    if (byte === 256) return constraint.complete && tokenizer.end.has(id);
    return constraint.canStart(byte) && constraint.accepts(tokenizer.tokenBytes(id));
  }
  // Prefer dense projection for open strings or any other broad prefix set.
  const limit = Math.floor(first.length / 32);
  const ids: number[] = [];
  for (let b = 0; b < groups.length; b++) {
    const group = groups[b];
    if (!group.length || !constraint.canStart(b)) continue;
    if (ids.length + group.length > limit) return allowed;
    for (const id of group) ids.push(id);
  }
  if (constraint.complete) {
    for (const id of tokenizer.end) if (id >= 0 && id < first.length) ids.push(id);
  }
  // Preserve the vocabulary's tie order for greedy and seeded sampling.
  return ids.filter(allowed).sort((a, b) => a - b);
}

// Stable high-to-low order for large or unbounded top_k. Equal scores must
// retain candidate order because the same random draw should pick the same id.
function rankTokens(
  logits: Float32Array,
  candidates?: number[],
  allowed?: (id: number) => boolean,
) {
  const length = candidates?.length ?? logits.length;
  let order = new Uint32Array(length);
  let count = 0;
  for (let j = 0; j < length; j++) {
    const id = candidates ? candidates[j] : j;
    if (!allowed || allowed(id)) order[count++] = id;
  }
  order = order.subarray(0, count);
  // Avoid vocabulary-sized scratch space for a sparse grammar.
  const compare = (a: number, b: number) => logits[b] - logits[a];
  if (count < 1024 || count * 32 < logits.length) return order.sort(compare);

  // Map IEEE 754 bits to ascending unsigned keys. Positive scores run in
  // reverse bit order, negatives already have increasing magnitude. Tie ±0.
  const bits = new Uint32Array(logits.buffer, logits.byteOffset, logits.length);
  const keys = new Uint32Array(logits.length);
  const low = new Uint32Array(2048),
    mid = new Uint32Array(2048),
    high = new Uint32Array(1024);
  for (let j = 0; j < count; j++) {
    const id = order[j];
    if (Number.isNaN(logits[id])) return Array.from(order).sort(compare);
    const word = logits[id] === 0 ? 0 : bits[id];
    const key = word >>> 31 ? word : ~word & 0x7fffffff;
    keys[id] = key;
    low[key & 2047]++;
    mid[(key >>> 11) & 2047]++;
    high[key >>> 22]++;
  }

  // Three stable counting passes, least significant digit first.
  let scratch = new Uint32Array(count);
  let shift = 0;
  for (const offsets of [low, mid, high]) {
    let start = 0;
    for (let i = 0; i < offsets.length; i++) {
      const size = offsets[i];
      offsets[i] = start;
      start += size;
    }
    for (let i = 0; i < count; i++) {
      const id = order[i];
      scratch[offsets[(keys[id] >>> shift) & 2047]++] = id;
    }
    [order, scratch] = [scratch, order];
    shift += 11;
  }
  return order;
}

// KMP fallback lengths let overlapping stops resume without rescanning prior
// tokens. Stop strings are limited to 4096 UTF-16 code units.
function stopFallback(stop: string) {
  const fallback = new Uint16Array(stop.length);
  for (let i = 1, n = 0; i < stop.length; i++) {
    while (n && stop[i] !== stop[n]) n = fallback[n - 1];
    if (stop[i] === stop[n]) n++;
    fallback[i] = n;
  }
  return fallback;
}

class StopBuffer {
  private pending = '';
  private readonly patterns: { stop: string; matched: number; fallback?: Uint16Array }[];
  constructor(stops: string[]) {
    this.patterns = stops.map((stop) => ({ stop, matched: 0 }));
  }
  push(
    piece: string,
  ):
    | { text: string; done: false; matched?: undefined }
    | { text: string; done: true; matched: string } {
    if (!this.patterns.length || !piece) return { text: piece, done: false };
    const length = this.pending.length + piece.length;
    let matched: string | undefined;
    let first = length,
      hold = 0,
      longest = '';
    for (const pattern of this.patterns) {
      const { stop } = pattern;
      let n = pattern.matched;
      for (let i = 0; i < piece.length; i++) {
        // Most stop strings never match a prefix. Build the table only on demand.
        while (n && piece[i] !== stop[n]) {
          const fallback = (pattern.fallback ??= stopFallback(stop));
          n = fallback[n - 1];
        }
        if (piece[i] === stop[n]) n++;
        if (n === stop.length) {
          // Another stop can finish later in this piece but start earlier.
          const start = this.pending.length + i + 1 - n;
          if (start < first) {
            first = start;
            matched = stop;
          }
          break;
        }
      }
      pattern.matched = n;
      if (n > hold) {
        hold = n;
        longest = stop;
      }
    }
    if (matched !== undefined)
      return { text: (this.flush() + piece).slice(0, first), done: true, matched };
    // The held suffix is exactly a prefix of one stop. Reference that prefix
    // directly so a growing match doesn't require copying the entire buffer.
    const emit = length - hold;
    const text =
      emit <= this.pending.length
        ? this.pending.slice(0, emit)
        : this.pending + piece.slice(0, emit - this.pending.length);
    this.pending = longest.slice(0, hold);
    return { text, done: false };
  }
  flush() {
    const s = this.pending;
    this.pending = '';
    for (const pattern of this.patterns) pattern.matched = 0;
    return s;
  }
}

function probability(tokenizer: Tokenizer, logits: Float32Array, id: number, k: number): Logprob {
  // Report the model distribution before sampling controls and grammar masks.
  const top: number[] = [];
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    max = Math.max(max, logits[i]);
    if (!k || (top.length === k && logits[i] <= logits[top[k - 1]])) continue;
    let j = top.length;
    while (j && logits[i] > logits[top[j - 1]]) j--;
    top.splice(j, 0, i);
    if (top.length > k) top.pop();
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  const logZ = Math.log(sum) + max;
  function entry(i: number) {
    const bytes = tokenizer.tokenBytes(i);
    return {
      token: Buffer.from(bytes).toString('utf8'),
      bytes: Array.from(bytes),
      logprob: logits[i] - logZ,
    };
  }
  return { ...entry(id), top_logprobs: top.map(entry) };
}

function constraintFor(value: SamplingParams['structuredOutputs']) {
  if (value === undefined) return;
  check(
    object(value) && Object.keys(value).length === 1,
    'Specify one structured output constraint',
  );
  try {
    if ('choice' in value) {
      check(
        Array.isArray(value.choice) &&
          value.choice.length > 0 &&
          value.choice.length <= 1024 &&
          value.choice.every((s) => typeof s === 'string' && s.length && s.length <= 4096),
        'Expected nonempty text choices',
      );
      return new JsonConstraint([...new Set(value.choice)]);
    }
    if ('json_object' in value && value.json_object === true)
      return new JsonConstraint({ type: 'object' });
    if ('json' in value && object(value.json)) return new JsonConstraint(value.json);
    throw Error('Expected choice, json or json_object');
  } catch (e) {
    throw new VLLMError(messageOf(e), 400, 'BadRequestError', 'structured_outputs');
  }
}

export function validateIds(ids: readonly number[], size: number, name: string, empty = false) {
  check(Array.isArray(ids) && (empty || ids.length > 0), 'Expected token IDs for ' + name, name);
  for (const id of ids) bounds(id, name, 0, size - 1);
}

export class Sampler {
  readonly limit: number;
  private readonly allowed?: Set<number>;
  private readonly counts = new Map<number, number>();
  private readonly seen: Set<number>;
  private readonly rng: () => number;
  private readonly decoder = new TextDecoder('utf-8', { ignoreBOM: true });
  private readonly filter: StopBuffer;
  private readonly constraint?: JsonConstraint;
  private readonly stops: Set<number>;
  private generated = 0;

  constructor(
    private readonly tokenizer: Tokenizer,
    prompt: number[],
    private readonly p: SamplingParams,
    private readonly index: number,
    remaining: number,
  ) {
    const vocab = tokenizer.tokens.length;
    this.limit = bounds(p.maxTokens ?? Math.min(16, remaining), 'max_tokens', 1, remaining);
    bounds(p.minTokens ?? 0, 'min_tokens', 0, this.limit);
    bounds(p.temperature ?? 1, 'temperature', 0, 100, false);
    bounds(p.topK ?? 0, 'top_k', -1, 1_000_000);
    bounds(p.topP ?? 1, 'top_p', Number.MIN_VALUE, 1, false);
    bounds(p.minP ?? 0, 'min_p', 0, 1, false);
    bounds(p.repetitionPenalty ?? 1, 'repetition_penalty', Number.MIN_VALUE, 100, false);
    bounds(p.frequencyPenalty ?? 0, 'frequency_penalty', -2, 2, false);
    bounds(p.presencePenalty ?? 0, 'presence_penalty', -2, 2, false);
    if (p.logprobs !== undefined) bounds(p.logprobs, 'logprobs', 0, 20);
    for (const flag of [p.ignoreEos, p.skipSpecialTokens, p.includeStopStrInOutput])
      check(flag === undefined || typeof flag === 'boolean', 'Expected a boolean sampling option');
    if (p.seed !== undefined) bounds(p.seed, 'seed', -2147483648, 4294967295);
    this.rng = random(p.seed === undefined ? undefined : p.seed + index);
    this.seen = new Set(prompt);
    const stops = typeof p.stop === 'string' ? [p.stop] : (p.stop ?? []);
    check(
      Array.isArray(stops) &&
        stops.length <= 128 &&
        stops.every((s) => typeof s === 'string' && s.length > 0 && s.length <= 4096),
      'Expected nonempty stop strings',
      'stop',
    );
    this.filter = new StopBuffer([...stops]);
    if (p.allowedTokenIds !== undefined) {
      validateIds(p.allowedTokenIds, vocab, 'allowed_token_ids');
      this.allowed = new Set(p.allowedTokenIds);
    }
    if (p.stopTokenIds !== undefined) validateIds(p.stopTokenIds, vocab, 'stop_token_ids', true);
    this.stops = new Set(p.stopTokenIds);
    if (p.logitBias !== undefined) {
      check(object(p.logitBias), 'Expected a logit_bias object');
      for (const [token, bias] of Object.entries(p.logitBias)) {
        check(/^(0|[1-9]\d*)$/.test(token), 'Expected a token ID in logit_bias');
        bounds(Number(token), 'logit_bias', 0, vocab - 1);
        bounds(bias, 'logit_bias', -100, 100, false);
      }
    }
    this.constraint = constraintFor(p.structuredOutputs);
    if (this.constraint)
      check(
        !stops.length && !this.stops.size && !p.minTokens && !p.ignoreEos,
        'Structured outputs use their own stopping rules',
      );
  }

  private pick(scores: Float32Array) {
    const p = this.p;
    const penalty = p.repetitionPenalty ?? 1;
    if (penalty !== 1)
      for (const id of this.seen)
        scores[id] = scores[id] < 0 ? scores[id] * penalty : scores[id] / penalty;
    if (p.presencePenalty || p.frequencyPenalty)
      for (const [id, n] of this.counts)
        scores[id] -= (p.presencePenalty ?? 0) + (p.frequencyPenalty ?? 0) * n;
    if (p.logitBias)
      for (const [id, bias] of Object.entries(p.logitBias)) scores[Number(id)] += bias;
    if (this.generated < (p.minTokens ?? 0)) {
      if (!p.ignoreEos) for (const id of this.tokenizer.end) scores[id] = -Infinity;
      for (const id of this.stops) scores[id] = -Infinity;
    }
    const selection = this.constraint && allowedTokens(this.tokenizer, this.constraint);
    const ids = Array.isArray(selection) ? selection : undefined;
    const eligible = (id: number) =>
      this.tokenizer.tokens[id] !== '' &&
      (!this.allowed || this.allowed.has(id)) &&
      (typeof selection !== 'function' || selection(id)) &&
      Number.isFinite(scores[id]);
    const temperature = p.temperature ?? 1;
    if (temperature < 1e-5 || p.topK === 1) {
      let best = -1,
        max = -Infinity;
      for (let i = 0; i < (ids?.length ?? scores.length); i++) {
        const id = ids ? ids[i] : i;
        if (scores[id] > max && eligible(id)) {
          best = id;
          max = scores[id];
        }
      }
      check(best >= 0, 'No valid next token for these sampling constraints');
      return best;
    }
    const order = rankTokens(scores, ids, eligible);
    check(order.length, 'No valid next token for these sampling constraints');
    const n = p.topK && p.topK > 0 ? Math.min(p.topK, order.length) : order.length;
    const weights = new Float64Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const w = Math.exp((scores[order[i]] - scores[order[0]]) / temperature);
      if (w < (p.minP ?? 0)) break;
      sum += weights[i] = w;
    }
    let mass = 0,
      last = 0;
    for (; last < n; last++) {
      mass += weights[last];
      if (mass >= sum * (p.topP ?? 1)) break;
    }
    let draw = this.rng() * mass;
    for (let i = 0; i < last; i++) if ((draw -= weights[i]) <= 0) return order[i];
    return order[Math.min(last, n - 1)];
  }

  next(logits: Float32Array, cachedTokens: number): Delta {
    const { p, tokenizer, constraint } = this;
    const id = this.pick(p.logprobs === undefined ? logits : logits.slice());
    this.generated++;
    this.counts.set(id, (this.counts.get(id) ?? 0) + 1);
    this.seen.add(id);
    const eos = tokenizer.end.has(id) && !p.ignoreEos;
    const stopId = this.stops.has(id);
    const skip =
      (p.skipSpecialTokens !== false && (tokenizer.isSpecial(id) || tokenizer.end.has(id))) ||
      ((eos || stopId) && !p.includeStopStrInOutput);
    const bytes = tokenizer.tokenBytes(id);
    if (constraint && !eos) constraint.advance(bytes);
    let text = skip ? '' : this.decoder.decode(bytes, { stream: true });
    const length = this.generated >= this.limit;
    const terminal = eos || stopId || constraint?.finished;
    if (terminal || length) text += this.decoder.decode();
    const piece =
      this.generated <= (p.minTokens ?? 0)
        ? { text, done: false, matched: undefined }
        : this.filter.push(text);
    const delta: Delta = { index: this.index, text: piece.text, tokenIds: [id], cachedTokens };
    if (p.logprobs !== undefined) delta.logprobs = [probability(tokenizer, logits, id, p.logprobs)];
    if (piece.done) {
      delta.stopReason = piece.matched;
      if (p.includeStopStrInOutput) delta.text += piece.matched;
    } else if (stopId) delta.stopReason = id;
    if (terminal || piece.done || length) {
      delta.finishReason = terminal || piece.done || constraint?.complete ? 'stop' : 'length';
      if (!piece.done) delta.text += this.filter.flush();
    }
    return delta;
  }
}
