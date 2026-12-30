import { planTools } from './tools.js';
import { once } from 'node:events';
import type { ServerResponse } from 'node:http';
import { bounds, check, object } from './errors.js';
import type { LLM } from './llm.js';
import type {
  ChatRequest,
  CompletionRequest,
  EmbeddingRequest,
  GenerationRequest,
  Usage,
} from './protocol.js';
import type { Delta, Prompt, RequestOptions, SamplingParams } from './types.js';

function prompts(value: unknown): readonly Prompt[] {
  if (typeof value === 'string') return [value];
  check(Array.isArray(value) && value.length, 'Expected text, token IDs or a batch of prompts');
  if (typeof value[0] === 'number') return [value];
  check(
    value.every((v) => typeof v === 'string') || value.every(Array.isArray),
    'Expected a homogeneous prompt batch',
  );
  return value;
}

export function flags(body: Record<string, unknown>, ...keys: string[]) {
  for (const key of keys)
    check(body[key] == null || typeof body[key] === 'boolean', 'Expected boolean ' + key, key);
}

export async function embeddings(llm: LLM, body: EmbeddingRequest, options: RequestOptions) {
  const { encoding_format: format = 'float', dimensions } = body;
  check(format === 'float' || format === 'base64', 'Expected float or base64', 'encoding_format');
  if (dimensions !== undefined) bounds(dimensions, 'dimensions', 1, llm.model.dimension);
  const outputs = await llm.embedBatch(prompts(body.input), options);
  const tokens = outputs.reduce((n, item) => n + item.promptTokenIds.length, 0);
  const data = outputs.map(({ embedding }, index) => {
    if (dimensions && dimensions < embedding.length) {
      embedding.length = dimensions;
      const norm = Math.sqrt(embedding.reduce((s, x) => s + x * x, 0)) || 1;
      embedding = embedding.map((x) => x / norm);
    }
    if (format === 'float') return { index, object: 'embedding', embedding };
    const bytes = Buffer.allocUnsafe(embedding.length * 4);
    embedding.forEach((v, i) => bytes.writeFloatLE(v, i * 4));
    return { index, object: 'embedding', embedding: bytes.toString('base64') };
  });
  return {
    object: 'list',
    data,
    model: llm.model.name,
    usage: { prompt_tokens: tokens, total_tokens: tokens },
  };
}

function sampling(body: GenerationRequest, chat: boolean): SamplingParams {
  const b = body as ChatRequest;
  if (chat) {
    check(
      b.logprobs == null || typeof b.logprobs === 'boolean',
      'Expected a boolean for chat logprobs',
    );
    check(b.top_logprobs == null || b.logprobs, 'top_logprobs requires logprobs');
    check(b.max_completion_tokens == null || b.max_tokens == null, 'Specify a single token limit');
  }
  let structured = body.structured_outputs;
  const format = body.response_format;
  if (format) {
    check(!structured, 'Specify just one of structured_outputs and response_format');
    if (format.type === 'json_object') structured = { json_object: true };
    else if (format.type === 'json_schema') {
      check(
        object(format.json_schema) && object(format.json_schema.schema),
        'Expected json_schema.schema',
      );
      structured = { json: format.json_schema.schema };
    } else check(format.type === 'text', 'Expected text, json_object or json_schema');
  }
  return {
    n: b.n,
    maxTokens: chat ? (b.max_completion_tokens ?? b.max_tokens) : b.max_tokens,
    minTokens: b.min_tokens,
    temperature: b.temperature,
    topP: b.top_p,
    topK: b.top_k,
    minP: b.min_p,
    seed: b.seed,
    stop: b.stop,
    stopTokenIds: b.stop_token_ids,
    ignoreEos: b.ignore_eos,
    skipSpecialTokens: b.skip_special_tokens,
    includeStopStrInOutput: b.include_stop_str_in_output,
    presencePenalty: b.presence_penalty,
    frequencyPenalty: b.frequency_penalty,
    repetitionPenalty: b.repetition_penalty,
    allowedTokenIds: b.allowed_token_ids,
    logitBias: b.logit_bias,
    structuredOutputs: structured,
    logprobs: chat
      ? b.logprobs
        ? (b.top_logprobs ?? 0)
        : undefined
      : (body as CompletionRequest).logprobs,
  };
}

interface TextCursor {
  offset: number;
  decoder?: TextDecoder;
}

function textScores(part: Delta, cursor: TextCursor) {
  if (!part.logprobs) return null;
  const rows = part.logprobs;
  return {
    tokens: rows.map((r) => r.token),
    token_logprobs: rows.map((r) => r.logprob),
    top_logprobs: rows.map((row) =>
      Object.fromEntries([...row.top_logprobs, row].map((t) => [t.token, t.logprob])),
    ),
    text_offset: rows.map((row) => {
      // Token text may contain a replacement character for a partial UTF-8
      // sequence. Count each code point once, when its last byte arrives.
      const start = cursor.offset;
      cursor.decoder ??= new TextDecoder();
      const text = cursor.decoder.decode(Uint8Array.from(row.bytes), { stream: true });
      cursor.offset += Array.from(text).length;
      return start;
    }),
  };
}

export async function writeEvent(res: ServerResponse, event: unknown, signal: AbortSignal) {
  signal.throwIfAborted();
  if (!res.write('data: ' + (event === '[DONE]' ? event : JSON.stringify(event)) + '\n\n'))
    await once(res, 'drain', { signal });
}

const common = [
  'model',
  'stream',
  'stream_options',
  'max_tokens',
  'temperature',
  'top_k',
  'top_p',
  'min_p',
  'min_tokens',
  'n',
  'seed',
  'stop',
  'stop_token_ids',
  'include_stop_str_in_output',
  'skip_special_tokens',
  'ignore_eos',
  'frequency_penalty',
  'presence_penalty',
  'repetition_penalty',
  'allowed_token_ids',
  'logit_bias',
  'return_token_ids',
  'structured_outputs',
  'response_format',
  'user',
  'logprobs',
  'priority',
  'request_id',
  'cache_salt',
];
const chatFields = new Set([
  ...common,
  'messages',
  'max_completion_tokens',
  'top_logprobs',
  'tools',
  'tool_choice',
  'parallel_tool_calls',
]);
const completionFields = new Set([...common, 'prompt', 'echo']);

export async function completion(
  llm: LLM,
  res: ServerResponse,
  input: Record<string, unknown>,
  chat: boolean,
  options: RequestOptions & { signal: AbortSignal; requestId: string },
) {
  const fields = chat ? chatFields : completionFields;
  for (const key of Object.keys(input)) check(fields.has(key), 'Unsupported parameter ' + key, key);
  flags(input, 'stream', 'echo', 'return_token_ids');
  const b = input as unknown as CompletionRequest;
  if (b.stream_options != null) {
    check(b.stream && object(b.stream_options), 'stream_options requires streaming');
    flags(b.stream_options, 'include_usage', 'continuous_usage_stats');
  }
  const params = sampling(b, chat);
  const n = params.n ?? 1;
  const request = input as unknown as ChatRequest;
  if (chat)
    check(Array.isArray(request.messages) && request.messages.length, 'Expected nonempty messages');
  const plan = chat ? planTools(request) : undefined;
  if (plan) {
    check(
      !params.structuredOutputs && params.logprobs === undefined,
      'Tool calls use their own JSON constraints and scoring',
    );
    params.structuredOutputs = { json: plan.schema };
  }
  const batch = chat ? [llm.renderChat(plan?.messages ?? request.messages)] : prompts(b.prompt);
  const ids = batch.map((prompt) => (typeof prompt === 'string' ? llm.tokenize(prompt) : prompt));
  if (chat && params.maxTokens === undefined)
    params.maxTokens = Math.min(256, llm.model.maxModelLen - ids[0].length);
  const echo = b.echo
    ? batch.map((p, i) => (typeof p === 'string' ? p : llm.detokenize(ids[i])))
    : [];
  check(
    !b.echo || params.logprobs === undefined,
    'echo with prompt log probabilities requires prompt scoring',
  );
  const base = {
    id: (chat ? 'chatcmpl-' : 'cmpl-') + options.requestId,
    created: Math.floor(Date.now() / 1000),
    model: llm.model.name,
    object: chat ? (b.stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion',
  };
  const promptTokens = ids.reduce((s, x) => s + x.length, 0);
  let generated = 0,
    cached = 0;
  const usage = (): Usage => ({
    prompt_tokens: promptTokens,
    completion_tokens: generated,
    total_tokens: promptTokens + generated,
    prompt_tokens_details: { cached_tokens: cached },
  });
  const cursors = new Map<number, TextCursor>();
  function choice(part: Delta, index: number) {
    const promptIndex = Math.floor(index / n);
    const first = !cursors.has(index);
    const prefix = first ? (echo[promptIndex] ?? '') : '';
    const cursor = cursors.get(index) ?? { offset: 0 };
    if (first) cursors.set(index, cursor);
    generated += part.tokenIds.length;
    if (first && index % n === 0) cached += part.cachedTokens;
    const common = {
      index,
      finish_reason: part.finishReason ?? null,
      stop_reason: part.stopReason ?? null,
      token_ids: b.return_token_ids ? part.tokenIds : undefined,
    };
    if (!chat)
      return {
        ...common,
        text: prefix + part.text,
        logprobs: textScores(part, cursor),
        prompt_token_ids: b.return_token_ids && first ? ids[promptIndex] : undefined,
      };
    if (plan) return { ...common, logprobs: null, ...plan.output(part, first, !!b.stream) };
    const message = { role: 'assistant', content: part.text };
    return {
      ...common,
      logprobs: part.logprobs ? { content: part.logprobs } : null,
      ...(b.stream
        ? { delta: { role: first ? 'assistant' : undefined, content: part.text } }
        : { message }),
    };
  }
  const promptIds = chat && b.return_token_ids ? ids[0] : undefined;
  if (!b.stream) {
    const result = await llm.generateBatch(ids, params, options);
    const choices = result.flatMap((r, i) => r.outputs.map((o) => choice(o, i * n + o.index)));
    return { ...base, choices, prompt_token_ids: promptIds, usage: usage() };
  }
  const source = llm.streamBatch(ids, params, options);
  const include = b.stream_options?.include_usage;
  const continuous = include && b.stream_options?.continuous_usage_stats;
  try {
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache',
      'x-accel-buffering': 'no',
    });
    res.flushHeaders();
    for await (const part of source) {
      const first = !cursors.size;
      const choices = [choice(part, part.index)];
      await writeEvent(
        res,
        {
          ...base,
          choices,
          prompt_token_ids: first ? promptIds : undefined,
          usage: continuous ? usage() : include ? null : undefined,
        },
        options.signal,
      );
    }
    if (include) await writeEvent(res, { ...base, choices: [], usage: usage() }, options.signal);
    await writeEvent(res, '[DONE]', options.signal);
    res.end();
  } finally {
    await source.return();
  }
}
