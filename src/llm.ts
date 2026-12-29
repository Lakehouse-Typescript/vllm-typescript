import { score, rerank } from './scoring.js';
import type { TextInput } from './protocol.js';
import { turns } from './tools.js';
import { availableParallelism } from 'node:os';
import { basename } from 'node:path';
import { randomUUID } from 'node:crypto';
import { BlockPool } from './cache.js';
import { bounds, check, object } from './errors.js';
import { startExecutor } from './model/executor.js';
import { inspectModel } from './model/checkpoint.js';
import { Tokenizer } from './model/tokenizer.js';
import { Sampler, validateIds } from './sampling.js';
import { Scheduler, type Sequence } from './scheduler.js';
import { GenerationStream } from './stream.js';
import type {
  CompletionOutput,
  Delta,
  EmbeddingOutput,
  EngineOptions,
  Message,
  ModelInfo,
  Prompt,
  RequestOptions,
  RequestOutput,
  SamplingParams,
} from './types.js';

export class LLM {
  private constructor(
    readonly model: Readonly<ModelInfo>,
    private readonly tokenizer: Tokenizer,
    private readonly scheduler: Scheduler,
  ) {}

  static async load(options: EngineOptions) {
    check(
      object(options) && typeof options.model === 'string' && options.model,
      'Expected a model path',
    );
    const name =
      options.servedModelName ?? basename(options.model).replace(/\.(?:gguf|safetensors)$/i, '');
    check(
      typeof name === 'string' && name.trim().length > 0 && name.length <= 256,
      'Invalid model name',
    );
    const device = options.device ?? 'cpu';
    check(device === 'cpu' || device === 'webgpu', 'Expected cpu or webgpu');
    check(
      options.adapter === undefined ||
        (device === 'webgpu' && typeof options.adapter === 'string' && options.adapter.length),
      'Adapter selection requires a WebGPU device',
    );
    const threads = bounds(
      options.threads ?? (device === 'cpu' ? Math.min(4, availableParallelism()) : 1),
      'threads',
      1,
      device === 'cpu' ? 32 : 1,
    );
    const maxWeightBytes = bounds(
      options.maxWeightBytes ?? 4 * 1024 ** 3,
      'maxWeightBytes',
      1,
      Number.MAX_SAFE_INTEGER,
    );
    const kvBudget = bounds(
      options.kvCacheBytes ?? 512 * 1024 ** 2,
      'kvCacheBytes',
      1,
      Number.MAX_SAFE_INTEGER,
    );
    const maxSeqs = bounds(options.maxNumSeqs ?? 16, 'maxNumSeqs', 1, 1024);
    const maxTokens = bounds(options.maxNumBatchedTokens ?? 32, 'maxNumBatchedTokens', 1, 4096);
    const queueSize = bounds(options.maxQueueSize ?? 256, 'maxQueueSize', 0, 100000);
    const blockSize = bounds(options.blockSize ?? 16, 'blockSize', 1, 1024);
    check(
      options.enablePrefixCaching === undefined || typeof options.enablePrefixCaching === 'boolean',
      'Expected a boolean for enablePrefixCaching',
    );
    const { metadata, parameters } = inspectModel(options.model);
    check(parameters * 4 <= maxWeightBytes, 'Model exceeds the decoded weight memory limit');
    const tokenizer = new Tokenizer(metadata);
    const executor = await startExecutor({
      model: options.model,
      threads,
      blockSize,
      maxWeightBytes,
      device,
      adapter: options.adapter,
    });
    try {
      const { architecture, context, dimension, kvBytesPerToken, adapter } = executor.info;
      const capacity = kvBytesPerToken ? Math.floor(kvBudget / (kvBytesPerToken * blockSize)) : 0;
      const maxLen = Math.min(context, kvBytesPerToken ? capacity * blockSize : context, 131072);
      check(maxLen >= 2, 'KV cache budget is too small for one block');
      const maxModelLen = bounds(options.maxModelLen ?? maxLen, 'maxModelLen', 2, maxLen);
      const numBlocks = Math.min(
        capacity,
        2 * maxSeqs * Math.ceil(maxModelLen / blockSize),
        262144,
      );
      const pool = new BlockPool(blockSize, numBlocks, options.enablePrefixCaching ?? true);
      const scheduler = new Scheduler(executor, pool, maxSeqs, maxTokens, queueSize);
      return new LLM(
        Object.freeze({
          name,
          architecture,
          dimension,
          vocabSize: tokenizer.tokens.length,
          task: tokenizer.bert ? 'embed' : 'generate',
          maxModelLen,
          blockSize,
          numBlocks,
          kvBytesPerToken,
          parameters,
          threads,
          device,
          adapter,
        }),
        tokenizer,
        scheduler,
      );
    } catch (e) {
      await executor.close();
      throw e;
    }
  }

  get healthy() {
    return this.scheduler.healthy;
  }
  stats() {
    return this.scheduler.stats();
  }
  resetPrefixCache() {
    return this.scheduler.pool.reset();
  }
  abort(requestId: string) {
    return this.scheduler.abort(requestId);
  }
  close() {
    return this.scheduler.close();
  }
  [Symbol.asyncDispose]() {
    return this.close();
  }

  tokenize(text: string, addSpecialTokens = true) {
    check(typeof text === 'string', 'Expected prompt text');
    return this.tokenizer.encode(text, true, addSpecialTokens);
  }
  detokenize(ids: readonly number[], skipSpecialTokens = true) {
    validateIds(ids, this.model.vocabSize, 'tokens', true);
    return this.tokenizer.decode(ids, skipSpecialTokens);
  }
  tokenStrings(ids: readonly number[]) {
    validateIds(ids, this.model.vocabSize, 'tokens', true);
    return ids.map((id) => this.tokenizer.tokens[id]);
  }
  renderChat(messages: readonly Message[], addGenerationPrompt = true) {
    const chatML = this.tokenizer.ids.has('<|im_start|>') && this.tokenizer.ids.has('<|im_end|>');
    check(
      chatML || this.tokenizer.ids.has('<|start_header_id|>'),
      'Model needs a supported chat template',
    );
    const header = (role: string) =>
      chatML
        ? '<|im_start|>' + role + '\n'
        : '<|start_header_id|>' + role + '<|end_header_id|>\n\n';
    const end = chatML ? '<|im_end|>\n' : '<|eot_id|>';
    const text = turns(messages)
      .map((m) => header(m.role) + m.content + end)
      .join('');
    return text + (addGenerationPrompt ? header('assistant') : '');
  }
  chat(messages: readonly Message[], params: SamplingParams = {}, options: RequestOptions = {}) {
    return this.generate(this.renderChat(messages), params, options);
  }
  streamChat(
    messages: readonly Message[],
    params: SamplingParams = {},
    options: RequestOptions = {},
  ) {
    return this.stream(this.renderChat(messages), params, options);
  }

  private encode(prompt: Prompt, generation: boolean) {
    const ids = typeof prompt === 'string' ? this.tokenize(prompt) : prompt;
    validateIds(ids, this.model.vocabSize, 'prompt');
    check(
      ids.length + Number(generation) <= this.model.maxModelLen,
      'Prompt exceeds the model context of ' + this.model.maxModelLen + ' tokens',
      'prompt',
    );
    return [...ids];
  }

  private start(prompts: readonly Prompt[], params: SamplingParams, options: RequestOptions) {
    check(this.model.task === 'generate', 'This model serves embeddings');
    check(Array.isArray(prompts) && prompts.length, 'Expected one or more prompts');
    check(
      params && typeof params === 'object' && !Array.isArray(params),
      'Expected sampling parameters',
    );
    const n = bounds(params.n ?? 1, 'n', 1, 128);
    check(n * prompts.length <= 1024, 'At most 1024 sequences per request');
    this.scheduler.checkCapacity(n * prompts.length);
    const p = structuredClone(params);
    const inputs = prompts.map((prompt) => this.encode(prompt, true));
    const requestId = options.requestId ?? randomUUID();
    const stream = new GenerationStream(
      requestId,
      (emit, end, ready) => {
        const sequences = inputs.flatMap((ids, i) =>
          Array.from({ length: n }, (_, j) => {
            const sampler = new Sampler(
              this.tokenizer,
              ids,
              p,
              j,
              this.model.maxModelLen - ids.length,
            );
            return {
              ids: ids.slice(),
              sampler,
              emit(item: Delta | Float32Array) {
                const delta = item as Delta;
                delta.index = i * n + j;
                emit(delta);
              },
            };
          }),
        );
        return this.scheduler.submit(requestId, sequences, options, end, ready);
      },
      () => this.scheduler.schedule(),
    );
    return { inputs, stream, n };
  }

  stream(prompt: Prompt, params: SamplingParams = {}, options: RequestOptions = {}) {
    return this.streamBatch([prompt], params, options);
  }

  streamBatch(
    prompts: readonly Prompt[],
    params: SamplingParams = {},
    options: RequestOptions = {},
  ) {
    return this.start(prompts, params, options).stream;
  }

  async generate(prompt: Prompt, params: SamplingParams = {}, options: RequestOptions = {}) {
    return (await this.generateBatch([prompt], params, options))[0];
  }

  async generateBatch(
    prompts: readonly Prompt[],
    params: SamplingParams = {},
    options: RequestOptions = {},
  ): Promise<RequestOutput[]> {
    const { inputs, stream, n } = this.start(prompts, params, options);
    const outputs = inputs.map(() =>
      Array.from({ length: n }, (_, index): CompletionOutput => ({
        index,
        text: '',
        tokenIds: [],
        cachedTokens: 0,
        finishReason: 'length',
      })),
    );
    for await (const part of stream) {
      const output = outputs[Math.floor(part.index / n)][part.index % n];
      output.text += part.text;
      output.tokenIds.push(...part.tokenIds);
      if (part.logprobs) (output.logprobs ??= []).push(...part.logprobs);
      if (part.finishReason) output.finishReason = part.finishReason;
      if (part.stopReason !== undefined) output.stopReason = part.stopReason;
      output.cachedTokens = part.cachedTokens;
    }
    return inputs.map((promptTokenIds, i) => ({
      requestId: stream.requestId,
      promptTokenIds,
      outputs: outputs[i],
      numCachedTokens: outputs[i][0].cachedTokens,
    }));
  }

  score(queries: TextInput, documents: TextInput, options: RequestOptions = {}) {
    return score(this, queries, documents, options);
  }

  rerank(query: string, documents: TextInput, topN = 0, options: RequestOptions = {}) {
    return rerank(this, query, documents, topN, options);
  }

  async embed(input: Prompt, options: RequestOptions = {}) {
    return (await this.embedBatch([input], options))[0];
  }

  async embedBatch(
    inputs: readonly Prompt[],
    options: RequestOptions = {},
  ): Promise<EmbeddingOutput[]> {
    check(
      Array.isArray(inputs) && inputs.length > 0 && inputs.length <= 1024,
      'Expected 1 to 1024 inputs',
    );
    this.scheduler.checkCapacity(1);
    const results = new Array<EmbeddingOutput>(inputs.length);
    // Group text before tokenizing. For token or mixed batches, compare whole
    // validated ID sequences as well. Every logical row owns its arrays.
    const textRows = new Map<string, number[]>();
    const tokenRows = inputs.every((input) => typeof input === 'string')
      ? undefined
      : new Map<string, number[]>();
    const sequences: Sequence[] = [];
    for (const [i, input] of inputs.entries()) {
      const known = typeof input === 'string' && textRows.get(input);
      if (known) {
        known.push(i);
        continue;
      }
      const ids = this.encode(input, false);
      const key = tokenRows ? ids.join(',') : '';
      const group = tokenRows?.get(key);
      const positions = group ?? [];
      positions.push(i);
      if (typeof input === 'string') textRows.set(input, positions);
      if (group) continue;
      this.scheduler.checkCapacity(sequences.length + 1);
      tokenRows?.set(key, positions);
      sequences.push({
        ids,
        emit(row) {
          const embedding = Array.from(row as Float32Array);
          results[i] = { promptTokenIds: ids, embedding };
          for (let j = 1; j < positions.length; j++)
            results[positions[j]] = { promptTokenIds: ids.slice(), embedding: embedding.slice() };
        },
      });
    }
    return new Promise((resolve, reject) => {
      this.scheduler.submit(options.requestId ?? randomUUID(), sequences, options, (error) =>
        error === undefined ? resolve(results) : reject(error),
      );
    });
  }
}
