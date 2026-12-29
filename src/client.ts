import { VLLMError, object } from './errors.js';
import type {
  ScoreRequest,
  ScoreResponse,
  RerankRequest,
  RerankResponse,
  ChatChunk,
  ChatRequest,
  ChatResponse,
  CompletionChunk,
  CompletionRequest,
  CompletionResponse,
  EmbeddingRequest,
  EmbeddingResponse,
  ModelCard,
  TokenizeRequest,
  TokenizeResponse,
} from './protocol.js';

export type * from './protocol.js';
export type { Message, FunctionTool, ToolChoice, ToolCall, JsonSchema } from './types.js';
export { VLLMError } from './errors.js';

export interface ClientOptions {
  baseURL?: string;
  apiKey?: string;
  fetch?: typeof fetch;
}
export interface CallOptions {
  signal?: AbortSignal;
  requestId?: string;
}

function apiError(payload: unknown, status: number) {
  const error = object(payload) && object(payload.error) ? payload.error : {};
  return new VLLMError(
    String(error.message ?? 'HTTP ' + status),
    status,
    String(error.type ?? 'APIError'),
    typeof error.param === 'string' ? error.param : undefined,
  );
}

function protocolError(detail: string) {
  return new VLLMError(detail, 502, 'ProtocolError');
}

// An event may span several reads, UTF-8 characters and data lines.
async function* events<T>(response: Response, signal: AbortSignal): AsyncGenerator<T> {
  if (!response.body) throw protocolError('Missing event stream');
  const reader = response.body.getReader();
  const cancel = () => {
    void reader.cancel(signal.reason).catch(() => {});
  };
  signal.addEventListener('abort', cancel, { once: true });
  const decoder = new TextDecoder();
  const fragments: string[] = [];
  let skipLF = false,
    data: string[] = [];
  try {
    for (;;) {
      signal.throwIfAborted();
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      const chunk = decoder.decode(value, { stream: !done });
      let start = 0;
      for (let i = 0; i < chunk.length; i++) {
        const c = chunk[i];
        // A CR terminates the line immediately. Discard an optional LF even
        // when it arrives in a separate read.
        if (skipLF) {
          skipLF = false;
          if (c === '\n') {
            start = i + 1;
            continue;
          }
        }
        if (c !== '\r' && c !== '\n') continue;
        skipLF = c === '\r';
        const tail = chunk.slice(start, i);
        const line = fragments.length ? fragments.join('') + tail : tail;
        fragments.length = 0;
        start = i + 1;
        if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
        if (line || !data.length) continue;
        const raw = data.join('\n');
        data = [];
        if (raw === '[DONE]') return;
        let item: unknown;
        try {
          item = JSON.parse(raw);
        } catch {
          throw protocolError('Invalid JSON in event stream');
        }
        if (!object(item)) throw protocolError('Invalid completion event');
        if (item.error)
          throw apiError(
            item,
            object(item.error) && typeof item.error.code === 'number' ? item.error.code : 500,
          );
        if (!Array.isArray(item.choices))
          throw protocolError('Missing choices in completion event');
        yield item as T;
        // One read can contain several events. The caller can abort between them.
        signal.throwIfAborted();
      }
      if (start < chunk.length) fragments.push(chunk.slice(start));
      if (done) throw protocolError('Event stream ended before [DONE]');
    }
  } finally {
    signal.removeEventListener('abort', cancel);
    cancel();
    reader.releaseLock();
  }
}

export class VLLMClient {
  private readonly root: string;
  private readonly send: typeof fetch;
  private readonly apiKey?: string;
  constructor(options: ClientOptions = {}) {
    this.root = (options.baseURL ?? 'http://127.0.0.1:8000')
      .replace(/\/+$/, '')
      .replace(/\/v1$/, '');
    this.send = options.fetch ?? globalThis.fetch.bind(globalThis);
    this.apiKey = options.apiKey;
  }
  private async request(path: string, input: unknown, options: CallOptions) {
    options.signal?.throwIfAborted();
    const headers = new Headers();
    if (this.apiKey) headers.set('authorization', 'Bearer ' + this.apiKey);
    if (options.requestId) headers.set('x-request-id', options.requestId);
    if (input !== undefined) headers.set('content-type', 'application/json');
    const response = await this.send(this.root + path, {
      headers,
      signal: options.signal,
      method: input === undefined ? 'GET' : 'POST',
      body: JSON.stringify(input),
    });
    if (options.signal?.aborted) {
      void response.body?.cancel(options.signal.reason).catch(() => {});
      options.signal.throwIfAborted();
    }
    if (!response.ok) {
      const text = await response.text();
      let payload: unknown;
      try {
        payload = JSON.parse(text);
      } catch {
        payload = { error: { message: text || response.statusText } };
      }
      throw apiError(payload, response.status);
    }
    return response;
  }
  private async json<T>(path: string, input: unknown, options: CallOptions): Promise<T> {
    const response = await this.request(path, input, options);
    try {
      return (await response.json()) as T;
    } catch (e) {
      if (e instanceof SyntaxError) throw protocolError('Invalid JSON response');
      throw e;
    }
  }
  private async stream<T>(path: string, input: unknown, options: CallOptions) {
    const controller = new AbortController();
    const signal = options.signal
      ? AbortSignal.any([options.signal, controller.signal])
      : controller.signal;
    const response = await this.request(path, input, { ...options, signal });
    const source = events<T>(response, signal);
    const stream: AsyncIterableIterator<T> = {
      [Symbol.asyncIterator]() {
        return this;
      },
      async next() {
        try {
          return await source.next();
        } catch (e) {
          if (controller.signal.aborted) return { done: true, value: undefined };
          throw e;
        }
      },
      async return() {
        controller.abort();
        await source.return(undefined);
        if (response.body && !response.body.locked) void response.body.cancel().catch(() => {});
        return { done: true, value: undefined };
      },
    };
    return stream;
  }
  models(options: CallOptions = {}) {
    return this.json<{ object: 'list'; data: ModelCard[] }>('/v1/models', undefined, options);
  }
  async health(options: CallOptions = {}) {
    const response = await this.request('/health', undefined, options);
    void response.body?.cancel().catch(() => {});
    return true;
  }
  version(options: CallOptions = {}) {
    return this.json<{ version: string }>('/version', undefined, options);
  }
  score(input: ScoreRequest, options: CallOptions = {}) {
    return this.json<ScoreResponse>('/score', input, options);
  }
  rerank(
    input: RerankRequest & { return_documents: false },
    options?: CallOptions,
  ): Promise<RerankResponse<false>>;
  rerank(
    input: RerankRequest & { return_documents?: true },
    options?: CallOptions,
  ): Promise<RerankResponse>;
  rerank(input: RerankRequest, options?: CallOptions): Promise<RerankResponse<boolean>>;
  rerank(input: RerankRequest, options: CallOptions = {}) {
    return this.json<RerankResponse<boolean>>('/rerank', input, options);
  }
  tokenize(input: TokenizeRequest, options: CallOptions = {}) {
    return this.json<TokenizeResponse>('/tokenize', input, options);
  }
  detokenize(input: { model?: string; tokens: readonly number[] }, options: CallOptions = {}) {
    return this.json<{ prompt: string }>('/detokenize', input, options);
  }
  embeddings(
    input: EmbeddingRequest & { encoding_format: 'base64' },
    options?: CallOptions,
  ): Promise<EmbeddingResponse<string>>;
  embeddings(
    input: EmbeddingRequest & { encoding_format?: 'float' },
    options?: CallOptions,
  ): Promise<EmbeddingResponse>;
  embeddings(
    input: EmbeddingRequest,
    options?: CallOptions,
  ): Promise<EmbeddingResponse<number[] | string>>;
  embeddings(input: EmbeddingRequest, options: CallOptions = {}) {
    return this.json<EmbeddingResponse<number[] | string>>('/v1/embeddings', input, options);
  }
  chat(
    input: ChatRequest & { stream: true },
    options?: CallOptions,
  ): Promise<AsyncIterableIterator<ChatChunk>>;
  chat(input: ChatRequest & { stream?: false }, options?: CallOptions): Promise<ChatResponse>;
  chat(
    input: ChatRequest,
    options?: CallOptions,
  ): Promise<ChatResponse | AsyncIterableIterator<ChatChunk>>;
  chat(input: ChatRequest, options: CallOptions = {}) {
    return input.stream
      ? this.stream<ChatChunk>('/v1/chat/completions', input, options)
      : this.json<ChatResponse>('/v1/chat/completions', input, options);
  }
  complete(
    input: CompletionRequest & { stream: true },
    options?: CallOptions,
  ): Promise<AsyncIterableIterator<CompletionChunk>>;
  complete(
    input: CompletionRequest & { stream?: false },
    options?: CallOptions,
  ): Promise<CompletionResponse>;
  complete(
    input: CompletionRequest,
    options?: CallOptions,
  ): Promise<CompletionResponse | AsyncIterableIterator<CompletionChunk>>;
  complete(input: CompletionRequest, options: CallOptions = {}) {
    return input.stream
      ? this.stream<CompletionChunk>('/v1/completions', input, options)
      : this.json<CompletionResponse>('/v1/completions', input, options);
  }
}
