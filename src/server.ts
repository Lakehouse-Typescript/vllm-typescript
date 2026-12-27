import { scoringResponse } from './scoring.js';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { randomUUID, timingSafeEqual } from 'node:crypto';
import { createRequire } from 'node:module';
import { completion, embeddings, flags } from './api.js';
import { bounds, check, object, VLLMError } from './errors.js';
import type { LLM } from './llm.js';
import type { EngineStats, Message } from './types.js';
import type { EmbeddingRequest } from './protocol.js';

export const version: string = createRequire(import.meta.url)('../package.json').version;
export interface ServerOptions {
  host?: string;
  port?: number;
  apiKey?: string;
  maxBodyBytes?: number;
}

async function read(req: IncomingMessage, limit: number) {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > limit) {
      req.resume();
      throw new VLLMError('Request body too large', 413, 'PayloadTooLargeError');
    }
    chunks.push(chunk);
  }
  let value: unknown;
  try {
    value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
  } catch {
    throw new VLLMError('Expected a UTF-8 JSON body');
  }
  check(object(value), 'Expected a JSON object');
  return Object.fromEntries(Object.entries(value).filter(([, v]) => v != null));
}

function json(res: ServerResponse, data: unknown, status = 200) {
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(data));
}

function metrics(s: EngineStats, name: string) {
  const label = '{model_name=' + JSON.stringify(name) + '}';
  const gauges = {
    num_requests_running: s.running,
    num_requests_waiting: s.waiting,
    kv_cache_usage_perc: s.totalBlocks ? s.usedBlocks / s.totalBlocks : 0,
    prefix_cache_blocks: s.cachedBlocks,
  };
  const counters = {
    prefix_cache_queries_total: s.prefixCacheQueries,
    prefix_cache_hits_total: s.prefixCacheHits,
    prompt_tokens_total: s.promptTokens,
    generation_tokens_total: s.generationTokens,
    request_success_total: s.finished,
    request_aborted_total: s.aborted,
    request_failed_total: s.failed,
    batches_total: s.batches,
  };
  return Object.entries({ ...gauges, ...counters })
    .map(
      ([key, value]) =>
        '# TYPE vllm:' +
        key +
        (key in gauges ? ' gauge' : ' counter') +
        '\nvllm:' +
        key +
        label +
        ' ' +
        value +
        '\n',
    )
    .join('');
}

const endpoints = new Set([
  '/v1/chat/completions',
  '/v1/completions',
  '/v1/embeddings',
  '/tokenize',
  '/detokenize',
  '/score',
  '/v1/score',
  '/rerank',
  '/v1/rerank',
  '/v2/rerank',
]);
export async function startServer(llm: LLM, options: ServerOptions = {}) {
  const port = bounds(options.port ?? 8000, 'port', 0, 65535);
  const host = options.host ?? '127.0.0.1';
  const limit = bounds(options.maxBodyBytes ?? 2 ** 20, 'maxBodyBytes', 1, 2 ** 30);
  check(
    options.apiKey === undefined || (typeof options.apiKey === 'string' && !!options.apiKey.trim()),
    'Expected a nonempty API key',
  );
  const auth = options.apiKey && Buffer.from('Bearer ' + options.apiKey);
  const model = llm.model.name;
  const created = Math.floor(Date.now() / 1000);
  async function route(req: IncomingMessage, res: ServerResponse) {
    const path = req.url?.split('?')[0] ?? '/';
    const get = req.method === 'GET';
    if (get && path === '/health') {
      res.writeHead(llm.healthy ? 200 : 503).end();
      return;
    }
    if (auth) {
      const supplied = Buffer.from(req.headers.authorization ?? '');
      if (auth.length !== supplied.length || !timingSafeEqual(auth, supplied))
        throw new VLLMError('Invalid API key', 401, 'AuthenticationError');
    }
    if (get && path === '/version') return json(res, { version });
    if (get && path === '/metrics') {
      res.writeHead(200, { 'content-type': 'text/plain; version=0.0.4; charset=utf-8' });
      res.end(metrics(llm.stats(), model));
      return;
    }
    if (get && path === '/v1/models')
      return json(res, {
        object: 'list',
        data: [
          {
            id: model,
            created,
            object: 'model',
            owned_by: 'vllm',
            root: model,
            parent: null,
            max_model_len: llm.model.maxModelLen,
            permission: [],
          },
        ],
      });
    if (!endpoints.has(path)) throw new VLLMError('Unknown endpoint', 404, 'NotFoundError');
    if (req.method !== 'POST') throw new VLLMError('Expected POST', 405, 'MethodNotAllowedError');
    const controller = new AbortController();
    res.once('close', () => {
      if (!res.writableFinished) controller.abort();
    });
    const body = await read(req, limit);
    if (body.model !== undefined && body.model !== model)
      throw new VLLMError(
        'Unknown model. Use /v1/models to list models',
        404,
        'NotFoundError',
        'model',
      );
    const requestId = body.request_id ?? req.headers['x-request-id'] ?? randomUUID();
    check(
      typeof requestId === 'string' && /^[\x21-\x7e]{1,256}$/.test(requestId),
      'Invalid request ID',
    );
    res.setHeader('x-request-id', requestId);
    const request = {
      signal: controller.signal,
      requestId,
      cacheSalt: body.cache_salt as string | undefined,
      priority: body.priority as number | undefined,
    };
    if (path === '/tokenize') {
      flags(body, 'add_generation_prompt', 'add_special_tokens', 'return_token_strs');
      check((body.messages == null) !== (body.prompt == null), 'Specify prompt or messages');
      const text =
        body.messages == null
          ? body.prompt
          : llm.renderChat(body.messages as Message[], body.add_generation_prompt !== false);
      check(typeof text === 'string', 'Expected prompt text');
      const tokens = llm.tokenize(text, body.add_special_tokens !== false);
      return json(res, {
        tokens,
        count: tokens.length,
        max_model_len: llm.model.maxModelLen,
        token_strs: body.return_token_strs ? llm.tokenStrings(tokens) : null,
      });
    }
    if (path === '/detokenize')
      return json(res, { prompt: llm.detokenize(body.tokens as number[]) });
    if (path.endsWith('/score') || path.endsWith('/rerank'))
      return json(res, await scoringResponse(llm, body, path.endsWith('/rerank'), request));
    if (path === '/v1/embeddings')
      return json(res, await embeddings(llm, body as unknown as EmbeddingRequest, request));
    const result = await completion(llm, res, body, path === '/v1/chat/completions', request);
    if (result) json(res, result);
  }

  const server = createServer((req, res) => {
    void route(req, res).catch((e) => {
      if (res.destroyed || res.writableEnded) return;
      const error =
        e instanceof VLLMError ? e : new VLLMError('Inference failed', 500, 'InternalServerError');
      const payload = {
        error: {
          message: error.message,
          type: error.type,
          code: error.status,
          param: error.param ?? null,
        },
      };
      if (res.headersSent) res.end('data: ' + JSON.stringify(payload) + '\n\ndata: [DONE]\n\n');
      else json(res, payload, error.status);
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => {
      server.off('error', reject);
      resolve();
    });
  });
  const address = server.address();
  if (!address || typeof address === 'string') throw Error('Missing server address');
  const url =
    'http://' +
    (address.family === 'IPv6' ? '[' + address.address + ']' : address.address) +
    ':' +
    address.port;
  let closing: Promise<void> | undefined;
  function close() {
    return (closing ??= new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections();
    }));
  }
  return { url, port: address.port, close, [Symbol.asyncDispose]: close };
}
