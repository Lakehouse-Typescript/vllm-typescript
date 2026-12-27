import { bounds, check } from './errors.js';
import type { LLM } from './llm.js';
import type { RankedDocument, TextInput } from './protocol.js';
import type { RequestOptions } from './types.js';

function strings(input: TextInput) {
  const values = typeof input === 'string' ? [input] : input;
  check(
    Array.isArray(values) &&
      values.length &&
      values.every((v) => typeof v === 'string' && v.length),
    'Expected nonempty text or a list of texts',
  );
  return Array.from<string>(values);
}

export async function score(llm: LLM, left: TextInput, right: TextInput, options: RequestOptions) {
  const queries = strings(left),
    documents = strings(right);
  check(
    queries.length === 1 || queries.length === documents.length,
    'Supply one query or one query per document',
  );
  const rows = await llm.embedBatch([...queries, ...documents], options);
  const promptTokens = rows.reduce((n, row) => n + row.promptTokenIds.length, 0);
  // Both pooling modes return unit vectors. Encode a shared query only once.
  const scores = documents.map((_, i) => {
    const query = rows[queries.length === 1 ? 0 : i].embedding;
    const doc = rows[queries.length + i].embedding;
    const dot = query.reduce((sum, x, j) => sum + x * doc[j], 0);
    return Math.max(-1, Math.min(1, dot));
  });
  return { scores, promptTokens };
}

export async function rerank(
  llm: LLM,
  query: string,
  input: TextInput,
  topN: number,
  options: RequestOptions,
) {
  check(typeof query === 'string', 'Expected a single query');
  bounds(topN, 'top_n', 0, Number.MAX_SAFE_INTEGER);
  const documents = strings(input);
  const { scores, promptTokens } = await score(llm, query, documents, options);
  const ranked: RankedDocument[] = scores.map((relevance_score, index) => ({
    index,
    document: { text: documents[index] },
    relevance_score,
  }));
  ranked.sort((a, b) => b.relevance_score - a.relevance_score);
  return { results: ranked.slice(0, topN || ranked.length), promptTokens };
}

export async function scoringResponse(
  llm: LLM,
  body: Record<string, unknown>,
  rank: boolean,
  options: RequestOptions & { requestId: string },
) {
  const model = llm.model.name;
  const usage = (n: number) => ({ prompt_tokens: n, total_tokens: n });
  if (rank) {
    const { results, promptTokens } = await llm.rerank(
      body.query as string,
      body.documents as TextInput,
      body.top_n as number | undefined,
      options,
    );
    return { id: 'rerank-' + options.requestId, model, results, usage: usage(promptTokens) };
  }
  const pairs = [
    ['queries', 'documents'],
    ['queries', 'items'],
    ['text_1', 'text_2'],
    ['data_1', 'data_2'],
  ].filter(([a, b]) => Object.hasOwn(body, a) && Object.hasOwn(body, b));
  check(pairs.length === 1, 'Specify one pair of query and document fields');
  const [[a, b]] = pairs;
  const { scores, promptTokens } = await llm.score(
    body[a] as TextInput,
    body[b] as TextInput,
    options,
  );
  return {
    id: 'embd-' + options.requestId,
    model,
    object: 'list',
    created: Math.floor(Date.now() / 1000),
    data: scores.map((value, index) => ({ index, object: 'score', score: value })),
    usage: { ...usage(promptTokens), completion_tokens: 0 },
  };
}
