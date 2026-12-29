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
  // Float32 pooling rounds each coordinate. Include both lengths so identical
  // vectors keep a cosine of one even when their stored norm is slightly off.
  const scores = documents.map((_, i) => {
    const query = rows[queries.length === 1 ? 0 : i].embedding;
    const doc = rows[queries.length + i].embedding;
    let dot = 0,
      leftNorm = 0,
      rightNorm = 0;
    for (let j = 0; j < query.length; j++) {
      dot += query[j] * doc[j];
      leftNorm += query[j] * query[j];
      rightNorm += doc[j] * doc[j];
    }
    const norm = Math.sqrt(leftNorm * rightNorm);
    return norm ? Math.max(-1, Math.min(1, dot / norm)) : 0;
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
  const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
  const results: RankedDocument[] = order.slice(0, topN || order.length).map((index) => ({
    index,
    document: { text: documents[index] },
    relevance_score: scores[index],
  }));
  return { results, promptTokens };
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
    const { return_documents: includeText = true } = body;
    check(
      typeof includeText === 'boolean',
      'Expected boolean return_documents',
      'return_documents',
    );
    const { results, promptTokens } = await llm.rerank(
      body.query as string,
      body.documents as TextInput,
      body.top_n as number | undefined,
      options,
    );
    return {
      id: 'rerank-' + options.requestId,
      model,
      results: includeText
        ? results
        : results.map(({ index, relevance_score }) => ({ index, relevance_score })),
      usage: usage(promptTokens),
    };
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
