import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileFor, fixture, load, serve } from './fixture.mjs';

const model = () => fixture('llama', 128, 'a', true);

test('equal text and token rows share inference while keeping independent outputs', async (t) => {
  const llm = await load(t, { maxNumSeqs: 2, maxQueueSize: 0 }, model());
  const raw = [82];
  const promise = llm.embedBatch(['R', raw, 'S', [82], 'S']);
  raw[0] = 1;
  const rows = await promise;
  assert.equal(llm.stats().promptTokens, 2);
  assert.deepEqual(
    rows.map((r) => r.promptTokenIds),
    [[82], [82], [83], [82], [83]],
  );
  assert.deepEqual(rows[0], rows[1]);
  assert.deepEqual(rows[0], rows[3]);
  assert.deepEqual(rows[2], rows[4]);
  assert.notDeepEqual(rows[0].embedding, rows[2].embedding);
  rows[0].promptTokenIds[0] = 0;
  rows[0].embedding.fill(0);
  assert.deepEqual(rows[1], await llm.embed('R'));
  await assert.rejects(llm.embedBatch(['R', 'S', 'T']), { status: 429 });
  await assert.rejects(llm.embedBatch([[82], ['82']]), { status: 400 });
  await assert.rejects(llm.embedBatch(Array(1025).fill('R')), { status: 400 });
  await assert.rejects(llm.embedBatch(['R', 'R'], { signal: AbortSignal.abort() }), {
    name: 'AbortError',
  });
});

test('base64 matches float32 in input order, including duplicated token sequences', async (t) => {
  const { client, llm } = await serve(t, {}, { model: await fileFor(t, model()) });
  const prompts = ['R', 'SR', 'R', 'S', 'SR'];
  const ids = prompts.map((text) => llm.tokenize(text));
  for (const dimensions of [2, 4]) {
    const before = llm.stats().promptTokens;
    const plain = await client.embeddings({ input: prompts, dimensions });
    const encoded = await client.embeddings({ input: ids, dimensions, encoding_format: 'base64' });
    assert.equal(llm.stats().promptTokens - before, 8);
    assert.deepEqual(plain.usage, { prompt_tokens: 7, total_tokens: 7 });
    assert.deepEqual(encoded.usage, plain.usage);
    assert.equal(encoded.data.length, prompts.length);
    for (const [i, row] of encoded.data.entries()) {
      assert.equal(row.index, i);
      const bytes = Buffer.from(row.embedding, 'base64');
      assert.equal(bytes.length, dimensions * 4);
      for (let j = 0; j < dimensions; j++)
        assert.equal(bytes.readFloatLE(4 * j), Math.fround(plain.data[i].embedding[j]));
    }
  }
});

test('reranking preserves exact self scores, stable indices, usage and requested text', async (t) => {
  const { client, llm, server } = await serve(t, {}, { model: await fileFor(t, model()) });
  const query = 'R',
    documents = ['S', 'R', 'R', 'S'];
  const scores = await client.score({ queries: query, documents });
  assert.equal(llm.stats().promptTokens, 2);
  const [other, first, second, repeat] = scores.data;
  assert.equal(first.score, 1);
  assert.equal(second.score, 1);
  assert.equal(other.score, repeat.score);
  assert.ok(other.score < 1);
  const full = await client.rerank({ query, documents });
  assert.deepEqual(
    full.results.map((r) => r.index),
    [1, 2, 0, 3],
  );
  for (const r of full.results) {
    assert.equal(r.document.text, documents[r.index]);
    assert.equal(r.relevance_score, scores.data[r.index].score);
  }
  const input = { query, documents, top_n: 2, return_documents: false };
  const reduced = await client.rerank(input);
  assert.deepEqual(reduced.usage, { prompt_tokens: 5, total_tokens: 5 });
  assert.deepEqual(reduced.results, [
    { index: 1, relevance_score: 1 },
    { index: 2, relevance_score: 1 },
  ]);
  for (const path of ['/v1/rerank', '/v2/rerank']) {
    const res = await fetch(server.url + path, { method: 'POST', body: JSON.stringify(input) });
    assert.equal(res.status, 200);
    assert.deepEqual((await res.json()).results, reduced.results);
  }
  assert.deepEqual(
    (await client.rerank({ ...input, return_documents: true })).results,
    full.results.slice(0, 2),
  );
  await assert.rejects(client.rerank({ ...input, return_documents: 'false' }), {
    status: 400,
    param: 'return_documents',
  });
});
