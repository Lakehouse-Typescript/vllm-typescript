import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setTimeout as sleep } from 'node:timers/promises';
import { serve } from './fixture.mjs';
import { VLLMClient, VLLMError, version } from '../dist/index.js';

const messages = [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }];
const greedy = { max_tokens: 4, temperature: 0 };

test('bearer auth, model discovery, chat tokenization, health and version', async (t) => {
  const { client, server, llm } = await serve(t, { apiKey: 'correct' });
  const unauthorized = new VLLMClient({ baseURL: server.url, apiKey: 'wrong' });
  assert.equal(await unauthorized.health(), true);
  await assert.rejects(unauthorized.models(), { status: 401, type: 'AuthenticationError' });
  await assert.rejects(unauthorized.tokenize({ prompt: 'x' }), { status: 401 });
  assert.equal((await client.version()).version, version);
  const { data } = await client.models();
  assert.equal(data[0].id, 'tiny');
  assert.equal(data[0].max_model_len, 128);
  const encoded = await client.tokenize({ messages, return_token_strs: true });
  assert.equal(encoded.count, encoded.tokens.length);
  assert.equal(encoded.token_strs[0], '<|im_start|>');
  assert.deepEqual(encoded.tokens, llm.tokenize(llm.renderChat(messages)));
  const prompt = 'hello, 🦊! café\n中文';
  const { tokens } = await client.tokenize({ prompt });
  assert.deepEqual(await client.detokenize({ tokens }), { prompt });
  await assert.rejects(client.chat({ model: 'absent', messages }), { status: 404, param: 'model' });
  await server.close();
  assert.equal(llm.healthy, true);
});

test('batched text completions and SSE agree on indices, token counts, offsets and echoed text', async (t) => {
  const { client, server } = await serve(t);
  const p = {
    prompt: [
      [65, 66],
      [67, 68, 69, 70, 71],
    ],
    ...greedy,
    n: 2,
    return_token_ids: true,
    echo: true,
  };
  const full = await client.complete(p, { requestId: 'my-id' });
  assert.equal(full.id, 'cmpl-my-id');
  assert.deepEqual(
    full.choices.map((c) => c.text),
    ['ABaaaa', 'ABaaaa', 'CDEFGaaaa', 'CDEFGaaaa'],
  );
  assert.deepEqual(full.choices[2].prompt_token_ids, p.prompt[1]);
  assert.equal(full.usage.prompt_tokens, 7);
  assert.equal(full.usage.completion_tokens, 16);
  const chunks = await Array.fromAsync(
    await client.complete({
      ...p,
      stream: true,
      stream_options: { include_usage: true, continuous_usage_stats: true },
    }),
  );
  assert.equal(chunks.length, 17);
  assert.deepEqual(chunks.at(-1).choices, []);
  assert.equal(chunks.at(-1).usage.total_tokens, 23);
  assert.equal(chunks.at(-1).usage.prompt_tokens_details.cached_tokens, 4);
  assert.equal(chunks[2].usage.completion_tokens, 3);
  for (const choice of full.choices) {
    const items = chunks.flatMap((c) => c.choices).filter((c) => c.index === choice.index);
    assert.equal(items.map((c) => c.text).join(''), choice.text);
    assert.deepEqual(
      items.flatMap((c) => c.token_ids),
      choice.token_ids,
    );
    assert.equal(items.at(-1).finish_reason, 'length');
  }
  const scores = await client.complete({ prompt: 'z', ...greedy, logprobs: 2 });
  assert.deepEqual(scores.choices[0].logprobs.text_offset, [0, 1, 2, 3]);
  assert.equal(
    scores.choices[0].logprobs.top_logprobs[0].a,
    scores.choices[0].logprobs.token_logprobs[0],
  );
  const metrics = await (await fetch(server.url + '/metrics')).text();
  assert.match(metrics, /vllm:generation_tokens_total\{model_name="tiny"\} 36/);
  assert.match(metrics, /vllm:kv_cache_usage_perc\{model_name="tiny"\} 0/);
});

test('streaming token offsets match the full response while a potential stop buffers text', async (t) => {
  const { client } = await serve(t);
  const p = { prompt: 'z', ...greedy, logprobs: 2, stop: 'aaaab' };
  const full = await client.complete(p);
  const chunks = await Array.fromAsync(await client.complete({ ...p, stream: true }));
  assert.deepEqual(
    chunks.map((c) => c.choices[0].text),
    ['', '', '', 'aaaa'],
  );
  assert.deepEqual(
    chunks.flatMap((c) => c.choices[0].logprobs.text_offset),
    full.choices[0].logprobs.text_offset,
  );
});

test('text score offsets count split characters separately for each batched choice', async (t) => {
  const { client } = await serve(t);
  // Each byte is a separate token in this model, including the JSON quotes.
  const value = 'àộ🌊x';
  const request = {
    prompt: ['one', 'two'],
    n: 2,
    max_tokens: 16,
    temperature: 0,
    logprobs: 1,
    response_format: { type: 'json_schema', json_schema: { name: 'label', schema: { const: value } } },
  };
  const expected = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5];
  const full = await client.complete(request);
  const chunks = await Array.fromAsync(await client.complete({ ...request, stream: true }));
  assert.equal(full.choices.length, 4);
  for (const choice of full.choices) {
    const parts = chunks.flatMap((chunk) => chunk.choices).filter((c) => c.index === choice.index);
    assert.equal(choice.text, JSON.stringify(value));
    assert.equal(parts.map((p) => p.text).join(''), choice.text);
    assert.deepEqual(choice.logprobs.text_offset, expected);
    assert.deepEqual(parts.flatMap((p) => p.logprobs.text_offset), expected);
  }
});

test('chat SSE reports roles, token scores, stop reasons and optional final usage', async (t) => {
  const { client } = await serve(t);
  const p = {
    messages,
    temperature: 0,
    max_completion_tokens: 16,
    n: 2,
    stop: ['aaa'],
    logprobs: true,
    top_logprobs: 2,
    return_token_ids: true,
  };
  const full = await client.chat(p);
  const stream = await client.chat({ ...p, stream: true, stream_options: { include_usage: true } });
  const events = await Array.fromAsync(stream);
  assert.equal(events.at(-1).usage.completion_tokens, 6);
  assert.equal(events.at(-1).usage.total_tokens, full.usage.total_tokens);
  assert.deepEqual(events[0].prompt_token_ids, full.prompt_token_ids);
  for (const { index, message, stop_reason, finish_reason, logprobs } of full.choices) {
    const chunks = events.flatMap((c) => c.choices).filter((c) => c.index === index);
    assert.equal(chunks[0].delta.role, 'assistant');
    assert.equal(chunks.map((c) => c.delta.content).join(''), message.content);
    assert.equal(stop_reason, 'aaa');
    assert.equal(finish_reason, 'stop');
    assert.deepEqual(
      chunks.flatMap((c) => c.logprobs.content),
      logprobs.content,
    );
    assert.equal(logprobs.content[0].top_logprobs.length, 2);
  }
  const short = await client.chat({ messages, stream: true, ...greedy });
  for await (const item of short) assert.equal(item.usage, undefined);
});

test('structured output and base64 embeddings use the requested protocols', async (t) => {
  const { client } = await serve(t);
  const resp = await client.chat({
    messages,
    temperature: 0,
    max_tokens: 32,
    response_format: {
      type: 'json_schema',
      json_schema: {
        name: 'answer',
        strict: true,
        schema: { type: 'object', properties: { city: { const: 'Paris' } }, required: ['city'] },
      },
    },
  });
  assert.deepEqual(JSON.parse(resp.choices[0].message.content), { city: 'Paris' });
  const choice = await client.complete({ prompt: 'x', structured_outputs: { choice: ['yes'] } });
  assert.equal(choice.choices[0].text, 'yes');
  const a = await client.embeddings({ input: ['hello', 'ab'], dimensions: 2 });
  const b = await client.embeddings({ input: 'hello', dimensions: 2, encoding_format: 'base64' });
  assert.deepEqual(a.usage, { prompt_tokens: 7, total_tokens: 7 });
  assert.ok(Math.abs(Math.hypot(...a.data[0].embedding) - 1) < 1e-6);
  const bytes = Buffer.from(b.data[0].embedding, 'base64');
  assert.equal(bytes.length, 8);
  assert.equal(bytes.readFloatLE(), Math.fround(a.data[0].embedding[0]));
});

test('invalid JSON, oversized requests, unsupported options and errors after SSE headers', async (t) => {
  const { client, server, llm } = await serve(t, { maxBodyBytes: 256 });
  const post = (body) => fetch(server.url + '/v1/completions', { method: 'POST', body });
  for (const bad of ['{', '[]', 'false', 'null', Buffer.from([0xff])])
    assert.equal((await post(bad)).status, 400);
  assert.equal((await post(' '.repeat(257))).status, 413);
  for (const body of [
    { prompt: 'x', seed: 'hi' },
    { prompt: [1, 'x'] },
    { prompt: 'x', stream: 'yes' },
    { prompt: 'x', temperature: -1 },
    { prompt: 'x', unknown: true },
    { prompt: 'x', stream_options: {} },
    { prompt: 'x', allowed_token_ids: [8888] },
  ])
    await assert.rejects(client.complete(body), { status: 400 });
  await assert.rejects(client.chat({ messages, top_logprobs: 2 }), { status: 400 });
  await assert.rejects(client.chat({ messages: [] }), { status: 400 });
  await assert.rejects(client.detokenize({ tokens: [-1] }), { status: 400 });
  await assert.rejects(client.embeddings({ input: [''], encoding_format: 'bad' }), { status: 400 });
  await assert.rejects(client.tokenize({ prompt: 'hi', messages }), { status: 400 });
  const bad = await client.complete({
    prompt: 'a',
    stream: true,
    min_tokens: 2,
    allowed_token_ids: [257],
  });
  await assert.rejects(bad.next(), (e) => e instanceof VLLMError && e.status === 400);
  assert.equal(llm.stats().usedBlocks, 0);
  assert.equal((await client.complete({ prompt: 'a', ...greedy })).choices[0].text, 'aaaa');
});

test('disconnect propagates to the scheduler and the engine accepts another request', async (t) => {
  const { client, llm } = await serve(t, {}, { maxNumBatchedTokens: 1, maxNumSeqs: 1 });
  const stream = await client.complete({
    prompt: 'x'.repeat(40),
    stream: true,
    max_tokens: 80,
    temperature: 0,
  });
  await stream.return();
  for (let i = 0; i < 100 && !llm.stats().aborted; i++) await sleep(5);
  assert.equal(llm.stats().aborted, 1);
  assert.equal(llm.stats().usedBlocks, 0);
  assert.equal((await client.complete({ prompt: 'a', ...greedy })).choices[0].text, 'aaaa');
});

test('cosine scores broadcast a query, preserve input indices and rank ties stably', async (t) => {
  const { client, server } = await serve(t);
  const documents = ['one', 'two', 'three'];
  const scores = await client.score({ queries: 'a', documents });
  assert.equal(scores.usage.prompt_tokens, 12);
  assert.deepEqual(
    scores.data.map((d) => d.score),
    [1, 1, 1],
  );
  assert.deepEqual(
    (await client.score({ text_1: ['a', 'b'], text_2: ['b', 'c'] })).data,
    scores.data.slice(0, 2),
  );
  const ranked = await client.rerank({ query: 'a', documents, top_n: 2 });
  assert.deepEqual(
    ranked.results.map((r) => [r.index, r.document.text]),
    [
      [0, 'one'],
      [1, 'two'],
    ],
  );
  const response = await fetch(server.url + '/v2/rerank', {
    method: 'POST',
    body: JSON.stringify({ query: 'a', documents }),
  });
  assert.equal((await response.json()).results.length, 3);
  await assert.rejects(client.score({ queries: ['a', 'b'], documents }), { status: 400 });
  await assert.rejects(client.rerank({ query: 'a', documents, top_n: -1 }), { status: 400 });
});
