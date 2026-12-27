import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LLM, VLLMError } from '../dist/index.js';
import { load, fixture, fileFor } from './fixture.mjs';

const greedy = { temperature: 0, maxTokens: 5 };
test('batch and stream preserve choice indices, order and prompt ownership', async (t) => {
  const llm = await load(t, { maxNumSeqs: 3, maxNumBatchedTokens: 3 });
  const ids = llm.tokenize('abcdef');
  const pending = llm.generateBatch([ids, '🙂'], { ...greedy, n: 3 });
  ids.length = 0;
  const result = await pending;
  assert.equal(llm.detokenize(result[0].promptTokenIds), 'abcdef');
  assert.equal(llm.detokenize(result[1].promptTokenIds), '🙂');
  for (const row of result) {
    assert.deepEqual(
      row.outputs.map((o) => o.index),
      [0, 1, 2],
    );
    for (const o of row.outputs) {
      assert.equal(o.text, 'aaaaa');
      assert.deepEqual(o.tokenIds, Array(5).fill(97));
      assert.equal(o.finishReason, 'length');
    }
  }
  const { generationTokens, usedBlocks, waiting, running, maxBatchSize } = llm.stats();
  assert.deepEqual(
    [generationTokens, usedBlocks, waiting, running, maxBatchSize],
    [30, 0, 0, 0, 3],
  );
  const parts = await Array.fromAsync(llm.streamBatch(['x', 'y'], { ...greedy, n: 2 }));
  for (let i = 0; i < 4; i++) {
    const chosen = parts.filter((p) => p.index === i);
    assert.equal(chosen.length, 5);
    assert.equal(chosen.at(-1).finishReason, 'length');
  }
});

test('chunked prompt processing, shared parents, divergent tails and eviction agree with serial inference', async (t) => {
  const model = await fileFor(t, fixture('llama', 128, 'a', true));
  const reference = await load(t, { model, enablePrefixCaching: false, maxNumSeqs: 1 });
  const llm = await load(t, {
    model,
    maxNumSeqs: 4,
    maxNumBatchedTokens: 7,
    blockSize: 3,
    kvCacheBytes: 32 * 3 * 11,
  });
  const prompts = [
    'abcdefxa',
    'abcdefyb',
    'abcyxxz',
    'xxxxxxxy',
    'abcabcxx',
    'abcdefxa',
    'zzzzzzzz',
    'abcabcxx',
  ];
  const params = { ...greedy, logprobs: 4, maxTokens: 8 };
  const expected = await reference.generateBatch(prompts, params);
  const result = await llm.generateBatch(prompts, params);
  assert.ok(new Set(expected.map((o) => o.outputs[0].tokenIds.join())).size > 1);
  for (let i = 0; i < prompts.length; i++) {
    assert.deepEqual(result[i].outputs[0].tokenIds, expected[i].outputs[0].tokenIds);
    assert.deepEqual(result[i].outputs[0].logprobs, expected[i].outputs[0].logprobs);
  }
  assert.ok(llm.stats().maxBatchSize > 1);
  assert.ok(llm.stats().prefixCacheHits > 0);
  assert.equal(llm.stats().usedBlocks, 0);
});

test('only full blocks before the final prompt token hit, with per-salt isolation and reset', async (t) => {
  const llm = await load(t);
  const run = async (p, s = '') =>
    (await llm.generate(p, greedy, { cacheSalt: s })).numCachedTokens;
  assert.equal(await run('abcdefgh'), 0);
  assert.equal(await run('abcdefgh'), 4);
  assert.equal(await run('abcdefgh!'), 8);
  assert.equal(await run('abcdefgh!', 'tenant'), 0);
  assert.equal(await run('abcdzzz', 'tenant'), 4);
  assert.ok(llm.resetPrefixCache());
  assert.equal(llm.stats().cachedBlocks, 0);
  const multi = await llm.generate('abcdefghi', { ...greedy, n: 2 });
  assert.deepEqual(
    multi.outputs.map((o) => o.cachedTokens),
    [0, 8],
  );
  const noCache = await load(t, { enablePrefixCaching: false });
  await noCache.generate('abcdef', greedy);
  assert.equal((await noCache.generate('abcdef', greedy)).numCachedTokens, 0);
  assert.equal(noCache.stats().cachedBlocks, 0);
});

test('new arrivals join an in-flight decode, physical pages return after cancellation', async (t) => {
  const llm = await load(t, { maxNumSeqs: 2 });
  const stream = llm.stream('hello', { ...greedy, maxTokens: 65 }, { requestId: 'long' });
  await stream.next();
  assert.equal(llm.resetPrefixCache(), false);
  await llm.generate('next', greedy);
  assert.equal(llm.stats().maxBatchSize, 2);
  assert.equal(llm.abort('long'), true);
  assert.equal(llm.abort('long'), false);
  await assert.rejects(stream.next(), { name: 'AbortError' });
  assert.equal(llm.stats().usedBlocks, 0);
  assert.equal(llm.stats().aborted, 1);
  assert.equal((await llm.generate('hello', greedy)).outputs[0].text, 'aaaaa');
});

test('admission reserves enough capacity, honors priority and enforces queue limits', async (t) => {
  const llm = await load(t, { maxNumSeqs: 2, maxQueueSize: 1, kvCacheBytes: 32 * 12 });
  const order = [];
  const run = (name, priority) =>
    llm.generate('1234567', greedy, { requestId: name, priority }).then(() => order.push(name));
  const pending = [run('normal', 0), run('later', 1), run('first', -1)];
  await assert.rejects(run('overflow', 0), { status: 429 });
  await Promise.all(pending);
  assert.deepEqual(order, ['first', 'normal', 'later']);
  assert.equal(llm.stats().maxBatchSize, 1);
  assert.equal(llm.stats().usedBlocks, 0);
});

test('return before first read, pending reads, signals, ID reuse, and idempotent close', async (t) => {
  const llm = await load(t);
  const one = llm.stream('a', greedy, { requestId: 'one' });
  assert.throws(() => llm.stream('b', greedy, { requestId: 'one' }), /unique/);
  await one.return();
  const two = llm.stream('b', greedy, { requestId: 'one' });
  const read = two.next();
  await two.return();
  assert.equal((await read).done, true);
  const ac = new AbortController();
  const cancelled = llm.generate('c', greedy, { signal: ac.signal });
  ac.abort(Error('cancelled by caller'));
  await assert.rejects(cancelled, /cancelled by caller/);
  await assert.rejects(llm.generate('d', greedy, { signal: ac.signal }), /cancelled by caller/);
  const final = llm.stream('abc', greedy);
  await final.next();
  await Promise.all([llm.close(), llm.close()]);
  await assert.rejects(final.next(), { name: 'AbortError' });
  await assert.rejects(llm.generate('x'), { status: 503 });
  assert.equal(llm.stats().usedBlocks, 0);
});

test('invalid parameters reject before admission, sampling errors remain sequence-local', async (t) => {
  const llm = await load(t);
  for (const p of [
    { n: 0 },
    { seed: NaN },
    { topK: -2 },
    { minTokens: 6, maxTokens: 5 },
    { maxTokens: 128 },
    { minP: 1.1 },
    { topP: 0 },
    { temperature: Infinity },
    { logprobs: 21 },
    { stop: [''] },
    { allowedTokenIds: [] },
    { logitBias: { NaN: 2 } },
    { structuredOutputs: { json: { pattern: 'bad' } } },
    { structuredOutputs: { choice: [] } },
  ])
    await assert.rejects(llm.generate('x', p), VLLMError);
  for (const prompt of ['', [], [666], [-1], [1.2], 'x'.repeat(128)])
    await assert.rejects(llm.generate(prompt), VLLMError);
  assert.equal(llm.stats().batches, 0);
  const bad = llm.generate('hello', { ...greedy, minTokens: 2, allowedTokenIds: [257] });
  const good = llm.generate('hello', greedy);
  await assert.rejects(bad, /No valid/);
  assert.equal((await good).outputs[0].text, 'aaaaa');
  assert.equal(llm.stats().failed, 1);
  assert.equal(llm.stats().usedBlocks, 0);
});

test('configuration bounds fail at startup with useful errors', async (t) => {
  const model = await fileFor(t);
  for (const opts of [
    { threads: 0 },
    { maxNumSeqs: -1 },
    { blockSize: 0 },
    { maxNumBatchedTokens: 0 },
    { device: 'other' },
    { device: 'webgpu', threads: 2 },
    { maxModelLen: 129 },
    { kvCacheBytes: 64 },
    { maxQueueSize: 1.2 },
  ])
    await assert.rejects(LLM.load({ model, ...opts }), VLLMError);
});

test('slow consumers pause after a bounded queue and resume without blocking other sequences', async (t) => {
  const llm = await load(t, { maxNumSeqs: 2 });
  const slow = llm.stream('slow', { temperature: 0, maxTokens: 90 });
  const wait = () => new Promise((resolve) => setTimeout(resolve, 5));
  for (let i = 0; i < 100 && llm.stats().generationTokens < 32; i++) await wait();
  assert.equal(llm.stats().generationTokens, 32);
  await wait();
  assert.equal(llm.stats().generationTokens, 32);
  const other = await llm.generate('fast', greedy);
  assert.equal(other.outputs[0].text, 'aaaaa');
  assert.equal(llm.stats().generationTokens, 37);
  const deltas = await Array.fromAsync(slow);
  assert.equal(deltas.length, 90);
  assert.equal(llm.stats().usedBlocks, 0);
});

test('returning a paused stream wakes the next waiting request', async (t) => {
  const llm = await load(t, { maxNumSeqs: 1 });
  const slow = llm.stream('slow', { temperature: 0, maxTokens: 90 });
  const waiting = llm.generate('fast', greedy);
  for (let i = 0; i < 100 && llm.stats().generationTokens < 32; i++)
    await new Promise((r) => setTimeout(r, 5));
  assert.equal(llm.stats().waiting, 1);
  await slow.return();
  assert.equal((await waiting).outputs[0].text, 'aaaaa');
});
