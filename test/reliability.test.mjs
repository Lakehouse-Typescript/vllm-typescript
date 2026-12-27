import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { downloadModel } from '../dist/index.js';
import { Scheduler } from '../dist/scheduler.js';
import { BlockPool } from '../dist/cache.js';
import { Sampler } from '../dist/sampling.js';
import { load, fixture } from './fixture.mjs';

test('registry errors, short transfers and cancellation leave no partial checkpoints', async (t) => {
  const directory = await mkdtemp(join(tmpdir(), 'vllm-registry-'));
  t.after(() => rm(directory, { force: true, recursive: true }));
  const controller = new AbortController();
  const mock = t.mock.method(
    globalThis,
    'fetch',
    async () => new Response('missing', { status: 404 }),
  );
  await assert.rejects(downloadModel('all-minilm', { directory }), /HTTP 404/);
  mock.mock.mockImplementation(async () => new Response('truncated'));
  await assert.rejects(downloadModel('all-minilm', { directory }), /checksum/);
  await assert.rejects(
    downloadModel('all-minilm', {
      directory,
      signal: controller.signal,
      progress: () => controller.abort(),
    }),
    { name: 'AbortError' },
  );
  await assert.rejects(downloadModel('bad', { directory }), /Choose/);
  assert.deepEqual(await readdir(directory), []);
});

test('failed forward clears partially written cache entries and rejects waiting requests', async () => {
  const pool = new BlockPool(2, 8, true);
  const worker = {
    healthy: true,
    async forward() {
      throw Error('Device lost');
    },
    async close() {
      this.healthy = false;
    },
  };
  const scheduler = new Scheduler(worker, pool, 1, 8, 3);
  const submit = (id) =>
    new Promise((resolve, reject) =>
      scheduler.submit(
        id,
        [
          {
            ids: [1, 2, 3, 4, 5],
            emit() {
              assert.fail('Unexpected result');
            },
          },
        ],
        {},
        (error) => (error ? reject(error) : resolve()),
      ),
    );
  const results = await Promise.allSettled([submit('first'), submit('waiting')]);
  for (const result of results) {
    assert.equal(result.status, 'rejected');
    assert.match(result.reason.message, /Device lost/);
  }
  const { usedBlocks, cachedBlocks, failed, running, waiting } = scheduler.stats();
  assert.deepEqual([usedBlocks, cachedBlocks, failed, running, waiting], [0, 0, 2, 0, 0]);
  assert.equal(scheduler.healthy, false);
  await assert.rejects(submit('after'), { status: 503 });
});

test('large vocabulary ranking matches stable sorting with ties and both signs', () => {
  const logits = Float32Array.from({ length: 5001 }, (_, i) => (i % 7 === 0 ? 0 : Math.sin(i) * 9));
  const tokenizer = {
    tokens: Array(logits.length).fill('x'),
    end: new Set(),
    isSpecial: () => false,
    tokenBytes: () => Uint8Array.of(120),
  };
  const order = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  for (const topK of [4, 127, 5001]) {
    const p = { temperature: 8, topP: 0.98, seed: 13, topK, maxTokens: 20 };
    const sampler = new Sampler(tokenizer, [1], p, 0, 100);
    const reference = new Sampler(tokenizer, [1], p, 0, 100);
    const sorted = Float32Array.from(order, (id) => logits[id]);
    for (let i = 0; i < p.maxTokens; i++) {
      const rank = reference.next(sorted, 0).tokenIds[0];
      assert.equal(sampler.next(logits, 0).tokenIds[0], order[rank]);
    }
  }
});

test('many competing prompts reuse and evict pages without changing sampled output', async (t) => {
  const weights = fixture('llama', 96, 'a', true);
  const llm = await load(
    t,
    { blockSize: 3, kvCacheBytes: 32 * 3 * 15, maxNumBatchedTokens: 9, maxNumSeqs: 7 },
    weights,
  );
  const serial = await load(t, { enablePrefixCaching: false, maxNumSeqs: 1 }, weights);
  const run = (engine, i) =>
    engine.generate(
      'prefix' + (i % 4) + 'suffix'.slice(0, i % 7),
      {
        seed: i,
        temperature: 0.75,
        maxTokens: 1 + (i % 8),
        allowedTokenIds: [65, 66, 67, 68, 69, 70],
      },
      { priority: i % 3, cacheSalt: 'group' + (i % 2) },
    );
  const all = Array.from({ length: 100 }, (_, i) => i);
  const a = await Promise.all(all.map((i) => run(llm, i)));
  const b = await Promise.all(all.map((i) => run(serial, i)));
  assert.deepEqual(
    a.map((r) => r.outputs[0].tokenIds),
    b.map((r) => r.outputs[0].tokenIds),
  );
  assert.ok(llm.stats().prefixCacheHits > 100);
  assert.equal(llm.stats().usedBlocks, 0);
  assert.equal(llm.stats().finished, 100);
});
