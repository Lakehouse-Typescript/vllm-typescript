import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LLM, downloadModel } from '../dist/index.js';

async function compare(t, name, run) {
  const model = await downloadModel(name, { directory: process.env.VLLM_MODEL_DIR });
  const results = [];
  for (const device of ['cpu', 'webgpu']) {
    const llm = await LLM.load({
      model,
      device,
      adapter: device === 'webgpu' ? process.env.VLLM_ADAPTER : undefined,
      blockSize: 4,
    });
    try {
      if (device === 'webgpu') {
        assert.ok(llm.model.adapter);
        t.diagnostic(llm.model.adapter);
      }
      results.push(await run(llm));
    } finally {
      await llm.close();
    }
  }
  return results;
}

test('WebGPU projections match CPU on mixed prefill, shared pages and decode', async (t) => {
  const [cpu, gpu] = await compare(t, 'smollm2:135m', (llm) =>
    llm.generateBatch(
      ['The capital of France is', 'The capital of France is', 'The capital of Spain is'],
      { temperature: 0, maxTokens: 12, logprobs: 1 },
    ),
  );
  for (const [i, item] of cpu.entries()) {
    const a = item.outputs[0],
      b = gpu[i].outputs[0];
    assert.deepEqual(b.tokenIds, a.tokenIds);
    assert.equal(b.cachedTokens, a.cachedTokens);
    for (const [j, score] of a.logprobs.entries())
      assert.ok(Math.abs(score.logprob - b.logprobs[j].logprob) < 0.001);
  }
});

test('WebGPU projections preserve normalized BERT embeddings', async (t) => {
  const [cpu, gpu] = await compare(t, 'all-minilm', (llm) =>
    llm.embedBatch(['Hello world', 'open source software']),
  );
  for (const [i, item] of cpu.entries())
    for (const [j, x] of item.embedding.entries())
      assert.ok(Math.abs(gpu[i].embedding[j] - x) < 0.0001);
});
