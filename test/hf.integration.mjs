import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LLM, downloadModel } from '../dist/index.js';

test('SmolLM2-135M-Instruct BF16 and GGUF agree on byte BPE and split-half vs interleaved RoPE', async (t) => {
  const dir = process.env.VLLM_HF_MODEL;
  assert.ok(dir, 'Set VLLM_HF_MODEL to the SmolLM2-135M-Instruct checkpoint directory');
  const file = await downloadModel('smollm2:135m', { directory: process.env.VLLM_MODEL_DIR });
  const a = await LLM.load({ model: file });
  t.after(() => a.close());
  const b = await LLM.load({ model: dir });
  t.after(() => b.close());
  const text = 'What is 1+2? Grüße ㊗️! 😁';
  assert.deepEqual(a.tokenize(text), b.tokenize(text));
  const run = async (llm) =>
    (await llm.generate('The capital of France is', { temperature: 0, maxTokens: 12, logprobs: 3 }))
      .outputs[0];
  const expected = await run(a),
    actual = await run(b);
  assert.deepEqual(actual.tokenIds, expected.tokenIds);
  for (const [i, row] of actual.logprobs.entries())
    assert.ok(Math.abs(row.logprob - expected.logprobs[i].logprob) < 1e-4);
});
