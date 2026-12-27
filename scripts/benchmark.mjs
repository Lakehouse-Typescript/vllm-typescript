import { LLM, downloadModel } from '../dist/index.js';
import assert from 'node:assert/strict';

const model =
  process.argv[2] ??
  (await downloadModel('smollm2:135m', { directory: process.env.VLLM_MODEL_DIR }));
const prompts = ['France', 'Germany', 'Spain', 'Italy'].map(
  (c) => 'Name one city. The capital of ' + c + ' is',
);
const params = { temperature: 0, maxTokens: 12 };
const llm = await LLM.load({
  model,
  blockSize: 4,
  device: process.env.VLLM_DEVICE ?? 'cpu',
  adapter: process.env.VLLM_ADAPTER,
});
async function run(label, concurrent, reset) {
  if (reset) llm.resetPrefixCache();
  const before = llm.stats();
  const t0 = performance.now();
  const submit = async (prompt) => {
    const start = performance.now();
    const ids = [];
    let first;
    for await (const delta of llm.stream(prompt, params)) {
      first ??= performance.now() - start;
      ids.push(...delta.tokenIds);
    }
    return { ids, first };
  };
  const outputs = [];
  if (concurrent) outputs.push(...(await Promise.all(prompts.map(submit))));
  else for (const prompt of prompts) outputs.push(await submit(prompt));
  const seconds = (performance.now() - t0) / 1000;
  const tokens = outputs.reduce((n, r) => n + r.ids.length, 0);
  const after = llm.stats();
  console.log(
    JSON.stringify({
      label,
      seconds,
      outputTokens: tokens,
      outputTokensPerSecond: tokens / seconds,
      meanTimeToFirstTokenMs: outputs.reduce((n, r) => n + r.first, 0) / outputs.length,
      batches: after.batches - before.batches,
      cachedPromptTokens: after.prefixCacheHits - before.prefixCacheHits,
    }),
  );
  return outputs.map((r) => r.ids);
}
try {
  console.log(JSON.stringify(llm.model));
  await llm.generate('Warm up', { ...params, maxTokens: 2 });
  const reference = await run('serial', false, true);
  assert.deepEqual(await run('concurrent', true, true), reference);
  assert.deepEqual(await run('concurrent warm cache', true, false), reference);
} finally {
  await llm.close();
}
