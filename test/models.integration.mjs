import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LLM, downloadModel, startServer, VLLMClient } from '../dist/index.js';

const prompt = 'The capital of France is';
const messages = [{ role: 'user', content: 'What is the capital of France?' }];
const greedy = { temperature: 0, maxTokens: 12 };
async function open(t, name) {
  const path = await downloadModel(name, { directory: process.env.VLLM_MODEL_DIR });
  const llm = await LLM.load({
    model: path,
    servedModelName: name,
    blockSize: 4,
    maxNumBatchedTokens: 8,
  });
  const server = await startServer(llm, { port: 0 });
  t.after(async () => {
    await server.close();
    await llm.close();
  });
  return { llm, client: new VLLMClient({ baseURL: server.url }) };
}

// Independent token, distribution and vector reference data from Ollama
// TypeScript's llama.cpp and NumPy comparisons, see NOTICE.
test('SmolLM2 F16 matches greedy reference, shared prefixes and chat JSON', async (t) => {
  const { llm, client } = await open(t, 'smollm2:135m');
  assert.deepEqual(llm.tokenize(prompt), [504, 3575, 282, 4649, 314]);
  const result = await llm.generateBatch([prompt, prompt], greedy);
  for (const item of result)
    assert.equal(
      item.outputs[0].text,
      ' Paris. Paris is the largest city in France and the capital',
    );
  assert.equal(result[1].numCachedTokens, 4);
  assert.equal(llm.stats().maxBatchSize, 2);
  const stopped = await client.complete({ prompt, temperature: 0, max_tokens: 12, stop: 'is the' });
  assert.equal(stopped.choices[0].text, ' Paris. Paris ');
  const json = await client.chat({
    messages: [{ role: 'user', content: 'Return JSON with the capital of France.' }],
    max_tokens: 32,
    temperature: 0,
    structured_outputs: {
      json: {
        type: 'object',
        properties: {
          capital: { enum: ['London', 'Paris', 'Berlin'] },
        },
        required: ['capital'],
      },
    },
  });
  assert.deepEqual(JSON.parse(json.choices[0].message.content), { capital: 'Paris' });
});

test('Qwen2.5 Q4_K_M matches the float32 reference distribution and stops on EOS', async (t) => {
  const { llm, client } = await open(t, 'qwen2.5:0.5b');
  assert.deepEqual(llm.tokenize(prompt), [785, 6722, 315, 9625, 374]);
  const result = await llm.generate(prompt, { ...greedy, maxTokens: 1, logprobs: 5 });
  const top = result.outputs[0].logprobs[0].top_logprobs;
  const expected = [
    [12095, 0.21541938],
    [32671, 0.20310907],
    [30743, 0.09142715],
    [1304, 0.06492164],
    [65892, 0.03724767],
  ];
  for (const [i, [id, prob]] of expected.entries()) {
    assert.equal(top[i].token, llm.detokenize([id]));
    assert.ok(Math.abs(Math.exp(top[i].logprob) - prob) < 0.0001);
  }
  const stream = await client.chat({
    messages,
    temperature: 0,
    max_tokens: 16,
    stream: true,
    stream_options: { include_usage: true },
  });
  const chunks = await Array.fromAsync(stream);
  assert.equal(
    chunks
      .flatMap((c) => c.choices)
      .map((c) => c.delta.content)
      .join(''),
    'The capital of France is Paris.',
  );
  assert.equal(chunks.at(-2).choices[0].finish_reason, 'stop');
  assert.equal(chunks.at(-1).usage.completion_tokens, 8);
});

test('MiniLM BERT matches normalized reference and ranks semantically related text first', async (t) => {
  const { llm, client } = await open(t, 'all-minilm');
  const input = ['Hello world', 'A dog is running', 'A puppy runs', 'Database schema migration'];
  const { data } = await client.embeddings({ input });
  const [v, a, b, c] = data.map((item) => item.embedding);
  assert.equal(v.length, 384);
  assert.ok(Math.abs(Math.hypot(...v) - 1) < 1e-6);
  const expected = [
    -0.034462, 0.030832, 0.006646, 0.026054, -0.039426, -0.160372, 0.066924, -0.006533, -0.047473,
    0.014754,
  ];
  expected.forEach((x, i) => assert.ok(Math.abs(v[i] - x) < 0.0002));
  const dot = (x, y) => x.reduce((sum, value, i) => sum + value * y[i], 0);
  assert.ok(dot(a, b) > dot(a, c));
  const scores = await client.score({ queries: input[1], documents: input.slice(2) });
  assert.ok(Math.abs(scores.data[0].score - dot(a, b)) < 1e-6);
  const ranked = await client.rerank({
    query: input[1],
    documents: [input[3], input[2]],
    top_n: 1,
  });
  assert.equal(ranked.results[0].index, 1);
  assert.equal(ranked.results[0].document.text, input[2]);
  assert.deepEqual((await llm.embed(input[2])).embedding, b);
  await assert.rejects(client.chat({ messages }), { status: 400 });
});
