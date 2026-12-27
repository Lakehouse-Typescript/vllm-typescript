import { test } from 'node:test';
import assert from 'node:assert/strict';
import { load } from './fixture.mjs';
import { Sampler } from '../dist/sampling.js';

const params = { temperature: 0, maxTokens: 10 };
test('stop strings span tokens, flush at length and preserve included delimiters', async (t) => {
  const llm = await load(t);
  const run = async (p) => (await llm.generate('x', { ...params, ...p })).outputs[0];
  const stopped = await run({ stop: ['aaa', 'aab'] });
  assert.deepEqual(stopped.tokenIds, [97, 97, 97]);
  assert.equal(stopped.text, '');
  assert.equal(stopped.stopReason, 'aaa');
  assert.equal((await run({ stop: 'aaa', minTokens: 2 })).text, 'aa');
  assert.equal((await run({ stop: 'aaa', includeStopStrInOutput: true })).text, 'aaa');
  assert.equal((await run({ stop: 'aaaaab', maxTokens: 5 })).text, 'aaaaa');
  assert.equal((await run({ stopTokenIds: [97] })).text, '');
  assert.equal((await run({ stopTokenIds: [97], includeStopStrInOutput: true })).text, 'a');
  const eos = await run({ allowedTokenIds: [257] });
  assert.equal(eos.finishReason, 'stop');
  assert.deepEqual(eos.tokenIds, [257]);
  assert.equal(
    (await run({ allowedTokenIds: [257], ignoreEos: true, maxTokens: 2 })).finishReason,
    'length',
  );
});

test('UTF-8 decoding holds fragmentary tokens and matches a stop spanning characters', () => {
  const bytes = [...'A🎲!B'].flatMap((s) => [...Buffer.from(s)]);
  const tokenizer = {
    tokens: bytes,
    end: new Set(),
    isSpecial: () => false,
    tokenBytes: (i) => Uint8Array.of(bytes[i]),
  };
  const sampler = new Sampler(
    tokenizer,
    [0],
    { temperature: 0, stop: ['🎲!'], maxTokens: bytes.length },
    0,
    10,
  );
  const result = [];
  for (let i = 0; i < bytes.length; i++) {
    const scores = new Float32Array(bytes.length);
    scores[i] = 1;
    const part = sampler.next(scores, 0);
    result.push(part);
    if (part.finishReason) break;
  }
  assert.equal(result.map((p) => p.text).join(''), 'A');
  assert.equal(result.at(-1).stopReason, '🎲!');
});

test('structured generation enforces raw UTF-8 choices, nested schema and local refs', async (t) => {
  const llm = await load(t);
  const run = async (structuredOutputs) =>
    (await llm.generate('x', { ...params, maxTokens: 96, structuredOutputs })).outputs[0];
  assert.equal((await run({ choice: ['café 🎲'] })).text, 'café 🎲');
  assert.equal((await run({ choice: ['a', 'ab'] })).finishReason, 'stop');
  const answer = await run({
    json: {
      type: 'object',
      properties: {
        result: { type: 'array', minItems: 2, maxItems: 2, items: { $ref: '#/$defs/v' } },
      },
      required: ['result'],
      additionalProperties: false,
      $defs: { v: { type: 'integer', minimum: 2, maximum: 3 } },
    },
  });
  assert.deepEqual(JSON.parse(answer.text), { result: [2, 2] });
  assert.equal(answer.finishReason, 'stop');
  const partial = await llm.generate('x', { maxTokens: 1, structuredOutputs: { choice: ['abc'] } });
  assert.equal(partial.outputs[0].finishReason, 'length');
  assert.equal(partial.outputs[0].text, 'a');
});

test('raw log probabilities stay independent of masks, bias and penalties', async (t) => {
  const llm = await load(t);
  const [a, b] = await Promise.all([
    llm.generate('a', { ...params, logprobs: 2 }),
    llm.generate('a', { ...params, logprobs: 2, logitBias: { 98: 20 } }),
  ]);
  const aa = a.outputs[0],
    bb = b.outputs[0];
  assert.equal(aa.text, 'a'.repeat(10));
  assert.equal(bb.text, 'b'.repeat(10));
  assert.deepEqual(bb.logprobs[0].top_logprobs, aa.logprobs[0].top_logprobs);
  assert.ok(bb.logprobs[0].logprob < aa.logprobs[0].logprob);
  const p = { ...params, allowedTokenIds: [97, 98], logitBias: { 98: 3 }, maxTokens: 2 };
  const result = async (extra) => (await llm.generate('a', { ...p, ...extra })).outputs[0].text;
  assert.equal(await result({ presencePenalty: 2 }), 'ab');
  assert.equal(await result({ frequencyPenalty: 2 }), 'ab');
  assert.equal(await result({ repetitionPenalty: 2 }), 'bb');
});

test('seeded samples are repeatable across batch sizes and independent per choice', async (t) => {
  const llm = await load(t);
  const p = {
    seed: 555,
    temperature: 10,
    n: 3,
    topK: 20,
    topP: 0.98,
    minP: 0.25,
    maxTokens: 24,
    ignoreEos: true,
  };
  const a = await llm.generate('abc', p);
  const [b, c] = await llm.generateBatch(['abc', 'abc'], p);
  const tokens = (r) => r.outputs.map((o) => o.tokenIds);
  assert.deepEqual(tokens(a), tokens(b));
  assert.deepEqual(tokens(b), tokens(c));
  assert.notDeepEqual(tokens(a)[0], tokens(a)[1]);
});
