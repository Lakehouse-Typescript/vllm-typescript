import { test } from 'node:test';
import assert from 'node:assert/strict';
import { serve, fileFor, fixture } from './fixture.mjs';

const tool = {
  type: 'function',
  function: {
    name: 'weather',
    description: 'Forecast',
    parameters: {
      type: 'object',
      properties: { city: { const: 'Paris' } },
      required: ['city'],
      additionalProperties: false,
    },
  },
};
const p = {
  messages: [{ role: 'user', content: 'Forecast?' }],
  tools: [tool],
  temperature: 0,
  max_tokens: 96,
  parallel_tool_calls: false,
};
const named = { type: 'function', function: { name: 'weather' } };

test('named and required calls stream valid JSON and accept matching tool results', async (t) => {
  const { client } = await serve(t, {}, { maxModelLen: 1024, model: await largeModel(t) });
  for (const choice of [named, 'required']) {
    const input = { ...p, tool_choice: choice };
    const response = await client.chat(input);
    const { message, finish_reason } = response.choices[0];
    assert.equal(message.content, null);
    assert.equal(finish_reason, choice === named ? 'stop' : 'tool_calls');
    const call = message.tool_calls[0];
    assert.equal(call.function.name, 'weather');
    assert.deepEqual(JSON.parse(call.function.arguments), { city: 'Paris' });
    const stream = await client.chat({ ...input, stream: true });
    const events = await Array.fromAsync(stream);
    const calls = events.map((chunk) => chunk.choices[0].delta.tool_calls[0]);
    assert.equal(calls[0].function.name, 'weather');
    assert.equal(calls[0].index, 0);
    assert.equal(calls.at(-1).id, undefined);
    assert.deepEqual(JSON.parse(calls.map((c) => c.function.arguments).join('')), {
      city: 'Paris',
    });
    assert.equal(events.at(-1).choices[0].finish_reason, finish_reason);
    const messages = [
      ...p.messages,
      message,
      { role: 'tool', tool_call_id: call.id, content: '24 C' },
    ];
    const answer = await client.chat({ messages, max_tokens: 2, temperature: 0 });
    assert.equal(answer.choices[0].message.content, 'aa');
    await assert.rejects(client.chat({ messages: messages.slice(0, 2) }), { status: 400 });
  }
});

test('tool variants handle model selection, disabled tools, and invalid schemas', async (t) => {
  const { client } = await serve(t, {}, { model: await largeModel(t) });
  const other = { type: 'function', function: { name: 'clock' } };
  const result = await client.chat({ ...p, tools: [tool, other], tool_choice: 'required' });
  const call = result.choices[0].message.tool_calls[0];
  assert.ok(['clock', 'weather'].includes(call.function.name));
  assert.equal(result.choices[0].finish_reason, 'tool_calls');
  const none = await client.chat({ ...p, tool_choice: 'none', max_tokens: 3 });
  assert.equal(none.choices[0].message.content, 'aaa');
  for (const opts of [
    { tools: [tool, tool] },
    { tools: [], tool_choice: 'required' },
    { tool_choice: { type: 'function', function: { name: 'invalid' } } },
    { response_format: { type: 'json_object' } },
    { messages: [{ role: 'tool', content: 'orphan', tool_call_id: 'bad' }] },
  ])
    await assert.rejects(client.chat({ ...p, ...opts }), { status: 400 });
});

async function largeModel(t) {
  return fileFor(t, fixture('llama', 1024));
}
