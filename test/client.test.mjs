import { test } from 'node:test';
import assert from 'node:assert/strict';
import { VLLMClient } from '../dist/client.js';

function stub(body, status = 200) {
  return new VLLMClient({ fetch: async () => new Response(body, { status }) });
}
const request = { prompt: 'hello', stream: true };

test('aborting between events discards the rest of the current network read', async () => {
  const controller = new AbortController();
  const data =
    'data: {"choices":[{"text":"a"}]}\n\ndata: {"choices":[{"text":"b"}]}\n\ndata: [DONE]\n\n';
  const stream = await stub(data).complete(request, { signal: controller.signal });
  assert.equal((await stream.next()).value.choices[0].text, 'a');
  controller.abort();
  await assert.rejects(stream.next(), { name: 'AbortError' });
  assert.equal((await stream.next()).done, true);
});

test('SSE parser handles byte splits, CRLF, comment lines, multi-line JSON and a split emoji', async () => {
  const data = ': ping\r\n\r\ndata: {"choices":\r\ndata: [{"text":"🟩"}]}\r\n\r\ndata: [DONE]\n\n';
  const body = new ReadableStream({
    start(controller) {
      for (const byte of Buffer.from(data)) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  });
  assert.deepEqual(await Array.fromAsync(await stub(body).complete(request)), [
    { choices: [{ text: '🟩' }] },
  ]);
});

test('a complete CR-delimited event is available while the connection stays open', async (t) => {
  let writer;
  const body = new ReadableStream({
    start(controller) {
      writer = controller;
    },
  });
  const stream = await stub(body).complete(request);
  t.after(() => stream.return());
  const read = () =>
    Promise.race([stream.next(), new Promise((resolve) => setImmediate(() => resolve('waiting')))]);
  writer.enqueue(Buffer.from('data: {"choices":[]}\r\r'));
  assert.deepEqual(await read(), { done: false, value: { choices: [] } });
  writer.enqueue(Buffer.from('\ndata: [DONE]\r\r'));
  assert.deepEqual(await read(), { done: true, value: undefined });
});

test('a large fragmented event preserves text across mixed line endings', async () => {
  const text = '東京 🌍'.repeat(4000);
  const data = Buffer.from('data: {"choices":[{"text":"' + text + '"}]}\r\n\ndata: [DONE]\n\n');
  let offset = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (offset >= data.length) controller.close();
      else {
        controller.enqueue(data.subarray(offset, offset + 83));
        offset += 83;
      }
    },
  });
  assert.deepEqual(await Array.fromAsync(await stub(body).complete(request)), [
    { choices: [{ text }] },
  ]);
});

test('malformed and truncated streams surface protocol errors', async () => {
  for (const data of [
    'data: {bad}\n\n',
    'data: {"choices":[]}\n\n',
    'data: []\n\n',
    'data: {}\n\n',
    '',
  ]) {
    const s = await stub(data).complete(request);
    await assert.rejects(Array.fromAsync(s), { type: 'ProtocolError' });
  }
  await assert.rejects(stub('unavailable', 503).models(), { status: 503, message: 'unavailable' });
  await assert.rejects(stub('invalid').models(), { type: 'ProtocolError' });
});

test('return cancels a stream both before reading and while a read is pending', async () => {
  for (const read of [false, true]) {
    let cancelled = false;
    const body = new ReadableStream({
      cancel() {
        cancelled = true;
      },
    });
    const client = new VLLMClient({
      fetch: async (url, opts) => {
        assert.match(url, /\/v1\/completions$/);
        opts.signal.addEventListener('abort', () => {
          if (!body.locked) void body.cancel();
        });
        return new Response(body);
      },
    });
    const stream = await client.complete(request);
    const pending = read && stream.next();
    await stream.return();
    if (pending) assert.equal((await pending).done, true);
    assert.ok(cancelled);
  }
});

test('pre-aborted calls skip fetch and preserve the caller reason', async () => {
  const client = new VLLMClient({ fetch: async () => assert.fail('unexpected request') });
  const reason = new Error('canceled before send');
  await assert.rejects(client.models({ signal: AbortSignal.abort(reason) }), (error) => error === reason);
});

test('stream completion is independent of slow transport cleanup', { timeout: 5000 }, async () => {
  for (const read of [false, true]) {
    let cancellations = 0;
    const body = new ReadableStream({
      start(controller) {
        controller.enqueue(Buffer.from('data: [DONE]\n\n'));
      },
      cancel() {
        cancellations++;
        return new Promise(() => {});
      },
    });
    const stream = await stub(body).complete(request);
    if (read) assert.equal((await stream.next()).done, true);
    await stream.return();
    assert.equal(cancellations, 1);
    assert.equal(body.locked, false);
  }
});
