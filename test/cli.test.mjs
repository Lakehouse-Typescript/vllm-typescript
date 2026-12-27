import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import { promisify } from 'node:util';
import { fileFor } from './fixture.mjs';
import { version, VLLMClient } from '../dist/index.js';

const cli = (...args) =>
  promisify(execFile)(process.execPath, ['dist/cli.js', ...args], { timeout: 15000 });
test('CLI help, inspect, tokenize, generate and invalid inputs', async (t) => {
  const model = await fileFor(t);
  assert.equal((await cli('--version')).stdout.trim(), version);
  assert.match((await cli('--help')).stdout, /vllm serve/);
  assert.equal(JSON.parse((await cli('inspect', model)).stdout).architecture, 'llama');
  assert.deepEqual(JSON.parse((await cli('tokenize', model, 'Hi')).stdout), [72, 105]);
  assert.equal((await cli('generate', model, 'x', '--max-tokens', '3')).stdout, 'aaa\n');
  await assert.rejects(cli('generate', model, 'x', '--temperature', 'bad'), /Expected a number/);
  await assert.rejects(cli('serve', model, '--device', 'other'), /Expected cpu/);
  await assert.rejects(cli('invalid'), /Unknown command/);
});

test('CLI server discovery, remote chat and signal shutdown', { timeout: 30000 }, async (t) => {
  const model = await fileFor(t);
  const env = { ...process.env, VLLM_API_KEY: 'local-test' };
  const child = spawn(
    process.execPath,
    ['dist/cli.js', 'serve', model, '--port', '0', '--served-model-name', 'chat'],
    { env },
  );
  t.after(() => {
    if (child.exitCode === null) child.kill();
  });
  const exit = once(child, 'exit');
  const [first] = await Promise.race([
    once(child.stdout, 'data'),
    exit.then(() => {
      throw Error('CLI closed early');
    }),
  ]);
  const baseURL = first.toString().match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  assert.ok(baseURL);
  const client = new VLLMClient({ baseURL, apiKey: env.VLLM_API_KEY });
  assert.equal((await client.models()).data[0].id, 'chat');
  const result = await promisify(execFile)(
    process.execPath,
    ['dist/cli.js', 'chat', 'chat', 'Hi', '--url', baseURL, '--max-tokens', '2'],
    { env, timeout: 15000 },
  );
  assert.equal(result.stdout, 'aa\n');
  child.kill('SIGTERM');
  assert.deepEqual(await exit, [0, null]);
});
