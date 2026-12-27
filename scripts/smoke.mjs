import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import assert from 'node:assert/strict';
import { fixture } from '../test/fixture.mjs';

const dir = await mkdtemp(join(tmpdir(), 'vllm-package-'));
const run = promisify(execFile);
const pkg = JSON.parse(await readFile('package.json', 'utf8'));
const npm = (...args) =>
  run(process.execPath, [process.env.npm_execpath, ...args], { cwd: dir, timeout: 60000 });
try {
  await run(process.execPath, [
    process.env.npm_execpath,
    'pack',
    '--ignore-scripts',
    '--pack-destination',
    dir,
  ]);
  await writeFile(join(dir, 'package.json'), JSON.stringify({ private: true, type: 'module' }));
  await npm(
    'install',
    '--offline',
    '--ignore-scripts',
    '--no-audit',
    '--no-fund',
    './' + pkg.name + '-' + pkg.version + '.tgz',
  );
  await writeFile(join(dir, 'tiny.gguf'), fixture());
  for (const bin of Object.keys(pkg.bin)) {
    const { stdout } = await run(
      process.execPath,
      [join('node_modules', '.bin', bin), '--version'],
      { cwd: dir },
    );
    assert.equal(stdout.trim(), pkg.version);
  }
  const source = `
    import { LLM, startServer } from 'vllm-typescript';
    import { VLLMClient } from 'vllm-typescript/client';
    import assert from 'node:assert/strict';
    const llm = await LLM.load({model:'tiny.gguf'});
    const server = await startServer(llm,{port:0});
    try {
      const client = new VLLMClient({baseURL:server.url});
      const stream = await client.complete({prompt:'prompt',temperature:0,max_tokens:5,stream:true});
      const parts = await Array.fromAsync(stream);
      assert.equal(parts.map(c=>c.choices[0].text).join(''),'aaaaa');
      assert.equal(parts.at(-1).choices[0].finish_reason,'length');
    } finally {await server.close();await llm.close();}
  `;
  await writeFile(join(dir, 'check.mjs'), source);
  await run(process.execPath, ['check.mjs'], { cwd: dir, timeout: 30000 });
  console.log(
    'Packed CLI, CPU inference, server and streaming client passed on ' + process.version,
  );
} finally {
  await rm(dir, { force: true, recursive: true });
}
