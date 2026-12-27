import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rename, rm, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { check } from './errors.js';

// One pinned, public GGUF layer per alias. Model files stay outside npm.
const catalog = {
  'smollm2:135m': {
    repo: 'smollm2',
    size: 270885952,
    digest: 'f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57',
  },
  'qwen2.5:0.5b': {
    repo: 'qwen2.5',
    size: 397807936,
    digest: 'c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515',
  },
  'all-minilm': {
    repo: 'all-minilm',
    size: 45949216,
    digest: '797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662',
  },
} as const;
export type ModelName = keyof typeof catalog;
export function isModelName(name: string): name is ModelName {
  return Object.hasOwn(catalog, name);
}

export interface DownloadOptions {
  directory?: string;
  signal?: AbortSignal;
  progress?: (received: number, total: number) => void;
}

export async function downloadModel(name: ModelName, options: DownloadOptions = {}) {
  check(isModelName(name), 'Choose ' + Object.keys(catalog).join(', '));
  const { size, repo, digest } = catalog[name];
  const { directory = join(homedir(), '.cache', 'vllm-typescript'), signal } = options;
  signal?.throwIfAborted();
  const file = join(directory, digest + '.gguf');
  await mkdir(directory, { recursive: true });
  try {
    if ((await stat(file)).size === size) {
      const hash = createHash('sha256');
      for await (const part of createReadStream(file, { signal })) hash.update(part);
      if (hash.digest('hex') === digest) return file;
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
  const tmp = file + '.' + randomUUID() + '.part';
  const url = 'https://registry.ollama.ai/v2/library/' + repo + '/blobs/sha256:' + digest;
  const response = await fetch(url, { signal });
  if (!response.ok || !response.body) {
    await response.body?.cancel();
    throw Error('Model registry returned HTTP ' + response.status);
  }
  let received = 0;
  const hash = createHash('sha256');
  async function* chunks() {
    for await (const data of response.body!) {
      received += data.byteLength;
      check(received <= size, 'Model exceeds expected size');
      hash.update(data);
      options.progress?.(received, size);
      yield data;
    }
  }
  try {
    await pipeline(chunks(), createWriteStream(tmp, { flags: 'wx' }), { signal });
    check(received === size && hash.digest('hex') === digest, 'Model checksum mismatch');
    signal?.throwIfAborted();
    await rename(tmp, file);
    return file;
  } finally {
    await rm(tmp, { force: true });
  }
}
