#!/usr/bin/env node
import { parseArgs } from 'node:util';
import { text } from 'node:stream/consumers';
import { Tokenizer } from './model/tokenizer.js';
import { LLM } from './llm.js';
import { VLLMClient } from './client.js';
import { startServer, version } from './server.js';
import { downloadModel, isModelName } from './models.js';
import { inspectModel } from './model/checkpoint.js';
import { check, messageOf } from './errors.js';

const invokedName = process.argv[1]?.split(/[\\/]/).pop();
const cliName =
  invokedName === 'vllm-ts' || invokedName === 'vllm-typescript'
    ? invokedName
    : 'vllm';

const help = `vllm-typescript ${version}

Usage:
  ${cliName} serve MODEL [--host 127.0.0.1] [--port 8000] [--served-model-name NAME]
  ${cliName} generate MODEL "The capital of France is" [--max-tokens 16]
  ${cliName} chat MODEL "What is the capital of France?" [--url http://127.0.0.1:8000]
  ${cliName} embed MODEL "Hello world"
  ${cliName} tokenize MODEL "Hello world"
  ${cliName} inspect MODEL
  ${cliName} pull MODEL [--download-dir PATH]

MODEL accepts a GGUF file, a SafeTensors directory, or smollm2:135m, qwen2.5:0.5b, all-minilm.
The first use of a catalog name downloads and verifies the model.
Use --url with generate, chat, embed or tokenize to call a running server.
Prompts can also come from stdin. Set VLLM_API_KEY to enable bearer auth.

General options
  -h, --help  Show this help
  --version   Print the installed version

Example:
  ${cliName} inspect ./model.gguf

Engine options
  --device cpu|webgpu   --threads N   --adapter NAME
  --block-size N        --kv-cache-mb N     --max-weight-mb N
  --max-model-len N     --max-num-seqs N    --max-num-batched-tokens N
  --max-queue-size N    --disable-prefix-caching

Sampling options
  --temperature N   --top-k N   --top-p N   --min-p N   --seed N
  --max-tokens N    --min-tokens N    --stop TEXT    --choice TEXT
  Repeat --choice for a closed set of answers. Repeat --stop for multiple stops.`;

const str = { type: 'string' } as const;
const bool = { type: 'boolean' } as const;
const many = { type: 'string', multiple: true } as const;

async function main() {
  const {
    values: v,
    positionals: [command, model, ...words],
  } = parseArgs({
    allowPositionals: true,
    options: {
      help: { ...bool, short: 'h' },
      version: bool,
      host: str,
      port: str,
      'api-key': str,
      'served-model-name': str,
      'download-dir': str,
      device: str,
      threads: str,
      adapter: str,
      'block-size': str,
      'kv-cache-mb': str,
      'max-weight-mb': str,
      'max-model-len': str,
      'max-num-seqs': str,
      'max-num-batched-tokens': str,
      'max-queue-size': str,
      'disable-prefix-caching': bool,
      temperature: str,
      'top-k': str,
      'top-p': str,
      'min-p': str,
      seed: str,
      'max-tokens': str,
      'min-tokens': str,
      stop: many,
      choice: many,
      url: str,
    },
  });
  if (v.version || command === 'version') return console.log(version);
  if (v.help || !command || command === 'help') return console.log(help);
  const commands = ['serve', 'pull', 'inspect', 'chat', 'generate', 'embed', 'tokenize'];
  check(commands.includes(command), `Unknown command. Run ${cliName} --help`);
  check(model, `Provide a model path or catalog name. Run ${cliName} --help`);
  const interactive = ['chat', 'generate', 'embed', 'tokenize'].includes(command);
  check(interactive || (!words.length && !v.url), 'Unexpected arguments for ' + command);
  check(
    command !== 'pull' || isModelName(model),
    'Choose smollm2:135m, qwen2.5:0.5b or all-minilm',
  );
  const number = (s?: string) => {
    if (s === undefined) return;
    check(s.trim() && Number.isFinite(Number(s)), 'Expected a number, received ' + s);
    return Number(s);
  };
  const mb = (s?: string) => (s === undefined ? undefined : number(s)! * 1024 ** 2);
  const apiKey = v['api-key'] ?? process.env.VLLM_API_KEY;
  let prompt = words.join(' ');
  if (interactive && !words.length && !process.stdin.isTTY)
    prompt = (await text(process.stdin)).trimEnd();
  if (interactive) check(prompt, 'Provide a prompt as an argument or on stdin');
  const params = {
    temperature: number(v.temperature) ?? 0,
    topK: number(v['top-k']),
    topP: number(v['top-p']),
    minP: number(v['min-p']),
    seed: number(v.seed),
    maxTokens: number(v['max-tokens']),
    minTokens: number(v['min-tokens']),
    stop: v.stop,
    structuredOutputs: v.choice ? { choice: v.choice } : undefined,
  };
  const messages = [{ role: 'user' as const, content: prompt }];
  if (v.url) {
    const client = new VLLMClient({ baseURL: v.url, apiKey });
    if (command === 'tokenize')
      return console.log(JSON.stringify((await client.tokenize({ model, prompt })).tokens));
    if (command === 'embed')
      return console.log(
        JSON.stringify((await client.embeddings({ model, input: prompt })).data[0].embedding),
      );
    const opts = {
      model,
      stream: true as const,
      temperature: params.temperature,
      top_k: params.topK,
      top_p: params.topP,
      min_p: params.minP,
      seed: params.seed,
      max_tokens: params.maxTokens,
      min_tokens: params.minTokens,
      stop: params.stop,
      structured_outputs: params.structuredOutputs,
    };
    const stream =
      command === 'chat'
        ? await client.chat({ ...opts, messages })
        : await client.complete({ ...opts, prompt });
    for await (const part of stream)
      for (const c of part.choices)
        process.stdout.write('delta' in c ? (c.delta.content ?? '') : c.text);
    return console.log();
  }
  let last = -1;
  const file = isModelName(model)
    ? await downloadModel(model, {
        directory: v['download-dir'],
        progress(bytes, total) {
          const step = Math.floor((bytes / total) * 10);
          if (step !== last) {
            last = step;
            console.error('Downloading ' + model + ' ' + 10 * step + '%');
          }
        },
      })
    : model;
  if (command === 'pull') return console.log(file);
  if (command === 'inspect') {
    const { metadata, parameters, tensors } = inspectModel(file);
    const arch = String(metadata['general.architecture']);
    return console.log(
      JSON.stringify(
        {
          name: metadata['general.name'],
          architecture: arch,
          parameters,
          tensors: tensors.size,
          context: metadata[arch + '.context_length'],
          weightBytes: parameters * 4,
        },
        null,
        2,
      ),
    );
  }
  if (command === 'tokenize') {
    const tokenizer = new Tokenizer(inspectModel(file).metadata);
    return console.log(JSON.stringify(tokenizer.encode(prompt)));
  }
  check(!v.device || v.device === 'cpu' || v.device === 'webgpu', 'Expected cpu or webgpu');
  const llm = await LLM.load({
    model: file,
    servedModelName: v['served-model-name'] ?? (isModelName(model) ? model : undefined),
    device: v.device as 'cpu' | 'webgpu' | undefined,
    adapter: v.adapter,
    threads: number(v.threads),
    maxModelLen: number(v['max-model-len']),
    blockSize: number(v['block-size']),
    maxNumBatchedTokens: number(v['max-num-batched-tokens']),
    maxNumSeqs: number(v['max-num-seqs']),
    maxQueueSize: number(v['max-queue-size']),
    kvCacheBytes: mb(v['kv-cache-mb']),
    maxWeightBytes: mb(v['max-weight-mb']),
    enablePrefixCaching: !v['disable-prefix-caching'],
  });
  try {
    if (command === 'serve') {
      const server = await startServer(llm, { host: v.host, port: number(v.port), apiKey });
      console.log(
        'Serving ' +
          llm.model.name +
          ' on ' +
          server.url +
          '/v1 using ' +
          (llm.model.adapter ?? llm.model.threads + ' CPU thread(s)'),
      );
      await new Promise<void>((resolve) => {
        process.once('SIGINT', resolve);
        process.once('SIGTERM', resolve);
      });
      await server.close();
    } else if (command === 'embed')
      console.log(JSON.stringify((await llm.embed(prompt)).embedding));
    else {
      const source =
        command === 'chat' ? llm.streamChat(messages, params) : llm.stream(prompt, params);
      for await (const item of source) process.stdout.write(item.text);
      console.log();
    }
  } finally {
    await llm.close();
  }
}
main().catch((error) => {
  let message = messageOf(error);
  if (error instanceof TypeError && 'code' in error && String(error.code).startsWith('ERR_PARSE_ARGS_')) {
    message = `${message.split('. To specify a positional argument')[0]}\nRun ${cliName} --help for usage.`;
  }
  console.error(`${cliName}:`, message);
  process.exitCode = 1;
});
