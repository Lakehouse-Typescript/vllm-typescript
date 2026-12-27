# vLLM TypeScript — Local inference and model serving

Run a language model in Node.js, batch prompts, or serve a streaming HTTP API. The TypeScript engine loads GGUF and SafeTensors weights, schedules multiple sequences together, and reuses their shared attention history. CPU inference uses Node.js built-ins. An optional WebGPU backend runs matrix projections on a GPU.

Node.js 22.15+ · [Quick start](#quick-start) · [Model selection](#select-a-model) · [WebGPU](#use-webgpu) · [Features](FEATURES.md) · [Offline example](examples/offline.mts) · [Streaming](#stream-a-chat-response) · [Development](#development) · [License](#license)

## Quick start

From a source checkout, build the package and ask SmolLM2 a question.

```sh
npm ci
npm run build
node dist/cli.js chat smollm2:135m "What is the capital of France?" --max-tokens 8
```

The first run downloads the 271 MB GGUF model, checks its size and SHA-256 digest, and saves it under `~/.cache/vllm-typescript`. The reply starts with “The capital of France is Paris.” To use existing weights, pass a GGUF file or a Hugging Face checkpoint directory as the model.

Start a server bound to the local machine.

```sh
node dist/cli.js serve smollm2:135m --served-model-name local
```

In a second terminal, send a request to the running server.

```sh
node dist/cli.js chat local "Name a city in France." --url http://127.0.0.1:8000
```

For an HTTP client, use the server's `/v1` base URL and the model name `local`.

```sh
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":12}'
```

Set `VLLM_API_KEY` in the server and CLI environments to enable bearer authentication. Use `Authorization: Bearer <key>` with HTTP clients. The health probe is public.

## Generate in TypeScript

From a second Node.js project, run `npm install /path/to/vllm-typescript` with the path to the built checkout. The package includes the `vllm`, `vllm-ts`, and `vllm-typescript` commands. Use `npx vllm-ts --help` for CLI options.

```ts
import { LLM, downloadModel } from 'vllm-typescript';

const model = await downloadModel('smollm2:135m');
const llm = await LLM.load({ model, blockSize: 2 });

try {
  const results = await llm.generateBatch(
    ['The capital of France is', 'The capital of Spain is'],
    { temperature: 0, maxTokens: 8, stop: '.' },
  );
  for (const { outputs } of results) console.log(outputs[0].text);
  console.log(llm.stats());
} finally {
  await llm.close();
}
```

`generate` accepts text or token IDs. `generateBatch` preserves input order. `chat` applies the model's chat format. Use `stream`, `streamBatch` or `streamChat` for incremental text, sampled IDs and completion reasons. Supply `{ signal, requestId, cacheSalt, priority }` as the third argument to control a request. A smaller priority value runs earlier among waiting requests.

## Stream a chat response

The client-only entry point uses Fetch and Web Streams. Pass either the server root or its `/v1` endpoint.

```ts
import { VLLMClient } from 'vllm-typescript/client';

const client = new VLLMClient({
  baseURL: 'http://127.0.0.1:8000/v1',
  apiKey: process.env.VLLM_API_KEY,
});
const stream = await client.chat({
  model: 'local',
  messages: [{ role: 'user', content: 'Why do leaves look green?' }],
  temperature: 0,
  max_tokens: 32,
  stream: true,
  stream_options: { include_usage: true },
});
for await (const part of stream) {
  process.stdout.write(part.choices[0]?.delta.content ?? '');
  if (part.usage) console.log('\nGenerated tokens', part.usage.completion_tokens);
}
```

Use `break` to stop reading or pass `{ signal }` as a second argument to cancel a pending request. With `include_usage`, the final usage event carries an empty `choices` array. The server releases the sequence's pages when the client disconnects.

## Select a model

| Catalog name | File size | Decoded weights | Example use |
| --- | ---: | ---: | --- |
| `smollm2:135m` | 271 MB | 538 MB | Short chats, completions, JSON |
| `qwen2.5:0.5b` | 398 MB | 1.98 GB | Multilingual chat |
| `all-minilm` | 46 MB | 90 MB | 384-dimensional embeddings |

Use `node dist/cli.js pull all-minilm` to print a verified local model path. Run `node dist/cli.js inspect /path/to/model.gguf` to see the parameter count and decoded weight size. Allow memory for the tokenizer, attention cache and temporary buffers in addition to the weights.

For SafeTensors, pass a directory containing `config.json`, `tokenizer.json`, and `model.safetensors` or `model.safetensors.index.json` with the listed shard files. The loader uses `tokenizer_config.json` when present.

## Use WebGPU

For an installed package, add `webgpu` with `npm install webgpu`. The source checkout includes it for development.

```sh
node dist/cli.js serve smollm2:135m --device webgpu
```

The startup line reports the selected adapter. Use `--adapter` with an adapter name for a particular device. WebGPU holds the dense matrices on the device and runs the projections in WGSL. CPU workers handle tokenization, normalization, paged attention and sampling. The CPU backend uses up to four threads by default. Use `--threads 2` to choose a smaller CPU pool.

## Guides

[Offline generation](#generate-in-typescript) · [HTTP client](#stream-a-chat-response) · [GPU](#use-webgpu)

## Development

Run the examples from the built checkout. Node.js 22.15 supports these TypeScript files with `--experimental-strip-types`.

```sh
node --experimental-strip-types examples/offline.mts
node --experimental-strip-types examples/structured.mts
node --experimental-strip-types examples/embeddings.mts
node --experimental-strip-types examples/chat.mts http://127.0.0.1:8000
```

The first three examples also accept a local model path as their first argument. The chat example uses a running server.

| Command | What it checks |
| --- | --- |
| `npm run typecheck` | Library, examples and public TypeScript signatures |
| `npm test` | Local fixtures, kernels, caching, cancellation, CLI and HTTP |
| `npm run test:package` | Install the tarball offline and stream from the installed server |
| `npm run test:models` | Three real GGUF models and reference outputs |
| `npm run test:gpu` | CPU and WebGPU token, score and embedding agreement |
| `VLLM_HF_MODEL=/path/to/SmolLM2-135M-Instruct npm run test:hf` | SafeTensors and GGUF agreement |
| `npm run bench` | Four serial and concurrent prompts with cold and warm caches |

The model, GPU and benchmark commands reuse cached files and fetch additional catalog files on demand. Set `VLLM_MODEL_DIR` to choose their cache directory. Set `VLLM_ADAPTER` to select the adapter in the GPU checks. See [FEATURES.md](FEATURES.md) for the compatibility scope.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
