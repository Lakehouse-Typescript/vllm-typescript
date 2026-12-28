# vLLM TypeScript — Local LLM inference and model serving

Generate text from GGUF and SafeTensors models in Node.js. Run inference on the CPU or use WebGPU for matrix projections. The engine batches concurrent requests and reuses attention history for shared prefixes.

Node.js 22.15+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/vllm-typescript/blob/main/FEATURES.md) · [Inference and serving guide](GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

From the source checkout, build the CLI and ask SmolLM2 a question.

```sh
npm ci
npm run build
node dist/cli.js chat smollm2:135m "What is the capital of France?" --max-tokens 8
```

The first run downloads a 271 MB GGUF file, verifies it and saves it in `~/.cache/vllm-typescript`. Look for `Paris` in the response. To use local weights, replace `smollm2:135m` with a GGUF file or a SafeTensors checkpoint directory.

## Serve the model

Start a loopback server with the model name `local`.

```sh
node dist/cli.js serve smollm2:135m --served-model-name local
```

In a second terminal, ask the running server for a reply.

```sh
node dist/cli.js chat local "Name a city in France." --url http://127.0.0.1:8000
```

The HTTP base URL is `http://127.0.0.1:8000/v1`. Press Ctrl+C in the first terminal to stop the server.

[Choose a model](GUIDE.md#select-a-model) · [Generate in TypeScript](GUIDE.md#generate-in-typescript) · [Stream a response](GUIDE.md#stream-a-chat-response) · [WebGPU](GUIDE.md#use-webgpu) · [Offline example](examples/offline.mts)
