# vLLM TypeScript - Serve GGUF and SafeTensors models with batched inference

Run a language model from a GGUF file or SafeTensors checkpoint in Node.js. Use it from the CLI or serve it over HTTP. The engine batches concurrent requests and reuses attention history when prompts share a prefix. It runs on the CPU with optional WebGPU acceleration for matrix projections.

Node.js 22.15+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/vllm-typescript/blob/main/FEATURES.md) · [Inference and serving guide](GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

Ask SmolLM2 for the capital of France and check the generated reply. Build the CLI from the repository root. On the first run, the CLI downloads a 271 MB GGUF file, verifies it and caches it in `~/.cache/vllm-typescript` by default.

```sh
npm ci
npm run build
node dist/cli.js chat smollm2:135m "What is the capital of France?" --max-tokens 8
```

A typical reply mentions Paris. If you already have model weights, use the path to a GGUF file or a SafeTensors checkpoint directory in place of `smollm2:135m`.

## Serve the model

Reuse the cached model and serve it on your machine under the name `local`.

```sh
node dist/cli.js serve smollm2:135m --served-model-name local
```

In a second terminal, send a prompt to `local` on port 8000.

```sh
node dist/cli.js chat local "Name a city in France." --url http://127.0.0.1:8000
```

The HTTP base URL is `http://127.0.0.1:8000/v1`. Press Ctrl+C in the first terminal to stop the server.

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `vllm`.

Use `node dist/cli.js inspect smollm2:135m` to review the model after the first download. The [streaming example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#stream-a-chat-response) checks that a client can reconstruct a multilingual reply one byte at a time.

[Choose a model](GUIDE.md#select-a-model) · [Generate in TypeScript](GUIDE.md#generate-in-typescript) · [Stream a response](GUIDE.md#stream-a-chat-response) · [WebGPU](GUIDE.md#use-webgpu) · [Offline example](examples/offline.mts)

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `vllm`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `vllm` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/vllm" --version
```
