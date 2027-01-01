# Compatibility and operating guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

This independent TypeScript implementation follows the [vLLM scheduling design](https://docs.vllm.ai/en/stable/configuration/optimization/) and [prefix cache design](https://docs.vllm.ai/en/stable/design/prefix_caching/). The supported scope is single-machine inference with a model worker, an HTTP server, a CLI and a Fetch client.

## Model execution

| Component | Supported behavior |
| --- | --- |
| Decoder | Dense Llama, Qwen2 and Qwen3 blocks, grouped-query attention, RMSNorm, RoPE, SwiGLU, optional Q/K normalization and biases |
| Encoder | BERT GGUF with WordPiece, bidirectional attention, GELU, mean pooling and L2 normalization |
| GGUF | Versions 2 and 3, F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K tensors |
| Hugging Face | Local F32, F16 and BF16 SafeTensors for dense decoders, single or indexed shards, standard and Llama 3 RoPE scaling |
| Text | Byte-level BPE with SmolLM, Qwen, Llama 3 or standard byte pre-tokenization, plus BERT WordPiece |
| Chat | ChatML and Llama 3 headers, text messages and text content parts |
| Embeddings | Mean pooling for BERT and last-token pooling for decoders. Truncated vectors are normalized again. |
| Devices | Multithreaded CPU or WebGPU matrix projections with CPU attention, cache and sampling |

Use a local model whose tokenizer, architecture and attention configuration match the table. For a custom prompt template, render its text in your application and use raw generation. Weights expand to float32 in memory. WebGPU also needs device memory for projection matrices and staging buffers. Each model instance owns its worker and cache. Use `await llm.close()` or `await using` for deterministic cleanup.

Reference checks cover SmolLM2-135M-Instruct GGUF and BF16 SafeTensors, Qwen2.5-0.5B-Instruct GGUF, and all-MiniLM-L6-v2 GGUF. The model catalog uses pinned public layers from the Ollama registry. See the model providers for model licenses and use guidance.

## Scheduler and memory

| Engine option | Default | Behavior |
| --- | ---: | --- |
| `maxNumSeqs` | 16 | Active sequence limit across requests and parallel samples |
| `maxNumBatchedTokens` | 32 | Decoder work per step. Bidirectional encoder inputs remain whole. |
| `maxQueueSize` | 256 | Extra waiting slots beyond the active limit |
| `blockSize` | 16 | Key/value tokens per physical page |
| `kvCacheBytes` | 512 MiB | Upper bound for decoder page storage, allocated on demand |
| `maxWeightBytes` | 4 GiB | Maximum decoded parameter bytes |
| `maxModelLen` | Automatic | Minimum of model context, cache capacity and 131,072 tokens |
| `enablePrefixCaching` | true | Reuse complete prefix pages across requests |
| `threads` | Up to 4 | CPU threads sharing one set of weights |

The scheduler gives decode steps priority, then fills the remaining token budget with prompt chunks. It reserves enough capacity for admitted sequences to reach their token limits. A shorter generation limit can allow more requests to run together. Within a batch the worker flattens tokens for matrix projections and applies each sequence's page table and causal bounds for attention.

A full page is keyed by its token IDs and the preceding page generation. The first page also includes the request's cache salt. A cache hit leaves at least one prompt token for the final logits. Partial pages stay private. Free pages return to an eviction queue in reverse sequence order. Supply a distinct `cacheSalt` or HTTP `cache_salt` per trust group to isolate prefix reuse. Use `llm.resetPrefixCache()` while idle.

A stream pauses further scheduling once its queue reaches 32 events. A batch already in progress can add one event per participating sequence. Reading, cancelling, and disconnecting all release backpressure. Use `llm.stats()` to see active and waiting sequences, page counts, cache hits, token counts and batch sizes.

## HTTP API

| Route | Client method | Response |
| --- | --- | --- |
| `GET /health` | `health()` | Worker readiness |
| `GET /version` | `version()` | Package version |
| `GET /v1/models` | `models()` | Served name and context limit |
| `POST /v1/chat/completions` | `chat()` | Chat messages or SSE deltas |
| `POST /v1/completions` | `complete()` | Text or token-ID prompts, single or batched |
| `POST /v1/embeddings` | `embeddings()` | Float vectors or little-endian float32 in base64 |
| `POST /score` | `score()` | Cosine similarity for one query or one per document |
| `POST /rerank` | `rerank()` | Descending scores, original indices, `top_n` and `return_documents` |
| `POST /tokenize` | `tokenize()` | Token IDs, count and optional vocabulary strings |
| `POST /detokenize` | `detokenize()` | Decoded text |
| `GET /metrics` | HTTP GET | Prometheus counters and gauges |

The server binds to `127.0.0.1:8000` by default. `startServer(llm, { port: 0 })` selects a free port and returns `url`, `port` and `close()`. Close the server and then the caller-owned model. Use an API key, TLS termination and deployment-level rate limits for shared access. The JSON request limit defaults to 1 MiB. The client surfaces HTTP errors as `VLLMError` with `status`, `type` and an optional `param`.

The scoring routes also accept `/v1/score`, `/v1/rerank` and `/v2/rerank`. With an embedding model, use `client.rerank({ query: 'a dog', documents: ['a puppy', 'a train'], top_n: 1 })` to return the closest document. Scores use cosine similarity on the stored vectors. Equal scores keep their input order. Document text is included by default. For a LiteLLM request that already has the documents, pass `return_documents: false` to receive each original index and score.

```ts
const documents = ['Rail timetable', 'Refund policy', 'Refund policy'];
const { results } = await client.rerank({
  query: 'Refund policy',
  documents,
  top_n: 2,
  return_documents: false,
});
for (const hit of results) console.log(hit.index, documents[hit.index], hit.relevance_score);
```

Within a request, repeated text or identical token sequences share one model evaluation. Each position retains its own output arrays and counts toward API token usage. `llm.stats().promptTokens` counts the sequences actually scheduled, in tokens. The scheduler checks queue capacity against distinct sequences. Each embedding request accepts up to 1,024 inputs.

### Generation

Use camelCase with the offline library and snake_case with HTTP. Generation supports `n`, seed, temperature, top-k, top-p, min-p, min/max tokens, frequency, presence and repetition penalties, allowed token IDs, logit bias, stop strings, stop token IDs, EOS control, special-token handling and raw log probabilities. Use temperature zero for greedy output. For repeatable sampling each choice uses the request seed plus its index. The library and text endpoint default to 16 output tokens, chat to 256, each capped by remaining context. The CLI defaults to greedy decoding.

Streaming uses server-sent events ending with `[DONE]`. Set `stream_options.include_usage` for a final usage event, `return_token_ids` for token IDs and `X-Request-Id` to correlate requests. Usage counts prompt tokens once per prompt and generated tokens across choices. A stop string can suppress visible text while its tokens still count toward usage.

Text completions with `logprobs` report `text_offset` in Unicode code points for each choice. Tokens that share a UTF-8 character have the same starting offset in streamed and buffered responses. Chat scores include the original token bytes in `logprobs.content`.

### Structured outputs and calls

Use `structured_outputs.choice` for exact strings, `structured_outputs.json` for a schema, or `response_format` with `json_schema` or `json_object`. The decoder checks candidate token bytes against the grammar. Supported constraints include object properties, required keys, array and string lengths, enums, constants, unions, local references and integer ranges of up to 1,024 values. A `length` finish can carry a partial value. Check the finish reason before parsing. See the [JSON example](examples/structured.mts).

Chat accepts `tools` of type `function` with `tool_choice` set to `auto`, `required`, `none` or a named function. The server returns call IDs and JSON arguments for the application to validate and execute. Send each result as a `tool` message with the matching `tool_call_id`. Named calls stream their argument fragments. Automatic selection and parallel calls use a complete JSON value to choose the output variant. Function selection and answer quality depend on the model.
