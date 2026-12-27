import {
  LLM,
  startServer,
  type ChatChunk,
  type SamplingParams,
  type ModelInfo,
} from 'vllm-typescript';
import { VLLMClient, type ChatRequest, type CompletionChunk } from 'vllm-typescript/client';

const llm = await LLM.load({ model: 'model.gguf' });
const info: Readonly<ModelInfo> = llm.model;
const sampling = { structuredOutputs: { choice: ['yes', 'no'] } } satisfies SamplingParams;
const result = await llm.generate('Is ice cold?', sampling);
const ids: number[] = result.outputs[0].tokenIds;
const server = await startServer(llm, { port: 0 });
const client = new VLLMClient({ baseURL: server.url });
const req = {
  model: info.name,
  messages: [{ role: 'user', content: 'Hello' }],
} satisfies ChatRequest;
const reply = await client.chat(req);
const content: string | null = reply.choices[0].message.content;
const stream: AsyncIterableIterator<ChatChunk> = await client.chat({ ...req, stream: true });
const raw: AsyncIterableIterator<CompletionChunk> = await client.complete({
  prompt: ids,
  stream: true,
});
const plain: string = (await client.complete({ prompt: ids })).choices[0].text;
const base64: string = (await client.embeddings({ input: ids, encoding_format: 'base64' })).data[0]
  .embedding;
const vector: number[] = (await client.embeddings({ input: 'hi' })).data[0].embedding;
void [content, stream, raw, plain, base64, vector];
// @ts-expect-error Token IDs must be integers in one array.
await llm.generate([1, 'two']);
// @ts-expect-error A streamed response is consumed as an async iterable.
stream.choices;
