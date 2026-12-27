import { VLLMClient } from 'vllm-typescript/client';

const client = new VLLMClient({ baseURL: process.argv[2], apiKey: process.env.VLLM_API_KEY });
const { data } = await client.models();
const stream = await client.chat({
  model: data[0].id,
  messages: [{ role: 'user', content: 'What is the capital of France?' }],
  temperature: 0,
  max_tokens: 24,
  stream: true,
  stream_options: { include_usage: true },
});

for await (const part of stream) {
  process.stdout.write(part.choices[0]?.delta.content ?? '');
  if (part.usage) console.log('\nGenerated tokens', part.usage.completion_tokens);
}
