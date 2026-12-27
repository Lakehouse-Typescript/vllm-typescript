import { LLM, downloadModel } from 'vllm-typescript';

const model = process.argv[2] ?? (await downloadModel('smollm2:135m'));
const llm = await LLM.load({ model, blockSize: 2 });
try {
  const results = await llm.generateBatch(['The capital of France is', 'The capital of Spain is'], {
    temperature: 0,
    maxTokens: 8,
    stop: '.',
  });
  for (const result of results) {
    console.log(llm.detokenize(result.promptTokenIds) + result.outputs[0].text);
  }
  console.log(llm.stats());
} finally {
  await llm.close();
}
