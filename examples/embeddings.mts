import { LLM, downloadModel } from 'vllm-typescript';

const model = process.argv[2] ?? (await downloadModel('all-minilm'));
const llm = await LLM.load({ model });
try {
  const [query, ...documents] = await llm.embedBatch([
    'A dog is running',
    'A puppy runs',
    'Database schema migration',
  ]);
  for (const { embedding, promptTokenIds } of documents) {
    const cosine = query.embedding.reduce((sum, x, i) => sum + x * embedding[i], 0);
    console.log(cosine.toFixed(3), llm.detokenize(promptTokenIds));
  }
} finally {
  await llm.close();
}
