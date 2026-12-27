import { LLM, downloadModel } from 'vllm-typescript';

const model = process.argv[2] ?? (await downloadModel('smollm2:135m'));
const llm = await LLM.load({ model });
try {
  const result = await llm.chat(
    [{ role: 'user', content: 'Return JSON with the capital of France.' }],
    {
      maxTokens: 32,
      temperature: 0,
      structuredOutputs: {
        json: {
          type: 'object',
          properties: { capital: { enum: ['London', 'Paris', 'Berlin'] } },
          required: ['capital'],
          additionalProperties: false,
        },
      },
    },
  );
  const output = result.outputs[0];
  if (output.finishReason === 'length') throw Error('Increase maxTokens to finish the JSON value');
  console.log(JSON.parse(output.text));
} finally {
  await llm.close();
}
