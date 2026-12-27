import { parentPort, workerData } from 'node:worker_threads';
import { loadRunner, type BatchItem } from './runner.js';

const port = parentPort!;
const model = await loadRunner(workerData);
port.on('message', async (batch: BatchItem[] | null) => {
  if (!batch) {
    model.close();
    port.close();
    return;
  }
  const rows = await model.forward(batch);
  // Each result owns a separate output row. Move it into the sampler.
  port.postMessage(
    rows,
    rows.flatMap((row) => (row ? [row.buffer as ArrayBuffer] : [])),
  );
});
port.postMessage(model.info);
