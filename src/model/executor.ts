import { Worker } from 'node:worker_threads';
import type { BatchItem, LoadOptions, Row, loadRunner } from './runner.js';

type Info = Awaited<ReturnType<typeof loadRunner>>['info'];

// A single in-flight batch gives the worker exclusive write access to its
// page pool. Tokenization, scheduling and HTTP stay on the event loop.
export async function startExecutor(options: LoadOptions) {
  const worker = new Worker(new URL('./worker.js', import.meta.url), {
    workerData: options,
    execArgv: [],
  });
  const ready = Promise.withResolvers<Info>();
  let pending: ReturnType<typeof Promise.withResolvers<Row[]>> | undefined;
  let failure: Error | undefined;
  let closed = false;
  function fail(error: Error) {
    failure = error;
    ready.reject(error);
    pending?.reject(error);
  }
  worker.on('error', fail);
  const exit = new Promise<void>((resolve) =>
    worker.once('exit', (code) => {
      fail(new Error('Model worker exited with code ' + code));
      resolve();
    }),
  );
  worker.once('message', (info: Info) => {
    worker.on('message', (rows: Row[]) => {
      pending!.resolve(rows);
      pending = undefined;
      if (!closed) worker.unref();
    });
    worker.unref();
    ready.resolve(info);
  });
  const info = await ready.promise;
  return {
    info,
    get healthy() {
      return !closed && !failure;
    },
    async forward(items: BatchItem[]) {
      if (failure) throw failure;
      if (pending || closed) throw Error('Model worker is unavailable');
      worker.ref();
      pending = Promise.withResolvers<Row[]>();
      worker.postMessage(items);
      return pending.promise;
    },
    async close() {
      if (!closed && !failure) {
        closed = true;
        // A device map may still be in flight when the caller cancels a stream.
        if (pending) await pending.promise.catch(() => {});
        worker.ref();
        worker.postMessage(null);
      }
      await exit;
    },
  };
}
