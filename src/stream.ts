import type { Delta } from './types.js';

const highWaterMark = 32;

// A custom iterator can cancel a pending next() immediately, including before
// the first read. Async generator return() would wait for the current await.
export class GenerationStream implements AsyncIterableIterator<Delta> {
  private readonly queue: Delta[] = [];
  private readonly readers: PromiseWithResolvers<IteratorResult<Delta>>[] = [];
  private ended = false;
  private error: unknown;
  private readonly cancel: () => void;

  constructor(
    readonly requestId: string,
    subscribe: (
      emit: (item: Delta) => void,
      end: (error?: unknown) => void,
      ready: () => boolean,
    ) => () => void,
    private readonly wake: () => void,
  ) {
    this.cancel = subscribe(
      (item) => {
        const reader = this.readers.shift();
        if (reader) reader.resolve({ done: false, value: item });
        else this.queue.push(item);
      },
      (error) => {
        this.ended = true;
        this.error = error;
        if (error !== undefined) this.queue.length = 0;
        for (const reader of this.readers.splice(0)) {
          if (error !== undefined) reader.reject(error);
          else reader.resolve({ done: true, value: undefined });
        }
      },
      () => this.queue.length < highWaterMark,
    );
  }
  [Symbol.asyncIterator]() {
    return this;
  }
  async next(): Promise<IteratorResult<Delta>> {
    if (this.queue.length) {
      const item = this.queue.shift()!;
      if (!this.ended && this.queue.length === highWaterMark - 1) this.wake();
      return { done: false, value: item };
    }
    if (this.error !== undefined) throw this.error;
    if (this.ended) return { done: true, value: undefined };
    const reader = Promise.withResolvers<IteratorResult<Delta>>();
    this.readers.push(reader);
    return reader.promise;
  }
  async return(): Promise<IteratorResult<Delta>> {
    this.queue.length = 0;
    for (const reader of this.readers.splice(0)) reader.resolve({ done: true, value: undefined });
    this.cancel();
    this.error = undefined;
    return { done: true, value: undefined };
  }
}
