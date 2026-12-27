import { BlockPool, type BlockTable } from './cache.js';
import { bounds, check, VLLMError } from './errors.js';
import type { startExecutor } from './model/executor.js';
import type { BatchItem } from './model/runner.js';
import type { Sampler } from './sampling.js';
import type { Delta, EngineStats, RequestOptions } from './types.js';

export interface Sequence {
  ids: number[];
  sampler?: Sampler;
  emit: (output: Delta | Float32Array) => void;
}

interface Request {
  id: string;
  priority: number;
  salt: string;
  remaining: number;
  ready(): boolean;
  cleanup(): void;
  done(error?: unknown): void;
}
interface Job extends Sequence {
  request: Request;
  table?: BlockTable;
  offset: number;
}

export class Scheduler {
  private readonly requests = new Map<string, Request>();
  private waiting: Job[] = [];
  private running: Job[] = [];
  private busy = false;
  private closed = false;
  private readonly metrics = {
    prefixCacheHits: 0,
    prefixCacheQueries: 0,
    promptTokens: 0,
    generationTokens: 0,
    finished: 0,
    aborted: 0,
    failed: 0,
    batches: 0,
    maxBatchSize: 0,
  };

  constructor(
    private readonly executor: Awaited<ReturnType<typeof startExecutor>>,
    readonly pool: BlockPool,
    private readonly maxSeqs: number,
    private readonly maxTokens: number,
    private readonly queueSize: number,
  ) {}

  get healthy() {
    return !this.closed && this.executor.healthy;
  }
  stats(): EngineStats {
    return {
      ...this.metrics,
      running: this.running.length,
      waiting: this.waiting.length,
      usedBlocks: this.pool.used,
      totalBlocks: this.pool.count,
      cachedBlocks: this.pool.cached,
    };
  }

  checkCapacity(size: number) {
    if (this.running.length + this.waiting.length + size > this.queueSize + this.maxSeqs)
      throw new VLLMError('Engine queue is full', 429, 'RateLimitError');
  }

  submit(
    id: string,
    sequences: Sequence[],
    options: RequestOptions,
    done: Request['done'],
    ready = () => true,
  ) {
    if (!this.healthy) throw new VLLMError('Engine is closed', 503, 'ServiceUnavailableError');
    check(
      typeof id === 'string' && id.length && id.length <= 256 && !this.requests.has(id),
      'Expected a unique, nonempty request ID',
    );
    const { signal, priority = 0, cacheSalt = '' } = options;
    bounds(priority, 'priority', -2147483648, 2147483647);
    check(typeof cacheSalt === 'string' && cacheSalt.length <= 512, 'Invalid cache salt');
    signal?.throwIfAborted();
    this.checkCapacity(sequences.length);
    const abort = () => this.abort(id, signal?.reason);
    const request: Request = {
      id,
      priority,
      salt: cacheSalt,
      remaining: sequences.length,
      done,
      ready,
      cleanup: () => signal?.removeEventListener('abort', abort),
    };
    this.requests.set(id, request);
    signal?.addEventListener('abort', abort, { once: true });
    for (const seq of sequences) this.waiting.push({ ...seq, request, offset: 0 });
    this.waiting.sort((a, b) => a.request.priority - b.request.priority);
    this.schedule();
    return () => {
      if (this.requests.get(id) === request) this.abort(id);
    };
  }

  abort(id: string, reason: unknown = new DOMException('Request aborted', 'AbortError')) {
    const request = this.requests.get(id);
    if (!request) return false;
    this.finish(request, 'aborted', reason);
    this.schedule();
    return true;
  }

  private release(job: Job) {
    if (job.table) this.pool.release(job.table);
    this.running.splice(this.running.indexOf(job), 1);
  }

  private finish(request: Request, status: 'aborted' | 'finished' | 'failed', error?: unknown) {
    this.requests.delete(request.id);
    this.metrics[status]++;
    if (request.remaining) {
      this.waiting = this.waiting.filter((job) => job.request !== request);
      for (const job of [...this.running]) if (job.request === request) this.release(job);
    }
    request.cleanup();
    request.done(error);
  }

  schedule() {
    if (this.busy || this.closed || !this.requests.size) return;
    this.busy = true;
    setImmediate(() => void this.tick());
  }

  private select() {
    let budget = this.maxTokens;
    const batch: BatchItem[] = [],
      jobs: Job[] = [];
    const decoder = this.pool.count > 0;
    const add = (job: Job) => {
      const { ids, offset, table, sampler } = job;
      const end = decoder ? Math.min(ids.length, offset + budget) : ids.length;
      if (table) this.pool.extend(table, ids, offset, end);
      batch.push({
        ids: ids.slice(offset, end),
        offset,
        blocks: table?.blocks ?? [],
        output: end < ids.length ? 'none' : sampler ? 'logits' : 'embedding',
      });
      jobs.push(job);
      budget -= end - offset;
    };
    // Decode first, then fill the remaining token budget with prompt chunks.
    // Move scheduled sequences to the back to rotate ties across small budgets.
    const order = [...this.running].sort(
      (a, b) => Number(a.ids.length - a.offset > 1) - Number(b.ids.length - b.offset > 1),
    );
    for (const job of order) {
      if (budget <= 0) break;
      if (job.request.ready()) add(job);
    }
    this.running = [...this.running.filter((job) => !jobs.includes(job)), ...jobs];
    while (budget > 0 && this.waiting.length && this.running.length < this.maxSeqs) {
      const next = this.waiting.findIndex((job) => job.request.ready());
      if (next < 0) break;
      const job = this.waiting[next];
      if (decoder) {
        const capacity = job.ids.length + (job.sampler?.limit ?? 1) - 1;
        const table = this.pool.admit(job.ids, capacity, job.request.salt);
        if (!table) break;
        job.table = table;
        job.offset = table.cached;
        if (this.pool.enabled) {
          this.metrics.prefixCacheHits += table.cached;
          this.metrics.prefixCacheQueries += job.ids.length;
        }
      } else if (job.ids.length > budget && jobs.length) break;
      this.metrics.promptTokens += job.ids.length;
      this.waiting.splice(next, 1);
      this.running.push(job);
      add(job);
    }
    return { batch, jobs };
  }

  private async tick() {
    let idle = false;
    try {
      if (!this.requests.size) return;
      const { batch, jobs } = this.select();
      if (!jobs.length) {
        // A slow reader can hold the remaining capacity. Its next read,
        // cancellation or another submission will wake the scheduler.
        if (![...this.requests.values()].some((r) => !r.ready()))
          throw Error('Scheduler cannot make progress');
        idle = true;
        return;
      }
      this.metrics.batches++;
      this.metrics.maxBatchSize = Math.max(jobs.length, this.metrics.maxBatchSize);
      const rows = await this.executor.forward(batch);
      for (const [i, job] of jobs.entries()) {
        const { request, sampler } = job;
        // An abort can release the table while the worker finishes this batch.
        // No other batch can reuse the pages until this one returns.
        if (this.requests.get(request.id) !== request) continue;
        job.offset += batch[i].ids.length;
        const row = rows[i];
        if (!row) continue;
        try {
          if (sampler) {
            const delta = sampler.next(row, job.table!.cached);
            this.metrics.generationTokens++;
            job.emit(delta);
            if (!delta.finishReason) {
              job.ids.push(delta.tokenIds[0]);
              continue;
            }
          } else job.emit(row);
          this.release(job);
          if (--request.remaining === 0) this.finish(request, 'finished');
        } catch (e) {
          this.finish(request, 'failed', e);
        }
      }
    } catch (error) {
      // A failed forward pass may have written only some layers of a page.
      this.closed = true;
      for (const request of this.requests.values()) this.finish(request, 'failed', error);
      this.pool.reset();
      void this.executor.close();
    } finally {
      this.busy = false;
      if (!idle) this.schedule();
    }
  }

  async close() {
    this.closed = true;
    for (const id of this.requests.keys()) this.abort(id);
    await this.executor.close();
  }
}
