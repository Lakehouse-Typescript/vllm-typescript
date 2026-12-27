import type { Vector } from './math.js';

// Physical pages contain [layer, token, key/value, kv head, channel].
// Pages grow on demand and survive changes to a sequence's logical block table.
export class PagedAttention {
  private readonly pages: Vector[] = [];
  constructor(
    readonly blockSize: number,
    readonly layers: number,
    readonly kv: number,
    readonly headSize: number,
  ) {}

  page(id: number) {
    return (this.pages[id] ??= new Float32Array(this.layers * this.blockSize * 2 * this.kv));
  }

  write(table: number[], layer: number, pos: number, key: Vector, value: Vector) {
    const page = this.page(table[Math.floor(pos / this.blockSize)]);
    const offset = (layer * this.blockSize + (pos % this.blockSize)) * 2 * this.kv;
    page.set(key, offset);
    page.set(value, offset + this.kv);
  }

  attend(table: number[], layer: number, length: number, query: Vector) {
    const { kv, blockSize, headSize, pages } = this;
    const output = new Float32Array(query.length);
    const scores = new Float32Array(length);
    const groups = query.length / kv;
    const scale = 1 / Math.sqrt(headSize);
    for (let h = 0; h < query.length; h += headSize) {
      const base = layer * blockSize * 2 * kv + Math.floor(h / headSize / groups) * headSize;
      let max = -Infinity;
      for (let start = 0, b = 0; start < length; start += blockSize, b++) {
        const page = pages[table[b]];
        const end = Math.min(start + blockSize, length);
        for (let t = start, k = base; t < end; t++, k += 2 * kv) {
          let dot = 0;
          for (let j = 0; j < headSize; j++) dot += query[h + j] * page[k + j];
          scores[t] = dot * scale;
          max = Math.max(max, scores[t]);
        }
      }
      let sum = 0;
      for (let t = 0; t < length; t++) sum += scores[t] = Math.exp(scores[t] - max);
      for (let start = 0, b = 0; start < length; start += blockSize, b++) {
        const page = pages[table[b]];
        const end = Math.min(start + blockSize, length);
        for (let t = start, v = base + kv; t < end; t++, v += 2 * kv) {
          const p = scores[t] / sum;
          for (let j = 0; j < headSize; j++) output[h + j] += p * page[v + j];
        }
      }
    }
    return output;
  }
}
