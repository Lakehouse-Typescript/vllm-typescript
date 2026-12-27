interface Page {
  id: number;
  refs: number;
  generation: number;
  key?: string;
}

export interface BlockTable {
  blocks: number[];
  reserved: number;
  cached: number;
  salt: string;
}

/** Full pages are immutable. Partial pages have a single writer. */
export class BlockPool {
  private readonly pages: Page[];
  private readonly free = new Set<Page>();
  private readonly index = new Map<string, Page>();
  private generation = 0;
  private reserved = 0;

  constructor(
    readonly size: number,
    readonly count: number,
    readonly enabled: boolean,
  ) {
    this.pages = Array.from({ length: count }, (_, id) => ({ id, refs: 0, generation: 0 }));
    for (const page of this.pages) this.free.add(page);
  }

  get used() {
    return this.count - this.free.size;
  }
  get cached() {
    return this.index.size;
  }

  // The parent generation uniquely identifies the whole path, including its
  // salt. Recycling a physical id never makes an old descendant match.
  private key(parent: number | undefined, salt: string, ids: readonly number[], start: number) {
    const root = parent === undefined ? salt : this.pages[parent].generation;
    return JSON.stringify([root, ids.slice(start, start + this.size)]);
  }

  // Reserve capacity, not physical pages. This bounds the worst-case working
  // set and guarantees forward progress even when every sequence grows.
  admit(prompt: readonly number[], capacity: number, salt: string): BlockTable | undefined {
    const blocks: number[] = [];
    let needed = Math.ceil(capacity / this.size);
    if (this.enabled) {
      for (let i = 0; i + this.size < prompt.length; i += this.size) {
        const hit = this.index.get(this.key(blocks.at(-1), salt, prompt, i));
        if (!hit) break;
        if (hit.refs) needed--;
        blocks.push(hit.id);
      }
    }
    if (needed + this.reserved > this.free.size) return;
    for (const id of blocks) {
      const page = this.pages[id];
      if (!page.refs++) this.free.delete(page);
    }
    const reserved = Math.ceil(capacity / this.size) - blocks.length;
    this.reserved += reserved;
    return { blocks, reserved, salt, cached: blocks.length * this.size };
  }

  extend(table: BlockTable, ids: readonly number[], start: number, end: number) {
    const { blocks, salt } = table;
    for (let i = Math.floor(start / this.size); i * this.size < end; i++) {
      if (i === blocks.length) {
        const page = this.free.values().next().value!;
        this.free.delete(page);
        if (page.key) this.index.delete(page.key);
        page.key = undefined;
        page.generation = ++this.generation;
        page.refs = 1;
        blocks.push(page.id);
        table.reserved--;
        this.reserved--;
      }
      if (!this.enabled || (i + 1) * this.size > end) continue;
      // The worker executes sequences in this order at every layer. A later
      // arrival in this batch can already read an earlier writer's full page.
      const page = this.pages[blocks[i]];
      const key = this.key(blocks[i - 1], salt, ids, i * this.size);
      if (!this.index.has(key)) {
        page.key = key;
        this.index.set(key, page);
      }
    }
  }

  release(table: BlockTable) {
    this.reserved -= table.reserved;
    for (let i = table.blocks.length - 1; i >= 0; i--) {
      const page = this.pages[table.blocks[i]];
      if (--page.refs === 0) this.free.add(page);
    }
  }

  reset() {
    if (this.used) return false;
    for (const page of this.index.values()) page.key = undefined;
    this.index.clear();
    return true;
  }
}
