import type { Vector } from './math.js';
import { messageOf } from '../errors.js';

// Each workgroup reduces one dot product. Use a 2D grid of rows for
// vocabulary projections wider than the per-dimension dispatch limit.
const shader = `
struct Shape { cols: u32, rows: u32 }
@group(0) @binding(0) var<storage, read> matrix: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;
var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let row = group.y * grid.x + group.x;
  if (row >= shape.rows) { return; }
  var sum = 0.0;
  for (var j = lane; j < shape.cols; j += 64u) {
    sum += matrix[row * shape.cols + j] * input[group.z * shape.cols + j];
  }
  scratch[lane] = sum;
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    workgroupBarrier();
    if (lane < stride) { scratch[lane] += scratch[lane + stride]; }
  }
  if (lane == 0u) { output[group.z * shape.rows + row] = scratch[0]; }
}`;

export async function createGPU(matrices: Vector[], adapterName?: string) {
  const { create, globals } = await import('webgpu').catch((error) => {
    throw Error('Install webgpu to use this device. ' + messageOf(error));
  });
  const { GPUBufferUsage: usage, GPUMapMode: mode } = globals as typeof globalThis;
  let gpu: GPU | undefined = create(adapterName ? ['adapter=' + adapterName] : []);
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('No matching WebGPU adapter found');
  const maxBytes = Math.max(16 * 1024 ** 2, ...matrices.map((w) => w.byteLength));
  if (maxBytes > Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize))
    throw Error('Model matrix exceeds the WebGPU adapter buffer limit');
  const device = await adapter.requestDevice({
    requiredLimits: { maxStorageBufferBindingSize: maxBytes, maxBufferSize: maxBytes },
  });
  const name = [adapter.info.vendor, adapter.info.architecture, adapter.info.description]
    .join(' ')
    .trim();
  let failure: Error | undefined;
  device.addEventListener('uncapturederror', (event) => {
    failure = Error(event.error.message);
  });
  void device.lost.then((info) => {
    failure = Error('WebGPU device lost. ' + info.message);
  });
  try {
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' },
    });
    const weights = new Map<Vector, GPUBuffer>();
    // Keep immutable model weights on the device across scheduler steps.
    device.pushErrorScope('out-of-memory');
    for (const w of new Set(matrices)) {
      const buffer = device.createBuffer({
        size: w.byteLength,
        usage: usage.STORAGE,
        mappedAtCreation: true,
      });
      new Float32Array(buffer.getMappedRange()).set(w);
      buffer.unmap();
      weights.set(w, buffer);
    }
    const oom = await device.popErrorScope();
    if (oom) throw Error(oom.message);
    const shape = device.createBuffer({ size: 8, usage: usage.UNIFORM | usage.COPY_DST });
    let input: GPUBuffer, output: GPUBuffer, readback: GPUBuffer;
    function ensure(buffer: GPUBuffer | undefined, bytes: number, flags: number) {
      if (buffer && buffer.size >= bytes) return buffer;
      buffer?.destroy();
      return device.createBuffer({ size: bytes, usage: flags });
    }
    async function project(w: Vector, xs: Vector[], bias?: Vector): Promise<Vector[]> {
      if (failure) throw failure;
      const cols = xs[0].length,
        rows = w.length / cols;
      const count = Math.floor(maxBytes / (4 * Math.max(rows, cols)));
      if (xs.length > count) {
        const result: Vector[] = [];
        for (let i = 0; i < xs.length; i += count)
          result.push(...(await project(w, xs.slice(i, i + count), bias)));
        return result;
      }
      const data = new Float32Array(cols * xs.length);
      xs.forEach((x, i) => data.set(x, i * cols));
      const bytes = 4 * rows * xs.length;
      input = ensure(input, data.byteLength, usage.STORAGE | usage.COPY_DST);
      output = ensure(output, bytes, usage.STORAGE | usage.COPY_SRC);
      readback = ensure(readback, bytes, usage.MAP_READ | usage.COPY_DST);
      device.queue.writeBuffer(input, 0, data);
      device.queue.writeBuffer(shape, 0, new Uint32Array([cols, rows]));
      const bind = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [weights.get(w)!, input, output, shape].map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      const width = Math.min(rows, 4096);
      pass.dispatchWorkgroups(width, Math.ceil(rows / width), xs.length);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(mode.READ, 0, bytes);
      try {
        if (failure) throw failure;
        const values = new Float32Array(readback.getMappedRange(0, bytes));
        return xs.map((_, i) => {
          const y = values.slice(i * rows, (i + 1) * rows);
          if (bias) for (let j = 0; j < rows; j++) y[j] += bias[j];
          return y;
        });
      } finally {
        readback.unmap();
      }
    }
    // Dawn polls the instance for mapAsync. Keep it alive until the device closes.
    return {
      project,
      adapter: name,
      close() {
        if (gpu) device.destroy();
        gpu = undefined;
      },
    };
  } catch (error) {
    device.destroy();
    throw error;
  }
}
