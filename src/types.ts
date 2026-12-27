export interface JsonSchema {
  type?: string | string[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  additionalProperties?: boolean;
  items?: JsonSchema;
  enum?: unknown[];
  const?: unknown;
  anyOf?: JsonSchema[];
  minItems?: number;
  maxItems?: number;
  minLength?: number;
  maxLength?: number;
  minimum?: number;
  maximum?: number;
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  [key: string]: unknown;
}
export type OutputFormat = 'json' | JsonSchema;

export type Prompt = string | readonly number[];
export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}
export interface FunctionTool {
  type: 'function';
  function: { name: string; description?: string; parameters?: JsonSchema; strict?: boolean };
}
export type ToolChoice =
  'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };
export interface Message {
  role: 'system' | 'developer' | 'user' | 'assistant' | 'tool';
  tool_calls?: readonly ToolCall[];
  tool_call_id?: string;
  content: string | null | readonly { type: 'text'; text: string }[];
}
export interface EngineOptions {
  /** Absolute or relative path to a GGUF file or a local SafeTensors checkpoint. */
  model: string;
  servedModelName?: string;
  device?: 'cpu' | 'webgpu';
  adapter?: string;
  threads?: number;
  maxModelLen?: number;
  maxNumSeqs?: number;
  maxNumBatchedTokens?: number;
  maxQueueSize?: number;
  blockSize?: number;
  kvCacheBytes?: number;
  maxWeightBytes?: number;
  enablePrefixCaching?: boolean;
}
export interface SamplingParams {
  n?: number;
  maxTokens?: number;
  minTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  seed?: number;
  stop?: string | readonly string[];
  stopTokenIds?: readonly number[];
  ignoreEos?: boolean;
  skipSpecialTokens?: boolean;
  includeStopStrInOutput?: boolean;
  presencePenalty?: number;
  frequencyPenalty?: number;
  repetitionPenalty?: number;
  allowedTokenIds?: readonly number[];
  logitBias?: Record<string, number>;
  logprobs?: number;
  structuredOutputs?: { choice: readonly string[] } | { json: JsonSchema } | { json_object: true };
}
export interface RequestOptions {
  signal?: AbortSignal;
  requestId?: string;
  cacheSalt?: string;
  priority?: number;
}
export interface TokenScore {
  token: string;
  bytes: number[];
  logprob: number;
}
export interface Logprob extends TokenScore {
  top_logprobs: TokenScore[];
}
export type FinishReason = 'length' | 'stop';
export interface Delta {
  index: number;
  text: string;
  tokenIds: number[];
  logprobs?: Logprob[];
  finishReason?: FinishReason;
  stopReason?: string | number;
  cachedTokens: number;
}
export interface CompletionOutput extends Delta {
  finishReason: FinishReason;
}
export interface RequestOutput {
  requestId: string;
  promptTokenIds: number[];
  outputs: CompletionOutput[];
  numCachedTokens: number;
}
export interface EmbeddingOutput {
  promptTokenIds: number[];
  embedding: number[];
}
export interface ModelInfo {
  name: string;
  architecture: string;
  device: 'cpu' | 'webgpu';
  adapter?: string;
  threads: number;
  task: 'generate' | 'embed';
  vocabSize: number;
  dimension: number;
  maxModelLen: number;
  blockSize: number;
  numBlocks: number;
  kvBytesPerToken: number;
  parameters: number;
}
export interface EngineStats {
  running: number;
  waiting: number;
  usedBlocks: number;
  totalBlocks: number;
  cachedBlocks: number;
  prefixCacheHits: number;
  prefixCacheQueries: number;
  promptTokens: number;
  generationTokens: number;
  finished: number;
  aborted: number;
  failed: number;
  batches: number;
  maxBatchSize: number;
}
