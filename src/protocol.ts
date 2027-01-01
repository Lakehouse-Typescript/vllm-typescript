import type {
  FunctionTool,
  ToolCall,
  ToolChoice,
  FinishReason,
  JsonSchema,
  Logprob,
  Message,
  Prompt,
  SamplingParams,
} from './types.js';

export interface ModelCard {
  id: string;
  object: 'model';
  created: number;
  owned_by: string;
  max_model_len?: number;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prompt_tokens_details?: { cached_tokens: number };
}

export interface InferenceRequest {
  model?: string;
  priority?: number;
  cache_salt?: string;
  request_id?: string;
}
export interface GenerationRequest extends InferenceRequest {
  stream?: boolean;
  stream_options?: { include_usage?: boolean; continuous_usage_stats?: boolean };
  max_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  min_p?: number;
  min_tokens?: number;
  n?: number;
  seed?: number;
  stop?: string | readonly string[];
  stop_token_ids?: readonly number[];
  include_stop_str_in_output?: boolean;
  skip_special_tokens?: boolean;
  ignore_eos?: boolean;
  frequency_penalty?: number;
  presence_penalty?: number;
  repetition_penalty?: number;
  allowed_token_ids?: readonly number[];
  logit_bias?: Record<string, number>;
  return_token_ids?: boolean;
  structured_outputs?: SamplingParams['structuredOutputs'];
  response_format?:
    | { type: 'text' | 'json_object' }
    | { type: 'json_schema'; json_schema: { name: string; schema: JsonSchema; strict?: boolean } };
  user?: string;
}
export interface ChatRequest extends GenerationRequest {
  messages: readonly Message[];
  tools?: readonly FunctionTool[];
  tool_choice?: ToolChoice;
  parallel_tool_calls?: boolean;
  max_completion_tokens?: number;
  logprobs?: boolean;
  top_logprobs?: number;
}
export interface CompletionRequest extends GenerationRequest {
  prompt: Prompt | readonly Prompt[];
  logprobs?: number;
  echo?: boolean;
}

export interface EmbeddingRequest extends InferenceRequest {
  input: Prompt | readonly Prompt[];
  encoding_format?: 'float' | 'base64';
  dimensions?: number;
  user?: string;
}
export interface EmbeddingResponse<T = number[]> {
  object: 'list';
  model: string;
  data: { object: 'embedding'; index: number; embedding: T }[];
  usage: { prompt_tokens: number; total_tokens: number };
}
export type TokenizeRequest = {
  model?: string;
  add_special_tokens?: boolean;
  return_token_strs?: boolean;
} & ({ prompt: string } | { messages: readonly Message[]; add_generation_prompt?: boolean });
export interface TokenizeResponse {
  tokens: number[];
  count: number;
  max_model_len: number;
  token_strs?: string[] | null;
}

interface BaseChoice {
  index: number;
  finish_reason: FinishReason | 'tool_calls' | null;
  stop_reason?: string | number | null;
  token_ids?: number[];
  prompt_token_ids?: number[];
}
export interface ChatChoice extends BaseChoice {
  logprobs?: { content: Logprob[] } | null;
}
export interface TextChoice extends BaseChoice {
  text: string;
  logprobs?: {
    tokens: string[];
    token_logprobs: number[];
    top_logprobs: Record<string, number>[];
    text_offset: number[];
  } | null;
}
interface ResponseBase {
  id: string;
  created: number;
  model: string;
}
export interface ChatResponse extends ResponseBase {
  object: 'chat.completion';
  choices: (ChatChoice & {
    message: { role: 'assistant'; content: string | null; tool_calls?: ToolCall[] };
  })[];
  usage: Usage;
  prompt_token_ids?: number[];
}
export interface ChatChunk extends ResponseBase {
  object: 'chat.completion.chunk';
  choices: (ChatChoice & {
    delta: {
      role?: 'assistant';
      content?: string | null;
      tool_calls?: {
        index: number;
        type?: 'function';
        id?: string;
        function: { name?: string; arguments: string };
      }[];
    };
  })[];
  usage?: Usage | null;
  prompt_token_ids?: number[];
}
export interface CompletionResponse extends ResponseBase {
  object: 'text_completion';
  choices: TextChoice[];
  usage: Usage;
}
export type CompletionChunk = Omit<CompletionResponse, 'usage'> & { usage?: Usage | null };

export type TextInput = string | readonly string[];
export type ScoreRequest = InferenceRequest &
  (
    | { queries: TextInput; documents: TextInput }
    | { queries: TextInput; items: TextInput }
    | { text_1: TextInput; text_2: TextInput }
    | { data_1: TextInput; data_2: TextInput }
  );
export interface ScoreResponse {
  id: string;
  object: 'list';
  created: number;
  model: string;
  data: { index: number; object: 'score'; score: number }[];
  usage: Usage;
}
export interface RerankRequest extends InferenceRequest {
  query: string;
  documents: TextInput;
  top_n?: number;
  /** Include document text in the results. Defaults to true. */
  return_documents?: boolean;
}
export interface RankedDocument {
  index: number;
  document: { text: string };
  relevance_score: number;
}
export interface RerankResponse<IncludeText extends boolean = true> {
  id: string;
  model: string;
  results: (IncludeText extends true ? RankedDocument : Omit<RankedDocument, 'document'>)[];
  usage: { prompt_tokens: number; total_tokens: number };
}
