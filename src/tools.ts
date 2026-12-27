import { randomUUID } from 'node:crypto';
import { check, object, VLLMError } from './errors.js';
import type { ChatRequest } from './protocol.js';
import type { Delta, JsonSchema, Message, ToolCall } from './types.js';

function functionName(value: unknown) {
  check(typeof value === 'string' && /^[a-zA-Z0-9_-]{1,64}$/.test(value), 'Invalid function name');
  return value;
}

function argumentsOf(text: unknown) {
  check(typeof text === 'string', 'Expected JSON function arguments');
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new VLLMError('Invalid JSON function arguments');
  }
  check(object(parsed), 'Function arguments must be an object');
  return parsed;
}

export function turns(messages: readonly Message[]) {
  check(Array.isArray(messages) && messages.length, 'Expected nonempty messages', 'messages');
  const pending = new Map<string, string>();
  const result = messages.map((m) => {
    check(
      object(m) &&
        typeof m.role === 'string' &&
        ['system', 'developer', 'assistant', 'user', 'tool'].includes(m.role),
      'Invalid message role',
      'messages',
    );
    let content = m.content;
    if (Array.isArray(content))
      content = content
        .map((part) => {
          check(
            object(part) && part.type === 'text' && typeof part.text === 'string',
            'Expected text content parts',
          );
          return part.text;
        })
        .join('\n');
    if (m.role === 'tool') {
      const id = m.tool_call_id;
      check(
        typeof id === 'string' && pending.has(id) && typeof content === 'string',
        'Expected a matching tool result',
      );
      const response = JSON.stringify({ name: pending.get(id), result: content });
      pending.delete(id);
      return { role: 'user', content: '<tool_response>\n' + response + '\n</tool_response>' };
    }
    check(!pending.size, 'Supply all pending tool results');
    if (m.tool_calls != null) {
      check(
        m.role === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0,
        'Expected assistant function calls',
      );
      check(content == null || typeof content === 'string', 'Invalid assistant message');
      const calls = m.tool_calls.map((call) => {
        check(
          object(call) &&
            call.type === 'function' &&
            object(call.function) &&
            typeof call.id === 'string' &&
            call.id &&
            !pending.has(call.id),
          'Expected a unique function call ID',
        );
        const name = functionName(call.function.name);
        pending.set(call.id, name);
        return (
          '<tool_call>\n' +
          JSON.stringify({ name, arguments: argumentsOf(call.function.arguments) }) +
          '\n</tool_call>'
        );
      });
      content = [content, ...calls].filter(Boolean).join('\n');
    }
    check(typeof content === 'string', 'Expected message content', 'messages');
    return { role: m.role, content };
  });
  check(!pending.size, 'Supply all pending tool results');
  return result;
}

export function planTools(request: ChatRequest) {
  const {
    tools = [],
    tool_choice: choice = 'auto',
    parallel_tool_calls: parallel = true,
  } = request;
  check(Array.isArray(tools) && tools.length <= 32, 'Expected up to 32 tools');
  check(typeof parallel === 'boolean', 'Expected a boolean for parallel_tool_calls');
  const functions = new Map<string, JsonSchema>();
  for (const tool of tools) {
    check(
      object(tool) && tool.type === 'function' && object(tool.function),
      'Expected a function tool',
    );
    const fn = tool.function;
    const name = functionName(fn.name);
    check(!functions.has(name), 'Expected unique tool names');
    check(
      fn.description === undefined || typeof fn.description === 'string',
      'Invalid function description',
    );
    const schema = fn.parameters ?? { type: 'object', additionalProperties: false };
    check(
      object(schema) && (schema.type === undefined || schema.type === 'object'),
      'Expected object parameters',
    );
    functions.set(name, { ...schema, type: 'object' });
  }
  if (choice === 'none' || (!functions.size && choice === 'auto')) return;
  const named = typeof choice !== 'string';
  let selected: string | undefined;
  if (named) {
    check(
      object(choice) && choice.type === 'function' && object(choice.function),
      'Expected a named function',
    );
    selected = functionName(choice.function.name);
    check(functions.has(selected), 'Unknown function in tool_choice');
  } else {
    check((choice === 'required' || choice === 'auto') && functions.size, 'Invalid tool_choice');
    if (choice === 'required' && functions.size === 1 && !parallel)
      selected = [...functions.keys()][0];
  }

  const definitions = tools
    .filter((t) => !selected || selected === t.function.name)
    .map((t) => t.function);
  let schema: JsonSchema;
  const instructions = ['Available functions', ...definitions.map((fn) => JSON.stringify(fn))];
  if (selected) {
    schema = functions.get(selected)!;
    instructions.push('Return the JSON arguments for ' + selected + '.');
  } else {
    const variants: JsonSchema[] = [...functions].map(([name, parameters]) => ({
      type: 'object',
      properties: { name: { const: name }, arguments: parameters },
      required: ['name', 'arguments'],
      additionalProperties: false,
    }));
    const call = { anyOf: variants };
    const options: JsonSchema[] = [call];
    instructions.push('Return a JSON object with name and arguments for a function call.');
    if (parallel) {
      options.push({ type: 'array', items: call, minItems: 1, maxItems: 8 });
      instructions.push('For several calls, return an array of these objects.');
    }
    if (choice === 'auto') {
      options.push({
        type: 'object',
        properties: { answer: { type: 'string' } },
        required: ['answer'],
        additionalProperties: false,
      });
      instructions.push('For a direct reply use {"answer":"your answer"}.');
    }
    schema = { anyOf: options };
  }
  const messages: Message[] = [
    { role: 'system', content: instructions.join('\n') },
    ...request.messages,
  ];
  const buffered = new Map<number, string>();

  // Stream a selected function's arguments as they arrive. For the union
  // grammar the model chooses the variant and field order, so wait for a
  // complete value before exposing its name, arguments or direct answer.
  function output(part: Delta, first: boolean, stream: boolean) {
    const role = first ? 'assistant' : undefined;
    const reason =
      part.finishReason === 'stop' && !named ? 'tool_calls' : (part.finishReason ?? null);
    if (selected && stream) {
      const descriptor = first ? { id: 'call_' + randomUUID(), type: 'function' } : {};
      return {
        finish_reason: reason,
        delta: {
          role,
          tool_calls: [
            {
              index: 0,
              ...descriptor,
              function: { name: first ? selected : undefined, arguments: part.text },
            },
          ],
        },
      };
    }
    const text = (buffered.get(part.index) ?? '') + part.text;
    if (!part.finishReason) {
      buffered.set(part.index, text);
      return { finish_reason: null, delta: { role } };
    }
    buffered.delete(part.index);
    if (part.finishReason === 'length')
      return {
        finish_reason: 'length',
        ...(stream ? { delta: { role, content: text } } : { message: { role, content: text } }),
      };
    const value = selected ? { name: selected, arguments: argumentsOf(text) } : JSON.parse(text);
    if (typeof value.answer === 'string')
      return {
        finish_reason: 'stop',
        ...(stream
          ? { delta: { role, content: value.answer } }
          : { message: { role, content: value.answer } }),
      };
    const calls: ToolCall[] = (Array.isArray(value) ? value : [value]).map((call) => ({
      id: 'call_' + randomUUID(),
      type: 'function',
      function: { name: call.name, arguments: JSON.stringify(call.arguments) },
    }));
    return {
      finish_reason: reason,
      ...(stream
        ? { delta: { role, tool_calls: calls.map((c, index) => ({ ...c, index })) } }
        : { message: { role, content: null, tool_calls: calls } }),
    };
  }
  return { schema, messages, output };
}
