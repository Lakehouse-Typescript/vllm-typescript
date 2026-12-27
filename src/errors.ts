export class VLLMError extends Error {
  override name = 'VLLMError';
  constructor(
    message: string,
    readonly status = 400,
    readonly type = 'BadRequestError',
    readonly param?: string,
  ) {
    super(message);
  }
}

export function check(condition: unknown, message: string, param?: string): asserts condition {
  if (!condition) throw new VLLMError(message, 400, 'BadRequestError', param);
}

export function bounds(value: number, name: string, min: number, max: number, integer = true) {
  check(
    Number.isFinite(value) &&
      value >= min &&
      value <= max &&
      (!integer || Number.isSafeInteger(value)),
    name + ' must be ' + (integer ? 'an integer ' : '') + 'between ' + min + ' and ' + max,
    name,
  );
  return value;
}

export function object(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

export function messageOf(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}
