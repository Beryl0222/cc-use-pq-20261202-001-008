export class WorkbenchError extends Error {
  constructor(readonly code: string, message: string, readonly details?: object) {
    super(message);
    this.name = "WorkbenchError";
  }
}

export function demand(condition: unknown, code: string, message: string): asserts condition {
  if (!condition) {
    throw new WorkbenchError(code, message);
  }
}

export type Fields = Record<string, unknown>;

export function object(value: unknown, path: string): Fields {
  demand(value !== null && typeof value === "object" && !Array.isArray(value),
    "FORMAT", `${path} 应为对象`);
  const prototype = Object.getPrototypeOf(value);
  demand(prototype === null || prototype === Object.prototype, "FORMAT", `${path} 应为普通对象`);
  return value as Fields;
}

export function fields(value: unknown, path: string, required: string[], optional: string[] = []): Fields {
  const result = object(value, path);
  const allowed = new Set([...required, ...optional]);
  for (const key of Object.keys(result)) {
    demand(allowed.has(key), "FORMAT", `${path} 含未知字段 ${key}`);
  }
  for (const key of required) {
    demand(Object.hasOwn(result, key), "FORMAT", `${path} 缺少 ${key}`);
  }
  return result;
}

export function integer(value: unknown, path: string, min: number, max: number): number {
  demand(typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max,
    "FORMAT", `${path} 应为 ${min} 至 ${max} 之间的整数`);
  return value;
}

export function finite(value: unknown, path: string): number {
  demand(typeof value === "number" && Number.isFinite(value), "FORMAT", `${path} 应为有限数字`);
  return value === 0 ? 0 : value;
}

export function identifier(value: unknown, path: string): string {
  demand(typeof value === "string" && /^[A-Za-z][A-Za-z0-9_-]{0,47}$/.test(value)
    && !["constructor", "prototype", "__proto__"].includes(value), "FORMAT", `${path} 的名称不合法`);
  return value;
}

export function array(value: unknown, path: string, max: number): unknown[] {
  demand(Array.isArray(value) && value.length <= max, "FORMAT", `${path} 应为最多 ${max} 项的数组`);
  return Array.from(value);
}

export function named<T>(value: unknown, path: string, decode: (value: unknown, path: string) => T): Record<string, T> {
  const entries = Object.entries(object(value, path));
  demand(entries.length <= 128, "FORMAT", `${path} 命名项太多`);
  return Object.fromEntries(entries.map(([key, content]) => {
    identifier(key, path);
    return [key, decode(content, `${path}.${key}`)];
  }));
}

export function option<const T extends string>(value: unknown, path: string, choices: readonly T[]): T {
  demand(typeof value === "string" && (choices as readonly string[]).includes(value),
    "FORMAT", `${path} 允许的值为 ${choices.join("、")}`);
  return value as T;
}
