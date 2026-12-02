import { createHash } from "node:crypto";
import { demand, object } from "../graph/wire.js";

export function canonical(value: unknown): string {
  if (value === null || typeof value === "boolean" || typeof value === "string") {
    return JSON.stringify(value);
  }
  if (typeof value === "number") {
    demand(Number.isFinite(value), "FORMAT", "指纹输入必须为有限数");
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return "[" + Array.from(value, canonical).join(",") + "]";
  }
  const record = object(value, "指纹输入");
  return "{" + Object.keys(record).sort().map(key => JSON.stringify(key) + ":" + canonical(record[key])).join(",") + "}";
}

export function digest(value: unknown): string {
  return createHash("sha256").update(canonical(value)).digest("hex");
}

export function digestId(value: unknown, name: string): string {
  demand(typeof value === "string" && /^[a-f0-9]{64}$/.test(value), "FORMAT", `${name} 应为 SHA-256 标识`);
  return value;
}
