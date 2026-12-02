import { createReadStream } from "node:fs";
import { Readable } from "node:stream";
import { WorkbenchError } from "../graph/wire.js";

export const MAX_PAYLOAD = 16 * 2 ** 20;
export const DEFAULT_DATA_DIR = ".tensor-workbench";

export function parseBody(body: Buffer): unknown {
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(body);
    return JSON.parse(text) as unknown;
  } catch {
    throw new WorkbenchError("FORMAT", "请求体应为 UTF-8 JSON");
  }
}

export async function readBody(stream: Readable): Promise<unknown> {
  const chunks: Buffer[] = [];
  let bytes = 0;
  for await (const chunk of stream.iterator({ destroyOnReturn: false })) {
    const data = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    bytes += data.length;
    if (bytes > MAX_PAYLOAD) {
      throw new WorkbenchError("PAYLOAD_LIMIT", "请求体超过 16 MiB");
    }
    chunks.push(data);
  }
  return parseBody(Buffer.concat(chunks, bytes));
}

export function fromFile(path: string | undefined): Promise<unknown> {
  if (path === undefined || path === "-") {
    return readBody(process.stdin);
  }
  const stream = createReadStream(path);
  return readBody(stream).finally(() => stream.destroy());
}

export function errorBody(error: unknown) {
  if (error instanceof WorkbenchError) {
    return { code: error.code, message: error.message, ...(error.details === undefined ? {} : { details: error.details }) };
  }
  return { code: "INTERNAL", message: "无法处理本地请求" };
}
