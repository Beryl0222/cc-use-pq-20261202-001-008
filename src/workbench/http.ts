import { createServer, IncomingMessage, ServerResponse } from "node:http";
import { commandName, dispatch } from "./commands.js";
import { DEFAULT_DATA_DIR, errorBody, MAX_PAYLOAD, readBody } from "./transport.js";
import { Workbench } from "./workbench.js";
import { WorkbenchError } from "../graph/wire.js";
import { ENGINE } from "../planning/plan.js";

function send(response: ServerResponse, status: number, body: unknown): void {
  const json = JSON.stringify(body);
  response.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(json),
    "cache-control": "no-store",
  });
  response.end(json);
}

function errorStatus(code: string): number {
  switch (code) {
    case "NOT_FOUND":
    case "UNKNOWN_OPERATION": return 404;
    case "CONFLICT":
    case "INCOMPATIBLE":
    case "PLAN_MISMATCH": return 409;
    case "PAYLOAD_LIMIT": return 413;
    case "METHOD": return 405;
    case "STORAGE_UNAVAILABLE": return 503;
    case "MEDIA_TYPE": return 415;
    case "INTERNAL":
    case "PLAN":
    case "STORE":
    case "CORRUPT": return 500;
    case "FORMAT": return 400;
    default: return 422;
  }
}

async function handle(request: IncomingMessage, response: ServerResponse, bench: Workbench): Promise<void> {
  const path = request.url ?? "";
  if (path === "/health") {
    if (request.method !== "GET") {
      response.setHeader("allow", "GET");
      throw new WorkbenchError("METHOD", "健康入口只接收 GET");
    }
    bench.checkStorage();
    send(response, 200, { status: "ok", engine: ENGINE });
    return;
  }
  const match = /^\/v1\/([a-z-]+)$/.exec(path);
  if (!match) {
    throw new WorkbenchError("NOT_FOUND", "没有这个接口");
  }
  const command = commandName(match[1]);
  if (request.method !== "POST") {
    response.setHeader("allow", "POST");
    throw new WorkbenchError("METHOD", "工作台接口接收 POST");
  }
  const mediaType = request.headers["content-type"]?.split(";", 1)[0].trim().toLowerCase();
  if (mediaType !== "application/json") {
    throw new WorkbenchError("MEDIA_TYPE", "请求需要 application/json");
  }
  if (Number(request.headers["content-length"]) > MAX_PAYLOAD) {
    throw new WorkbenchError("PAYLOAD_LIMIT", "请求体超过 16 MiB");
  }
  const body = await readBody(request);
  send(response, 200, dispatch(bench, command, body));
}

export function workbenchServer(root = DEFAULT_DATA_DIR) {
  const bench = new Workbench(root);
  const server = createServer({ requestTimeout: 30_000 }, (request, response) => {
    handle(request, response, bench).catch((failure: unknown) => {
      const error = errorBody(failure);
      if (!response.headersSent && !response.destroyed) {
        if (!request.complete) {
          response.setHeader("connection", "close");
        }
        send(response, errorStatus(error.code), { error });
      }
    });
  });
  server.headersTimeout = 10_000;
  server.keepAliveTimeout = 3000;
  return server;
}
