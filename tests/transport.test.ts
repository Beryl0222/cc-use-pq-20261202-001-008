import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { AddressInfo } from "node:net";
import { spawn, spawnSync } from "node:child_process";
import { renameSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { workbenchServer } from "../src/workbench/http.js";
import { demo, temporary } from "./support.js";

test("HTTP 使用相同办理契约，错误保持稳定 HTTP 和业务状态", async t => {
  const root = temporary(t);
  const server = workbenchServer(root);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve())));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  function post(operation: string, request: string, contentType = "application/json") {
    return fetch(base + "/v1/" + operation, {
      method: "POST", body: request, headers: { "content-type": contentType },
    });
  }
  assert.equal((await fetch(base + "/health")).status, 200);
  assert.equal((await fetch(base + "/v1/run")).headers.get("allow"), "POST");
  assert.equal((await post("register-graph", "{}", "text/plain")).status, 415);
  assert.equal((await post("register-graph", "{")).status, 400);
  assert.equal((await post("not-here", "{}")).status, 404);
  assert.equal((await post("get-run", JSON.stringify({ runId: "a".repeat(64) }))).status, 404);
  const sample = demo();
  const request = JSON.stringify({ graph: sample.graph });
  const concurrent = await Promise.all(Array.from({ length: 4 }, () => post("register-graph", request)));
  assert.deepEqual(concurrent.map(reply => reply.status), [200, 200, 200, 200]);
  const rows = await Promise.all(concurrent.map(reply => reply.json()));
  rows.forEach(row => assert.deepEqual(row, rows[0]));
  assert.equal((await post("register-graph", JSON.stringify({ graph: { ...sample.graph, outputs: { x: "quality" } } }))).status, 409);
  renameSync(join(root, "graphs"), join(root, "old-graphs"));
  const unhealthy = await fetch(base + "/health");
  assert.equal(unhealthy.status, 503);
  assert.equal((await unhealthy.json()).error.code, "STORAGE_UNAVAILABLE");
});

test("CLI 新进程通过 stdin 办理并按失败退出", t => {
  const root = temporary(t);
  const cli = fileURLToPath(new URL("../src/cli.js", import.meta.url));
  const sample = demo();
  function call(operation: string, value: unknown) {
    const child = spawnSync(process.execPath, [cli, operation, "-"], {
      input: JSON.stringify(value), encoding: "utf8", env: { ...process.env, TENSOR_HOME: root },
    });
    assert.ifError(child.error);
    return child;
  }
  const graph = { id: sample.graph.id, version: sample.graph.version };
  assert.equal(call("register-graph", { graph: sample.graph }).status, 0);
  const input = call("register-input", { graph, feed: sample.feed });
  assert.equal(input.status, 0, input.stderr);
  const inputId = JSON.parse(input.stdout).id;
  const preview = call("register-plan", { inputId, config: { budgetBytes: 79 } });
  assert.equal(preview.status, 1);
  assert.equal(JSON.parse(preview.stderr).error.code, "BUDGET");
  assert.equal(preview.stdout, "");
  const plan = JSON.parse(call("register-plan", { inputId, config: { budgetBytes: 80 } }).stdout);
  const result = call("run", { inputId, planId: plan.id });
  assert.equal(result.status, 0, result.stderr);
  const run = JSON.parse(result.stdout);
  const read = call("inspect-run", { runId: run.id });
  assert.equal(read.status, 0, read.stderr);
  assert.deepEqual(JSON.parse(read.stdout).run.outputs.quality.data, [4, -1]);
});

test("独立进程竞争登记不同图定义时保留且仅保留已经赢得登记的版本", async t => {
  const home = temporary(t);
  const cli = fileURLToPath(new URL("../src/cli.js", import.meta.url));
  const sample = demo().graph;
  async function register(graph: unknown) {
    const child = spawn(process.execPath, [cli, "register-graph", "-"], {
      env: { ...process.env, TENSOR_HOME: home }, stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let error = "";
    child.stdout.setEncoding("utf8").on("data", data => { out += data; });
    child.stderr.setEncoding("utf8").on("data", data => { error += data; });
    child.stdin.end(JSON.stringify({ graph }));
    const [status] = await once(child, "close");
    return { status, out, error };
  }
  const rows = await Promise.all([
    register(sample),
    register({ ...sample, outputs: { quality: "quality" } }),
  ]);
  assert.deepEqual(rows.map(row => row.status).sort(), [0, 1]);
  const winner = JSON.parse(rows.find(row => row.status === 0)!.out);
  assert.equal(JSON.parse(rows.find(row => row.status === 1)!.error).error.code, "CONFLICT");
  const stored = spawnSync(process.execPath, [cli, "get-graph", "-"], {
    env: { ...process.env, TENSOR_HOME: home }, encoding: "utf8",
    input: JSON.stringify({ id: sample.id, version: sample.version }),
  });
  assert.equal(stored.status, 0, stored.stderr);
  assert.deepEqual(JSON.parse(stored.stdout), winner);
});
