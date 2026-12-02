import assert from "node:assert/strict";
import test from "node:test";
import { readdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Workbench } from "../src/workbench/workbench.js";
import { digest } from "../src/ledger/digest.js";
import { Ledger } from "../src/ledger/files.js";
import { code, graph, literal, registered, temporary } from "./support.js";

test("两份图版本、不同批形状和多个计划在重新打开后可回读", t => {
  const { bench, path, sample, input, ref } = registered(t);
  const plan = bench.registerPlan(input.id, { budgetBytes: 80 });
  const transcript = bench.run(input.id, plan.id);
  const calibration = bench.calibrate(input.id, plan.id);
  const updated = { ...sample.graph, version: "v2",
    constants: { ...sample.graph.constants, bias: literal([2], [6, 0]) } };
  bench.registerGraph(updated);
  const newInput = bench.registerInput({ ...ref, version: "v2" }, sample.feed);
  const rerun = new Workbench(path);
  assert.deepEqual(rerun.listVersions(ref.id).map(row => row.version), ["v1", "v2"]);
  assert.deepEqual(rerun.getInput(input.id), input.value);
  assert.deepEqual(rerun.getPlan(plan.id), plan.value);
  assert.deepEqual(rerun.getRun(transcript.id), transcript.value);
  assert.deepEqual(rerun.getCalibration(calibration.id), calibration.value);
  assert.deepEqual(rerun.describeGraph(ref).outputs.score.shape, ["batch", 2]);
  assert.equal(rerun.inspectRun(transcript.id).graph.graph.version, "v1");
  assert.equal(rerun.auditRun(transcript.id).verified, true);
  assert.equal(rerun.replayRun(transcript.id).matched, true);
  assert.throws(() => rerun.run(newInput.id, plan.id), code("PLAN_MISMATCH"));
  const changed = rerun.registerInput(ref, { features: literal([1, 2], [1, 0]) });
  assert.throws(() => rerun.run(changed.id, plan.id), code("PLAN_MISMATCH"));
  const compact = rerun.registerPlan(changed.id);
  assert.deepEqual(rerun.run(changed.id, compact.id).value.outputs.quality.data, [2]);
});

test("同形不同值可共享计划登记，回读继续绑定各自原值", t => {
  const { bench, input, ref } = registered(t);
  const changed = bench.registerInput(ref, { features: literal([2, 2], [2, 1, 0, -1]) });
  assert.notEqual(input.id, changed.id);
  const original = bench.registerPlan(input.id, { budgetBytes: 80 });
  const other = bench.registerPlan(changed.id, { budgetBytes: 80 });
  assert.equal(original.id, other.id);
  const first = bench.run(input.id, original.id);
  const second = bench.run(changed.id, original.id);
  assert.notEqual(first.value.outputsHash, second.value.outputsHash);
  assert.deepEqual(second.value.outputs.quality.data, [5, -1]);
  assert.equal(bench.inspectRun(first.id).input.feed.features.data[0], 1);
  assert.equal(bench.inspectRun(second.id).input.feed.features.data[0], 2);
});

test("图键不可改写，敲定同一内容可重试，未获准记录不生成", t => {
  const { bench, path, sample, ref, input } = registered(t);
  const rekeyed = { ...sample.graph, outputs: { preview: "score", quality: "quality", score: "score" } };
  assert.equal(bench.registerGraph(rekeyed).graphHash, bench.getGraph(ref).graphHash);
  assert.throws(() => bench.registerGraph({ ...sample.graph, outputs: { score: "quality" } }), code("CONFLICT"));
  assert.equal(bench.registerInput(ref, sample.feed).id, input.id);
  const preview = bench.previewPlan(input.id, { budgetBytes: 80 });
  assert.throws(() => bench.getPlan(preview.id), code("NOT_FOUND"));
  assert.throws(() => bench.registerPlan(input.id, { budgetBytes: 79 }), code("BUDGET"));
  assert.deepEqual(readdirSync(join(path, "plans")), []);
  assert.deepEqual(readdirSync(join(path, "inputs")), [input.id + ".json"]);
  assert.equal(bench.registerPlan(input.id, { budgetBytes: 80 }).id, preview.id);
  assert.equal(bench.registerPlan(input.id, { budgetBytes: 80 }).id, preview.id);
  assert.deepEqual(readdirSync(join(path, "plans")), [preview.id + ".json"]);
});

test("中途数值失败之后仍可用同一计划处理新输入", t => {
  const path = temporary(t);
  const bench = new Workbench(path);
  const g = graph([
    { id: "square", op: "mul", args: ["x", "x"] },
    { id: "score", op: "relu", args: ["square"] },
  ], { out: "score" }, { x: { dtype: "f32", shape: [2] } });
  const ref = { id: g.id, version: g.version };
  bench.registerGraph(g);
  const invalid = bench.registerInput(ref, { x: literal([2], [3, 1e30]) });
  const valid = bench.registerInput(ref, { x: literal([2], [3, -2]) });
  const plan = bench.registerPlan(invalid.id);
  assert.throws(() => bench.run(invalid.id, plan.id), code("NUMERIC"));
  assert.throws(() => bench.calibrate(invalid.id, plan.id), code("NUMERIC"));
  assert.deepEqual(readdirSync(join(path, "runs")), []);
  assert.deepEqual(readdirSync(join(path, "calibrations")), []);
  const result = bench.run(valid.id, plan.id);
  assert.deepEqual(result.value.outputs.out.data, [9, 4]);
  assert.equal(bench.auditRun(result.id).verified, true);
});

test("断点遗留临时文件不冒充已经登记的版本，损坏可定位", t => {
  const { bench, path, ref, sample } = registered(t);
  const graphs = join(path, "graphs");
  const real = join(graphs, "subtitle.v1.json");
  const backup = join(graphs, ".pending.tmp");
  renameSync(real, backup);
  assert.deepEqual(bench.listVersions(ref.id), []);
  assert.throws(() => bench.getGraph(ref), code("NOT_FOUND"));
  const written = bench.registerGraph(sample.graph);
  assert.equal(bench.getGraph(ref).graphHash, written.graphHash);
  const good = readFileSync(real, "utf8");
  const bad = JSON.parse(good);
  bad.value.graph.version = "v3";
  writeFileSync(real, JSON.stringify(bad));
  assert.throws(() => bench.getGraph(ref), code("CORRUPT"));
  assert.throws(() => bench.registerGraph(sample.graph), code("CORRUPT"));
  writeFileSync(real, good);
  assert.equal(bench.getGraph(ref).graph.version, "v1");
});

test("内容校验和属于文件位置，字段可解码也不保证证据关联正确", t => {
  const { bench, path, input } = registered(t);
  const plan = bench.registerPlan(input.id);
  const evidence = bench.run(input.id, plan.id);
  const ledger = new Ledger(path);
  const impossible = { ...evidence.value, outputs: { ...evidence.value.outputs, preview: literal([2, 2], [0, 0, 0, 0]) } };
  impossible.outputsHash = digest(impossible.outputs);
  const mismatch = ledger.save("runs", impossible);
  assert.throws(() => bench.auditRun(mismatch.id), /同一图值/);
  const unparseable = ledger.save("runs", { ...evidence.value, stats: { ...evidence.value.stats, sourceBytes: "40" } });
  assert.throws(() => bench.getRun(unparseable.id), code("CORRUPT"));
  const missing = "a".repeat(64);
  writeFileSync(join(path, "runs", missing + ".json"), readFileSync(join(path, "runs", evidence.id + ".json"), "utf8"));
  assert.throws(() => bench.getRun(missing), code("CORRUPT"));
});

test("计划对照按同一登记输入输出差异并归因实际容量变化", t => {
  const { bench, input } = registered(t);
  const baseline = bench.registerPlan(input.id, { kernels: "scalar", buffers: "fresh" });
  const candidate = bench.registerPlan(input.id, { kernels: "packed", buffers: "reuse" });
  const result = bench.comparePlans(input.id, baseline.id, candidate.id, { absolute: 0, relative: 0 });
  assert.equal(result.matched, true);
  assert.equal(result.baseline.outputsHash, result.candidate.outputsHash);
  assert.deepEqual(result.delta, { tensorBytes: -16, workspaceBytes: 16, visits: 4 });
  assert.deepEqual(result.changedSteps.map(step => step.node), ["project", "clip", "quality", "score"]);
  assert.deepEqual(result.changedSteps[0].candidate, { kernel: "matmul-packed", slot: 0, workspaceBytes: 16 });
  assert.throws(() => bench.comparePlans(input.id, baseline.id, baseline.id), code("PLAN_MISMATCH"));
});
