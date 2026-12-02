import assert from "node:assert/strict";
import test from "node:test";
import { bindGraph } from "../src/graph/bind.js";
import { tracePlan, verifyStats } from "../src/planning/audit.js";
import { planGraph, readConfiguration } from "../src/planning/plan.js";
import { runPlan } from "../src/planning/run.js";
import { WorkbenchError } from "../src/graph/wire.js";
import { code, demo, graph, literal } from "./support.js";

test("物理容量、逻辑峰值和最终保留量不是同一个量", () => {
  const sample = demo();
  const bound = bindGraph(sample.graph, sample.feed);
  const fresh = planGraph(bound, readConfiguration({ budgetBytes: 112 }));
  const reused = planGraph(bound, readConfiguration({ budgetBytes: 80 }));
  assert.equal(fresh.strategy, "fresh");
  assert.equal(fresh.requiredBytes, 112);
  assert.equal(reused.strategy, "reuse");
  assert.equal(reused.requiredBytes, 80);
  assert.equal(reused.logicalPeakBytes, 56);
  assert.equal(reused.scratchBytes, 0);
  assert.equal(reused.sourceBytes, 40);
  assert.deepEqual(reused.pruned, ["unused"]);
  assert.deepEqual(reused.steps.map(s => s.slot), [0, 1, 0, 2, 1]);
  const trace = tracePlan(bound, reused);
  assert.equal(trace.retainedBytes, 24);
  assert.equal(trace.reusedWrites, 2);
  assert.deepEqual(trace.steps[2].remainingValues, ["clip", "logits"]);
  assert.deepEqual(trace.steps[3].remainingValues, ["clip", "quality"]);
  assert.throws(() => planGraph(bound, readConfiguration({ budgetBytes: 79 })), (error: unknown) =>
    error instanceof WorkbenchError && error.code === "BUDGET"
      && (error.details as { requiredBytes: number }).requiredBytes === 80);
  assert.throws(() => planGraph(bound, readConfiguration({ budgetBytes: 80, buffers: "fresh" })), code("BUDGET"));
  const result = runPlan(bound, reused);
  verifyStats(trace, result.stats);
  assert.deepEqual(result.outputs, runPlan(bound, fresh).outputs);
});

test("可重复使用较大的槽，序列化只读有效张量区域", () => {
  const source = graph([
    { id: "a", op: "relu", args: ["x"] },
    { id: "b", op: "sum", args: ["a"], axis: 1, keepDims: false },
    { id: "c", op: "add", args: ["b", "b"] },
  ], { a: "c", b: "b" }, { x: { dtype: "f32", shape: [2, 3] } });
  const bound = bindGraph(source, { x: literal([2, 3], [-2, 5, 3, 4, 1, 1]) });
  const plan = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  assert.equal(plan.slots[0].elements, 6);
  assert.equal(plan.steps[2].slot, 0);
  assert.deepEqual(plan.steps[2].release, []);
  const run = runPlan(bound, plan);
  assert.deepEqual(run.outputs.a, literal([2], [16, 12]));
  assert.deepEqual(run.outputs.b, literal([2], [8, 6]));
  assert.equal(run.stats.steps[2].occupiedBytes, 16);
  assert.equal(run.stats.retainedBytes, 16);
  assert.deepEqual(tracePlan(bound, plan).steps[2].remainingValues, ["b", "c"]);
});

test("被图输出引用的输入始终驻留，未使用源和未执行算子不占用预算", () => {
  const source = graph([{ id: "bad", op: "mul", args: ["y", "y"] }], { a: "x", b: "x" }, {
    x: { dtype: "f32", shape: [] }, y: { dtype: "f32", shape: [] },
  });
  const bound = bindGraph(source, { x: literal([], [3]), y: literal([], [1e30]) });
  const plan = planGraph(bound, readConfiguration({ budgetBytes: 4 }));
  assert.deepEqual(plan.sources, ["x"]);
  assert.deepEqual(plan.pruned, ["bad"]);
  assert.equal(plan.estimatedVisits, 0);
  assert.equal(plan.outputElements, 2);
  assert.equal(plan.slotBytes, 0);
  const result = runPlan(bound, plan);
  assert.equal(result.stats.retainedBytes, 4);
  assert.deepEqual(result.outputs, { a: literal([], [3]), b: literal([], [3]) });
  result.outputs.a.data[0] = 8;
  assert.equal(result.outputs.b.data[0], 3);
  assert.deepEqual(tracePlan(bound, plan).steps, []);
});

test("独立追踪器可识别错误释放、覆盖共享值以及伪造运行证据", () => {
  const sample = demo();
  const bound = bindGraph(sample.graph, sample.feed);
  const plan = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  const early = structuredClone(plan);
  early.steps[2].release.push("logits");
  assert.throws(() => tracePlan(bound, early), /释放时机/);
  const overwrite = structuredClone(plan);
  overwrite.steps[2].slot = overwrite.steps[1].slot;
  assert.throws(() => tracePlan(bound, overwrite), /覆盖仍在使用的 logits/);
  const wrongSource = structuredClone(plan);
  wrongSource.sources.pop();
  assert.throws(() => tracePlan(bound, wrongSource), /输入覆盖/);
  const trace = tracePlan(bound, plan);
  const stats = runPlan(bound, plan).stats;
  const wrongStep = structuredClone(stats);
  wrongStep.steps[1].visits++;
  assert.throws(() => verifyStats(trace, wrongStep), /步骤 logits/);
  const wrongKernel = structuredClone(stats);
  wrongKernel.kernels["matmul-scalar"] = 4;
  assert.throws(() => verifyStats(trace, wrongKernel), /内核计数/);
});

test("计划分离工作量、单张量和导出上限", () => {
  const source = graph([{ id: "dot", op: "matmul", args: ["x", "x"] }], { y: "dot" },
    { x: { dtype: "f32", shape: [380, 380] } });
  const bound = bindGraph(source, { x: literal([380, 380], Array(380 * 380).fill(0)) });
  assert.throws(() => planGraph(bound, readConfiguration({})), code("WORK_LIMIT"));
  const exported = graph([], { a: "x", b: "x", c: "x" }, { x: { dtype: "f32", shape: [350_000] } });
  assert.throws(() => planGraph(bindGraph(exported, { x: literal([350_000], Array(350_000).fill(0)) }),
    readConfiguration({})), code("OUTPUT_LIMIT"));
  assert.throws(() => readConfiguration({ budgetBytes: -1 }), code("FORMAT"));
  assert.throws(() => readConfiguration({ buffers: "unbounded" }), code("FORMAT"));
});
