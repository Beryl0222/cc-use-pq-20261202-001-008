import assert from "node:assert/strict";
import test from "node:test";
import { bindGraph } from "../src/graph/bind.js";
import { Graph } from "../src/graph/contract.js";
import { TensorLiteral } from "../src/graph/tensor.js";
import { executeReference } from "../src/cpu/reference.js";
import { activeValues, planGraph, readConfiguration } from "../src/planning/plan.js";
import { runPlan } from "../src/planning/run.js";
import { compare } from "../src/workbench/compare.js";
import { code, graph, literal } from "./support.js";

function execute(source: Graph, feed: Record<string, TensorLiteral>, config = {}) {
  const bound = bindGraph(source, feed);
  const plan = planGraph(bound, readConfiguration(config));
  const result = runPlan(bound, plan);
  assert.deepEqual(result.outputs, executeReference(bound, activeValues(bound)));
  return { ...result, plan };
}

test("广播同时扩展左右张量，标量乘法和易变换布局串在一起", () => {
  const source = graph([
    { id: "sum", op: "add", args: ["x", "row"] },
    { id: "scaled", op: "mul", args: ["sum", "scale"] },
    { id: "moved", op: "transpose", args: ["scaled"], perm: [1, 0] },
    { id: "plus", op: "add", args: ["moved", "moved"] },
  ], { out: "plus" }, {
    x: { dtype: "f64", shape: [2, 1] }, row: { dtype: "f64", shape: [3] },
  });
  source.constants.scale = literal([], [0.5], "f64");
  const feed = { x: literal([2, 1], [3, -2], "f64"), row: literal([3], [0, 4, 9], "f64") };
  const result = execute(source, feed);
  assert.deepEqual(result.outputs.out, literal([3, 2], [3, -2, 7, 2, 12, 7], "f64"));
  assert.equal(result.stats.kernels["point-strided"], 2);
  assert.equal(result.stats.kernels["point-dense"], 1);
  const scalar = execute(source, feed, { kernels: "scalar" });
  assert.equal(scalar.stats.kernels["point-strided"], 3);
  assert.deepEqual(scalar.outputs, result.outputs);
});

test("批轴交叉广播的矩阵乘保持独立投影", () => {
  const source = graph([{ id: "dot", op: "matmul", args: ["a", "b"] }], { out: "dot" }, {
    a: { dtype: "f32", shape: [2, 1, 1, 2] }, b: { dtype: "f32", shape: [1, 3, 2, 1] },
  });
  const feed = {
    a: literal([2, 1, 1, 2], [1, 2, 3, 4]),
    b: literal([1, 3, 2, 1], [2, 1, 0, 3, -1, 2]),
  };
  for (const kernels of ["scalar", "tiled", "packed"]) {
    const run = execute(source, feed, { kernels });
    assert.deepEqual(run.outputs.out, literal([2, 3, 1, 1], [4, 6, 3, 10, 12, 5]));
    assert.equal(run.stats.steps[0].kernel, "matmul-" + kernels);
    assert.equal(run.stats.visits, kernels === "packed" ? 24 : 12);
  }
});

test("打包矩阵的尾列、尾行及暂存开销", () => {
  const rows = 19;
  const columns = 21;
  const inner = 18;
  const dims = { a: [rows, inner], b: [inner, columns] };
  const source = graph([{ id: "dot", op: "matmul", args: ["a", "b"] }], { out: "dot" }, {
    a: { dtype: "f32", shape: dims.a }, b: { dtype: "f32", shape: dims.b },
  });
  const feed = {
    a: literal(dims.a, Array.from({ length: rows * inner }, (_, i) => 1 + Math.floor(i / inner))),
    b: literal(dims.b, Array.from({ length: inner * columns }, (_, i) => i % columns - 2)),
  };
  const packed = execute(source, feed, { kernels: "auto" });
  const expected = Array.from({ length: rows * columns }, (_, i) =>
    (1 + Math.floor(i / columns)) * (i % columns - 2) * inner);
  assert.deepEqual(packed.outputs.out.data, expected);
  assert.equal(packed.stats.scratchBytes, 16 * inner * 4);
  assert.equal(packed.stats.visits, rows * columns * inner + columns * inner);
  const leanBytes = packed.stats.requiredBytes - packed.stats.scratchBytes;
  const lean = execute(source, feed, { kernels: "auto", budgetBytes: leanBytes });
  assert.equal(lean.stats.kernels["matmul-scalar"], 1);
  assert.equal(lean.stats.requiredBytes, leanBytes);
  assert.throws(() => execute(source, feed, { kernels: "packed", budgetBytes: leanBytes }), code("BUDGET"));
});

test("规约支持非末轴、负轴和维度保留", () => {
  const source = graph([
    { id: "mean", op: "mean", args: ["x"], axis: -2, keepDims: true },
    { id: "sum", op: "sum", args: ["x"], axis: 0, keepDims: false },
    { id: "last", op: "sum", args: ["mean"], axis: -1, keepDims: false },
  ], { mean: "mean", sum: "sum", last: "last" }, { x: { dtype: "f64", shape: [2, 2, 3] } });
  const feed = { x: literal([2, 2, 3], [1, 2, 3, 5, 8, 3, 2, 2, 2, 4, 6, 8], "f64") };
  const result = execute(source, feed);
  assert.deepEqual(result.outputs.mean, literal([2, 1, 3], [3, 5, 3, 3, 4, 5], "f64"));
  assert.deepEqual(result.outputs.sum, literal([2, 3], [3, 4, 5, 9, 14, 11], "f64"));
  assert.deepEqual(result.outputs.last, literal([2, 1], [11, 12], "f64"));
  assert.equal(result.stats.visits, 42);
});

test("softmax 避免指数溢出，并支持宽度为一和各列独立归一化", () => {
  const source = graph([
    { id: "p", op: "softmax", args: ["x"], axis: 0 },
    { id: "single", op: "softmax", args: ["y"], axis: -1 },
  ], { p: "p", single: "single" }, {
    x: { dtype: "f64", shape: [2, 3] }, y: { dtype: "f32", shape: [2, 1] },
  });
  const out = execute(source, {
    x: literal([2, 3], [Number.MAX_VALUE, -10001, 10001, -Number.MAX_VALUE, -10001, 10000], "f64"),
    y: literal([2, 1], [-3.4e38, 3.4e38]),
  }).outputs;
  assert.deepEqual(out.single.data, [1, 1]);
  assert.deepEqual(out.p.data.slice(0, 2), [1, 0.5]);
  assert.deepEqual(out.p.data.slice(3, 5), [0, 0.5]);
  assert.ok(Math.abs(out.p.data[2] - 0.7310585786300049) < 1e-15);
  assert.ok(Math.abs(out.p.data[2] + out.p.data[5] - 1) < 1e-15);
});

test("平均避免可规避的求和溢出，无法表示的输出拒绝", () => {
  const inputs = { x: { dtype: "f64" as const, shape: [2] } };
  const feed = { x: literal([2], [Number.MAX_VALUE, Number.MAX_VALUE], "f64") };
  const mean = graph([{ id: "m", op: "mean", args: ["x"], axis: 0, keepDims: false }], { out: "m" }, inputs);
  assert.deepEqual(execute(mean, feed).outputs.out, literal([], [Number.MAX_VALUE], "f64"));
  assert.deepEqual(execute(mean, { x: literal([2], [Number.MIN_VALUE, Number.MIN_VALUE], "f64") }).outputs.out,
    literal([], [Number.MIN_VALUE], "f64"));
  const triple = { ...mean, inputs: { x: { dtype: "f64" as const, shape: [3] } } };
  assert.deepEqual(execute(triple, { x: literal([3], Array(3).fill(Number.MAX_VALUE), "f64") }).outputs.out,
    literal([], [Number.MAX_VALUE], "f64"));
  const sum = { ...mean, nodes: [{ id: "m", op: "sum" as const, args: ["x"], axis: 0, keepDims: false }] };
  assert.throws(() => execute(sum, feed), code("NUMERIC"));
  const fp = graph([{ id: "r", op: "mul", args: ["x", "x"] }], { out: "r" }, { x: { dtype: "f32", shape: [] } });
  assert.throws(() => execute(fp, { x: literal([], [1e30]) }), /超出 f32/);
});

test("比较报告返回首个越界位置并区分零值相对误差", () => {
  const base = { p: literal([3], [100, 0, -2], "f64") };
  const measured = { p: literal([3], [100.1, 0.1, -3], "f64") };
  const [result] = compare(measured, base, { absolute: 0.01, relative: 0.01 });
  assert.equal(result.failures, 2);
  assert.equal(result.maxRelative, null);
  assert.equal(result.maxAbsolute, 1);
  assert.deepEqual(result.firstFailure, { index: 1, actual: 0.1, expected: 0 });
  const widest = compare({ x: literal([], [Number.MAX_VALUE], "f64") },
    { x: literal([], [-Number.MAX_VALUE], "f64") }, { absolute: Number.MAX_VALUE, relative: 0.5 });
  assert.equal(widest[0].failures, 1);
  assert.equal(widest[0].maxAbsolute, null);
  assert.equal(widest[0].maxRelative, 2);
  assert.throws(() => compare(measured, { p: literal([1, 3], [100, 0, -2], "f64") },
    { absolute: 0, relative: 0 }), code("VERIFY"));
});
