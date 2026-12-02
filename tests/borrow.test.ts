import assert from "node:assert/strict";
import test, { TestContext } from "node:test";
import { Workbench } from "../src/workbench/workbench.js";
import {
  BorrowSession,
  borrowTensors,
  createBorrowSession,
  TensorBorrower,
} from "../src/workbench/borrow.js";
import { bindGraph } from "../src/graph/bind.js";
import { planGraph, readConfiguration } from "../src/planning/plan.js";
import { WorkbenchError } from "../src/graph/wire.js";
import { code, graph, literal, registered, temporary } from "./support.js";

function newBench(t: TestContext): Workbench {
  return new Workbench(temporary(t));
}

const relu4 = () => graph(
  [{ id: "r", op: "relu", args: ["x"] }],
  { out: "r" },
  { x: { dtype: "f32", shape: [4] } },
);

test("登记图的稠密借用视图零拷贝，交付值与 JSON run 完全一致", t => {
  const { bench, sample, ref } = registered(t);
  const input = bench.registerInput(ref, sample.feed);
  const plan = bench.registerPlan(input.id, {});
  const jsonRun = bench.run(input.id, plan.id);

  const features = new Float32Array(sample.feed.features.data);
  const targets: Record<string, Float32Array> = {
    score: new Float32Array(4),
    preview: new Float32Array(4),
    quality: new Float32Array(2),
  };
  const result = bench.runBorrowed({
    inputId: input.id,
    planId: plan.id,
    borrows: { features: { dtype: "f32", shape: [2, 2], data: features } },
    targets,
    extraBytes: 1 << 20,
  });

  assert.deepEqual(Array.from(targets.quality), jsonRun.value.outputs.quality.data);
  assert.deepEqual(Array.from(targets.score), jsonRun.value.outputs.score.data);
  assert.deepEqual(Array.from(targets.preview), jsonRun.value.outputs.preview.data);
  assert.deepEqual(result.values, jsonRun.value.outputs);
  assert.equal(result.stats.visits, jsonRun.value.stats.visits);
  assert.equal(result.borrows.features.mode, "direct");
  assert.equal(result.borrows.features.zeroCopy, true);
  assert.equal(result.borrows.features.chargedBytes, 0);
  assert.equal(result.memory.breakdown.materializedInputsBytes, 0);
  // 常量 weights(2x2 f32=16B) + bias(2 f32=8B) 仍需从图定义物化。
  assert.equal(result.memory.breakdown.constantsBytes, 24);
  assert.equal(result.memory.breakdown.slotsBytes, plan.value.slotBytes);
  assert.equal(result.memory.chargedBytes, 24 + plan.value.slotBytes);
  assert.equal(result.memory.headroomBytes, (1 << 20) - result.memory.chargedBytes);
  assert.equal(result.materialized, false);
  assert.deepEqual(result.notes, []);
});

test("带元素偏移的稠密切片按连续视图直接借用，不复制整段宿主缓冲", t => {
  const bench = newBench(t);
  const source = graph(
    [{ id: "r", op: "relu", args: ["x"] }],
    { out: "r" },
    { x: { dtype: "f32", shape: [6] } },
  );
  const host = new Float32Array([99, 98, -1, 2, -3, 4, 5, 6]);
  const out = new Float32Array(6);
  const result = bench.runBorrowed({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [6], data: host, offset: 2 } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [0, 2, 0, 4, 5, 6]);
  assert.equal(result.borrows.x.mode, "direct");
  assert.equal(result.borrows.x.chargedBytes, 0);
  assert.equal(result.memory.chargedBytes, 24); // 单个 f32[6] 结果槽
});

test("非连续转置与切片视图按逻辑数值物化解释，并披露原因；f64 标量同样支持", t => {
  const bench = newBench(t);

  // 宿主 [3,2] 稠密缓冲被描述成 [2,3] 的转置视图（步长 [1,2]）。
  const host = new Float32Array([1, 2, 3, 4, 5, 6]);
  const transposeGraph = graph(
    [{ id: "tr", op: "transpose", args: ["x"], perm: [1, 0] }],
    { out: "tr" },
    { x: { dtype: "f32", shape: [2, 3] } },
  );
  const out = new Float32Array(6);
  const result = bench.runBorrowed({
    graph: transposeGraph,
    borrows: { x: { dtype: "f32", shape: [2, 3], data: host, strides: [1, 2] } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [1, 2, 3, 4, 5, 6]);
  assert.equal(result.borrows.x.mode, "materialized");
  assert.equal(result.borrows.x.zeroCopy, false);
  assert.equal(result.borrows.x.chargedBytes, 24);
  assert.match(result.borrows.x.reason ?? "", /步长/);
  assert.equal(result.memory.breakdown.materializedInputsBytes, 24);
  assert.ok(result.materialized);
  assert.ok(result.notes.some(note => note.includes("输入 x")));

  // 带偏移的跨步切片：逻辑位置对应宿主索引 1,2,5,6。
  const host2 = new Float32Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const out2 = new Float32Array(4);
  const relu22 = graph(
    [{ id: "r", op: "relu", args: ["x"] }],
    { out: "r" },
    { x: { dtype: "f32", shape: [2, 2] } },
  );
  const sliced = bench.runBorrowed({
    graph: relu22,
    borrows: { x: { dtype: "f32", shape: [2, 2], data: host2, offset: 1, strides: [4, 1] } },
    targets: { out: { data: out2 } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out2), [1, 2, 5, 6]);
  assert.equal(sliced.borrows.x.mode, "materialized");

  // f64 标量输入/目标。
  const f64Graph = graph(
    [{ id: "s", op: "add", args: ["x", "y"] }],
    { out: "s" },
    { x: { dtype: "f64", shape: [] }, y: { dtype: "f64", shape: [] } },
  );
  const x64 = new Float64Array([1.5]);
  const y64 = new Float64Array([2.5]);
  const o64 = new Float64Array(1);
  const f64 = bench.runBorrowed({
    graph: f64Graph,
    borrows: {
      x: { dtype: "f64", shape: [], data: x64 },
      y: { dtype: "f64", shape: [], data: y64 },
    },
    targets: { out: { data: o64 } },
    extraBytes: 1024,
  });
  assert.equal(o64[0], 4);
  assert.equal(f64.memory.breakdown.slotsBytes, 8);
});

test("同一底层缓冲上范围不相交的视图互不阻挡，且都零拷贝", t => {
  const bench = newBench(t);
  const backing = new Float32Array(8);
  backing.set([1, 2, 3, 4], 0);
  backing.set([10, 20, 30, 40], 4);
  const source = graph(
    [{ id: "add", op: "add", args: ["a", "b"] }],
    { out: "add" },
    { a: { dtype: "f32", shape: [2, 2] }, b: { dtype: "f32", shape: [2, 2] } },
  );
  const viewA = new Float32Array(backing.buffer, 0, 4);
  const viewB = new Float32Array(backing.buffer, 16, 4);
  const out = new Float32Array(4);
  const result = bench.runBorrowed({
    graph: source,
    borrows: {
      a: { dtype: "f32", shape: [2, 2], data: viewA },
      b: { dtype: "f32", shape: [2, 2], data: viewB },
    },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [11, 22, 33, 44]);
  assert.equal(result.borrows.a.mode, "direct");
  assert.equal(result.borrows.b.mode, "direct");
  assert.equal(result.memory.breakdown.materializedInputsBytes, 0);
  assert.ok(result.aliases.disjointSharing.some(pair =>
    pair.views.includes("input:a") && pair.views.includes("input:b")));
  // 两个输入视图共享 backing 缓冲；输出目标是独立 TypedArray，归入另一分组。
  const backingGroup = result.aliases.groups.find(g => g.views.some(v => v.name === "a"));
  assert.ok(backingGroup, "应能找到输入 a 所在的缓冲分组");
  assert.deepEqual(backingGroup.views.map(v => v.name).sort(), ["a", "b"]);
  assert.equal(result.aliases.groups.length, 2);
});

test("目标与尚有消费者的输入重叠时私有计算，后一分支仍读到原始输入", t => {
  const bench = newBench(t);
  const source = graph(
    [
      { id: "a", op: "relu", args: ["x"] },
      { id: "b", op: "mul", args: ["x", "x"] },
    ],
    { oa: "a", ob: "b" },
    { x: { dtype: "f32", shape: [4] } },
  );
  // x 借用视图与 oa 目标是同一块区域；b 分支在图后段仍要消费 x。
  const shared = new Float32Array([-1, 2, -3, 4]);
  const ob = new Float32Array(4);
  const result = bench.runBorrowed({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: shared } },
    targets: { oa: { data: shared }, ob: { data: ob } },
    extraBytes: 4096,
  });
  assert.deepEqual(Array.from(shared), [0, 2, 0, 4]);
  assert.deepEqual(Array.from(ob), [1, 4, 9, 16]);
  assert.deepEqual(result.outputs.oa.aliasedInputs, ["x"]);
  assert.equal(result.outputs.oa.commit, "arena");
  assert.deepEqual(result.aliases.inputTargetAliases, [
    { input: "x", target: "oa", intersectingBytes: 16 },
  ]);
});

test("重叠目标写入不一致时拒绝，所有宿主缓冲保持调用前的值", t => {
  const bench = newBench(t);
  const source = graph(
    [
      { id: "a", op: "relu", args: ["x"] },
      { id: "b", op: "mul", args: ["x", "x"] },
    ],
    { oa: "a", ob: "b" },
    { x: { dtype: "f32", shape: [4] } },
  );
  const x = new Float32Array([1, 2, 3, 4]);
  const sharedTarget = new Float32Array([9, 9, 9, 9]);
  assert.throws(() => bench.runBorrowed({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: x } },
    targets: { oa: { data: sharedTarget }, ob: { data: sharedTarget } },
    extraBytes: 1 << 20,
  }), (error: unknown) => {
    assert.ok(error instanceof WorkbenchError && error.code === "OVERLAP");
    return true;
  });
  assert.deepEqual(Array.from(sharedTarget), [9, 9, 9, 9]);
  assert.deepEqual(Array.from(x), [1, 2, 3, 4]);

  // 失败后工作台仍可继续办理。
  const out = new Float32Array(4);
  const ok = bench.runBorrowed({
    graph: relu4(),
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([-1, -2, 3, 4]) } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [0, 0, 3, 4]);
  assert.equal(ok.ok, true);
});

test("重叠目标在重叠范围一致时成功，每个目标确实拿到所属输出", t => {
  const bench = newBench(t);
  const source = graph(
    [{ id: "r", op: "relu", args: ["x"] }],
    { a: "r", b: "r" },
    { x: { dtype: "f32", shape: [4] } },
  );
  // 两个目标在同一缓冲上错位两元素，重叠部分的输出全为 5，逐字节一致。
  const backing = new Float32Array(8).fill(7);
  const x = new Float32Array([5, 5, 5, 5]);
  const targetA = new Float32Array(backing.buffer, 0, 8);
  const targetB = new Float32Array(backing.buffer, 8, 6);
  const result = bench.runBorrowed({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: x } },
    targets: { a: { data: targetA }, b: { data: targetB } },
    extraBytes: 1 << 20,
  });
  assert.deepEqual(Array.from(targetA.subarray(0, 4)), [5, 5, 5, 5]);
  assert.deepEqual(Array.from(targetB.subarray(0, 4)), [5, 5, 5, 5]);
  assert.deepEqual(Array.from(backing), [5, 5, 5, 5, 5, 5, 7, 7]);
  assert.equal(result.outputs.a.overlapConsistent, true);
  assert.deepEqual(result.outputs.a.overlappingTargets, ["b"]);
  assert.equal(result.aliases.targetOverlaps[0]?.consistent, true);

  // 两个输出名指向同一图值且目标就是同一块区域时同样成功。
  const same = new Float32Array(4);
  const again = bench.runBorrowed({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([1, 2, 3, 4]) } },
    targets: { a: { data: same }, b: { data: same } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(same), [1, 2, 3, 4]);
  assert.equal(again.aliases.targetOverlaps.length, 1);
});

test("后面的算子数值失败时，先前已算好的结果也不会提前写入宿主", t => {
  const bench = newBench(t);
  // a=relu(x) 是先完成的输出；bad=mul(a,y) 在 f32 下溢出为 Infinity。
  const source = graph(
    [
      { id: "a", op: "relu", args: ["x"] },
      { id: "bad", op: "mul", args: ["a", "y"] },
    ],
    { oa: "a", ob: "bad" },
    { x: { dtype: "f32", shape: [] }, y: { dtype: "f32", shape: [] } },
  );
  const shared = new Float32Array([1e30]); // x 与 oa 目标复用同一片存储
  const y = new Float32Array([1e30]);
  const sharedBefore = shared[0];
  const yBefore = y[0];
  const ob = new Float32Array([-1]);
  assert.throws(() => bench.runBorrowed({
    graph: source,
    borrows: {
      x: { dtype: "f32", shape: [], data: shared },
      y: { dtype: "f32", shape: [], data: y },
    },
    targets: { oa: { data: shared }, ob: { data: ob } },
    extraBytes: 1 << 20,
  }), code("NUMERIC"));
  assert.equal(shared[0], sharedBefore);
  assert.equal(y[0], yBefore);
  assert.equal(ob[0], -1);

  // 失败约定也适用于输入输出复用存储：同一块缓冲下次仍可正常借用。
  const reusable = new Float32Array([-7, 8]);
  const out = new Float32Array(2);
  const retry = bench.runBorrowed({
    graph: graph([{ id: "r", op: "relu", args: ["x"] }], { out: "r" },
      { x: { dtype: "f32", shape: [2] } }),
    borrows: { x: { dtype: "f32", shape: [2], data: reusable } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [0, 8]);
  assert.equal(retry.ok, true);
});

test("额度计入槽、暂存与交付保留副本，不足时以 BUDGET 拒绝", t => {
  const bench = newBench(t);

  // relu f32[4]：只有一个 16 字节结果槽需要新建。
  const x4 = new Float32Array([-1, 2, -3, 4]);
  const out4 = new Float32Array(4);
  assert.throws(() => bench.runBorrowed({
    graph: relu4(),
    borrows: { x: { dtype: "f32", shape: [4], data: x4 } },
    targets: { out: { data: out4 } },
    extraBytes: 15,
  }), (error: unknown) => {
    assert.ok(error instanceof WorkbenchError && error.code === "BUDGET");
    assert.equal((error.details as { chargedBytes: number }).chargedBytes, 16);
    return true;
  });
  assert.deepEqual(Array.from(out4), [0, 0, 0, 0]);
  const ok4 = bench.runBorrowed({
    graph: relu4(),
    borrows: { x: { dtype: "f32", shape: [4], data: x4 } },
    targets: { out: { data: out4 } },
    extraBytes: 16,
  });
  assert.deepEqual(Array.from(out4), [0, 2, 0, 4]);
  assert.equal(ok4.memory.chargedBytes, 16);

  // 打包矩阵乘：输出槽 8*8*4=256B，打包暂存 16*8*4=512B，合计 768B。
  const matmul = graph(
    [{ id: "dot", op: "matmul", args: ["a", "b"] }],
    { out: "dot" },
    { a: { dtype: "f32", shape: [8, 16] }, b: { dtype: "f32", shape: [16, 8] } },
  );
  const a = new Float32Array(8 * 16).fill(1);
  const b = new Float32Array(16 * 8).fill(1);
  const dotOut = new Float32Array(8 * 8);
  const packedRequest = {
    graph: matmul,
    config: { kernels: "packed" },
    borrows: {
      a: { dtype: "f32" as const, shape: [8, 16], data: a },
      b: { dtype: "f32" as const, shape: [16, 8], data: b },
    },
    targets: { out: { data: dotOut } },
  };
  assert.throws(() => bench.runBorrowed({ ...packedRequest, extraBytes: 767 }), code("BUDGET"));
  const packed = bench.runBorrowed({ ...packedRequest, extraBytes: 768 });
  assert.equal(packed.memory.breakdown.scratchBytes, 512);
  assert.equal(packed.memory.breakdown.slotsBytes, 256);
  assert.equal(packed.memory.chargedBytes, 768);
  assert.ok(Array.from(dotOut).every(value => value === 16));
  assert.equal(packed.stats.steps[0]?.kernel, "matmul-packed");

  // 无算子的根输出与目标别名重叠：需要 16B 交付保留副本。
  const rootGraph = graph([], { out: "x" }, { x: { dtype: "f32", shape: [4] } });
  const rootBuffer = new Float32Array(6);
  rootBuffer.set([1, 2, 3, 4], 0);
  const rootX = new Float32Array(rootBuffer.buffer, 0, 4);
  const rootTarget = new Float32Array(rootBuffer.buffer, 4, 5);
  const rootRequest = {
    graph: rootGraph,
    borrows: { x: { dtype: "f32" as const, shape: [4], data: rootX } },
    targets: { out: { data: rootTarget } },
  };
  assert.throws(() => bench.runBorrowed({ ...rootRequest, extraBytes: 15 }), code("BUDGET"));
  const root = bench.runBorrowed({ ...rootRequest, extraBytes: 16 });
  assert.equal(root.memory.breakdown.deliveryReserveBytes, 16);
  assert.equal(root.outputs.out.commit, "reserve-copy");
  assert.deepEqual(Array.from(rootTarget.subarray(0, 4)), [1, 2, 3, 4]);
});

test("会话与别名入口可被宿主反复调用，底层函数入口同样可用", t => {
  const bench = newBench(t);
  const source = relu4();
  const session = createBorrowSession(bench);
  const x = new Float32Array(4);
  const out = new Float32Array(4);
  for (const [input, expected] of [
    [[-1, 2, -3, 4], [0, 2, 0, 4]],
    [[5, -6, 7, -8], [5, 0, 7, 0]],
  ] as const) {
    x.set(input);
    const result = session.run({
      graph: source,
      borrows: { x: { dtype: "f32", shape: [4], data: x } },
      targets: { out: { data: out } },
      extraBytes: 1024,
    });
    assert.deepEqual(Array.from(out), expected);
    assert.equal(result.stats.kernels["relu-dense"], 1);
  }
  // BorrowSession.borrow 与 Workbench.borrow / borrowRun 别名。
  const session2 = new BorrowSession(bench);
  x.set([-9, 9, -9, 9]);
  session2.borrow({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: x } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [0, 9, 0, 9]);
  bench.borrowRun({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([1, 1, 1, 1]) } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [1, 1, 1, 1]);
  bench.borrow({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([2, 2, 2, 2]) } },
    targets: { out: { data: out } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [2, 2, 2, 2]);

  // 纯函数入口：bindGraph + planGraph + borrowTensors。
  const bound = bindGraph(source, { x: literal([4], [-1, 0, 2, 3]) });
  const plan = planGraph(bound, readConfiguration({}));
  const fnX = new Float32Array([-1, 0, 2, 3]);
  const fnOut = new Float32Array(4);
  const fnResult = borrowTensors(bound, plan, {
    borrows: { x: { dtype: "f32", shape: [4], data: fnX } },
    targets: { out: { data: fnOut } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(fnOut), [0, 0, 2, 3]);
  assert.equal(fnResult.ok, true);
});

test("非法借用描述、目标容量与额度参数返回稳定错误码", t => {
  const bench = newBench(t);
  const goodX = () => ({ dtype: "f32" as const, shape: [4] as number[], data: new Float32Array([1, 2, 3, 4]) });
  const goodOut = () => ({ data: new Float32Array(4) });

  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: { x: goodX() }, targets: { out: { data: new Float32Array(3) } },
  }), code("SHAPE"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: { x: { dtype: "f32", shape: [2, 2], data: new Float32Array(3), strides: [2, 1] } },
    targets: { out: goodOut() },
  }), code("SHAPE"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: { x: { dtype: "f64", shape: [4], data: new Float32Array(4) } },
    targets: { out: goodOut() },
  }), code("DTYPE"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: { x: goodX() }, targets: {},
  }), code("TARGET"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: { y: goodX() }, targets: { out: goodOut() },
  }), code("INPUT"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: {}, targets: { out: goodOut() },
  }), code("INPUT"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: -1,
    borrows: { x: goodX() }, targets: { out: goodOut() },
  }), code("FORMAT"));
  assert.throws(() => bench.runBorrowed({
    graph: relu4(), extraBytes: 1024,
    borrows: { x: goodX() },
    targets: { out: { data: new Float32Array(4), strides: [0] } },
  }), code("SHAPE"));
  assert.throws(() => bench.runBorrowed({
    extraBytes: 1024,
    borrows: {}, targets: {},
  }), code("FORMAT"));
});

test("借用办理不写运行证据，原有 JSON 登记与执行路径不受影响", t => {
  const { bench, sample, ref } = registered(t);
  const input = bench.registerInput(ref, sample.feed);
  const plan = bench.registerPlan(input.id, { budgetBytes: 80, kernels: "tiled" });
  const before = bench.listVersions(ref.id);
  bench.runBorrowed({
    inputId: input.id, planId: plan.id,
    borrows: { features: { dtype: "f32", shape: [2, 2], data: new Float32Array(sample.feed.features.data) } },
    targets: {
      score: { data: new Float32Array(4) },
      preview: { data: new Float32Array(4) },
      quality: { data: new Float32Array(2) },
    },
    extraBytes: 1 << 20,
  });
  assert.deepEqual(bench.listVersions(ref.id), before);
  const run = bench.run(input.id, plan.id);
  assert.deepEqual(run.value.outputs.quality.data, [4, -1]);
  const inspected = bench.inspectRun(run.id);
  assert.equal(inspected.run.inputId, input.id);
  assert.equal(inspected.run.planId, plan.id);
});

test("兼容别名：裸 TypedArray 目标、inputs/outputs 映射名与多种入口", t => {
  const bench = newBench(t);
  const source = relu4();
  const x = new Float32Array([-1, 2, -3, 4]);
  const out = new Float32Array(4);

  // 目标直接给裸 TypedArray；映射名使用 inputs/outputs 别名。
  const result = bench.borrowTensors({
    graph: source,
    inputs: { x: { dtype: "f32", shape: [4], array: x } },
    outputs: { out },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out), [0, 2, 0, 4]);
  assert.equal(result.ok, true);

  // TensorBorrower 与 BorrowSession 是同一个会话类型的别名。
  const borrower = new TensorBorrower(bench);
  assert.ok(borrower instanceof BorrowSession);
  const out2 = new Float32Array(4);
  borrower.run({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([1, 2, 3, 4]) } },
    targets: { out: out2 },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out2), [1, 2, 3, 4]);

  // createBorrowSession 与 bench.borrowTensor 单数入口。
  const session = createBorrowSession(bench);
  const out3 = new Float32Array(4);
  session.run({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([4, 3, 2, 1]) } },
    targets: { out: { data: out3 } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out3), [4, 3, 2, 1]);
  const out4 = new Float32Array(4);
  bench.borrowTensor({
    graph: source,
    borrows: { x: { dtype: "f32", shape: [4], data: new Float32Array([0, 0, 0, 0]) } },
    targets: { out: { data: out4 } },
    extraBytes: 1024,
  });
  assert.deepEqual(Array.from(out4), [0, 0, 0, 0]);
});
