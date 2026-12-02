import assert from "node:assert/strict";
import test from "node:test";
import { bindGraph, validateGraph } from "../src/graph/bind.js";
import { orderGraph } from "../src/graph/contract.js";
import { shapeContract } from "../src/graph/symbols.js";
import { readTensor } from "../src/graph/tensor.js";
import { code, demo, graph, literal } from "./support.js";

test("逆序节点将生产者放在消费者前，仍校验不可达分支", () => {
  const sample = demo();
  const unordered = { ...sample.graph, nodes: [...sample.graph.nodes].reverse() };
  const ordered = orderGraph(validateGraph(unordered));
  assert.equal(ordered.length, sample.graph.nodes.length);
  for (const node of ordered) {
    for (const arg of node.args) {
      const producer = ordered.findIndex(candidate => candidate.id === arg);
      assert.ok(producer < ordered.indexOf(node));
    }
  }
  const broken = structuredClone(sample.graph);
  broken.nodes.at(-1)!.args[0] = "missing";
  assert.throws(() => validateGraph(broken), code("GRAPH"));
});

test("环、节点重名和输出悬挂分别拒绝", () => {
  const a = { id: "a", op: "relu" as const, args: ["b"] };
  const b = { id: "b", op: "relu" as const, args: ["a"] };
  assert.throws(() => validateGraph(graph([a, b], { out: "a" })), /依赖环.*a.*b.*a/);
  assert.throws(() => validateGraph(graph([a, a], { out: "a" })), /重复/);
  assert.throws(() => validateGraph(graph([], { out: "nowhere" })), /输出 out/);
  const conflict = graph([], { out: "x" }, { x: { dtype: "f32", shape: [] } });
  conflict.constants.x = literal([], [3]);
  assert.throws(() => validateGraph(conflict), /名称冲突/);
});

test("共享符号跨入口约束一致，同一图可绑定新批大小", () => {
  const declaration = graph([{ id: "add", op: "add", args: ["a", "b"] }], { y: "add" }, {
    a: { dtype: "f32", shape: ["N", 2] },
    b: { dtype: "f32", shape: ["N", 1] },
  });
  for (const n of [1, 3, 5]) {
    const bound = bindGraph(declaration, {
      a: literal([n, 2], Array(n * 2).fill(1)),
      b: literal([n, 1], Array(n).fill(2)),
    });
    assert.deepEqual(bound.specs.get("add"), { dtype: "f32", shape: [n, 2] });
  }
  assert.throws(() => bindGraph(declaration, { a: literal([2, 2], [1, 1, 1, 1]), b: literal([1, 1], [2]) }),
    /符号维 N/);
});

test("约束描述披露矩阵收缩轴已绑定和值仍需确认的广播", () => {
  const source = graph([
    { id: "dot", op: "matmul", args: ["left", "right"] },
    { id: "sum", op: "add", args: ["dot", "bias"] },
  ], { value: "sum" }, {
    left: { dtype: "f32", shape: ["B", 2, "K"] },
    right: { dtype: "f32", shape: [3, 4] },
    bias: { dtype: "f32", shape: ["C", 1, 4] },
  });
  const contract = shapeContract(source, orderGraph(source));
  assert.deepEqual(contract.fixedSymbols, { K: 3 });
  assert.deepEqual(contract.outputs.value.shape, [null, 2, 4]);
  assert.deepEqual(contract.unresolved, [{ kind: "broadcast", node: "sum", left: "B", right: "C" }]);
  const inputs = {
    left: literal([2, 2, 3], Array(12).fill(1)),
    right: literal([3, 4], Array(12).fill(1)),
    bias: literal([3, 1, 4], Array(12).fill(0)),
  };
  assert.throws(() => bindGraph(source, inputs), /sum.*不可广播/);
  assert.deepEqual(bindGraph(source, { ...inputs, bias: literal([1, 1, 4], [0, 0, 0, 0]) })
    .specs.get("sum")?.shape, [2, 2, 4]);
});

test("符号后的显式冲突可在登记期发现", () => {
  const declaration = graph([
    { id: "shift", op: "add", args: ["x", "bias"] },
    { id: "dot", op: "matmul", args: ["x", "weights"] },
  ], { a: "shift", b: "dot" }, {
    x: { dtype: "f32", shape: [2, "Y"] },
    bias: { dtype: "f32", shape: [5] },
    weights: { dtype: "f32", shape: [3, 4] },
  });
  assert.throws(() => validateGraph(declaration), /shift.*3.*5/);
  declaration.inputs.bias.shape = [1];
  assert.ok(validateGraph(declaration));
  declaration.nodes[1].args = ["bias", "weights"];
  assert.throws(() => validateGraph(declaration), /至少需要两个轴/);
});

test("精度、参数、标量轴和轴排列采用明确合同", () => {
  const source = graph([{ id: "mul", op: "mul", args: ["a", "b"] }], { out: "mul" }, {
    a: { dtype: "f32", shape: ["N"] }, b: { dtype: "f64", shape: ["C"] },
  });
  assert.throws(() => validateGraph(source), code("DTYPE"));
  const scalar = { a: { dtype: "f64" as const, shape: [] } };
  assert.throws(() => validateGraph(graph([{ id: "s", op: "softmax", axis: 0, args: ["a"] }], { out: "s" }, scalar)),
    code("SHAPE"));
  assert.throws(() => validateGraph(graph([{ id: "t", op: "transpose", perm: [0, 0], args: ["a"] }], { out: "t" }, scalar)),
    /轴排列/);
  const invalid = { ...source, nodes: [{ id: "r", op: "relu", args: ["a"], axis: 0 }] };
  assert.throws(() => validateGraph(invalid), /未知字段 axis/);
});

test("输入边界约束覆盖未知名称、缺项、精度和有限数", () => {
  const sample = demo();
  assert.throws(() => bindGraph(sample.graph, {}), /缺少输入 features/);
  assert.throws(() => bindGraph(sample.graph, { ...sample.feed, extra: literal([], [0]) }), /未声明输入 extra/);
  assert.throws(() => bindGraph(sample.graph, { features: literal([2, 2], [1, 2, 3, 4], "f64") }), code("DTYPE"));
  assert.throws(() => readTensor(literal([], [Infinity]), "x"), code("FORMAT"));
  assert.throws(() => readTensor(literal([], [3.5e38]), "x"), code("DTYPE"));
  assert.throws(() => readTensor(literal([1025, 1025], []), "x"), code("SHAPE"));
  assert.throws(() => readTensor(literal([1], []), "x"), /需要 1 个元素/);
  assert.deepEqual(readTensor(literal([2], [-0, 0.1]), "x"), literal([2], [0, Math.fround(0.1)]));
  assert.equal(Object.is(readTensor(literal([], [-0]), "x").data[0], -0), false);
});

test("非法编解码键不可替代真正的输入或图值", () => {
  const sample = demo();
  const strange = JSON.parse('{"constructor":{"dtype":"f32","shape":[2,2],"data":[1,2,3,4]}}');
  assert.throws(() => bindGraph(sample.graph, strange), /名称不合法/);
  assert.throws(() => validateGraph({ ...sample.graph, schemaVersion: 2 }), /协议版本/);
  assert.throws(() => validateGraph({ ...sample.graph, outputs: {} }), /至少一个输出/);
  assert.throws(() => bindGraph(new Date(), {}), /普通对象/);
  assert.throws(() => readTensor(literal([1, 0], []), "x"), code("FORMAT"));
});
