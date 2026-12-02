import { Graph, Node, orderGraph, readGraph } from "./contract.js";
import { axisIndex, broadcast, count, InputSpec, readTensor, TensorLiteral, TensorSpec } from "./tensor.js";
import { demand, named, WorkbenchError } from "./wire.js";
import { shapeContract } from "./symbols.js";

export interface BoundNode {
  node: Node;
  inputs: TensorSpec[];
  output: TensorSpec;
}
export interface BoundGraph {
  graph: Graph;
  sources: Map<string, TensorLiteral>;
  nodes: BoundNode[];
  specs: Map<string, TensorSpec>;
}

function resolveNodes(order: Node[], specs: Map<string, TensorSpec>, visit: (node: BoundNode) => void): void {
  for (const node of order) {
    const inputs = node.args.map(id => specs.get(id));
    if (inputs.some(input => input === undefined)) {
      continue;
    }
    const inputSpecs = inputs as TensorSpec[];
    try {
      const output = infer(node, inputSpecs);
      specs.set(node.id, output);
      visit({ node, inputs: inputSpecs, output });
    } catch (error) {
      if (error instanceof WorkbenchError) {
        throw new WorkbenchError(error.code, `${node.id} (${node.op})：${error.message}`);
      }
      throw error;
    }
  }
}

export function validateGraph(value: unknown): Graph {
  const graph = readGraph(value);
  const order = orderGraph(graph);
  shapeContract(graph, order);
  return graph;
}

function checkInput(id: string, rule: InputSpec, tensor: TensorLiteral, symbols: Map<string, number>): void {
  demand(tensor.dtype === rule.dtype, "DTYPE", `输入 ${id} 需要 ${rule.dtype}`);
  demand(tensor.shape.length === rule.shape.length, "SHAPE", `输入 ${id} 的秩不符`);
  for (const [axis, dim] of rule.shape.entries()) {
    const actual = tensor.shape[axis];
    if (typeof dim === "number") {
      demand(actual === dim, "SHAPE", `输入 ${id} 的轴 ${axis} 应为 ${dim}，实际为 ${actual}`);
    } else {
      const previous = symbols.get(dim);
      demand(previous === undefined || previous === actual, "SHAPE",
        `输入 ${id} 的符号维 ${dim} 已绑定为 ${previous}，实际为 ${actual}`);
      symbols.set(dim, actual);
    }
  }
}

export function bindGraph(value: unknown, feed: unknown): BoundGraph {
  const graph = readGraph(value);
  const order = orderGraph(graph);
  const inputs = named(feed, "feed", readTensor);
  const symbols = new Map<string, number>();
  for (const id of Object.keys(inputs)) {
    demand(Object.hasOwn(graph.inputs, id), "INPUT", `未声明输入 ${id}`);
  }
  for (const [id, rule] of Object.entries(graph.inputs)) {
    demand(Object.hasOwn(inputs, id), "INPUT", `缺少输入 ${id}`);
    checkInput(id, rule, inputs[id], symbols);
  }
  const sources = new Map([...Object.entries(inputs), ...Object.entries(graph.constants)]);
  const specs = new Map<string, TensorSpec>(sources);
  const nodes: BoundNode[] = [];
  resolveNodes(order, specs, node => nodes.push(node));
  demand(nodes.length === order.length, "GRAPH", "部分图值无法推导");
  return { graph, sources, specs, nodes };
}

export function infer(node: Node, inputs: TensorSpec[]): TensorSpec {
  const [left, right] = inputs;
  demand(inputs.every(input => input.dtype === left.dtype), "DTYPE", "输入张量精度必须一致");
  const dtype = left.dtype;
  const shape = left.shape;
  let result: number[];
  switch (node.op) {
    case "add":
    case "mul":
      result = broadcast(shape, right.shape);
      break;
    case "matmul": {
      const other = right.shape;
      demand(shape.length >= 2 && other.length >= 2, "SHAPE", "矩阵乘至少需要两个轴");
      demand(shape.at(-1) === other.at(-2), "SHAPE", "矩阵乘的收缩维不一致");
      result = [...broadcast(shape.slice(0, -2), other.slice(0, -2)), shape.at(-2)!, other.at(-1)!];
      break;
    }
    case "sum":
    case "mean": {
      const axis = axisIndex(node.axis, shape.length);
      result = node.keepDims ? shape.map((dim, i) => i === axis ? 1 : dim) : shape.filter((_, i) => i !== axis);
      break;
    }
    case "softmax":
      axisIndex(node.axis, shape.length);
      result = [...shape];
      break;
    case "transpose":
      demand(node.perm.length === shape.length, "SHAPE", "轴排列长度与张量的秩不一致");
      result = node.perm.map(i => shape[i]);
      break;
    case "relu":
      result = [...shape];
      break;
  }
  count(result);
  return { dtype, shape: result };
}
