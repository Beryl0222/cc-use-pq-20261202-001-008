import { array, demand, fields, identifier, integer, named, option } from "./wire.js";
import { InputSpec, MAX_RANK, readInputSpec, readTensor, TensorLiteral } from "./tensor.js";

export const OPS = ["add", "mul", "relu", "matmul", "sum", "mean", "softmax", "transpose"] as const;
export type Op = typeof OPS[number];
export type Node =
  | { id: string; op: "add" | "mul" | "matmul" | "relu"; args: string[] }
  | { id: string; op: "sum" | "mean"; args: string[]; axis: number; keepDims: boolean }
  | { id: string; op: "softmax"; args: string[]; axis: number }
  | { id: string; op: "transpose"; args: string[]; perm: number[] };

export interface Graph {
  schemaVersion: 1;
  id: string;
  version: string;
  inputs: Record<string, InputSpec>;
  constants: Record<string, TensorLiteral>;
  nodes: Node[];
  outputs: Record<string, string>;
}

function readNode(value: unknown, index: number): Node {
  const path = `nodes[${index}]`;
  const raw = fields(value, path, ["id", "op", "args"], ["axis", "keepDims", "perm"]);
  const id = identifier(raw.id, `${path}.id`);
  const op = option(raw.op, `${path}.op`, OPS);
  const binary = op === "matmul" || op === "add" || op === "mul";
  const args = array(raw.args, `${path}.args`, 2).map(arg => identifier(arg, `${path}.args`));
  demand(args.length === (binary ? 2 : 1), "GRAPH", `${id} 的输入数量与 ${op} 不符`);
  switch (op) {
    case "sum":
    case "mean":
      fields(raw, path, ["id", "op", "args", "axis"], ["keepDims"]);
      demand(raw.keepDims === undefined || typeof raw.keepDims === "boolean", "FORMAT", `${path}.keepDims 应为布尔值`);
      return { id, op, args, axis: integer(raw.axis, `${path}.axis`, -MAX_RANK, MAX_RANK - 1), keepDims: raw.keepDims ?? false };
    case "softmax":
      fields(raw, path, ["id", "op", "args", "axis"]);
      return { id, op, args, axis: integer(raw.axis, `${path}.axis`, -MAX_RANK, MAX_RANK - 1) };
    case "transpose": {
      fields(raw, path, ["id", "op", "args", "perm"]);
      const perm = array(raw.perm, `${path}.perm`, MAX_RANK)
        .map(dim => integer(dim, `${path}.perm`, 0, MAX_RANK - 1));
      demand(perm.every(dim => dim < perm.length) && new Set(perm).size === perm.length,
        "SHAPE", `${id} 的轴排列无效`);
      return { id, op, args, perm };
    }
    default:
      fields(raw, path, ["id", "op", "args"]);
      return { id, op, args };
  }
}

export function readGraph(value: unknown): Graph {
  const raw = fields(value, "graph", ["schemaVersion", "id", "version", "inputs", "constants", "nodes", "outputs"]);
  demand(raw.schemaVersion === 1, "FORMAT", "图协议版本不受支持");
  const inputs = named(raw.inputs, "inputs", readInputSpec);
  const constants = named(raw.constants, "constants", readTensor);
  const nodes = array(raw.nodes, "nodes", 256).map(readNode);
  const outputs = named(raw.outputs, "outputs", identifier);
  demand(Object.keys(outputs).length > 0, "GRAPH", "图必须声明至少一个输出");
  return {
    schemaVersion: 1,
    id: identifier(raw.id, "graph.id"),
    version: identifier(raw.version, "graph.version"),
    inputs,
    constants,
    nodes,
    outputs,
  };
}

export function orderGraph(graph: Graph): Node[] {
  const roots = new Set([...Object.keys(graph.inputs), ...Object.keys(graph.constants)]);
  demand(roots.size === Object.keys(graph.inputs).length + Object.keys(graph.constants).length,
    "GRAPH", "输入与常量的名称冲突");
  const nodes = new Map<string, Node>();
  for (const node of graph.nodes) {
    demand(!roots.has(node.id) && !nodes.has(node.id), "GRAPH", `重复的图值 ${node.id}`);
    nodes.set(node.id, node);
  }
  const ordered: Node[] = [];
  const visiting = new Set<string>();
  const finished = new Set<string>();
  function visit(id: string, consumer: string): void {
    if (roots.has(id) || finished.has(id)) {
      return;
    }
    demand(!visiting.has(id), "GRAPH", `依赖环经过 ${[...visiting, id].join(" → ")}`);
    const node = nodes.get(id);
    demand(node, "GRAPH", `${consumer} 引用了不存在的图值 ${id}`);
    visiting.add(id);
    for (const arg of node.args) {
      visit(arg, node.id);
    }
    visiting.delete(id);
    finished.add(id);
    ordered.push(node);
  }
  for (const node of graph.nodes) {
    visit(node.id, node.id);
  }
  for (const [name, target] of Object.entries(graph.outputs)) {
    visit(target, `输出 ${name}`);
  }
  return ordered;
}
