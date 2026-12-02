import { Graph, Node } from "./contract.js";
import { axisIndex, MAX_ELEMENTS } from "./tensor.js";
import { demand, WorkbenchError } from "./wire.js";

type Dimension = number | string | null;
type Shape = Dimension[];

export interface Constraint {
  node: string;
  left: Dimension;
  right: Dimension;
  kind: "equal" | "broadcast";
}

export interface ShapeContract {
  outputs: Record<string, { dtype: "f32" | "f64"; shape: Shape }>;
  fixedSymbols: Record<string, number>;
  unresolved: Constraint[];
}

class Dimensions {
  private readonly equivalences = new Map<string, number | string>();
  readonly constraints: Constraint[] = [];

  resolve(dim: Dimension): Dimension {
    if (typeof dim !== "string") return dim;
    const alias = this.equivalences.get(dim);
    return alias === undefined ? dim : this.resolve(alias);
  }

  requireEqual(left: Dimension, right: Dimension, node: string): Dimension {
    const a = this.resolve(left);
    const b = this.resolve(right);
    if (a === b) return a;
    if (a === null || b === null) {
      this.constraints.push({ kind: "equal", node, left: a, right: b });
      return a ?? b;
    }
    if (typeof a === "string") {
      this.equivalences.set(a, b);
    } else if (typeof b === "string") {
      this.equivalences.set(b, a);
    } else {
      demand(false, "SHAPE", `收缩维 ${a} 与 ${b} 不一致`);
    }
    return this.resolve(a);
  }

  broadcast(a: Shape, b: Shape, node: string): Shape {
    const rank = Math.max(a.length, b.length);
    const result: Shape = [];
    for (let i = 0; i < rank; i++) {
      const left = i < rank - a.length ? 1 : a[i - rank + a.length];
      const right = i < rank - b.length ? 1 : b[i - rank + b.length];
      const x = this.resolve(left);
      const y = this.resolve(right);
      if (x === 1 || x === y) {
        result.push(y);
      } else if (y === 1) {
        result.push(x);
      } else {
        this.constraints.push({ kind: "broadcast", node, left, right });
        result.push(typeof x === "number" ? x : typeof y === "number" ? y : null);
      }
    }
    return result;
  }

  close(): Constraint[] {
    const unresolved: Constraint[] = [];
    for (const constraint of this.constraints) {
      const left = this.resolve(constraint.left);
      const right = this.resolve(constraint.right);
      if (typeof left === "number" && typeof right === "number") {
        demand(left === right || constraint.kind === "broadcast" && (left === 1 || right === 1), "SHAPE",
          `${constraint.node} 的维度 ${left} 和 ${right} 不满足 ${constraint.kind} 约束`);
      } else if (left === null || right === null || left !== right) {
        unresolved.push({ ...constraint, left, right });
      }
    }
    return unresolved;
  }
}

function infer(node: Node, a: Shape, b: Shape, dims: Dimensions): Shape {
  switch (node.op) {
    case "add":
    case "mul":
      return dims.broadcast(a, b, node.id);
    case "matmul":
      demand(a.length >= 2 && b.length >= 2, "SHAPE", "矩阵乘至少需要两个轴");
      dims.requireEqual(a.at(-1)!, b.at(-2)!, node.id);
      return [...dims.broadcast(a.slice(0, -2), b.slice(0, -2), node.id), a.at(-2)!, b.at(-1)!];
    case "sum":
    case "mean": {
      const axis = axisIndex(node.axis, a.length);
      return node.keepDims ? a.map((d, i) => i === axis ? 1 : d) : a.filter((_, i) => i !== axis);
    }
    case "softmax":
      axisIndex(node.axis, a.length);
      return a;
    case "transpose":
      demand(node.perm.length === a.length, "SHAPE", "轴排列长度与张量的秩不一致");
      return node.perm.map(axis => a[axis]);
    case "relu":
      return a;
  }
}

export function shapeContract(graph: Graph, order: Node[]): ShapeContract {
  const dims = new Dimensions();
  const specs = new Map(Object.entries({ ...graph.inputs, ...graph.constants }));
  const symbols = new Set<string>();
  for (const { shape } of Object.values(graph.inputs)) {
    for (const dim of shape) {
      if (typeof dim === "string") symbols.add(dim);
    }
  }
  const shapes = new Map<string, Shape>();
  for (const [id, { shape }] of specs) shapes.set(id, shape);
  for (const node of order) {
    const [left, right] = node.args;
    const dtype = specs.get(left)!.dtype;
    demand(node.args.every(id => specs.get(id)!.dtype === dtype), "DTYPE", `${node.id} 的输入精度不一致`);
    try {
      const shape = infer(node, shapes.get(left)!, shapes.get(right) ?? [], dims);
      shapes.set(node.id, shape);
      specs.set(node.id, { dtype, shape: [] });
    } catch (error) {
      if (!(error instanceof WorkbenchError)) throw error;
      throw new WorkbenchError(error.code, `${node.id} (${node.op})：${error.message}`);
    }
  }
  const unresolved = dims.close();
  for (const [id, shape] of shapes) {
    const lowerBound = shape.reduce<number>((size, dim) => {
      const resolved = dims.resolve(dim);
      return size * (typeof resolved === "number" ? resolved : 1);
    }, 1);
    demand(lowerBound <= MAX_ELEMENTS, "SHAPE", `${id} 的最小尺寸已超过张量上限`);
  }
  const fixedSymbols: Record<string, number> = {};
  for (const symbol of [...symbols].sort()) {
    const resolved = dims.resolve(symbol);
    if (typeof resolved === "number") fixedSymbols[symbol] = resolved;
  }
  const outputs = Object.fromEntries(Object.entries(graph.outputs).map(([name, id]) => [name, {
    dtype: specs.get(id)!.dtype, shape: shapes.get(id)!.map(dim => dims.resolve(dim)),
  }]));
  return { outputs, fixedSymbols, unresolved };
}
