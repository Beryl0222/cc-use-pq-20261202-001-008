import { BoundGraph, BoundNode } from "../graph/bind.js";
import { count, round, TensorLiteral } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";

function coordinate(index: number, shape: readonly number[]): number[] {
  const parts: number[] = [];
  for (let axis = shape.length - 1; axis >= 0; axis--) {
    parts.unshift(index % shape[axis]);
    index = Math.floor(index / shape[axis]);
  }
  return parts;
}

function at(tensor: TensorLiteral, parts: readonly number[]): number {
  const shift = parts.length - tensor.shape.length;
  let flat = 0;
  for (const [axis, width] of tensor.shape.entries()) {
    flat = flat * width + (width === 1 ? 0 : parts[axis + shift]);
  }
  return tensor.data[flat];
}

function evaluate(bound: BoundNode, operands: TensorLiteral[]): TensorLiteral {
  const [left, right] = operands;
  const { node, output } = bound;

  function axisValues(position: number[], axis: number, visit: (value: number) => void): void {
    const target = [...position];
    for (let i = 0; i < left.shape[axis]; i++) {
      target[axis] = i;
      visit(at(left, target));
    }
  }

  function element(index: number): number {
    const part = coordinate(index, output.shape);
    switch (node.op) {
      case "add":
        return at(left, part) + at(right, part);
      case "mul":
        return at(left, part) * at(right, part);
      case "relu":
        return Math.max(0, left.data[index]);
      case "transpose": {
        const source = Array<number>(part.length);
        for (const [axis, original] of node.perm.entries()) {
          source[original] = part[axis];
        }
        return at(left, source);
      }
      case "matmul": {
        const batch = part.slice(0, -2);
        const i = part.at(-2)!;
        const j = part.at(-1)!;
        let dot = 0;
        for (let k = 0; k < left.shape.at(-1)!; k++) {
          dot += at(left, [...batch, i, k]) * at(right, [...batch, k, j]);
        }
        return dot;
      }
      case "sum":
      case "mean": {
        const axis = node.axis >= 0 ? node.axis : left.shape.length + node.axis;
        if (!node.keepDims) {
          part.splice(axis, 0, 0);
        }
        const width = left.shape[axis];
        let scale = 1;
        if (node.op === "mean") {
          let largest = 0;
          axisValues(part, axis, value => { largest = Math.max(largest, Math.abs(value)); });
          if (largest > Number.MAX_VALUE / width) scale = largest;
        }
        let total = 0;
        axisValues(part, axis, value => { total += value / scale; });
        return node.op === "mean" ? total / width * scale : total;
      }
      case "softmax":
        throw new Error("softmax 使用独立切片路径");
    }
  }

  const size = count(output.shape);
  const data = Array<number>(size);
  if (node.op === "softmax") {
    const axis = node.axis >= 0 ? node.axis : left.shape.length + node.axis;
    const width = left.shape[axis];
    const step = left.shape.slice(axis + 1).reduce((a, b) => a * b, 1);
    for (let origin = 0; origin < size; origin++) {
      if (Math.floor(origin / step) % width !== 0) continue;
      const indices = Array.from({ length: width }, (_, item) => origin + item * step);
      const max = indices.reduce((result, i) => Math.max(result, left.data[i]), -Infinity);
      const numerator = indices.map(i => Math.exp(left.data[i] - max));
      const total = numerator.reduce((a, b) => a + b, 0);
      for (const [item, i] of indices.entries()) {
        data[i] = numerator[item] / total;
      }
    }
  } else {
    for (let i = 0; i < size; i++) data[i] = element(i);
  }
  for (let i = 0; i < data.length; i++) {
    data[i] = round(data[i], output.dtype);
    demand(Number.isFinite(data[i]), "NUMERIC", `参考路径的 ${node.id} 在位置 ${i} 溢出`);
  }
  return { dtype: output.dtype, shape: output.shape, data };
}

export function executeReference(bound: BoundGraph, active: ReadonlySet<string>): Record<string, TensorLiteral> {
  const values = new Map(bound.sources);
  for (const node of bound.nodes) {
    if (active.has(node.node.id)) {
      const operands = node.node.args.map(id => values.get(id)!);
      values.set(node.node.id, evaluate(node, operands));
    }
  }
  return Object.fromEntries(Object.entries(bound.graph.outputs).map(([name, id]) => {
    const tensor = values.get(id)!;
    return [name, { dtype: tensor.dtype, shape: [...tensor.shape], data: [...tensor.data] }];
  }));
}
