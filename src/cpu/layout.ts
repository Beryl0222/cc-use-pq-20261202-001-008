import { BoundNode } from "../graph/bind.js";
import { axisIndex, broadcastStrides, count, strides } from "../graph/tensor.js";

export interface PointLayout {
  shape: number[];
  left: number[];
  right: number[];
  contiguous: boolean;
}

export interface MatrixLayout {
  blocks: number[];
  m: number;
  n: number;
  k: number;
  left: number[];
  right: number[];
}

export interface AxisLayout {
  outer: number;
  width: number;
  inner: number;
}

export function pointLayout(value: BoundNode): PointLayout {
  const shape = value.output.shape;
  const [a, b] = value.inputs;
  const left = broadcastStrides(a.shape, shape);
  const right = broadcastStrides(b.shape, shape);
  const contiguous = shape.every((dim, i) => dim === 1 || left[i] !== 0 && right[i] !== 0);
  return { shape, left, right, contiguous };
}

export function matrixLayout(value: BoundNode): MatrixLayout {
  const [a, b] = value.inputs;
  const blocks = value.output.shape.slice(0, -2);
  const m = a.shape.at(-2)!;
  const k = a.shape.at(-1)!;
  const n = b.shape.at(-1)!;
  return {
    blocks, m, n, k,
    left: broadcastStrides(a.shape.slice(0, -2), blocks).map(step => step * m * k),
    right: broadcastStrides(b.shape.slice(0, -2), blocks).map(step => step * k * n),
  };
}

export function axisLayout(shape: readonly number[], axis: number): AxisLayout {
  const index = axisIndex(axis, shape.length);
  return { outer: count(shape.slice(0, index)), width: shape[index], inner: count(shape.slice(index + 1)) };
}

export function transposeStrides(input: readonly number[], perm: readonly number[]): number[] {
  const dense = strides(input);
  return perm.map(axis => dense[axis]);
}

export function offset(flat: number, shape: readonly number[], step: readonly number[]): number {
  let value = 0;
  for (let axis = shape.length - 1; axis >= 0; axis--) {
    value += (flat % shape[axis]) * step[axis];
    flat = Math.floor(flat / shape[axis]);
  }
  return value;
}
