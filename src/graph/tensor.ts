import { array, demand, fields, finite, identifier, integer, option } from "./wire.js";

export type DType = "f32" | "f64";
export type Storage = Float32Array | Float64Array;
export interface TensorSpec {
  dtype: DType;
  shape: number[];
}
export interface TensorLiteral extends TensorSpec {
  data: number[];
}
export interface Tensor extends TensorSpec {
  data: Storage;
}
export interface InputSpec {
  dtype: DType;
  shape: (string | number)[];
}

export const MAX_RANK = 6;
export const MAX_ELEMENTS = 2 ** 20;
export const DTYPES = ["f32", "f64"] as const;

export function count(shape: readonly number[]): number {
  demand(shape.length <= MAX_RANK, "SHAPE", "张量维数超过上限");
  let size = 1;
  for (const dim of shape) {
    demand(Number.isInteger(dim) && dim > 0 && dim <= MAX_ELEMENTS, "SHAPE", "维度超出有效范围");
    size *= dim;
    demand(size <= MAX_ELEMENTS, "SHAPE", "张量元素超过上限");
  }
  return size;
}

export function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((dim, i) => dim === b[i]);
}

export function strides(shape: readonly number[]): number[] {
  const result = Array<number>(shape.length);
  let stride = 1;
  for (let dim = shape.length - 1; dim >= 0; dim--) {
    result[dim] = stride;
    stride *= shape[dim];
  }
  return result;
}

export function byteWidth(dtype: DType): number {
  return dtype === "f32" ? 4 : 8;
}

export function storage(dtype: DType, elements: number): Storage {
  return dtype === "f32" ? new Float32Array(elements) : new Float64Array(elements);
}

export function round(value: number, dtype: DType): number {
  const rounded = dtype === "f32" ? Math.fround(value) : value;
  return rounded === 0 ? 0 : rounded;
}

export function readInputSpec(value: unknown, path: string): InputSpec {
  const raw = fields(value, path, ["dtype", "shape"]);
  const dtype = option(raw.dtype, `${path}.dtype`, DTYPES);
  const shape = array(raw.shape, `${path}.shape`, MAX_RANK).map((dim, i) =>
    typeof dim === "string"
      ? identifier(dim, `${path}.shape[${i}]`)
      : integer(dim, `${path}.shape[${i}]`, 1, MAX_ELEMENTS));
  count(shape.map(dim => typeof dim === "number" ? dim : 1));
  return { dtype, shape };
}

export function readTensor(value: unknown, path: string): TensorLiteral {
  const raw = fields(value, path, ["dtype", "shape", "data"]);
  const dtype = option(raw.dtype, `${path}.dtype`, DTYPES);
  const shape = array(raw.shape, `${path}.shape`, MAX_RANK)
    .map((dim, i) => integer(dim, `${path}.shape[${i}]`, 1, MAX_ELEMENTS));
  const size = count(shape);
  const data = array(raw.data, `${path}.data`, size);
  demand(data.length === size, "SHAPE", `${path} 需要 ${size} 个元素`);
  for (let i = 0; i < data.length; i++) {
    const number = round(finite(data[i], `${path}.data[${i}]`), dtype);
    demand(Number.isFinite(number), "DTYPE", `${path}.data[${i}] 超出 ${dtype} 的范围`);
    data[i] = number;
  }
  return { dtype, shape, data: data as number[] };
}

export function materialize(value: TensorLiteral): Tensor {
  const data = storage(value.dtype, value.data.length);
  data.set(value.data);
  return { dtype: value.dtype, shape: value.shape, data };
}

export function serialize(value: Tensor): TensorLiteral {
  return { dtype: value.dtype, shape: [...value.shape], data: Array.from(value.data) };
}

export function broadcast(a: readonly number[], b: readonly number[]): number[] {
  const rank = Math.max(a.length, b.length);
  const shape = new Array<number>(rank);
  for (let i = 1; i <= rank; i++) {
    const left = a[a.length - i] ?? 1;
    const right = b[b.length - i] ?? 1;
    demand(left === right || left === 1 || right === 1, "SHAPE",
      `形状 [${a}] 与 [${b}] 在倒数第 ${i} 轴不可广播`);
    shape[rank - i] = Math.max(left, right);
  }
  count(shape);
  return shape;
}

export function broadcastStrides(input: readonly number[], result: readonly number[]): number[] {
  const dense = strides(input);
  const shift = result.length - input.length;
  return result.map((_, i) => i < shift || input[i - shift] === 1 ? 0 : dense[i - shift]);
}

export function axisIndex(axis: number, rank: number): number {
  const index = axis < 0 ? rank + axis : axis;
  demand(index >= 0 && index < rank, "SHAPE", `轴 ${axis} 超出 ${rank} 维张量范围`);
  return index;
}
