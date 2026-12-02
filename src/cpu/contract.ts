import { BoundNode } from "../graph/bind.js";
import { axisLayout, AxisLayout, matrixLayout, MatrixLayout, pointLayout, PointLayout, transposeStrides } from "./layout.js";
import { byteWidth, count } from "../graph/tensor.js";
import { packedElements } from "./packed.js";

export type KernelPolicy = "auto" | "scalar" | "tiled" | "packed";

export type KernelCall =
  | { kind: "point-strided" | "point-dense"; layout: PointLayout }
  | { kind: "matmul-scalar" | "matmul-tiled" | "matmul-packed"; layout: MatrixLayout }
  | { kind: "reduce-axis" | "softmax-axis"; layout: AxisLayout }
  | { kind: "relu-dense" }
  | { kind: "transpose-copy"; strides: number[] };

export type Kernel = KernelCall["kind"];

export function prepareKernel(bound: BoundNode, policy: KernelPolicy): KernelCall {
  switch (bound.node.op) {
    case "add":
    case "mul": {
      const layout = pointLayout(bound);
      return { kind: layout.contiguous && policy !== "scalar" ? "point-dense" : "point-strided", layout };
    }
    case "matmul": {
      const layout = matrixLayout(bound);
      if (policy === "packed" || policy === "auto" && layout.m >= 8 && layout.n >= 8 && layout.k >= 16) {
        return { kind: "matmul-packed", layout };
      }
      return { kind: policy === "tiled" ? "matmul-tiled" : "matmul-scalar", layout };
    }
    case "relu":
      return { kind: "relu-dense" };
    case "sum":
    case "mean":
      return { kind: "reduce-axis", layout: axisLayout(bound.inputs[0].shape, bound.node.axis) };
    case "softmax":
      return { kind: "softmax-axis", layout: axisLayout(bound.inputs[0].shape, bound.node.axis) };
    case "transpose":
      return { kind: "transpose-copy", strides: transposeStrides(bound.inputs[0].shape, bound.node.perm) };
  }
}

export function kernelCost(bound: BoundNode, call: KernelCall): { scratchBytes: number; visits: number } {
  const items = count(bound.output.shape);
  switch (call.kind) {
    case "matmul-packed": {
      const { blocks, k, n } = call.layout;
      return {
        scratchBytes: packedElements(call.layout) * byteWidth(bound.output.dtype),
        visits: (items + count(blocks) * n) * k,
      };
    }
    case "matmul-scalar":
    case "matmul-tiled":
      return { scratchBytes: 0, visits: items * call.layout.k };
    case "softmax-axis":
      return { scratchBytes: 0, visits: items * 3 };
    case "reduce-axis":
      return { scratchBytes: 0, visits: count(bound.inputs[0].shape) * (bound.node.op === "mean" ? 2 : 1) };
    default:
      return { scratchBytes: 0, visits: items };
  }
}
