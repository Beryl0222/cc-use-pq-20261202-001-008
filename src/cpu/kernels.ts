import { BoundNode } from "../graph/bind.js";
import { count, DType, round, Storage } from "../graph/tensor.js";
import { WorkbenchError } from "../graph/wire.js";
import { AxisLayout, MatrixLayout, offset, PointLayout } from "./layout.js";
import { KernelCall } from "./contract.js";
import { packedMatmul } from "./packed.js";

type Write = (index: number, value: number) => void;

function writer(target: Storage, dtype: DType, id: string): Write {
  return (index, number) => {
    const value = round(number, dtype);
    if (!Number.isFinite(value)) {
      throw new WorkbenchError("NUMERIC", `${id} 在位置 ${index} 产生超出 ${dtype} 的数值`, { node: id, index });
    }
    target[index] = value;
  };
}

function point(a: Storage, b: Storage, size: number, layout: PointLayout,
  dense: boolean, multiply: boolean, write: Write): void {
  for (let i = 0; i < size; i++) {
    const left = a[dense ? i : offset(i, layout.shape, layout.left)];
    const right = b[dense ? i : offset(i, layout.shape, layout.right)];
    write(i, multiply ? left * right : left + right);
  }
}

function matmul(a: Storage, b: Storage, layout: MatrixLayout, tile: number, write: Write): number {
  const { blocks, m, n, k } = layout;
  const batches = count(blocks);
  let visits = 0;
  for (let batch = 0; batch < batches; batch++) {
    const left = offset(batch, blocks, layout.left);
    const right = offset(batch, blocks, layout.right);
    const destination = batch * m * n;
    for (let firstRow = 0; firstRow < m; firstRow += tile) {
      const lastRow = Math.min(m, firstRow + tile);
      for (let firstColumn = 0; firstColumn < n; firstColumn += tile) {
        const lastColumn = Math.min(n, firstColumn + tile);
        for (let i = firstRow; i < lastRow; i++) {
          for (let j = firstColumn; j < lastColumn; j++) {
            let sum = 0;
            for (let p = 0; p < k; p++) {
              sum += a[left + i * k + p] * b[right + p * n + j];
            }
            write(destination + i * n + j, sum);
            visits += k;
          }
        }
      }
    }
  }
  return visits;
}

function reduce(data: Storage, layout: AxisLayout, average: boolean, write: Write): number {
  const { outer, width, inner } = layout;
  let visits = 0;
  for (let before = 0; before < outer; before++) {
    for (let after = 0; after < inner; after++) {
      const origin = before * width * inner + after;
      let scale = 1;
      if (average) {
        let largest = 0;
        for (let along = 0; along < width; along++) {
          largest = Math.max(largest, Math.abs(data[origin + along * inner]));
        }
        if (largest > Number.MAX_VALUE / width) scale = largest;
        visits += width;
      }
      let sum = 0;
      for (let along = 0; along < width; along++) {
        sum += data[origin + along * inner] / scale;
      }
      write(before * inner + after, average ? sum / width * scale : sum);
      visits += width;
    }
  }
  return visits;
}

function softmax(data: Storage, layout: AxisLayout, write: Write): number {
  const { outer, width, inner } = layout;
  let visits = 0;
  for (let before = 0; before < outer; before++) {
    for (let after = 0; after < inner; after++) {
      const origin = before * width * inner + after;
      let max = -Infinity;
      for (let along = 0; along < width; along++) {
        max = Math.max(max, data[origin + along * inner]);
      }
      let sum = 0;
      for (let along = 0; along < width; along++) {
        sum += Math.exp(data[origin + along * inner] - max);
      }
      for (let along = 0; along < width; along++) {
        const index = origin + along * inner;
        write(index, Math.exp(data[index] - max) / sum);
      }
      visits += width * 3;
    }
  }
  return visits;
}

export function applyKernel(bound: BoundNode, call: KernelCall, inputs: Storage[], target: Storage,
  scratch: ArrayBuffer): number {
  const [a, b] = inputs;
  const { node, output } = bound;
  const write = writer(target, output.dtype, node.id);
  switch (call.kind) {
    case "point-dense":
    case "point-strided":
      point(a, b, target.length, call.layout, call.kind === "point-dense", node.op === "mul", write);
      return target.length;
    case "matmul-scalar":
      return matmul(a, b, call.layout, 1, write);
    case "matmul-tiled":
      return matmul(a, b, call.layout, 16, write);
    case "matmul-packed":
      return packedMatmul(a, b, output.dtype, call.layout, scratch, write);
    case "reduce-axis":
      return reduce(a, call.layout, node.op === "mean", write);
    case "softmax-axis":
      return softmax(a, call.layout, write);
    case "relu-dense":
      for (let i = 0; i < a.length; i++) write(i, Math.max(0, a[i]));
      return a.length;
    case "transpose-copy":
      for (let i = 0; i < target.length; i++) {
        write(i, a[offset(i, output.shape, call.strides)]);
      }
      return target.length;
  }
}
