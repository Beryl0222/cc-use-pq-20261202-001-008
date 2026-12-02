import { byteWidth, count, DType, Storage } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { MatrixLayout, offset } from "./layout.js";

const COLUMN_TILE = 16;

export function packedElements(layout: MatrixLayout): number {
  return layout.k * Math.min(layout.n, COLUMN_TILE);
}

export function packedMatmul(a: Storage, b: Storage, dtype: DType, layout: MatrixLayout, scratch: ArrayBuffer,
  write: (index: number, value: number) => void): number {
  const { blocks, m, n, k } = layout;
  const capacity = packedElements(layout);
  demand(capacity * byteWidth(dtype) <= scratch.byteLength, "PLAN", "矩阵打包所需的暂存区不足");
  const packed = dtype === "f32" ? new Float32Array(scratch, 0, capacity) : new Float64Array(scratch, 0, capacity);
  const batches = count(blocks);
  let visits = 0;
  for (let batch = 0; batch < batches; batch++) {
    const left = offset(batch, blocks, layout.left);
    const right = offset(batch, blocks, layout.right);
    const output = batch * m * n;
    for (let first = 0; first < n; first += COLUMN_TILE) {
      const columns = Math.min(n - first, COLUMN_TILE);
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < columns; j++) {
          packed[j * k + p] = b[right + p * n + first + j];
        }
      }
      visits += columns * k;
      for (let i = 0; i < m; i++) {
        const row = left + i * k;
        for (let j = 0; j < columns; j++) {
          let total = 0;
          for (let p = 0; p < k; p++) {
            total += a[row + p] * packed[j * k + p];
          }
          write(output + i * n + first + j, total);
        }
        visits += columns * k;
      }
    }
  }
  return visits;
}
