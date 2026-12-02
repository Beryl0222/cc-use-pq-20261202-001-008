import { sameShape, TensorLiteral } from "../graph/tensor.js";
import { demand, fields, finite } from "../graph/wire.js";

export interface Tolerance {
  absolute: number;
  relative: number;
}
export interface Difference {
  name: string;
  length: number;
  failures: number;
  maxAbsolute: number | null;
  maxRelative: number | null;
  firstFailure: { index: number; actual: number; expected: number } | null;
}

export function readTolerance(value: unknown): Tolerance {
  const raw = fields(value, "tolerance", [], ["absolute", "relative"]);
  const absolute = finite(raw.absolute ?? 1e-7, "absolute");
  const relative = finite(raw.relative ?? 1e-6, "relative");
  demand(absolute >= 0 && relative >= 0 && relative <= 1, "FORMAT", "容差需要非负，且相对容差不能超过一");
  return { absolute, relative };
}

export function compare(actual: Record<string, TensorLiteral>, expected: Record<string, TensorLiteral>,
  tolerance: Tolerance): Difference[] {
  const names = Object.keys(expected).sort();
  demand(names.length === Object.keys(actual).length, "VERIFY", "候选与参考的输出名称数量不同");
  return names.map(name => {
    const a = actual[name];
    const e = expected[name];
    demand(Object.hasOwn(actual, name) && a.dtype === e.dtype && sameShape(a.shape, e.shape) && a.data.length === e.data.length,
      "VERIFY", `输出 ${name} 的精度、形状或长度不同`);
    let failures = 0;
    let maxAbsolute = 0;
    let maxRelative = 0;
    let firstFailure: Difference["firstFailure"] = null;
    for (const [index, wanted] of e.data.entries()) {
      const value = a.data[index];
      demand(Number.isFinite(wanted) && Number.isFinite(value), "VERIFY", `输出 ${name} 含有非有限数`);
      const absolute = Math.abs(value - wanted);
      const relative = absolute === 0 ? 0 : Math.abs(wanted) === 0 ? Infinity
        : Number.isFinite(absolute) ? absolute / Math.abs(wanted) : Math.abs(value / Math.abs(wanted) - Math.sign(wanted));
      maxAbsolute = Math.max(maxAbsolute, absolute);
      maxRelative = Math.max(maxRelative, relative);
      const within = Number.isFinite(absolute)
        ? absolute <= tolerance.absolute + tolerance.relative * Math.abs(wanted)
        : Math.abs(value / Number.MAX_VALUE - wanted / Number.MAX_VALUE)
          <= tolerance.absolute / Number.MAX_VALUE + tolerance.relative * (Math.abs(wanted) / Number.MAX_VALUE);
      if (!within) {
        failures++;
        firstFailure ??= { index, actual: value, expected: wanted };
      }
    }
    return {
      name, length: e.data.length, failures, firstFailure,
      maxAbsolute: Number.isFinite(maxAbsolute) ? maxAbsolute : null,
      maxRelative: Number.isFinite(maxRelative) ? maxRelative : null,
    };
  });
}
