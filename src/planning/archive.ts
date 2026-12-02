import { KernelCall } from "../cpu/contract.js";
import { byteWidth, DTYPES, MAX_ELEMENTS, MAX_RANK, TensorSpec } from "../graph/tensor.js";
import { array, demand, fields, identifier, integer, named, option } from "../graph/wire.js";
import { digestId } from "../ledger/digest.js";
import { ENGINE, MAX_BYTES, MAX_EXPORTED_ELEMENTS, MAX_VISITS, Plan, readConfiguration, Slot, Step } from "./plan.js";

function names(value: unknown, path: string, maximum: number): string[] {
  return array(value, path, maximum).map((entry, i) => identifier(entry, `${path}[${i}]`));
}

function integers(value: unknown, path: string, lower: number): number[] {
  return array(value, path, MAX_RANK).map((entry, i) => integer(entry, `${path}[${i}]`, lower, MAX_ELEMENTS));
}

function tensorSpec(value: unknown, path: string): TensorSpec {
  const raw = fields(value, path, ["dtype", "shape"]);
  const shape = integers(raw.shape, path + ".shape", 1);
  demand(shape.reduce((size, dim) => size * dim, 1) <= MAX_ELEMENTS, "CORRUPT", `${path} 的张量过大`);
  return { dtype: option(raw.dtype, path + ".dtype", DTYPES), shape };
}

function readCall(value: unknown, path: string): KernelCall {
  const raw = fields(value, path, ["kind"], ["layout", "strides"]);
  switch (raw.kind) {
    case "point-dense":
    case "point-strided": {
      const data = fields(raw.layout, path + ".layout", ["shape", "left", "right", "contiguous"]);
      const shape = integers(data.shape, path + ".shape", 1);
      const left = integers(data.left, path + ".left", 0);
      const right = integers(data.right, path + ".right", 0);
      demand(typeof data.contiguous === "boolean" && left.length === right.length && left.length === shape.length,
        "CORRUPT", `${path} 的点算布局不完整`);
      return { kind: raw.kind, layout: { shape, left, right, contiguous: data.contiguous } };
    }
    case "matmul-scalar":
    case "matmul-tiled":
    case "matmul-packed": {
      const data = fields(raw.layout, path + ".layout", ["blocks", "m", "n", "k", "left", "right"]);
      const blocks = integers(data.blocks, path + ".blocks", 1);
      const left = integers(data.left, path + ".left", 0);
      const right = integers(data.right, path + ".right", 0);
      demand(left.length === right.length && right.length === blocks.length, "CORRUPT", `${path} 的矩阵批轴布局不完整`);
      return { kind: raw.kind, layout: {
        blocks, left, right,
        m: integer(data.m, path + ".m", 1, MAX_ELEMENTS),
        n: integer(data.n, path + ".n", 1, MAX_ELEMENTS),
        k: integer(data.k, path + ".k", 1, MAX_ELEMENTS),
      } };
    }
    case "reduce-axis":
    case "softmax-axis": {
      const data = fields(raw.layout, path + ".layout", ["outer", "width", "inner"]);
      return { kind: raw.kind, layout: {
        outer: integer(data.outer, path + ".outer", 1, MAX_ELEMENTS),
        width: integer(data.width, path + ".width", 1, MAX_ELEMENTS),
        inner: integer(data.inner, path + ".inner", 1, MAX_ELEMENTS),
      } };
    }
    case "transpose-copy":
      return { kind: raw.kind, strides: integers(raw.strides, path + ".strides", 1) };
    case "relu-dense":
      return { kind: raw.kind };
    default:
      demand(false, "CORRUPT", `${path} 含该引擎版本未知的内核`);
  }
}

function readSlot(value: unknown, index: number): Slot {
  const path = `slots[${index}]`;
  const raw = fields(value, path, ["id", "dtype", "elements"]);
  demand(raw.id === index, "CORRUPT", "槽序号与保存顺序不符");
  return {
    id: index,
    dtype: option(raw.dtype, path + ".dtype", DTYPES),
    elements: integer(raw.elements, path + ".elements", 1, MAX_ELEMENTS),
  };
}

function readStep(value: unknown, index: number): Step {
  const path = `steps[${index}]`;
  const raw = fields(value, path, ["id", "call", "slot", "spec", "args", "release", "visits", "scratchBytes"]);
  const args = names(raw.args, path + ".args", 2);
  const release = names(raw.release, path + ".release", 2);
  demand(args.length > 0 && release.every(entry => args.includes(entry)) && new Set(release).size === release.length,
    "CORRUPT", `${path} 的输入与释放列表不一致`);
  return {
    id: identifier(raw.id, path + ".id"), call: readCall(raw.call, path + ".call"),
    slot: integer(raw.slot, path + ".slot", 0, 255),
    spec: tensorSpec(raw.spec, path + ".spec"), args, release,
    visits: integer(raw.visits, path + ".visits", 1, MAX_VISITS),
    scratchBytes: integer(raw.scratchBytes, path + ".scratchBytes", 0, MAX_BYTES),
  };
}

export function readPlan(value: unknown): Omit<Plan, "id"> {
  const raw = fields(value, "plan", [
    "engine", "graphHash", "inputSpecs", "outputs", "config", "strategy", "sources", "steps", "slots", "pruned",
    "sourceBytes", "slotBytes", "scratchBytes", "requiredBytes", "logicalPeakBytes", "estimatedVisits", "outputElements",
  ]);
  demand(raw.engine === ENGINE, "INCOMPATIBLE", "计划记录的引擎格式不受支持");
  const steps = array(raw.steps, "steps", 256).map(readStep);
  const slots = array(raw.slots, "slots", 256).map(readSlot);
  const config = readConfiguration(raw.config);
  const sourceBytes = integer(raw.sourceBytes, "sourceBytes", 0, MAX_BYTES);
  const slotBytes = integer(raw.slotBytes, "slotBytes", 0, MAX_BYTES);
  const scratchBytes = integer(raw.scratchBytes, "scratchBytes", 0, MAX_BYTES);
  const requiredBytes = integer(raw.requiredBytes, "requiredBytes", 1, MAX_BYTES);
  const logicalPeakBytes = integer(raw.logicalPeakBytes, "logicalPeakBytes", 1, requiredBytes);
  const estimatedVisits = integer(raw.estimatedVisits, "estimatedVisits", 0, MAX_VISITS);
  demand(requiredBytes === sourceBytes + slotBytes + scratchBytes && requiredBytes <= config.budgetBytes
    && slotBytes === slots.reduce((total, slot) => total + slot.elements * byteWidth(slot.dtype), 0)
    && scratchBytes === steps.reduce((max, step) => Math.max(max, step.scratchBytes), 0)
    && estimatedVisits === steps.reduce((total, step) => total + step.visits, 0),
  "CORRUPT", "计划归档的资源合计不符");
  const strategy = option(raw.strategy, "strategy", ["fresh", "reuse"]);
  demand((config.buffers === "auto" || config.buffers === strategy)
    && (strategy !== "fresh" || steps.length === slots.length && new Set(steps.map(step => step.slot)).size === slots.length),
  "CORRUPT", "计划归档的缓冲策略不符");
  demand(steps.every(step => step.slot < slots.length && slots[step.slot].dtype === step.spec.dtype),
    "CORRUPT", "计划归档的步骤槽与精度不符");
  const outputs = named(raw.outputs, "outputs", identifier);
  demand(Object.keys(outputs).length > 0, "CORRUPT", "计划归档缺少输出");
  return {
    engine: ENGINE, graphHash: digestId(raw.graphHash, "graphHash"),
    inputSpecs: named(raw.inputSpecs, "inputSpecs", tensorSpec), outputs, config, strategy,
    sources: names(raw.sources, "sources", 256), steps, slots, pruned: names(raw.pruned, "pruned", 256),
    sourceBytes, slotBytes, scratchBytes, requiredBytes, logicalPeakBytes, estimatedVisits,
    outputElements: integer(raw.outputElements, "outputElements", 1, MAX_EXPORTED_ELEMENTS),
  };
}
