import { named, array, demand, fields, finite, identifier, integer, option, WorkbenchError } from "../graph/wire.js";
import { readTensor, TensorLiteral } from "../graph/tensor.js";
import { Kernel } from "../cpu/contract.js";
import { MAX_BYTES, MAX_VISITS } from "../planning/plan.js";
import { Execution, RuntimeStats, StepStats } from "../planning/run.js";
import { Difference, readTolerance, Tolerance } from "../workbench/compare.js";
import { digest, digestId } from "./digest.js";

export interface GraphRef {
  id: string;
  version: string;
}

export interface InputRevision {
  schemaVersion: 1;
  graph: GraphRef;
  graphHash: string;
  feed: Record<string, TensorLiteral>;
}

export interface RunEvidence extends Execution {
  schemaVersion: 1;
  engine: string;
  graph: GraphRef;
  graphHash: string;
  inputId: string;
  planId: string;
  outputsHash: string;
}

export interface CalibrationEvidence {
  schemaVersion: 1;
  engine: string;
  graphHash: string;
  inputId: string;
  planId: string;
  candidateHash: string;
  referenceHash: string;
  tolerance: Tolerance;
  passed: boolean;
  differences: Difference[];
}

const KERNELS: readonly Kernel[] = [
  "point-strided", "point-dense", "relu-dense", "matmul-scalar", "matmul-tiled",
  "matmul-packed", "reduce-axis", "softmax-axis", "transpose-copy",
];

export function graphRef(value: unknown): GraphRef {
  const raw = fields(value, "graph", ["id", "version"]);
  return { id: identifier(raw.id, "graph.id"), version: identifier(raw.version, "graph.version") };
}

function nonnegative(value: unknown, path: string): number {
  const number = finite(value, path);
  demand(number >= 0, "FORMAT", `${path} 必须为非负数`);
  return number;
}

function boolean(value: unknown, path: string): boolean {
  demand(typeof value === "boolean", "FORMAT", `${path} 应为布尔值`);
  return value;
}

function schema(version: unknown): 1 {
  demand(version === 1, "INCOMPATIBLE", "证据协议版本不受支持");
  return 1;
}

export function readInputRevision(value: unknown): InputRevision {
  const raw = fields(value, "input", ["schemaVersion", "graph", "graphHash", "feed"]);
  return {
    schemaVersion: schema(raw.schemaVersion),
    graph: graphRef(raw.graph),
    graphHash: digestId(raw.graphHash, "graphHash"),
    feed: named(raw.feed, "feed", readTensor),
  };
}

function readStep(value: unknown, i: number): StepStats {
  const path = `stats.steps[${i}]`;
  const raw = fields(value, path, ["id", "kernel", "slot", "occupiedBytes", "scratchBytes", "visits", "reused", "durationMs"]);
  return {
    id: identifier(raw.id, path + ".id"),
    kernel: option(raw.kernel, path + ".kernel", KERNELS),
    slot: integer(raw.slot, path + ".slot", 0, 255),
    occupiedBytes: integer(raw.occupiedBytes, path + ".occupiedBytes", 0, MAX_BYTES),
    scratchBytes: integer(raw.scratchBytes, path + ".scratchBytes", 0, MAX_BYTES),
    visits: integer(raw.visits, path + ".visits", 1, MAX_VISITS),
    reused: boolean(raw.reused, path + ".reused"),
    durationMs: nonnegative(raw.durationMs, path + ".durationMs"),
  };
}

function readStats(value: unknown): RuntimeStats {
  const raw = fields(value, "stats", [
    "requiredBytes", "sourceBytes", "slotBytes", "scratchBytes", "logicalPeakBytes", "retainedBytes",
    "reusedWrites", "visits", "kernels", "durationMs", "steps",
  ]);
  const kernels = named(raw.kernels, "stats.kernels", (entry, path) => integer(entry, path, 1, 256));
  for (const key of Object.keys(kernels)) option(key, "stats.kernels", KERNELS);
  return {
    requiredBytes: integer(raw.requiredBytes, "requiredBytes", 0, MAX_BYTES),
    sourceBytes: integer(raw.sourceBytes, "sourceBytes", 0, MAX_BYTES),
    slotBytes: integer(raw.slotBytes, "slotBytes", 0, MAX_BYTES),
    scratchBytes: integer(raw.scratchBytes, "scratchBytes", 0, MAX_BYTES),
    logicalPeakBytes: integer(raw.logicalPeakBytes, "logicalPeakBytes", 0, MAX_BYTES),
    retainedBytes: integer(raw.retainedBytes, "retainedBytes", 0, MAX_BYTES),
    reusedWrites: integer(raw.reusedWrites, "reusedWrites", 0, 256),
    visits: integer(raw.visits, "visits", 0, MAX_VISITS),
    durationMs: nonnegative(raw.durationMs, "durationMs"),
    steps: array(raw.steps, "stats.steps", 256).map(readStep),
    kernels,
  };
}

export function readRun(value: unknown): RunEvidence {
  const raw = fields(value, "run", [
    "schemaVersion", "engine", "graph", "graphHash", "inputId", "planId", "outputs", "stats", "outputsHash",
  ]);
  const outputs = named(raw.outputs, "outputs", readTensor);
  const outputsHash = digestId(raw.outputsHash, "outputsHash");
  demand(digest(outputs) === outputsHash, "CORRUPT", "运行证据的输出指纹不符");
  return {
    schemaVersion: schema(raw.schemaVersion),
    engine: identifier(raw.engine, "engine"),
    graph: graphRef(raw.graph),
    graphHash: digestId(raw.graphHash, "graphHash"),
    inputId: digestId(raw.inputId, "inputId"),
    planId: digestId(raw.planId, "planId"),
    stats: readStats(raw.stats),
    outputs,
    outputsHash,
  };
}

function readDifference(value: unknown, i: number): Difference {
  const path = `differences[${i}]`;
  const raw = fields(value, path, ["name", "length", "failures", "firstFailure", "maxAbsolute", "maxRelative"]);
  const length = integer(raw.length, path + ".length", 1, 2 ** 20);
  const failures = integer(raw.failures, path + ".failures", 0, length);
  let firstFailure: Difference["firstFailure"] = null;
  if (raw.firstFailure !== null) {
    const first = fields(raw.firstFailure, path + ".firstFailure", ["index", "actual", "expected"]);
    firstFailure = {
      index: integer(first.index, path + ".index", 0, length - 1),
      actual: finite(first.actual, path + ".actual"),
      expected: finite(first.expected, path + ".expected"),
    };
  }
  demand((failures === 0) === (firstFailure === null), "CORRUPT", "校准的失败数与首差证据不符");
  return {
    name: identifier(raw.name, path + ".name"), length, failures, firstFailure,
    maxAbsolute: raw.maxAbsolute === null ? null : nonnegative(raw.maxAbsolute, path + ".maxAbsolute"),
    maxRelative: raw.maxRelative === null ? null : nonnegative(raw.maxRelative, path + ".maxRelative"),
  };
}

export function readCalibration(value: unknown): CalibrationEvidence {
  const raw = fields(value, "calibration", [
    "schemaVersion", "engine", "graphHash", "inputId", "planId", "candidateHash", "referenceHash",
    "tolerance", "passed", "differences",
  ]);
  const differences = array(raw.differences, "differences", 128).map(readDifference);
  const passed = boolean(raw.passed, "passed");
  demand(differences.length > 0 && new Set(differences.map(difference => difference.name)).size === differences.length
    && passed === differences.every(difference => difference.failures === 0), "CORRUPT", "校准结果与逐输出证据不符");
  return {
    schemaVersion: schema(raw.schemaVersion),
    engine: identifier(raw.engine, "engine"),
    graphHash: digestId(raw.graphHash, "graphHash"),
    inputId: digestId(raw.inputId, "inputId"),
    planId: digestId(raw.planId, "planId"),
    candidateHash: digestId(raw.candidateHash, "candidateHash"),
    referenceHash: digestId(raw.referenceHash, "referenceHash"),
    tolerance: readTolerance(raw.tolerance),
    passed, differences,
  };
}

export function decodeEvidence<T>(raw: unknown, read: (value: unknown) => T): T {
  try {
    return read(raw);
  } catch (error) {
    if (error instanceof WorkbenchError && error.code !== "CORRUPT" && error.code !== "INCOMPATIBLE") {
      throw new WorkbenchError("CORRUPT", `归档内容无法读取：${error.message}`);
    }
    throw error;
  }
}
