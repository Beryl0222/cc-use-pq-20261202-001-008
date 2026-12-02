import { performance } from "node:perf_hooks";
import { bindGraph, BoundGraph, validateGraph } from "../graph/bind.js";
import { Graph } from "../graph/contract.js";
import {
  byteWidth,
  count,
  DType,
  DTYPES,
  materialize,
  round,
  serialize,
  storage,
  Storage,
  strides as denseStrides,
  Tensor,
  TensorLiteral,
} from "../graph/tensor.js";
import { WorkbenchError, array, demand, integer, object, option } from "../graph/wire.js";
import { applyKernel } from "../cpu/kernels.js";
import { offset as strideOffset } from "../cpu/layout.js";
import { Plan, planGraph, readConfiguration } from "../planning/plan.js";
import { RuntimeStats, StepStats } from "../planning/run.js";

/**
 * 进程内张量借用（tensor borrow）。
 *
 * 宿主与工作台处于同一个 Node.js 进程时，输入不必再经 JSON 序列化：宿主直接交出
 * 自己拥有的 TypedArray 视图，用形状、偏移和各轴元素步长描述逻辑张量；输出也可以
 * 直接交付到宿主提供的 TypedArray 区域。所有内核都在工作台私有的缓冲中完成，整图
 * 成功后才做一次事务化交付，因此任何数值、预算或重叠冲突失败都不会改动宿主数据。
 */

export const DEFAULT_BORROW_BYTES = 32 * 2 ** 20;
export const MAX_BORROW_BYTES = 256 * 2 ** 20;

/** 宿主借出的视图描述。步长以元素为单位，与工作台内部的步长约定一致。 */
export interface BorrowView {
  dtype: DType;
  shape: number[];
  /** 宿主底层 TypedArray；其自身的 byteOffset 会被计入实际字节位置。 */
  data: Float32Array | Float64Array;
  /** 逻辑起点相对 `data[0]` 的元素偏移，默认 0。 */
  offset?: number;
  /** 各轴元素步长，默认按行主序稠密步长。切片、转置视图可显式给出。 */
  strides?: number[];
}

/** 宿主提供的输出交付区域；默认按输出合同的稠密行主序写入。 */
export interface BorrowTarget {
  /** 可省略，由图输出合同与 TypedArray 类型共同确定；给出时必须一致。 */
  dtype?: DType;
  data: Float32Array | Float64Array;
  offset?: number;
  strides?: number[];
}

/** 目标可以是完整描述，也可以直接是裸 TypedArray（形状由输出合同决定）。 */
export type BorrowTargetInput = BorrowTarget | Storage;

/** 借用办理请求。`borrows` 以图输入名为键，`targets` 以图输出名为键。 */
export interface BorrowRequest {
  /** 已登记输入标识（与 planId 配套，走已登记的图/计划）。 */
  inputId?: string;
  planId?: string;
  /** 或直接给完整图定义（也接受 {id, version} 登记引用，由 Workbench 解析）。 */
  graph?: unknown;
  config?: unknown;
  borrows: Record<string, BorrowView>;
  targets: Record<string, BorrowTargetInput>;
  /** 本次允许工作台额外新建缓冲、暂存与交付保留副本使用的张量字节额度。 */
  extraBytes?: number;
}

/** 解码器产出的请求，描述字段为未校验的宿主原始对象。 */
export interface ParsedBorrowRequest {
  inputId?: string;
  planId?: string;
  graph?: unknown;
  config?: unknown;
  borrows: Record<string, unknown>;
  targets: Record<string, unknown>;
  extraBytes: number;
}

export type BorrowMode = "direct" | "materialized";
export type CommitMode = "arena" | "reserve-copy" | "root-view";

export interface BorrowInputReport {
  name: string;
  dtype: DType;
  shape: number[];
  elements: number;
  /** 逻辑张量自身的字节数（宿主外部空间，不计入额度）。 */
  bytes: number;
  /** direct = 零拷贝直接借用宿主存储；materialized = 新建稠密副本后喂给内核。 */
  mode: BorrowMode | "unused";
  zeroCopy: boolean;
  /** 本次为该输入新建的缓冲字节（direct 时为 0）。 */
  chargedBytes: number;
  /** 没有直接借用/需要物化的原因；直接借用时为 null。 */
  reason: string | null;
}

export interface BorrowTargetReport {
  name: string;
  valueId: string;
  dtype: DType;
  shape: number[];
  elements: number;
  bytes: number;
  /** 交付方式：始终在整图成功后事务提交到宿主目标。 */
  commit: CommitMode;
  /** 目标与哪些借入输入共享底层字节范围。 */
  aliasedInputs: string[];
  /** 与哪些其他输出目标共享底层字节范围。 */
  overlappingTargets: string[];
  /** 重叠范围内的写入是否逐字节一致；无重叠时为 null。 */
  overlapConsistent: boolean | null;
  /** 因别名场景保留的交付副本字节。 */
  reserveBytes: number;
  reason: string | null;
}

export interface BorrowMemoryReport {
  /** 调用方给出的额外张量内存额度。 */
  allowanceBytes: number;
  /** 本次实际计入额度的新建张量字节。 */
  chargedBytes: number;
  headroomBytes: number;
  breakdown: {
    /** 图常量从 JSON 字面量物化的缓冲。 */
    constantsBytes: number;
    /** 非稠密借入视图的稠密物化副本。 */
    materializedInputsBytes: number;
    /** 计划缓冲槽（图中间值与结果）。 */
    slotsBytes: number;
    /** 内核复用暂存区（如矩阵打包）。 */
    scratchBytes: number;
    /** 为保证别名场景下交付正确而保留的结果副本。 */
    deliveryReserveBytes: number;
  };
  /** 宿主借用/目标空间的逻辑字节合计（外部空间，仅作观测，不占额度）。 */
  externalBytes: number;
}

export interface ByteOverlapEntry {
  targets: [string, string];
  intersectingBytes: number;
  consistent: boolean;
}

export interface InputTargetAliasEntry {
  input: string;
  target: string;
  intersectingBytes: number;
}

export interface SharedBufferGroup {
  bufferId: number;
  bufferBytes: number;
  views: Array<{ kind: "input" | "target"; name: string; logicalBytes: number }>;
}

export interface BorrowAliasReport {
  groups: SharedBufferGroup[];
  inputTargetAliases: InputTargetAliasEntry[];
  targetOverlaps: ByteOverlapEntry[];
  /** 同一底层缓冲但实际字节范围不相交的视图对——互不阻挡。 */
  disjointSharing: Array<{ views: [string, string] }>;
}

export interface BorrowRunResult {
  ok: true;
  kind: "tensor-borrow";
  /** 每个命名输出的交付回执。 */
  outputs: Record<string, BorrowTargetReport>;
  /** 每个借入输入的借用/物化报告。 */
  borrows: Record<string, BorrowInputReport>;
  memory: BorrowMemoryReport;
  aliases: BorrowAliasReport;
  /** 与 JSON `run` 同构的运行统计（内核、访问量、步骤耗时等）。 */
  stats: RuntimeStats;
  /** 便利字段：已交付结果的 JSON 同形值，供进程内断言与对照。 */
  values: Record<string, TensorLiteral>;
  /** 本次是否发生过额外物化。 */
  materialized: boolean;
  /** 物化/未直接交付的人类可读原因汇总。 */
  notes: string[];
}

/* ------------------------------------------------------------------ */
/* 视图解析与字节位置分析                                                */
/* ------------------------------------------------------------------ */

type Interval = [number, number];

interface ResolvedView {
  dtype: DType;
  shape: number[];
  strides: number[];
  /** 相对 base[0] 的元素偏移。 */
  offset: number;
  base: Storage;
  count: number;
  /** 每个逻辑平铺元素在 base 中的元素索引（含 offset 与步长）。 */
  positions: number[];
  /** 每个逻辑元素占用的绝对字节区间，合并后有序。 */
  intervals: Interval[];
  dense: boolean;
}

function typedArrayOf(value: unknown, path: string): Storage {
  demand(value instanceof Float32Array || value instanceof Float64Array, "FORMAT",
    `${path} 必须是 Float32Array 或 Float64Array`);
  return value as Storage;
}

/** 兼容宿主可能使用的 TypedArray 字段名。 */
function readDataField(raw: Record<string, unknown>, path: string): Storage | undefined {
  for (const key of ["data", "array", "typedArray", "view"]) {
    const candidate = raw[key];
    if (candidate instanceof Float32Array || candidate instanceof Float64Array) {
      return typedArrayOf(candidate, `${path}.${key}`);
    }
  }
  return undefined;
}

function readShape(value: unknown, path: string): number[] {
  const shape = array(value, path, 6).map((dim, i) => integer(dim, `${path}[${i}]`, 1, 1_048_576));
  count(shape);
  return shape;
}

function readStrides(value: unknown, path: string, rank: number): number[] {
  const raw = array(value, path, 6);
  demand(raw.length === rank, "SHAPE", `${path} 的步长数量应与秩 ${rank} 一致`);
  return raw.map((step, i) => integer(step, `${path}[${i}]`, -Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER));
}

function mergeIntervals(intervals: Interval[]): Interval[] {
  const sorted = intervals
    .filter(([start, end]) => end > start)
    .sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  const merged: Interval[] = [];
  for (const interval of sorted) {
    const last = merged[merged.length - 1];
    if (last && interval[0] <= last[1]) {
      if (interval[1] > last[1]) last[1] = interval[1];
    } else {
      merged.push([interval[0], interval[1]]);
    }
  }
  return merged;
}

function intersectionLength(a: readonly Interval[], b: readonly Interval[]): number {
  let total = 0;
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    const start = Math.max(a[i][0], b[j][0]);
    const end = Math.min(a[i][1], b[j][1]);
    if (start < end) total += end - start;
    if (a[i][1] < b[j][1]) i += 1;
    else j += 1;
  }
  return total;
}

function intersects(a: readonly Interval[], b: readonly Interval[]): boolean {
  return intersectionLength(a, b) > 0;
}

function isArrayBufferLike(value: unknown): value is ArrayBufferLike {
  return value !== null && typeof value === "object"
    && typeof (value as { byteLength?: unknown }).byteLength === "number";
}

/**
 * 把宿主描述解析为带实际字节位置的视图。expected 为图合同（数值形状、精度），
 * 传入时强制一致；直接给图的便捷路径可省略。
 */
export function resolveBorrowView(value: unknown, path: string,
  expected?: { dtype: DType; shape: readonly number[] }): ResolvedView {
  const raw = object(value, path);
  const dataField = readDataField(raw, path);
  const hasData = dataField !== undefined;
  const hasBuffer = !hasData && isArrayBufferLike(raw.buffer);
  demand(hasData || hasBuffer, "FORMAT", `${path} 需要提供 TypedArray 的 data（或 array/view），或 ArrayBuffer 的 buffer`);

  let base: Storage;
  let offsetElements = 0;
  if (hasData) {
    base = dataField!;
    offsetElements = raw.offset === undefined ? 0 : integer(raw.offset, `${path}.offset`, 0, Number.MAX_SAFE_INTEGER);
    demand(raw.byteOffset === undefined, "FORMAT",
      `${path} 以 TypedArray 给出时偏移请用元素字段 offset；byteOffset 只用于 buffer 形式`);
  } else {
    const buffer = raw.buffer as ArrayBufferLike;
    const dtypeHint: DType = raw.dtype === undefined ? "f32" : option(raw.dtype, `${path}.dtype`, DTYPES);
    base = dtypeHint === "f32" ? new Float32Array(buffer) : new Float64Array(buffer);
    const byteOffset = raw.byteOffset === undefined
      ? 0 : integer(raw.byteOffset, `${path}.byteOffset`, 0, Number.MAX_SAFE_INTEGER);
    const width = byteWidth(dtypeHint);
    demand(byteOffset % width === 0, "FORMAT", `${path}.byteOffset 必须按 ${width} 字节对齐`);
    offsetElements = byteOffset / width;
  }

  const inferredDtype: DType = base instanceof Float32Array ? "f32" : "f64";
  let dtype: DType;
  if (raw.dtype === undefined) {
    dtype = inferredDtype;
  } else {
    dtype = option(raw.dtype, `${path}.dtype`, DTYPES);
    demand(dtype === inferredDtype, "DTYPE", `${path}.dtype=${dtype} 与 TypedArray 的元素类型 ${inferredDtype} 不符`);
  }

  const shape = readShape(raw.shape ?? expected?.shape ?? undefined, `${path}.shape`);
  if (expected) {
    demand(dtype === expected.dtype, "DTYPE", `${path} 的精度 ${dtype} 与图合同要求的 ${expected.dtype} 不符`);
    demand(shape.length === expected.shape.length && shape.every((dim, i) => dim === expected.shape[i]),
      "SHAPE", `${path} 的逻辑形状 [${shape}] 与图合同 [${expected.shape}] 不符`);
  }
  const n = count(shape);

  let strides: number[];
  if (raw.strides !== undefined) {
    strides = readStrides(raw.strides, `${path}.strides`, shape.length);
  } else if (raw.byteStrides !== undefined) {
    const width = byteWidth(dtype);
    const byteSteps = readStrides(raw.byteStrides, `${path}.byteStrides`, shape.length);
    demand(byteSteps.every(step => step % width === 0), "FORMAT", `${path}.byteStrides 必须是元素宽度 ${width} 的整数倍`);
    strides = byteSteps.map(step => step / width);
  } else if (raw.stride !== undefined) {
    strides = readStrides(raw.stride, `${path}.stride`, shape.length);
  } else {
    strides = denseStrides(shape);
  }

  const width = byteWidth(dtype);
  const positions = new Array<number>(n);
  const rawIntervals: Interval[] = [];
  for (let flat = 0; flat < n; flat += 1) {
    const index = offsetElements + strideOffset(flat, shape, strides);
    demand(Number.isSafeInteger(index) && index >= 0 && index < base.length,
      "SHAPE", `${path} 的逻辑元素 ${flat} 访问到 TypedArray 索引 ${index}，超出长度 ${base.length}（形状 [${shape}]，偏移 ${offsetElements}，步长 [${strides}]）`);
    positions[flat] = index;
    const start = base.byteOffset + index * width;
    rawIntervals.push([start, start + width]);
  }
  const intervals = mergeIntervals(rawIntervals);
  const canonical = denseStrides(shape);
  const dense = strides.every((step, axis) => step === canonical[axis]);
  return { dtype, shape, strides, offset: offsetElements, base, count: n, positions, intervals, dense };
}

/** 目标视图额外要求：每个逻辑位置必须落到不同的宿主元素，避免目标自身重叠。 */
function resolveTarget(value: unknown, path: string,
  expected: { dtype: DType; shape: readonly number[] }): ResolvedView {
  // 目标形状由图输出合同决定，宿主可以直接交出裸 TypedArray 区域。
  const descriptor = value instanceof Float32Array || value instanceof Float64Array
    ? { data: value }
    : value;
  const view = resolveBorrowView(descriptor, path, expected);
  const unique = new Set(view.positions);
  demand(unique.size === view.count, "SHAPE",
    `${path} 的步长使多个输出逻辑元素写入同一个 TypedArray 位置，目标视图必须是可区分的`);
  return view;
}

/* ------------------------------------------------------------------ */
/* 请求解码                                                             */
/* ------------------------------------------------------------------ */

const NAME_PATTERN = /^[A-Za-z][A-Za-z0-9_-]{0,47}$/;
const FORBIDDEN_NAMES = new Set(["constructor", "prototype", "__proto__"]);

function checkMapKeys(record: Record<string, unknown>, path: string): void {
  for (const key of Object.keys(record)) {
    demand(NAME_PATTERN.test(key) && !FORBIDDEN_NAMES.has(key), "FORMAT", `${path} 的名称不合法：${key}`);
  }
}

export function readBorrowRequest(value: unknown): ParsedBorrowRequest {
  const raw = object(value, "borrow-request");
  const borrowMap = raw.borrows ?? raw.borrowed ?? raw.tensors ?? raw.views ?? raw.inputs ?? {};
  const targetMap = raw.targets ?? raw.destinations ?? raw.sinks ?? raw.outputs ?? {};
  const borrows = object(borrowMap, "borrows");
  const targets = object(targetMap, "targets");
  checkMapKeys(borrows, "borrows");
  checkMapKeys(targets, "targets");
  const allowance = raw.extraBytes ?? raw.allowanceBytes ?? raw.memoryBytes ?? raw.quotaBytes
    ?? raw.borrowBytes ?? raw.budgetBytes ?? DEFAULT_BORROW_BYTES;
  const extraBytes = integer(allowance, "extraBytes", 0, MAX_BORROW_BYTES);
  if (raw.inputId !== undefined) demand(typeof raw.inputId === "string", "FORMAT", "inputId 应为字符串");
  if (raw.planId !== undefined) demand(typeof raw.planId === "string", "FORMAT", "planId 应为字符串");
  return {
    inputId: raw.inputId as string | undefined,
    planId: raw.planId as string | undefined,
    graph: raw.graph,
    config: raw.config,
    borrows: borrows as Record<string, unknown>,
    targets: targets as Record<string, unknown>,
    extraBytes,
  };
}

/* ------------------------------------------------------------------ */
/* 别名与重叠分析                                                       */
/* ------------------------------------------------------------------ */

interface ViewRef {
  kind: "input" | "target";
  name: string;
  view: ResolvedView;
}

function buildAliasReport(inputs: ViewRef[], targets: ViewRef[]): BorrowAliasReport {
  const all = [...inputs, ...targets];
  const bufferIds = new Map<ArrayBufferLike, number>();
  const groups: SharedBufferGroup[] = [];
  for (const ref of all) {
    const buffer = ref.view.base.buffer;
    let id = bufferIds.get(buffer);
    if (id === undefined) {
      id = groups.length;
      bufferIds.set(buffer, id);
      groups.push({ bufferId: id, bufferBytes: buffer.byteLength, views: [] });
    }
    groups[id].views.push({
      kind: ref.kind,
      name: ref.name,
      logicalBytes: ref.view.count * byteWidth(ref.view.dtype),
    });
  }

  const inputTargetAliases: InputTargetAliasEntry[] = [];
  for (const input of inputs) {
    for (const target of targets) {
      if (input.view.base.buffer !== target.view.base.buffer) continue;
      const bytes = intersectionLength(input.view.intervals, target.view.intervals);
      if (bytes > 0) inputTargetAliases.push({ input: input.name, target: target.name, intersectingBytes: bytes });
    }
  }

  const targetOverlaps: ByteOverlapEntry[] = [];
  const disjointSharing: Array<{ views: [string, string] }> = [];
  for (let i = 0; i < targets.length; i += 1) {
    for (let j = i + 1; j < targets.length; j += 1) {
      const a = targets[i];
      const b = targets[j];
      if (a.view.base.buffer !== b.view.base.buffer) continue;
      const bytes = intersectionLength(a.view.intervals, b.view.intervals);
      if (bytes > 0) {
        // 能走到报告阶段说明字节级一致性校验已全部通过。
        targetOverlaps.push({ targets: [a.name, b.name], intersectingBytes: bytes, consistent: true });
      } else {
        disjointSharing.push({ views: [`target:${a.name}`, `target:${b.name}`] });
      }
    }
  }
  for (let i = 0; i < inputs.length; i += 1) {
    for (let j = i + 1; j < inputs.length; j += 1) {
      const a = inputs[i];
      const b = inputs[j];
      if (a.view.base.buffer === b.view.base.buffer && !intersects(a.view.intervals, b.view.intervals)) {
        disjointSharing.push({ views: [`input:${a.name}`, `input:${b.name}`] });
      }
    }
  }
  for (const input of inputs) {
    for (const target of targets) {
      if (input.view.base.buffer === target.view.base.buffer
        && !intersects(input.view.intervals, target.view.intervals)) {
        disjointSharing.push({ views: [`input:${input.name}`, `target:${target.name}`] });
      }
    }
  }
  return { groups, inputTargetAliases, targetOverlaps, disjointSharing };
}

function aliasedInputNames(input: ViewRef[], target: ViewRef): string[] {
  return input
    .filter(candidate => candidate.view.base.buffer === target.view.base.buffer
      && intersectionLength(candidate.view.intervals, target.view.intervals) > 0)
    .map(candidate => candidate.name)
    .sort();
}

function overlappingTargetNames(targets: ViewRef[], current: ViewRef): string[] {
  return targets
    .filter(other => other !== current
      && other.view.base.buffer === current.view.base.buffer
      && intersectionLength(other.view.intervals, current.view.intervals) > 0)
    .map(other => other.name)
    .sort();
}

/* ------------------------------------------------------------------ */
/* 执行                                                                 */
/* ------------------------------------------------------------------ */

interface ResolvedInput {
  name: string;
  spec: { dtype: DType; shape: number[] };
  view: ResolvedView;
  mode: BorrowMode;
  storage: Storage;
  chargedBytes: number;
  reason: string | null;
}

interface ResolvedTargetEntry {
  name: string;
  valueId: string;
  spec: { dtype: DType; shape: number[] };
  view: ResolvedView;
}

/**
 * 借用办理主入口：按已登记计划的调度执行同一张图，输入取自借用视图，
 * 输出事务化交付到宿主目标。
 */
export function executeBorrow(bound: BoundGraph, plan: Plan, req: ParsedBorrowRequest): BorrowRunResult {
  const started = performance.now();
  const graphInputNames = new Set(Object.keys(bound.graph.inputs));

  /* ---- 解析并校验借入视图 ---- */
  const activeInputNames = plan.sources.filter(id => graphInputNames.has(id));
  for (const name of Object.keys(req.borrows)) {
    demand(graphInputNames.has(name), "INPUT", `借用视图 ${name} 不是图声明的输入`);
  }
  const resolvedInputs = new Map<string, ResolvedInput>();
  const inputRefs: ViewRef[] = [];
  for (const name of Object.keys(req.borrows)) {
    const spec = bound.specs.get(name);
    demand(spec, "INPUT", `图输入 ${name} 没有可绑定的合同`);
    const view = resolveBorrowView(req.borrows[name], `borrows.${name}`, spec);
    if (activeInputNames.includes(name)) {
      if (view.dense) {
        const data = view.base.subarray(view.offset, view.offset + view.count) as Storage;
        resolvedInputs.set(name, {
          name, spec: { dtype: spec.dtype, shape: [...spec.shape] }, view,
          mode: "direct", storage: data, chargedBytes: 0, reason: null,
        });
      } else {
        const copy = storage(view.dtype, view.count);
        for (let i = 0; i < view.count; i += 1) copy[i] = view.base[view.positions[i]];
        resolvedInputs.set(name, {
          name, spec: { dtype: spec.dtype, shape: [...spec.shape] }, view,
          mode: "materialized", storage: copy,
          chargedBytes: view.count * byteWidth(view.dtype),
          reason: "视图带非稠密轴步长（切片/转置），内核按逻辑平铺寻址，已物化为连续缓冲",
        });
      }
    }
    inputRefs.push({ kind: "input", name, view });
  }
  for (const name of activeInputNames) {
    demand(resolvedInputs.has(name), "INPUT", `活动图输入 ${name} 缺少借用视图`);
  }

  /* ---- 解析并校验输出目标 ---- */
  const outputEntries = Object.entries(plan.outputs);
  for (const name of Object.keys(req.targets)) {
    demand(outputEntries.some(([outputName]) => outputName === name), "INPUT", `目标 ${name} 不是图声明的输出`);
  }
  const resolvedTargets = new Map<string, ResolvedTargetEntry>();
  const targetRefs: ViewRef[] = [];
  for (const [name, valueId] of outputEntries) {
    demand(Object.hasOwn(req.targets, name), "TARGET", `输出 ${name} 缺少宿主交付目标`);
    const spec = bound.specs.get(valueId);
    demand(spec, "CORRUPT", `输出 ${name} 引用了未知图值 ${valueId}`);
    const view = resolveTarget(req.targets[name], `targets.${name}`, spec);
    resolvedTargets.set(name, { name, valueId, spec: { dtype: spec.dtype, shape: [...spec.shape] }, view });
    targetRefs.push({ kind: "target", name, view });
  }

  /* ---- 额度预算（静态计入所有新建张量） ---- */
  let constantsBytes = 0;
  for (const id of plan.sources) {
    if (!graphInputNames.has(id)) {
      const spec = bound.specs.get(id)!;
      constantsBytes += count(spec.shape) * byteWidth(spec.dtype);
    }
  }
  const materializedInputsBytes = [...resolvedInputs.values()]
    .reduce((sum, input) => sum + input.chargedBytes, 0);
  const slotsBytes = plan.slotBytes;
  const scratchBytes = plan.scratchBytes;

  // 输出值若直接来自零拷贝借入的根输入，且其目标与该输入字节相交，
  // 提交时需要一份私有结果副本，避免“边读边写”污染尚未读取的源元素。
  const reserveValueIds = new Set<string>();
  for (const target of resolvedTargets.values()) {
    const rootInput = resolvedInputs.get(target.valueId);
    if (rootInput && rootInput.mode === "direct"
      && rootInput.view.base.buffer === target.view.base.buffer
      && intersects(rootInput.view.intervals, target.view.intervals)) {
      reserveValueIds.add(target.valueId);
    }
  }
  const deliveryReserveBytes = [...reserveValueIds].reduce((sum, valueId) => {
    const spec = bound.specs.get(valueId)!;
    return sum + count(spec.shape) * byteWidth(spec.dtype);
  }, 0);
  const chargedBytes = constantsBytes + materializedInputsBytes + slotsBytes
    + scratchBytes + deliveryReserveBytes;
  if (chargedBytes > req.extraBytes) {
    throw new WorkbenchError("BUDGET",
      `本次借用办理需要 ${chargedBytes} 字节额外张量内存，调用方额度为 ${req.extraBytes} 字节`, {
        kind: "borrow-quota",
        allowanceBytes: req.extraBytes,
        chargedBytes,
        breakdown: { constantsBytes, materializedInputsBytes, slotsBytes, scratchBytes, deliveryReserveBytes },
      });
  }

  const externalBytes = [...inputRefs, ...targetRefs]
    .reduce((sum, ref) => sum + ref.view.count * byteWidth(ref.view.dtype), 0);

  /* ---- 装配源值（借入直供 / 物化副本 / 常量物化） ---- */
  const values = new Map<string, Tensor>();
  for (const id of plan.sources) {
    const borrowed = resolvedInputs.get(id);
    if (borrowed) {
      values.set(id, { dtype: borrowed.spec.dtype, shape: borrowed.spec.shape, data: borrowed.storage });
    } else {
      const literal = bound.sources.get(id);
      demand(literal !== undefined, "PLAN", `计划来源 ${id} 没有张量定义`);
      values.set(id, materialize(literal as TensorLiteral));
    }
  }

  /* ---- 私有缓冲槽与暂存区（与 JSON 运行同构） ---- */
  const arena = plan.slots.map(slot => storage(slot.dtype, slot.elements));
  const scratch = new ArrayBuffer(plan.scratchBytes);

  const nodes = new Map(bound.nodes.map(node => [node.node.id, node]));
  const owners = new Map<number, string>();
  const slotsByValue = new Map<string, number>();
  const written = new Set<number>();
  const kernels: RuntimeStats["kernels"] = {};
  const steps: StepStats[] = [];
  let reusedWrites = 0;
  let visits = 0;
  const sourceBytesForStats = plan.sources.reduce((total, id) => total + values.get(id)!.data.byteLength, 0);
  let live = sourceBytesForStats;
  let logicalPeakBytes = live;

  for (const step of plan.steps) {
    const target = arena[step.slot];
    const node = nodes.get(step.id);
    demand(node && target && !owners.has(step.slot), "PLAN", `步骤 ${step.id} 的槽被占用或不存在`);
    const operands = step.args.map(id => {
      const value = values.get(id);
      demand(value, "PLAN", `步骤 ${step.id} 读到了已释放的值 ${id}`);
      return value.data;
    });
    const data = target.subarray(0, count(step.spec.shape));
    demand(data.length === count(step.spec.shape), "PLAN", `${step.id} 的槽容量不足`);
    const stepStart = performance.now();
    const actualVisits = applyKernel(node!, step.call, operands, data, scratch);
    const durationMs = performance.now() - stepStart;
    demand(actualVisits === step.visits, "PLAN", `${step.id} 的内核访问次数超出计划`);
    values.set(step.id, { ...step.spec, data });
    owners.set(step.slot, step.id);
    slotsByValue.set(step.id, step.slot);
    const reused = written.has(step.slot);
    if (reused) reusedWrites += 1;
    written.add(step.slot);
    kernels[step.call.kind] = (kernels[step.call.kind] ?? 0) + 1;
    visits += actualVisits;
    live += data.byteLength;
    logicalPeakBytes = Math.max(logicalPeakBytes, live + step.scratchBytes);
    steps.push({
      id: step.id, kernel: step.call.kind, slot: step.slot, occupiedBytes: live,
      scratchBytes: step.scratchBytes, visits: actualVisits, reused, durationMs,
    });
    for (const expired of step.release) {
      const value = values.get(expired);
      demand(value, "PLAN", `释放了不存在的图值 ${expired}`);
      live -= value.data.byteLength;
      values.delete(expired);
      const slot = slotsByValue.get(expired);
      if (slot !== undefined) {
        owners.delete(slot);
        slotsByValue.delete(expired);
      }
    }
  }

  /* ---- 交付事务：先做重叠一致性校验，任何宿主写入都在其后 ---- */
  const encodeF32 = new Float32Array(1);
  const encodeF32Bytes = new Uint8Array(encodeF32.buffer);
  const encodeF64 = new Float64Array(1);
  const encodeF64Bytes = new Uint8Array(encodeF64.buffer);
  function encodedBytes(value: number, dtype: DType): Uint8Array {
    const rounded = round(value, dtype);
    if (dtype === "f32") {
      encodeF32[0] = rounded;
      return encodeF32Bytes;
    }
    encodeF64[0] = rounded;
    return encodeF64Bytes;
  }

  // 字节级一致性地图：ArrayBuffer -> (绝对字节偏移 -> 已约定的字节值)。
  const byteMaps = new Map<ArrayBufferLike, Map<number, number>>();
  for (const target of resolvedTargets.values()) {
    const result = values.get(target.valueId)!;
    demand(result, "PLAN", `输出 ${target.name} 的值未保留`);
    const width = byteWidth(target.spec.dtype);
    let bufferMap = byteMaps.get(target.view.base.buffer);
    if (!bufferMap) {
      bufferMap = new Map<number, number>();
      byteMaps.set(target.view.base.buffer, bufferMap);
    }
    for (let i = 0; i < target.view.count; i += 1) {
      const value = round(result.data[i] ?? 0, target.spec.dtype);
      demand(Number.isFinite(value), "NUMERIC", `输出 ${target.name} 在位置 ${i} 产生非有限数值`);
      const absolute = target.view.base.byteOffset + target.view.positions[i] * width;
      const bytes = encodedBytes(value, target.spec.dtype);
      for (let b = 0; b < width; b += 1) {
        const byteOffset = absolute + b;
        const existing = bufferMap.get(byteOffset);
        if (existing === undefined) {
          bufferMap.set(byteOffset, bytes[b]);
        } else if (existing !== bytes[b]) {
          throw new WorkbenchError("OVERLAP",
            `目标 ${target.name} 与其他目标在共享字节位置 ${byteOffset} 的写入结果不一致，重叠交付被拒绝`, {
              target: target.name, byteOffset,
            });
        }
      }
    }
  }

  // 为别名根输出准备私有交付副本（额度已在前面预留）。
  const reserves = new Map<string, Storage>();
  for (const valueId of reserveValueIds) {
    const result = values.get(valueId)!;
    const reserve = storage(result.dtype, count(result.shape));
    reserve.set(result.data.subarray(0, reserve.length));
    reserves.set(valueId, reserve);
  }

  // 一致性全部通过后才第一次写宿主目标。
  const reports: Record<string, BorrowTargetReport> = {};
  const targetRefList = [...targetRefs];
  for (const target of resolvedTargets.values()) {
    const result = values.get(target.valueId)!;
    const source = reserves.get(target.valueId) ?? result.data;
    for (let i = 0; i < target.view.count; i += 1) {
      target.view.base[target.view.positions[i]] = round(source[i], target.spec.dtype);
    }
    const ref = targetRefList.find(candidate => candidate.name === target.name)!;
    const aliased = aliasedInputNames(inputRefs, ref);
    const overlapping = overlappingTargetNames(targetRefList, ref);
    const usedReserve = reserves.has(target.valueId);
    const rootDirect = graphInputNames.has(target.valueId)
      && resolvedInputs.get(target.valueId)?.mode === "direct";
    const commit: CommitMode = usedReserve ? "reserve-copy" : rootDirect ? "root-view" : "arena";
    const reasons: string[] = [];
    if (aliased.length > 0) {
      reasons.push(`目标字节范围与借入输入 ${aliased.join("、")} 相交，内核未直接写入目标，改为私有计算后事务交付`);
    }
    if (overlapping.length > 0) {
      reasons.push(`目标与 ${overlapping.join("、")} 字节重叠，已校验重叠写入逐字节一致后分别交付`);
    }
    if (!target.view.dense) reasons.push("目标使用非稠密步长，已按逻辑元素逐位写入");
    if (usedReserve) reasons.push("输出源与目标共用底层缓冲，已保留私有副本保证交付不被自身覆盖");
    reports[target.name] = {
      name: target.name, valueId: target.valueId, dtype: target.spec.dtype,
      shape: [...target.spec.shape], elements: target.view.count,
      bytes: target.view.count * byteWidth(target.spec.dtype), commit,
      aliasedInputs: aliased, overlappingTargets: overlapping,
      overlapConsistent: overlapping.length > 0, reserveBytes: usedReserve
        ? count(target.spec.shape) * byteWidth(target.spec.dtype) : 0,
      reason: reasons.length > 0 ? reasons.join("；") : null,
    };
  }

  const aliases = buildAliasReport(inputRefs, targetRefs);

  const inputReports: Record<string, BorrowInputReport> = {};
  const notes: string[] = [];
  let materialized = false;
  for (const ref of inputRefs) {
    const resolved = resolvedInputs.get(ref.name);
    if (!resolved) {
      inputReports[ref.name] = {
        name: ref.name, dtype: ref.view.dtype, shape: [...ref.view.shape], elements: ref.view.count,
        bytes: ref.view.count * byteWidth(ref.view.dtype), mode: "unused", zeroCopy: true,
        chargedBytes: 0, reason: "该视图不属于本次计划的活动来源，未参与执行",
      };
      continue;
    }
    if (resolved.mode === "materialized") materialized = true;
    inputReports[ref.name] = {
      name: ref.name, dtype: resolved.view.dtype, shape: [...resolved.spec.shape],
      elements: resolved.view.count, bytes: resolved.view.count * byteWidth(resolved.view.dtype),
      mode: resolved.mode, zeroCopy: resolved.mode === "direct",
      chargedBytes: resolved.chargedBytes, reason: resolved.reason,
    };
    if (resolved.reason) notes.push(`输入 ${ref.name}：${resolved.reason}`);
  }
  for (const report of Object.values(reports)) {
    if (report.reason) notes.push(`输出 ${report.name}：${report.reason}`);
    if (report.commit === "reserve-copy") materialized = true;
  }

  const valuesOut: Record<string, TensorLiteral> = {};
  for (const [name, valueId] of outputEntries) {
    valuesOut[name] = serialize(values.get(valueId)!);
  }

  const outputValueIds = new Set(Object.values(plan.outputs));
  const retainedBytes = [...values.entries()]
    .filter(([id]) => outputValueIds.has(id))
    .reduce((sum, [, tensor]) => sum + tensor.data.byteLength, 0);
  const stats: RuntimeStats = {
    requiredBytes: chargedBytes,
    sourceBytes: sourceBytesForStats,
    slotBytes: slotsBytes, scratchBytes, logicalPeakBytes, retainedBytes,
    reusedWrites, visits, kernels, steps,
    durationMs: performance.now() - started,
  };

  return {
    ok: true, kind: "tensor-borrow",
    outputs: reports, borrows: inputReports,
    memory: {
      allowanceBytes: req.extraBytes, chargedBytes,
      headroomBytes: req.extraBytes - chargedBytes,
      breakdown: { constantsBytes, materializedInputsBytes, slotsBytes, scratchBytes, deliveryReserveBytes },
      externalBytes,
    },
    aliases, stats, values: valuesOut, materialized, notes,
  };
}

/** 不经过登记台账，直接用完整图定义办理借用。 */
export function executeBorrowGraph(graph: Graph, request: BorrowRequest | ParsedBorrowRequest): BorrowRunResult {
  const req = readBorrowRequest(request);
  const validated = graph.schemaVersion === 1 && Array.isArray(graph.nodes) ? validateGraph(graph) : graph;
  // 用借用视图的形状构造零值占位馈给以完成符号绑定；真实数据始终来自借用视图。
  const feed: Record<string, TensorLiteral> = {};
  for (const [name, descriptor] of Object.entries(req.borrows)) {
    const view = resolveBorrowView(descriptor, `borrows.${name}`);
    feed[name] = { dtype: view.dtype, shape: [...view.shape], data: new Array<number>(view.count).fill(0) };
  }
  const bound = bindGraph(validated, feed);
  const plan = planGraph(bound, readConfiguration(req.config ?? {}));
  return executeBorrow(bound, plan, req);
}

/* ------------------------------------------------------------------ */
/* 宿主侧入口：独立函数与会话                                           */
/* ------------------------------------------------------------------ */

/**
 * 可被宿主反复调用的借用会话。每个请求独立完成“解析—执行—事务交付”，
 * 会话本身不持有张量状态；同一 Workbench 上可顺序发起任意多次办理。
 */
export class BorrowSession {
  constructor(private readonly bench: { runBorrowed(value: unknown): BorrowRunResult }) {}

  run(request: BorrowRequest): BorrowRunResult {
    return this.bench.runBorrowed(request);
  }

  /** `run` 的语义别名，突出“借用办理”。 */
  borrow(request: BorrowRequest): BorrowRunResult {
    return this.run(request);
  }
}

export function createBorrowSession(bench: { runBorrowed(value: unknown): BorrowRunResult }): BorrowSession {
  return new BorrowSession(bench);
}

/** 函数式入口：给定已绑定图与计划直接办理（测试与嵌入式调用常用）。 */
export function borrowTensors(bound: BoundGraph, plan: Plan, request: BorrowRequest): BorrowRunResult {
  return executeBorrow(bound, plan, readBorrowRequest(request));
}

/** `borrowTensors` 的别名，贴近“运行一次借用办理”的叫法。 */
export const runBorrowed = borrowTensors;
export const runTensorBorrow = borrowTensors;
export const borrowTensorRun = borrowTensors;
export const borrow = borrowTensors;

/** 会话类的别名，便于按“借用器”命名导入。 */
export { BorrowSession as TensorBorrower };
