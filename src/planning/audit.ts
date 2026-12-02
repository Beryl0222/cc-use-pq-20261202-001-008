import { BoundGraph } from "../graph/bind.js";
import { byteWidth, count, sameShape, TensorSpec } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { Kernel } from "../cpu/contract.js";
import { digest } from "../ledger/digest.js";
import { Plan } from "./plan.js";
import { RuntimeStats } from "./run.js";

interface Allocation {
  tensor: TensorSpec;
  slot: number | null;
}

export interface TraceStep {
  id: string;
  kernel: Kernel;
  slot: number;
  occupancy: number;
  workspace: number;
  bytesAfterRelease: number;
  reused: boolean;
  visits: number;
  remainingValues: string[];
}

export interface PlanTrace {
  sourceBytes: number;
  arenaBytes: number;
  workspaceBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  retainedBytes: number;
  estimatedVisits: number;
  reusedWrites: number;
  steps: TraceStep[];
}

function size(tensor: TensorSpec): number {
  return count(tensor.shape) * byteWidth(tensor.dtype);
}

function references(plan: Omit<Plan, "id">): Map<string, number> {
  const uses = new Map<string, number>();
  for (const target of [...plan.steps.flatMap(step => step.args), ...Object.values(plan.outputs)]) {
    uses.set(target, (uses.get(target) ?? 0) + 1);
  }
  return uses;
}

function symbolsMatch(bound: BoundGraph, key: string, recorded: TensorSpec): boolean {
  const actual = bound.specs.get(key);
  return actual !== undefined && actual.dtype === recorded.dtype && sameShape(actual.shape, recorded.shape);
}

export function tracePlan(bound: BoundGraph, plan: Omit<Plan, "id">): PlanTrace {
  demand(plan.graphHash === digest(bound.graph) && digest(bound.graph.outputs) === digest(plan.outputs),
    "PLAN", "计划追踪的输出与原图不符");
  const uses = references(plan);
  const sourceNames = new Set(plan.sources);
  demand(sourceNames.size === plan.sources.length
    && [...bound.sources.keys()].every(key => sourceNames.has(key) === uses.has(key)),
    "PLAN", "计划的图输入覆盖不符");
  const live = new Map<string, Allocation>();
  let sourceBytes = 0;
  for (const name of sourceNames) {
    const tensor = bound.sources.get(name);
    demand(tensor && uses.has(name), "PLAN", `${name} 无可核验的来源`);
    sourceBytes += size(tensor);
    live.set(name, { tensor, slot: null });
  }
  const slots = new Map(plan.slots.map(slot => [slot.id, slot]));
  demand(slots.size === plan.slots.length, "PLAN", "计划缓冲槽编号重复");
  const arenaBytes = [...slots.values()].reduce((sum, slot) => sum + slot.elements * byteWidth(slot.dtype), 0);
  const original = new Map(bound.nodes.map(({ node }) => [node.id, node]));
  const activeSlots = new Map<number, string>();
  const usedSlots = new Set<number>();
  const seenNodes = new Set<string>();
  let current = sourceBytes;
  let logicalPeakBytes = current;
  let workspaceBytes = 0;
  let estimatedVisits = 0;
  let reusedWrites = 0;
  const steps: TraceStep[] = [];

  for (const step of plan.steps) {
    const node = original.get(step.id);
    demand(node && !seenNodes.has(step.id) && uses.has(step.id)
      && node.args.length === step.args.length && node.args.every((arg, i) => arg === step.args[i])
      && symbolsMatch(bound, step.id, step.spec), "PLAN", `${step.id} 的算子或张量合同与原图不符`);
    seenNodes.add(step.id);
    const slot = slots.get(step.slot);
    demand(slot && slot.dtype === step.spec.dtype && slot.elements >= count(step.spec.shape),
      "PLAN", `${step.id} 的缓冲槽规格不足`);
    demand(!activeSlots.has(step.slot), "PLAN", `${step.id} 会覆盖仍在使用的 ${activeSlots.get(step.slot)}`);
    const reused = usedSlots.has(step.slot);
    if (reused) reusedWrites++;
    usedSlots.add(step.slot);
    activeSlots.set(step.slot, step.id);
    live.set(step.id, { tensor: step.spec, slot: step.slot });
    current += size(step.spec);
    const occupancy = current;
    workspaceBytes = Math.max(workspaceBytes, step.scratchBytes);
    logicalPeakBytes = Math.max(logicalPeakBytes, current + step.scratchBytes);
    estimatedVisits += step.visits;
    const released = new Set<string>();
    for (const arg of step.args) {
      const existing = live.get(arg);
      const remaining = (uses.get(arg) ?? 0) - 1;
      demand(existing && remaining >= 0 && arg !== step.id, "PLAN", `${step.id} 的输入 ${arg} 不可读`);
      uses.set(arg, remaining);
      if (remaining === 0) {
        current -= size(existing.tensor);
        live.delete(arg);
        released.add(arg);
        if (existing.slot !== null) activeSlots.delete(existing.slot);
      }
    }
    demand(released.size === step.release.length && step.release.every(arg => released.has(arg))
      && new Set(step.release).size === released.size, "PLAN", `${step.id} 的释放时机与消费者不符`);
    steps.push({
      id: step.id, kernel: step.call.kind, slot: step.slot, occupancy, workspace: step.scratchBytes,
      bytesAfterRelease: current, reused, visits: step.visits, remainingValues: [...live.keys()].sort(),
    });
  }
  const retained = new Set(Object.values(plan.outputs));
  demand(retained.size === live.size && [...retained].every(name => live.has(name)) && usedSlots.size === slots.size,
    "PLAN", "退出时保留的图值或槽不完整");
  const requiredBytes = sourceBytes + arenaBytes + workspaceBytes;
  demand(requiredBytes <= plan.config.budgetBytes && requiredBytes === plan.requiredBytes
    && sourceBytes === plan.sourceBytes && arenaBytes === plan.slotBytes && workspaceBytes === plan.scratchBytes
    && logicalPeakBytes === plan.logicalPeakBytes && estimatedVisits === plan.estimatedVisits,
    "PLAN", "追踪的容量或算子工作量与计划摘要不符");
  return {
    sourceBytes, arenaBytes, workspaceBytes, requiredBytes,
    logicalPeakBytes, retainedBytes: current, estimatedVisits, reusedWrites, steps,
  };
}

export function verifyStats(trace: PlanTrace, stats: RuntimeStats): void {
  demand(stats.requiredBytes === trace.requiredBytes && stats.sourceBytes === trace.sourceBytes
    && stats.slotBytes === trace.arenaBytes && stats.scratchBytes === trace.workspaceBytes
    && stats.logicalPeakBytes === trace.logicalPeakBytes && stats.retainedBytes === trace.retainedBytes
    && stats.visits === trace.estimatedVisits && stats.reusedWrites === trace.reusedWrites,
    "CORRUPT", "保存的运行总量与原计划的容量或访问证据不符");
  demand(Number.isFinite(stats.durationMs) && stats.durationMs >= 0
    && stats.steps.length === trace.steps.length, "CORRUPT", "运行计时或步骤数无效");
  const counts: RuntimeStats["kernels"] = {};
  for (const [i, planned] of trace.steps.entries()) {
    const ran = stats.steps[i];
    demand(ran.id === planned.id && ran.kernel === planned.kernel && ran.slot === planned.slot
      && ran.occupiedBytes === planned.occupancy && ran.scratchBytes === planned.workspace
      && ran.reused === planned.reused && ran.visits === planned.visits
      && Number.isFinite(ran.durationMs) && ran.durationMs >= 0 && ran.durationMs <= stats.durationMs,
    "CORRUPT", `步骤 ${planned.id} 的运行证据与计划不符`);
    counts[ran.kernel] = (counts[ran.kernel] ?? 0) + 1;
  }
  demand(digest(counts) === digest(stats.kernels), "CORRUPT", "运行内核计数与步骤记录不符");
}
