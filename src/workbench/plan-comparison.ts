import { BoundGraph } from "../graph/bind.js";
import { demand } from "../graph/wire.js";
import { digest } from "../ledger/digest.js";
import { tracePlan, verifyStats } from "../planning/audit.js";
import { Plan } from "../planning/plan.js";
import { runPlan } from "../planning/run.js";
import { compare, Tolerance } from "./compare.js";

function measures(plan: Plan, runtime: ReturnType<typeof runPlan>["stats"]) {
  return {
    planId: plan.id,
    tensorBytes: runtime.requiredBytes,
    workspaceBytes: runtime.scratchBytes,
    logicalPeakBytes: runtime.logicalPeakBytes,
    visits: runtime.visits,
    reusedWrites: runtime.reusedWrites,
    kernels: runtime.kernels,
  };
}

function changes(baseline: Plan, candidate: Plan) {
  const before = new Map(baseline.steps.map(step => [step.id, step]));
  const differences = [];
  for (const replacement of candidate.steps) {
    const original = before.get(replacement.id);
    demand(original !== undefined, "PLAN_MISMATCH", "两个计划执行了不同的图值");
    before.delete(replacement.id);
    if (original.call.kind !== replacement.call.kind || original.slot !== replacement.slot
      || original.scratchBytes !== replacement.scratchBytes) {
      differences.push({
        node: replacement.id,
        baseline: { kernel: original.call.kind, slot: original.slot, workspaceBytes: original.scratchBytes },
        candidate: { kernel: replacement.call.kind, slot: replacement.slot, workspaceBytes: replacement.scratchBytes },
      });
    }
  }
  demand(before.size === 0, "PLAN_MISMATCH", "两个计划执行了不同的图值");
  return differences;
}

export function comparePlansOnInput(bound: BoundGraph, baseline: Plan, candidate: Plan, tolerance: Tolerance) {
  demand(baseline.id !== candidate.id, "PLAN_MISMATCH", "比较需要两个不同的计划登记");
  const baselineTrace = tracePlan(bound, baseline);
  const candidateTrace = tracePlan(bound, candidate);
  const a = runPlan(bound, baseline);
  const b = runPlan(bound, candidate);
  verifyStats(baselineTrace, a.stats);
  verifyStats(candidateTrace, b.stats);
  const differences = compare(b.outputs, a.outputs, tolerance);
  return {
    graphHash: baseline.graphHash,
    baseline: { ...measures(baseline, a.stats), outputsHash: digest(a.outputs) },
    candidate: { ...measures(candidate, b.stats), outputsHash: digest(b.outputs) },
    delta: {
      tensorBytes: b.stats.requiredBytes - a.stats.requiredBytes,
      workspaceBytes: b.stats.scratchBytes - a.stats.scratchBytes,
      visits: b.stats.visits - a.stats.visits,
    },
    changedSteps: changes(baseline, candidate),
    tolerance,
    matched: differences.every(result => result.failures === 0),
    differences,
  };
}
