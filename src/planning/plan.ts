import { BoundGraph, BoundNode } from "../graph/bind.js";
import { byteWidth, count, DType, TensorSpec } from "../graph/tensor.js";
import { demand, fields, integer, option, WorkbenchError } from "../graph/wire.js";
import { kernelCost, KernelCall, prepareKernel, KernelPolicy } from "../cpu/contract.js";
import { digest } from "../ledger/digest.js";

export const ENGINE = "cpu-v1";
export const MAX_BYTES = 256 * 2 ** 20;
export const MAX_VISITS = 50_000_000;
export const MAX_EXPORTED_ELEMENTS = 2 ** 20;
export type BufferPolicy = "auto" | "fresh" | "reuse";

export interface Configuration {
  budgetBytes: number;
  buffers: BufferPolicy;
  kernels: KernelPolicy;
}

export interface Slot {
  id: number;
  dtype: DType;
  elements: number;
}

export interface Step {
  id: string;
  call: KernelCall;
  scratchBytes: number;
  slot: number;
  spec: TensorSpec;
  args: string[];
  release: string[];
  visits: number;
}

export interface Plan {
  id: string;
  engine: typeof ENGINE;
  graphHash: string;
  inputSpecs: Record<string, TensorSpec>;
  outputs: Record<string, string>;
  config: Configuration;
  strategy: Exclude<BufferPolicy, "auto">;
  sources: string[];
  steps: Step[];
  slots: Slot[];
  pruned: string[];
  sourceBytes: number;
  scratchBytes: number;
  slotBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  estimatedVisits: number;
  outputElements: number;
}

export function readConfiguration(value: unknown): Configuration {
  const raw = fields(value, "config", [], ["budgetBytes", "buffers", "kernels"]);
  return {
    budgetBytes: integer(raw.budgetBytes ?? 32 * 2 ** 20, "budgetBytes", 0, MAX_BYTES),
    buffers: option(raw.buffers ?? "auto", "buffers", ["auto", "fresh", "reuse"]),
    kernels: option(raw.kernels ?? "auto", "kernels", ["auto", "scalar", "tiled", "packed"]),
  };
}

export function activeValues(bound: BoundGraph): Set<string> {
  const active = new Set(Object.values(bound.graph.outputs));
  for (let i = bound.nodes.length - 1; i >= 0; i--) {
    const { node } = bound.nodes[i];
    if (active.has(node.id)) {
      for (const arg of node.args) active.add(arg);
    }
  }
  return active;
}

function bytes(spec: TensorSpec): number {
  return byteWidth(spec.dtype) * count(spec.shape);
}

function inputSpecs(bound: BoundGraph): Record<string, TensorSpec> {
  return Object.fromEntries(Object.keys(bound.graph.inputs).sort().map(id => {
    const { dtype, shape } = bound.sources.get(id)!;
    return [id, { dtype, shape }];
  }));
}

interface Schedule {
  sources: string[];
  pruned: string[];
  sourceBytes: number;
  scratchBytes: number;
  steps: Omit<Step, "slot">[];
  estimatedVisits: number;
  logicalPeakBytes: number;
  outputElements: number;
}

function schedule(bound: BoundGraph, policy: KernelPolicy): Schedule {
  const outputElements = Object.values(bound.graph.outputs).reduce((sum, id) => sum + count(bound.specs.get(id)!.shape), 0);
  demand(outputElements <= MAX_EXPORTED_ELEMENTS, "OUTPUT_LIMIT",
    `命名输出合计 ${outputElements} 个元素，超过可回传上限 ${MAX_EXPORTED_ELEMENTS}`);
  const active = activeValues(bound);
  const nodes = bound.nodes.filter(({ node }) => active.has(node.id));
  const sources = [...bound.sources.keys()].filter(id => active.has(id)).sort();
  const sourceBytes = sources.reduce((total, id) => total + bytes(bound.specs.get(id)!), 0);
  const lastUse = new Map<string, number>();
  for (const [index, { node }] of nodes.entries()) {
    for (const arg of node.args) {
      lastUse.set(arg, index);
    }
  }
  for (const id of Object.values(bound.graph.outputs)) {
    lastUse.set(id, nodes.length);
  }
  let live = sourceBytes;
  let logicalPeakBytes = live;
  let estimatedVisits = 0;
  let scratchBytes = 0;
  const steps = nodes.map((boundNode: BoundNode, index) => {
    const { node, output } = boundNode;
    live += bytes(output);
    const call = prepareKernel(boundNode, policy);
    const cost = kernelCost(boundNode, call);
    logicalPeakBytes = Math.max(logicalPeakBytes, live + cost.scratchBytes);
    scratchBytes = Math.max(scratchBytes, cost.scratchBytes);
    const release = [...new Set(node.args)].filter(arg => lastUse.get(arg) === index);
    for (const id of release) {
      live -= bytes(bound.specs.get(id)!);
    }
    estimatedVisits += cost.visits;
    return {
      id: node.id, call, spec: output, args: node.args, release, ...cost,
    };
  });
  const pruned = bound.nodes.filter(({ node }) => !active.has(node.id)).map(({ node }) => node.id);
  return { sources, pruned, sourceBytes, scratchBytes, steps, estimatedVisits, logicalPeakBytes, outputElements };
}

function assign(schedule: Schedule, strategy: Plan["strategy"]): Pick<Plan, "steps" | "slots" | "slotBytes" | "requiredBytes"> {
  const slots: Slot[] = [];
  const owner = new Map<string, Slot>();
  const free = new Set<Slot>();
  const steps = schedule.steps.map(step => {
    const elements = count(step.spec.shape);
    let slot: Slot | undefined;
    if (strategy === "reuse") {
      for (const available of free) {
        if (available.dtype === step.spec.dtype && available.elements >= elements
          && (slot === undefined || available.elements < slot.elements
            || available.elements === slot.elements && available.id < slot.id)) {
          slot = available;
        }
      }
    }
    if (slot === undefined) {
      slot = { id: slots.length, dtype: step.spec.dtype, elements };
      slots.push(slot);
    } else {
      free.delete(slot);
    }
    owner.set(step.id, slot);
    for (const id of step.release) {
      const released = owner.get(id);
      if (released) {
        owner.delete(id);
        free.add(released);
      }
    }
    return { ...step, slot: slot.id };
  });
  const slotBytes = slots.reduce((total, slot) => total + slot.elements * byteWidth(slot.dtype), 0);
  return { steps, slots, slotBytes, requiredBytes: schedule.sourceBytes + slotBytes + schedule.scratchBytes };
}

export function planGraph(bound: BoundGraph, config: Configuration): Plan {
  function choose(prepared: Schedule) {
    const preferred: Plan["strategy"] = config.buffers === "reuse" ? "reuse" : "fresh";
    const arena = assign(prepared, preferred);
    if (config.buffers === "auto" && arena.requiredBytes > config.budgetBytes) {
      return { strategy: "reuse" as const, ...assign(prepared, "reuse") };
    }
    return { strategy: preferred, ...arena };
  }

  let prepared = schedule(bound, config.kernels);
  let selected = choose(prepared);
  if (config.kernels === "auto" && prepared.scratchBytes > 0
    && (selected.requiredBytes > config.budgetBytes || prepared.estimatedVisits > MAX_VISITS)) {
    prepared = schedule(bound, "scalar");
    selected = choose(prepared);
  }
  demand(prepared.estimatedVisits <= MAX_VISITS, "WORK_LIMIT",
    `图预计访问 ${prepared.estimatedVisits} 次，超过 ${MAX_VISITS}`);
  if (selected.requiredBytes > config.budgetBytes) {
    throw new WorkbenchError("BUDGET", `需要 ${selected.requiredBytes} 字节，预算为 ${config.budgetBytes}`, {
      budgetBytes: config.budgetBytes, requiredBytes: selected.requiredBytes,
      logicalPeakBytes: prepared.logicalPeakBytes, strategy: selected.strategy,
    });
  }
  const planBody: Omit<Plan, "id"> = {
    engine: ENGINE,
    graphHash: digest(bound.graph),
    inputSpecs: inputSpecs(bound),
    outputs: bound.graph.outputs,
    config,
    ...prepared,
    ...selected,
  };
  return { id: digest(planBody), ...planBody };
}
