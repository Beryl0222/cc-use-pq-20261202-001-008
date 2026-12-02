import { validateGraph, bindGraph } from "../graph/bind.js";
import { shapeContract } from "../graph/symbols.js";
import { Graph, orderGraph } from "../graph/contract.js";
import { readTensor, sameShape, count } from "../graph/tensor.js";
import { demand, named } from "../graph/wire.js";
import { executeReference } from "../cpu/reference.js";
import { digest, digestId } from "../ledger/digest.js";
import { CalibrationEvidence, decodeEvidence, graphRef, InputRevision, readCalibration, readInputRevision, readRun,
  RunEvidence } from "../ledger/evidence.js";
import { Ledger } from "../ledger/files.js";
import { activeValues, ENGINE, Plan, planGraph, readConfiguration } from "../planning/plan.js";
import { readPlan } from "../planning/archive.js";
import { tracePlan, verifyStats } from "../planning/audit.js";
import { runPlan } from "../planning/run.js";
import { comparePlansOnInput } from "./plan-comparison.js";
import { compare, readTolerance } from "./compare.js";
import { BorrowRunResult, executeBorrow, executeBorrowGraph, readBorrowRequest } from "./borrow.js";

interface GraphVersion {
  graph: Graph;
  graphHash: string;
}

interface Candidate {
  id: string;
  value: Omit<Plan, "id">;
}

const MAX_REFERENCE_VISITS = 2_000_000;
const MAX_REFERENCE_ELEMENTS = 500_000;

export class Workbench {
  private readonly ledger: Ledger;

  constructor(root: string) {
    this.ledger = new Ledger(root);
  }

  checkStorage(): void {
    this.ledger.checkDirectories();
  }

  listVersions(id: string) {
    return this.ledger.graphVersions(id).map(version => {
      const { graphHash, graph } = this.getGraph({ id, version });
      return { version, graphHash, schemaVersion: graph.schemaVersion };
    });
  }

  registerGraph(value: unknown): GraphVersion {
    const graph = validateGraph(value);
    const record = { graph, graphHash: digest(graph) };
    return this.ledger.put("graphs", graph.id + "/" + graph.version, record);
  }

  getGraph(value: unknown): GraphVersion {
    const { id, version } = graphRef(value);
    const record = this.ledger.get("graphs", id + "/" + version) as GraphVersion;
    demand(record.graph.id === id && record.graph.version === version && record.graphHash === digest(record.graph),
      "CORRUPT", "图的版本或指纹不符");
    return record;
  }

  describeGraph(value: unknown) {
    const { graph, graphHash } = this.getGraph(value);
    const order = orderGraph(graph);
    return { graphHash, inputs: graph.inputs, order: order.map(node => node.id), ...shapeContract(graph, order) };
  }

  registerInput(value: unknown, input: unknown): { id: string; value: InputRevision } {
    const graph = graphRef(value);
    const { graph: recorded, graphHash } = this.getGraph(graph);
    const feed = named(input, "feed", readTensor);
    bindGraph(recorded, feed);
    return this.ledger.save<InputRevision>("inputs", { schemaVersion: 1, graph, graphHash, feed });
  }

  getInput(id: unknown): InputRevision {
    return decodeEvidence(this.ledger.get("inputs", digestId(id, "inputId")), readInputRevision);
  }

  private bind(input: unknown) {
    const inputId = digestId(input, "inputId");
    const revision = this.getInput(inputId);
    const { graph, graphHash } = this.getGraph(revision.graph);
    demand(revision.schemaVersion === 1 && revision.graphHash === graphHash,
      "CORRUPT", "输入保存的图指纹与版本不符");
    return { bound: bindGraph(graph, revision.feed), revision, inputId };
  }

  private compile(input: unknown, configuration: unknown): Candidate {
    const { bound } = this.bind(input);
    const plan = planGraph(bound, readConfiguration(configuration));
    tracePlan(bound, plan);
    const { id, ...value } = plan;
    return { id, value };
  }

  previewPlan(input: unknown, configuration: unknown = {}): Candidate {
    return this.compile(input, configuration);
  }

  registerPlan(input: unknown, configuration: unknown = {}): Candidate {
    const { id, value } = this.compile(input, configuration);
    return { id, value: this.ledger.put("plans", id, value) };
  }

  getPlan(id: unknown): Omit<Plan, "id"> {
    const raw = this.ledger.get("plans", digestId(id, "planId"));
    return decodeEvidence(raw, readPlan);
  }

  private prepare(input: unknown, planKey: unknown) {
    const planId = digestId(planKey, "planId");
    const saved = this.getPlan(planId);
    demand(saved.engine === ENGINE, "INCOMPATIBLE", "当前引擎无法执行这个版本的计划");
    const { bound, revision, inputId } = this.bind(input);
    demand(saved.graphHash === revision.graphHash, "PLAN_MISMATCH", "计划与输入所属的图版本不同");
    const plan = planGraph(bound, readConfiguration(saved.config));
    demand(plan.id === planId, "PLAN_MISMATCH", "计划与当前输入形状或执行契约不符");
    return { bound, revision, inputId, plan };
  }

  explainPlan(input: unknown, planKey: unknown) {
    const { bound, plan } = this.prepare(input, planKey);
    return { planId: plan.id, ...tracePlan(bound, plan) };
  }

  comparePlans(input: unknown, baselineKey: unknown, candidateKey: unknown, tolerance: unknown = {}) {
    const { bound, plan: baseline, inputId } = this.prepare(input, baselineKey);
    const { plan: candidate } = this.prepare(inputId, candidateKey);
    return { inputId, ...comparePlansOnInput(bound, baseline, candidate, readTolerance(tolerance)) };
  }

  run(input: unknown, planKey: unknown): { id: string; value: RunEvidence } {
    const { bound, revision, inputId, plan } = this.prepare(input, planKey);
    const trace = tracePlan(bound, plan);
    const result = runPlan(bound, plan);
    verifyStats(trace, result.stats);
    return this.ledger.save("runs", {
      schemaVersion: 1, engine: ENGINE, graph: revision.graph, graphHash: revision.graphHash,
      inputId, planId: plan.id, outputsHash: digest(result.outputs), ...result,
    });
  }

  /**
   * 进程内张量借用办理：宿主直接交出 TypedArray 视图作为图输入，并提供输出目标
   * 区域；工作台按已登记的 inputId/planId（或直接给 graph）执行同一张图，把结果
   * 事务化交付到目标。失败（校验、额度、数值、重叠冲突）时不改动任何宿主缓冲。
   * 该入口不经过 JSON 契约，也不写入运行证据；可被同一宿主反复调用。
   */
  runBorrowed(value: unknown): BorrowRunResult {
    const request = readBorrowRequest(value);
    if (request.inputId !== undefined || request.planId !== undefined) {
      demand(request.inputId !== undefined && request.planId !== undefined, "FORMAT",
        "借用办理需要同时提供 inputId 与 planId");
      const { bound, plan } = this.prepare(request.inputId, request.planId);
      return executeBorrow(bound, plan, request);
    }
    demand(request.graph !== undefined, "FORMAT", "借用办理需要 inputId/planId 或 graph");
    const graphValue = request.graph;
    const isFullGraph = typeof graphValue === "object" && graphValue !== null
      && "schemaVersion" in graphValue && "nodes" in graphValue;
    const graph: Graph = isFullGraph
      ? validateGraph(graphValue)
      : this.getGraph(graphRef(graphValue)).graph;
    return executeBorrowGraph(graph, request);
  }

  /** `runBorrowed` 的语义别名。 */
  borrowRun(value: unknown): BorrowRunResult {
    return this.runBorrowed(value);
  }

  /** `runBorrowed` 的简短别名，突出“借用”。 */
  borrow(value: unknown): BorrowRunResult {
    return this.runBorrowed(value);
  }

  /** `runBorrowed` 的另一常见命名。 */
  runBorrow(value: unknown): BorrowRunResult {
    return this.runBorrowed(value);
  }

  /** `runBorrowed` 的复数张量命名。 */
  borrowTensors(value: unknown): BorrowRunResult {
    return this.runBorrowed(value);
  }

  /** `runBorrowed` 的单数命名。 */
  borrowTensor(value: unknown): BorrowRunResult {
    return this.runBorrowed(value);
  }

  getRun(key: unknown): RunEvidence {
    return decodeEvidence(this.ledger.get("runs", digestId(key, "runId")), readRun);
  }

  inspectRun(key: unknown) {
    const run = this.getRun(key);
    const graph = this.getGraph(run.graph);
    const input = this.getInput(run.inputId);
    const plan = this.getPlan(run.planId);
    demand(graph.graphHash === run.graphHash && input.graphHash === run.graphHash
      && plan.graphHash === run.graphHash && plan.engine === run.engine
      && digest(run.outputs) === run.outputsHash, "CORRUPT", "运行的图、输入、计划或输出证据不相符");
    return { run, graph, input, plan };
  }

  auditRun(key: unknown) {
    const evidence = this.inspectRun(key);
    const { bound } = this.bind(evidence.run.inputId);
    const trace = tracePlan(bound, evidence.plan);
    verifyStats(trace, evidence.run.stats);
    const aliases = new Map<string, string>();
    const outputs = named(evidence.run.outputs, "outputs", readTensor);
    demand(Object.keys(outputs).length === Object.keys(evidence.plan.outputs).length,
      "CORRUPT", "运行输出数与计划不符");
    for (const [name, target] of Object.entries(evidence.plan.outputs)) {
      const output = Object.hasOwn(outputs, name) ? outputs[name] : undefined;
      const spec = bound.specs.get(target)!;
      demand(output && output.dtype === spec.dtype && sameShape(output.shape, spec.shape),
        "CORRUPT", `归档输出 ${name} 的张量合同不符`);
      const checksum = digest(output);
      demand(!aliases.has(target) || aliases.get(target) === checksum,
        "CORRUPT", `输出 ${name} 与同一图值的另一别名不一致`);
      aliases.set(target, checksum);
    }
    return { runId: digestId(key, "runId"), outputsHash: evidence.run.outputsHash, trace, verified: true };
  }

  replayRun(key: unknown) {
    const { run: old } = this.inspectRun(key);
    const { bound, plan } = this.prepare(old.inputId, old.planId);
    const execution = runPlan(bound, plan);
    const outputsHash = digest(execution.outputs);
    return { matched: outputsHash === old.outputsHash, outputsHash, execution };
  }

  reference(input: unknown, planKey: unknown) {
    const { bound, inputId, plan } = this.prepare(input, planKey);
    const outputs = this.referenceOutputs(bound, plan);
    return { inputId, planId: plan.id, outputsHash: digest(outputs), outputs };
  }

  private referenceOutputs(bound: ReturnType<typeof bindGraph>, plan: Plan) {
    const totalElements = plan.sources.reduce((n, id) => n + bound.sources.get(id)!.data.length, 0)
      + plan.steps.reduce((n, step) => n + count(step.spec.shape), 0);
    const referenceVisits = plan.steps.reduce((n, step) => {
      if (step.call.kind !== "matmul-packed") return n + step.visits;
      return n + count(step.spec.shape) * step.call.layout.k;
    }, 0);
    demand(referenceVisits <= MAX_REFERENCE_VISITS && totalElements <= MAX_REFERENCE_ELEMENTS,
      "REFERENCE_LIMIT", "这次输入超过独立参考路径的小图范围");
    return executeReference(bound, activeValues(bound));
  }

  calibrate(input: unknown, planKey: unknown, rawTolerance: unknown = {}): { id: string; value: CalibrationEvidence } {
    const tolerance = readTolerance(rawTolerance);
    const { bound, revision, inputId, plan } = this.prepare(input, planKey);
    const reference = this.referenceOutputs(bound, plan);
    const candidate = runPlan(bound, plan);
    const differences = compare(candidate.outputs, reference, tolerance);
    return this.ledger.save("calibrations", {
      schemaVersion: 1, engine: ENGINE, graphHash: revision.graphHash, inputId, planId: plan.id,
      candidateHash: digest(candidate.outputs), referenceHash: digest(reference), tolerance,
      passed: differences.every(output => output.failures === 0), differences,
    });
  }

  getCalibration(key: unknown): CalibrationEvidence {
    const record = decodeEvidence(this.ledger.get("calibrations", digestId(key, "calibrationId")), readCalibration);
    const input = this.getInput(record.inputId);
    const plan = this.getPlan(record.planId);
    demand(input.graphHash === record.graphHash && plan.graphHash === record.graphHash && plan.engine === record.engine,
      "CORRUPT", "校准记录与输入及计划的归属不一致");
    const names = record.differences.map(entry => entry.name).sort();
    demand(digest(names) === digest(Object.keys(plan.outputs).sort()), "CORRUPT", "校准输出与计划不符");
    return record;
  }
}
