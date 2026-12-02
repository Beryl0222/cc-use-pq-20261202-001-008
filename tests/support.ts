import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TestContext } from "node:test";
import { Graph, Node } from "../src/graph/contract.js";
import { DType, TensorLiteral } from "../src/graph/tensor.js";
import { WorkbenchError } from "../src/graph/wire.js";
import { Workbench } from "../src/workbench/workbench.js";

export function temporary(t: TestContext): string {
  const path = mkdtempSync(join(tmpdir(), "tensor-test-"));
  t.after(() => rmSync(path, { recursive: true, force: true }));
  return path;
}

export function literal(shape: number[], data: number[], dtype: DType = "f32"): TensorLiteral {
  return { dtype, shape, data };
}

export function demo() {
  return JSON.parse(readFileSync(new URL("../../fixtures/subtitle.json", import.meta.url), "utf8")) as {
    graph: Graph;
    feed: Record<string, TensorLiteral>;
  };
}

export function graph(nodes: Node[], outputs: Graph["outputs"], inputs: Graph["inputs"] = {}): Graph {
  return { schemaVersion: 1, id: "graph", version: "v1", constants: {}, inputs, nodes, outputs };
}

export function code(value: string) {
  return (error: unknown): boolean => error instanceof WorkbenchError && error.code === value;
}

export function registered(t: TestContext) {
  const path = temporary(t);
  const bench = new Workbench(path);
  const sample = demo();
  bench.registerGraph(sample.graph);
  const ref = { id: sample.graph.id, version: sample.graph.version };
  const input = bench.registerInput(ref, sample.feed);
  return { path, bench, sample, ref, input };
}
