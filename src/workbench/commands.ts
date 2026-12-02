import { demand, fields, identifier } from "../graph/wire.js";
import { Workbench } from "./workbench.js";

export const COMMANDS = [
  "register-graph", "get-graph", "describe-graph", "list-versions", "register-input", "get-input",
  "preview-plan", "register-plan", "get-plan", "explain-plan", "compare-plans", "run", "get-run",
  "inspect-run", "audit-run", "replay-run", "reference", "calibrate", "get-calibration",
] as const;

export type Command = typeof COMMANDS[number];

export function commandName(value: unknown): Command {
  const name = identifier(value, "operation");
  demand(COMMANDS.includes(name as Command), "UNKNOWN_OPERATION", `未知操作 ${name}`);
  return name as Command;
}

export function dispatch(workbench: Workbench, command: Command, request: unknown): unknown {
  switch (command) {
    case "register-graph": {
      const body = fields(request, command, ["graph"]);
      return workbench.registerGraph(body.graph);
    }
    case "get-graph":
      return workbench.getGraph(request);
    case "list-versions":
      return workbench.listVersions(identifier(fields(request, command, ["id"]).id, "id"));
    case "describe-graph":
      return workbench.describeGraph(request);
    case "register-input": {
      const body = fields(request, command, ["graph", "feed"]);
      return workbench.registerInput(body.graph, body.feed);
    }
    case "get-input":
      return workbench.getInput(fields(request, command, ["inputId"]).inputId);
    case "preview-plan":
    case "register-plan": {
      const body = fields(request, command, ["inputId"], ["config"]);
      return command === "preview-plan"
        ? workbench.previewPlan(body.inputId, body.config)
        : workbench.registerPlan(body.inputId, body.config);
    }
    case "get-plan":
      return workbench.getPlan(fields(request, command, ["planId"]).planId);
    case "explain-plan": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.explainPlan(body.inputId, body.planId);
    }
    case "compare-plans": {
      const body = fields(request, command, ["inputId", "baselinePlanId", "candidatePlanId"], ["tolerance"]);
      return workbench.comparePlans(body.inputId, body.baselinePlanId, body.candidatePlanId, body.tolerance);
    }
    case "run": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.run(body.inputId, body.planId);
    }
    case "get-run":
      return workbench.getRun(fields(request, command, ["runId"]).runId);
    case "inspect-run":
      return workbench.inspectRun(fields(request, command, ["runId"]).runId);
    case "audit-run":
      return workbench.auditRun(fields(request, command, ["runId"]).runId);
    case "replay-run":
      return workbench.replayRun(fields(request, command, ["runId"]).runId);
    case "reference": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.reference(body.inputId, body.planId);
    }
    case "calibrate": {
      const body = fields(request, command, ["inputId", "planId"], ["tolerance"]);
      return workbench.calibrate(body.inputId, body.planId, body.tolerance);
    }
    case "get-calibration":
      return workbench.getCalibration(fields(request, command, ["calibrationId"]).calibrationId);
  }
}
