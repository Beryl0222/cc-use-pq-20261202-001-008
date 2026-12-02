import { errorBody, fromFile, DEFAULT_DATA_DIR } from "./workbench/transport.js";
import { commandName, COMMANDS, dispatch } from "./workbench/commands.js";
import { Workbench } from "./workbench/workbench.js";
import { demand, WorkbenchError } from "./graph/wire.js";

async function main(args: string[]): Promise<void> {
  const [action, path] = args;
  if (action === "--help" || action === undefined) {
    process.stdout.write("用法 npm run workbench -- <操作> [JSON文件或-]\n"
      + "环境变量 TENSOR_HOME 指定记录目录。操作如下。\n" + COMMANDS.join("\n") + "\n");
    return;
  }
  demand(args.length <= 2, "FORMAT", "操作只接收一个 JSON 文件参数");
  const operation = commandName(action);
  const data = await fromFile(path).catch(error => {
    if (error instanceof WorkbenchError) throw error;
    throw new WorkbenchError("INPUT_FILE", "无法读取请求文件");
  });
  const result = dispatch(new Workbench(process.env.TENSOR_HOME ?? DEFAULT_DATA_DIR), operation, data);
  process.stdout.write(JSON.stringify(result) + "\n");
}

main(process.argv.slice(2)).catch((error: unknown) => {
  process.stderr.write(JSON.stringify({ error: errorBody(error) }) + "\n");
  process.exitCode = 1;
});
