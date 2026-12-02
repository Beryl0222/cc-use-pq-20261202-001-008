import { integer } from "./graph/wire.js";
import { workbenchServer } from "./workbench/http.js";
import { DEFAULT_DATA_DIR, errorBody } from "./workbench/transport.js";

try {
  const port = integer(Number(process.env.PORT ?? "3000"), "PORT", 0, 65535);
  const server = workbenchServer(process.env.TENSOR_HOME ?? DEFAULT_DATA_DIR);
  server.once("error", error => {
    process.stderr.write(JSON.stringify({ error: errorBody(error) }) + "\n");
    process.exitCode = 1;
  });
  server.listen(port, "127.0.0.1", () => {
    const address = server.address();
    if (address && typeof address !== "string") {
      process.stdout.write(`张量工作台正在监听 http://127.0.0.1:${address.port}\n`);
    }
  });
} catch (failure) {
  process.stderr.write(JSON.stringify({ error: errorBody(failure) }) + "\n");
  process.exitCode = 1;
}
