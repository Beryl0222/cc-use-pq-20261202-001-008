# 张量推理工作台

内容团队可以用合成字幕特征复核 CPU 图的计算结果，在登记执行计划前核对张量缓冲容量，并用原来的输入、图和计划回读过去的结果。

## 启动

需要 Node.js 22 或更新版本。开发依赖按 `package-lock.json` 安装，业务运行只使用 Node.js 内置模块。

```sh
npm run build
npm test
npm run acceptance
PORT=3000 npm start
```

服务监听本机 `127.0.0.1`。用 `GET /health` 查看引擎和记录目录状态。服务和 CLI 都用 `TENSOR_HOME` 指定记录目录，默认 `.tensor-workbench/`。记录写入需要支持原子硬链接和目录同步的本地文件系统。

## 办理接口

HTTP 使用 `POST /v1/<操作>` 和 `application/json`。CLI 使用 `npm run --silent workbench -- <操作> <JSON文件>`，文件为 `-` 或省略时读标准输入。除健康检查外，两者使用相同的 JSON 请求字段和返回值。程序内可从构建产物 `dist/src/workbench/workbench.js` 导入 `Workbench`，编译器同时生成类型声明。

| 操作 | 请求字段 | 返回 |
| --- | --- | --- |
| `register-graph` | `graph` | 图定义和 `graphHash` |
| `get-graph`、`describe-graph` | `id`、`version` | 原始图，或推导出的输入输出合同、固定符号、待绑定约束 |
| `list-versions` | `id` | 已登记的版本和摘要 |
| `register-input` | `graph`（含 `id` 和 `version`）、`feed` | 输入登记 `{id,value}` |
| `preview-plan`、`register-plan` | `inputId`、可选 `config` | 计划 `{id,value}`，登记后才可执行 |
| `explain-plan` | `inputId`、`planId` | 每一步的占用、释放及保留值 |
| `run` | `inputId`、`planId` | 输出及运行证据 `{id,value}` |
| `reference` | `inputId`、`planId` | 独立参考张量和摘要 |
| `calibrate` | `inputId`、`planId`、可选 `tolerance` | 校准证据 `{id,value}` |
| `compare-plans` | `inputId`、`baselinePlanId`、`candidatePlanId`、可选 `tolerance` | 同一输入上的内核、资源统计与输出差异 |
| `get-input`、`get-plan`、`get-run`、`get-calibration` | 各自的 `inputId`、`planId`、`runId` 或 `calibrationId` | 对应归档 |
| `inspect-run`、`audit-run`、`replay-run` | `runId` | 完整归属，保存的证据核对，或用原计划重新计算 |

请求失败使用 `{"error":{"code":"…","message":"…"}}`。任何预算拒绝都发生在计划登记之前。并发登记同一图版本时，相同内容可幂等重试。不同内容使用新版标识，旧记录仍按原来的图、输入和计划工作。执行数值失败不会保存成功证据。运行耗时是观测值，输出指纹仅依赖张量数据。

## 图与数值

图协议版本为 `schemaVersion: 1`。图和输入的完整示例见 `fixtures/subtitle.json`。每个张量使用 `{dtype, shape, data}`，按行主序铺平，支持 `f32`、`f64` 和形状为 `[]` 的标量。每轴至少有一个元素，最多六轴，每个张量最多 1,048,576 个元素。输入声明的形状可以包含符号，同一符号在同一次绑定中必须处处一致。图描述用 `null` 表示依赖广播结果、尚无法预定的维度。索引、名称和参数在登记或绑定时校验，每个输入均须提供。

`add` 与 `mul` 从末轴对齐广播。矩阵乘在末两轴执行，前缀批轴可广播。`relu`、`transpose`、`sum`、`mean` 和 `softmax` 保持输入类型。规约与 softmax 支持负轴，规约还可通过 `keepDims` 保留长度为一的轴。中间标量计算使用 JavaScript Number，逐节点写回时舍入至声明类型。求和和矩阵乘按收缩轴顺序进行，平均按顺序累积，溢出风险存在时先以切片绝对最大值缩放再还原，softmax 沿指定轴先减最大值再指数归一化。无限值和 NaN 会被拒绝，正负零统一写为零。

校准逐元素比较 `|实际-参考| <= absolute + relative * |参考|`。默认 `absolute=1e-7`，`relative=1e-6`，两者可显式设为零。无法以有限数字表示的最大误差字段返回 `null`。参考运行限于小图，最多 50 万个驻留张量元素和 200 万次元素访问单位。

## 预算与运行证据

`config` 可指定 `budgetBytes`（默认 32 MiB，上限 256 MiB）、`buffers`（`auto`、`fresh`、`reuse`）和 `kernels`（`auto`、`scalar`、`tiled`、`packed`）。自动缓冲策略先尝试为每个步骤分配独立槽，预算紧张时尝试复用。同精度的空闲槽按所需容量匹配，生产时仍被上游步骤或输出引用的槽保持占用。共享输出使用同一图值，各命名输出可以独立读取。自动内核按具体形状决定是否打包矩阵，打包暂存或工作量超出上限时尝试标量路径。显式选择的内核策略保留其资源承诺。

预算计入本次实际物化的源张量、所有缓冲槽和内核复用暂存区的底层字节。JSON、Node.js 运行时开销和参考路径另有范围约束。物理容量与每步在用的张量容量分别记录，输出复制按导出元素上限约束。审计按照原计划重新数消费者和释放时机，逐步比对运行的数据访问次数、缓冲槽、暂存区及引用关系。
