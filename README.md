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

HTTP 与 CLI 只承载 JSON 契约；推理调用方与工作台同进程时，还可以使用下文的[进程内张量借用](#进程内张量借用borrow)接口，直接在宿主的 `TypedArray` 视图上计算并把结果交付回宿主区域，全程不经过 JSON 序列化。

## 进程内张量借用（Borrow）

`Workbench` 除上表的 JSON 操作外，提供可被同一宿主反复调用的借用办理 `runBorrowed(request)`（别名 `borrowRun`、`borrow`、`runBorrow`、`borrowTensors`、`borrowTensor`）。它不写运行证据，也不改变文件与 HTTP 路径的 JSON 契约。

请求以图输入名为键交出**借用视图**，以图输出名为键提供**交付目标**：

```ts
import { Workbench } from "./dist/src/workbench/workbench.js";

const bench = new Workbench(".tensor-workbench");
const graphRef = { id: "subtitle", version: "v1" };
const input = bench.registerInput(graphRef, feed);
const plan = bench.registerPlan(input.id, { budgetBytes: 32 * 1024 * 1024 });

const features = new Float32Array([1, 2, -1, 1]);      // 宿主缓冲区
const scoreOut = new Float32Array(4);
const qualityOut = new Float32Array(2);

const report = bench.runBorrowed({
  inputId: input.id,
  planId: plan.id,
  borrows: {
    // 视图 = dtype + 逻辑 shape + 宿主 TypedArray；
    // offset 是相对 data[0] 的元素偏移（默认 0），strides 是各轴元素步长（默认行主序稠密步长）。
    features: { dtype: "f32", shape: [2, 2], data: features },
    // 切片/转置视图示例：宿主 [3,2] 稠密缓冲按 [2,3] 转置视图描述
    // transposed: { dtype: "f32", shape: [2, 3], data: host32, strides: [1, 2] },
  },
  targets: {
    score: { data: scoreOut }, // 目标默认按输出合同稠密写入，data 容量必须足够
    preview: scoreOut,         // 目标也可以直接给裸 TypedArray
    quality: { data: qualityOut },
    // 目标同样支持 { data, offset, strides } 形式的非稠密交付布局
  },
  extraBytes: 4 * 1024 * 1024, // 本次允许工作台额外新建的张量内存（字节）
});
// 成功后 scoreOut / qualityOut 已持有各自输出；report.values 另带 JSON 同形结果便于断言。
```

也可以不走登记台账，直接传完整图：`bench.runBorrowed({ graph: <图定义>, borrows, targets, extraBytes, config })`；`graph` 为 `{id, version}` 时从记录目录读取。需要更底层时可从 `dist/src/workbench/borrow.js`（或 `dist/src/borrow.js`）导入 `borrowTensors(bound, plan, request)`、`executeBorrow`、`BorrowSession`/`createBorrowSession(bench)` 与全部类型，构建会生成声明文件。

**数值解释与物化披露。** 连续（规范稠密步长且边界合法）的借用视图直接以 `subarray` 零拷贝喂给内核，省掉整份输入复制，报告中 `borrows.<名>.mode` 为 `"direct"`、`chargedBytes` 为 0。可合法访问的非连续视图（切片、转置等任意元素步长）按逻辑坐标逐个取值、物化为连续稠密副本后执行，数值语义与 JSON 路径完全一致；此时 `mode` 为 `"materialized"`，`chargedBytes` 为副本字节，`reason` 说明不能直接借用的原因，顶层 `materialized` 与 `notes` 汇总本次额外物化。

**按实际字节位置判别名。** 每个视图都按 `ArrayBuffer`、`TypedArray.byteOffset`、元素宽度与各轴步长枚举实际占用的字节区间；`report.aliases` 给出缓冲分组、输入—目标字节相交（`inputTargetAliases`）、目标间重叠（`targetOverlaps`）以及同一缓冲上范围不相交的视图对（`disjointSharing`）。同一块底层存储但范围不相交的视图互不阻挡，也不会被复制。

**别名与重叠的安全交付。** 所有内核都在工作台私有的计划槽与暂存区中运行，借用的宿主输入只读；整图全部算子成功、且重叠一致性校验通过后，才第一次写宿主目标。因此：

- 目标区域与仍有消费者的输入共用字节时，不会在内核里就地覆盖输入（避免改掉后一分支的输入）；计算在私有缓冲完成，再事务交付，`outputs.<名>.aliasedInputs` 与 `reason` 披露该情况。
- 多个目标字节重叠时，只有重叠范围内所有待写入字节逐字节一致才成功；不一致抛 `OVERLAP` 且不写任何目标。一致时各目标仍分别写入自己完整的逻辑输出。
- 输出直接引用借入的根输入、且其目标与该输入别名时，工作台保留一份私有结果副本再交付（`commit: "reserve-copy"`，计入 `deliveryReserveBytes`），杜绝边读边写。
- 任何办理失败——非法视图、容量不足、额度拒绝、算子 `NUMERIC`、重叠冲突——都不会改动调用方已交出的任何缓冲；尤其是前一个算子结果已算出、后一个算子数值失败时，目标也保持调用前内容。失败后宿主可立即用原数据或新数据再次调用。

**本次额度。** `extraBytes` 默认 32 MiB、上限 256 MiB。无论借用了多少外部空间，只有工作台本次新建的张量内存计入额度：图常量物化（`constantsBytes`）、非稠密输入副本（`materializedInputsBytes`）、计划缓冲槽（`slotsBytes`）、内核暂存（`scratchBytes`）和为保证交付保留的副本（`deliveryReserveBytes`），合计为 `memory.chargedBytes`；宿主借用与目标空间只在 `memory.externalBytes` 中观测，不占额度。额度不足抛 `BUDGET`，`details` 含 `allowanceBytes`、`chargedBytes` 与分项。借用相关错误码还包括 `FORMAT`（描述/参数非法）、`SHAPE`（形状、秩、步长、越界或目标容量不足）、`DTYPE`（精度不符）、`INPUT`/`TARGET`（名称缺失或多余）、`OVERLAP`（重叠写入不一致）与 `NUMERIC`（内核数值失败，规则同 JSON 运行）。

## 图与数值

图协议版本为 `schemaVersion: 1`。图和输入的完整示例见 `fixtures/subtitle.json`。每个张量使用 `{dtype, shape, data}`，按行主序铺平，支持 `f32`、`f64` 和形状为 `[]` 的标量。每轴至少有一个元素，最多六轴，每个张量最多 1,048,576 个元素。输入声明的形状可以包含符号，同一符号在同一次绑定中必须处处一致。图描述用 `null` 表示依赖广播结果、尚无法预定的维度。索引、名称和参数在登记或绑定时校验，每个输入均须提供。

`add` 与 `mul` 从末轴对齐广播。矩阵乘在末两轴执行，前缀批轴可广播。`relu`、`transpose`、`sum`、`mean` 和 `softmax` 保持输入类型。规约与 softmax 支持负轴，规约还可通过 `keepDims` 保留长度为一的轴。中间标量计算使用 JavaScript Number，逐节点写回时舍入至声明类型。求和和矩阵乘按收缩轴顺序进行，平均按顺序累积，溢出风险存在时先以切片绝对最大值缩放再还原，softmax 沿指定轴先减最大值再指数归一化。无限值和 NaN 会被拒绝，正负零统一写为零。

校准逐元素比较 `|实际-参考| <= absolute + relative * |参考|`。默认 `absolute=1e-7`，`relative=1e-6`，两者可显式设为零。无法以有限数字表示的最大误差字段返回 `null`。参考运行限于小图，最多 50 万个驻留张量元素和 200 万次元素访问单位。

## 预算与运行证据

`config` 可指定 `budgetBytes`（默认 32 MiB，上限 256 MiB）、`buffers`（`auto`、`fresh`、`reuse`）和 `kernels`（`auto`、`scalar`、`tiled`、`packed`）。自动缓冲策略先尝试为每个步骤分配独立槽，预算紧张时尝试复用。同精度的空闲槽按所需容量匹配，生产时仍被上游步骤或输出引用的槽保持占用。共享输出使用同一图值，各命名输出可以独立读取。自动内核按具体形状决定是否打包矩阵，打包暂存或工作量超出上限时尝试标量路径。显式选择的内核策略保留其资源承诺。

预算计入本次实际物化的源张量、所有缓冲槽和内核复用暂存区的底层字节。JSON、Node.js 运行时开销和参考路径另有范围约束。物理容量与每步在用的张量容量分别记录，输出复制按导出元素上限约束。审计按照原计划重新数消费者和释放时机，逐步比对运行的数据访问次数、缓冲槽、暂存区及引用关系。
