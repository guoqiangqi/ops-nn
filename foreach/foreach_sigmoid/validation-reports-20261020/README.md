# ForeachSigmoid 验证交付副本（2026-10-20 轮次）

本目录是**验证产物副本**，不是算子源码，也不参与算子仓构建。原件与全部证据保留在任务工作区，可逐文件回溯（见 `MANIFEST.md`）。

## 1. 版本锚点

| 项 | 检查时（证据所依据） | 拷贝时（2026-10-22） |
| --- | --- | --- |
| `ops-nn` | detached HEAD `608b6714e9946d294685bce090b5dd5875f67d9d`，`foreach/foreach_sigmoid` 工作树干净 | 已切到 `fix/max_pool3d_grad_simt_int64_index` @ `380fb2b651225a531344f8f8fa748ae7b6628317`（其他任务操作，非本副本产生） |
| `operator-artifacts`（用例与资料） | `98630857570ffa62f7a695a966404c90222a88b9` | 同左 |
| 验证框架 `CannbotHarness` | `9c10a1b91a2b35287102e857a191f8a8d3b6cf4e` | `d55b76cf479eee4d334a8ea5236e6f7bb0169668` |

> 两个版本差异集中在 `op_host/op_api/aclnn_foreach_sigmoid.*` 等 ACLNN 接口源码（`608b6714` 快照不存在，新分支补齐）。本轮 ACLNN 接口源码相关检查按缺证据处理，未切换到用户未选定的工作树版本。

## 2. 结论摘要

| 维度 | 结论 | 计数 |
| --- | --- | --- |
| 静态检查 | **COMPLETED_WITH_ISSUES**（质量标签 NEEDS_REVISION，仅用于报告） | 87 项预定义检查全部完成并逐条复核（78 已完成 + 9 不适用）；17 条 finding（7 P1 / 10 P2）+ 3 条复核补充观察；1 条初检被复核否定 |
| ST 用例评审 | 评审 **COMPLETE**，设计覆盖 **PARTIAL** | 267 项场景检查：COVERED 89、DEFECT 25、GAP 77、不适用 76；22 条发现（均 P2） |
| 设备执行 | **NOT_REQUESTED** | 本轮未编包、未安装、未上板；任何“覆盖”均为声明层面，**不等于执行通过** |

静态 P1 集中在 arch35 Tiling 缺校验：列表内 dtype 一致性（`CODE.03/1`）、维度 ≤8（`CODE.04/1`）、输出描述符与 `out shape size ≥ x`（`CODE.04/2`，out 偏小时 SIMT 内核按输入元素数写回，存在越界写设备内存风险）；另有 TorchAIR vendored `op_proto` 缺 `DT_BF16`（`ROUTE.09/1`）。

## 3. 目录内容

```
reports/   静态检查报告、ST 用例评审报告、用例修订建议（md + csv）
cases/     as-reviewed：评审实际消费的合并副本（含 .sources.json 逐行来源）
           originals：7 份已绑定的原始交付 CSV（字节与原件一致）
           BINDING.md：接口/等级绑定依据与未导入项原因
MANIFEST.md  25 个副本与源文件的逐字节一致性校验结果
```

## 4. 已知统计缺陷（勿据此下结论）

ST 报告的「Shape 大小占比与容量边界」「int32 / 4G 元素 / 4GiB 字节见证」两节，对 TensorList 型用例（foreach 家族）全部退化为 `unknown` / 无见证：框架按单张量解析嵌套 shape，无法解出列表成员。属框架统计缺陷，最小复现与草稿见任务工作区 `FRAMEWORK-ISSUE-DRAFT.md`（本环境无 GitCode 认证，未提交；至 `d55b76c` 仍可复现）。

## 5. 使用提示

- 本目录在 `ops-nn` 工作树中为**未跟踪新增**，请勿随算子改动一起 `git add .` 提交到上游。
- 修订建议表为派单材料，用例与算子的实际修改由作者侧执行；本轮验证未改动任何用例原件与算子源码。
