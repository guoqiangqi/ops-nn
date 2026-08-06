# 旧 `NOT_CHANGED` 与新 `MeetRequirements` 映射审计

## 1. 审计目的和执行边界

本文在旧代码 `NOT_CHANGED` 清单基础上，核对当前 `PatternFusionPass` 的三个层次：

1. `Patterns()`：拓扑不满足时不产生匹配结果；
2. `MeetRequirements()` 及其本地判断函数：对已经匹配的候选返回 `true/false`；
3. `Replacement()`：只负责构造目标图，不承担正常融合拒绝。

本次只增加可追踪注释和诊断日志，不改变当前布尔判定、Pattern 数量、融合白名单或目标图结构。

旧代码依据：

- 旧 Pass：`canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`
- 提交：`f2bab1800e1e50381fdf84ec9b120483687d1382`
- SHA-256：`b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d`
- 旧返回清单：[03_old_pass_not_changed_paths.md](03_old_pass_not_changed_paths.md)

## 2. 为什么不是“18 项全部写成 MeetRequirements 的 18 个 if”

新框架执行顺序是：

```text
Patterns() 匹配拓扑
        ↓
MeetRequirements() 过滤匹配结果
        ↓
Replacement() 构造目标图
```

因此，旧条件可能有三种落点：

| 落点 | 含义 | 是否会进入 `MeetRequirements` |
|---|---|---|
| `PATTERN-NC` | Pattern 拓扑已经排除了该图 | 否 |
| `OLD-NC` | 已匹配候选在判断阶段被拒绝 | 是 |
| `AGGREGATE-NC` | 辅助判断失败后由上层汇总返回 | 是，但不是新的独立条件 |

框架规范还要求保留一小组 `FW-*` 构图检查，例如捕获节点、边界描述和目标输出数量；这些是新框架构图必需条件，不是旧 Pass 新增的业务拒绝。

## 3. 18 项旧返回的映射

| 旧编号 | 当前落点 | 当前代码位置 | 映射结论 |
|---|---|---|---|
| `NC-001` | `OLD-NC` 等价检查 | `AnalyzeBias` 的 `ReadConstTensor` | 新 API 无旧 weight 指针，以无法读取有效 bias Tensor 表达旧空 weight 边界 |
| `NC-002` | `OLD-NC` | `NormalizeConstShape` | 非一维 bias 存在未知维度时拒绝 |
| `NC-003` | `OLD-NC` | `NormalizeConstShape` | 非一维 bias 的 1 维数量不足时拒绝 |
| `NC-004` | `OLD-NC` | `NormalizeConstShape` | Conv2D/DepthwiseConv2D 的一维 bias 长度不等于 Cout 时拒绝 |
| `NC-005` | `PATTERN-NC` + 防御性 `FW` | `MakeOrdinaryPattern`、`BuildPlan` | Tail input1 必须存在；匹配后再次确认仅是结构保护 |
| `NC-006` | `OLD-NC` | `AnalyzeBias` | Variable 只允许 BiasAdd |
| `NC-007` | `PATTERN-NC` + 防御性 `FW` | `MakeReshapePattern`、`BuildPlan` | R 模式 Add.input1 必须连接 Reshape |
| `NC-008` | `OLD-NC` 等价检查 | `BuildPlan`/描述读取 | 新框架以 GNode 描述读取失败表达旧 OpDesc 缺失边界 |
| `NC-009` | `OLD-NC` | `AnalyzeBias` | R 的 Reshape input0 必须是一维 bias |
| `NC-010` | `OLD-NC` | `AnalyzeBias` | R 的 bias 候选 dtype 必须为 fp16/fp32 |
| `NC-011` | `OLD-NC` | `AnalyzeBias` | P 的 Data bias 必须是一维 |
| `NC-012` | `OLD-NC` | `AnalyzeBias` | P 的 Data bias 维度不能未知 |
| `NC-013` | `OLD-NC` 等价检查 | `AnalyzeBias` 固定端口来源解析 | 新 API 不调用旧 `GetWeights`，以唯一 bias 端口和来源解析表达旧“weight 数量为1” |
| `NC-014` | `AGGREGATE-NC` | `BuildPlan` 调用 `NormalizeConstShape` | 汇总 NC-001～NC-004 及 shape 调整失败，不重复增加业务分支 |
| `NC-015` | `OLD-NC` | `AnalyzeBias` | 找不到可用 bias 来源时拒绝 |
| `NC-016` | `PATTERN-NC` + 防御性 `FW` | Pattern 自包含约束、`BuildPlan` | Conv 额外消费者不形成可替换的自包含匹配 |
| `NC-017` | `PATTERN-NC` + 防御性 `FW` | Conv Pattern required inputs、`BuildPlan` | Conv 至少需要输入；目标 IR 还要求 x/filter |
| `NC-018` | `PATTERN-NC` + 防御性 `OLD-NC` | Conv bias optional input、`BuildPlan` | 已有 input2 的 Conv 不属于无 bias Pattern |

### 3.1 不能进入 `MeetRequirements` 的旧条件

`NC-005`、`NC-007`、`NC-016`、`NC-017` 的异常拓扑，在 Pattern 阶段已经不满足完整子图或 required input 条件；没有匹配结果就没有运行时拒绝日志。因此它们在 Pattern 构造处使用注释标记，在 `BuildPlan` 保留防御性确认。

## 4. 当前代码中发现的非旧 `NOT_CHANGED` 拒绝

这些项目本轮只编号、记录和打印日志，不删除、不放宽，也不把它们伪装成旧行为。

| 编号 | 位置 | 当前行为 | 旧代码对应 | 本轮结论 |
|---|---|---|---|---|
| `FW-001` | `HasRequiredConvAttrs` | 缺少 `strides` 或 `pads` 时拒绝 | 旧代码未以同样的前置判断返回 `NOT_CHANGED`；新目标 Conv IR 将其声明为必需属性 | 目标图构造必要条件，保留并单独标记 |
| `FW-002` | `BuildPlan` 的 capture、边界输入/描述、输出读取 | 框架信息不完整时拒绝 | 旧 API 行为不能直接映射到新接口 | 防止 Replacement 构图失败，保留并单独标记 |
| `FW-003` | `BuildPlan` 的 R single/double 输出拓扑检查 | 替换输出数量或旁路无法确定时拒绝 | 旧代码删除 Tail 后保留图连接，但没有新 Pattern 输出映射 | 新框架目标图构造检查，保留并单独标记 |
| `FW-004` | `BuildPlan` 的 Conv required input 检查 | x 或 filter 任一缺失时拒绝 | 旧代码只明确检查 Conv 至少存在一个数据输入 | 新目标 Conv IR 同时要求 x/filter，保留并单独标记 |
| `EXTRA-001` | `IsStaticDesc` 的统一 dtype/format/shape 非空和负维门槛 | 描述不完整或动态时拒绝 | 旧代码只在特定 bias shape 分支检查未知维度 | 当前范围外的统一描述收紧，暂不改变 |
| `EXTRA-002` | `AnalyzeBias` 的 R shape 来源、Const shape、shape dtype 检查 | 非 Const-backed Data、非 int32/int64 或可读 Const shape 时拒绝 | 旧 `.cc` 没有同名显式检查 | 额外行为，暂不改变 |
| `EXTRA-003` | `AddBroadcastCanPreserveOutputRank` | Add 广播 rank 无法满足当前证明时拒绝 | 旧 `.cc` 没有该独立检查 | 额外行为，暂不改变 |
| `EXTRA-004` | `AnalyzeBias` 的 Data 父节点、Const payload 和正维度检查 | 来源无法解析、payload 不完整或维度非正时拒绝 | 旧代码只明确检查特定来源、rank 和未知维度；这些完整性条件未作为独立 `NOT_CHANGED` 检查 | 额外行为，暂不改变 |
| `EXTRA-005` | 原 Conv 直接图输出检查 | Conv 原输出同时作为图输出时拒绝 | 旧代码未明确列出该拒绝 | 当前替换输出设计限制，暂不改变 |
| `EXTRA-006` | `QueryPlatform` 失败返回 `false` | 平台查询失败时当前 Pass 跳过候选 | 旧 `CheckPlatform` 失败状态是 `FAILED`，不是 `NOT_CHANGED` | 状态语义差异，暂不改变 |

`EXTRA-*` 不代表本轮已经批准为功能需求；它们只是当前代码存在的、需要避免与旧行为混淆的拒绝点。

## 5. 日志规范

参考同仓 `max_pool_fusion_pass.cpp`、`prelu_grad_fusion_pass.cpp` 和 `common/inc/error_util.h`：

- 预期跳过融合使用 `OPS_LOG_D`；
- 框架或描述读取失败也使用带编号的诊断日志，便于区分 `FW-*` 与 `OLD-NC-*`；
- Pattern 未匹配的候选不会调用 `MeetRequirements`，因此 `PATTERN-NC-*` 只添加源码注释，不虚构运行时日志；
- 本轮不使用日志改变返回值，不在 `Replacement` 中新增正常拒绝逻辑。

## 6. 复核闸门

本次代码改动关闭条件：

1. 18 个旧编号全部出现在本表，且每项都有 `PATTERN-NC`、`OLD-NC` 或 `AGGREGATE-NC` 落点；
2. `EXTRA-*` 和 `FW-*` 不被误写成旧代码行为；
3. 仅增加注释、日志和头文件引用，不改变任何 `return false` 的条件；
4. 通过源码静态检查确认旧编号、额外编号和日志调用齐全；
5. 运行定向构建/UT；若出现与本次日志改动无关的失败，单独记录，不顺手修改。
