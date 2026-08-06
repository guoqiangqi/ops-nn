# BiasAdd-Conv 新代码简化初步分析

状态：仅分析，未执行代码修改  
日期：2026-08-03  
适用文件：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`  

## 1. 分析目的

本报告分析当前新框架 BiasAdd-Conv 融合实现是否存在可以安全收敛的重复代码，目标是：

- 保留现有中文注释和功能说明；
- 不改变哪些图融合、哪些图不融合的结论；
- 不改变 T/C/R/P 分类；
- 不改变八类 Pattern 的输入、输出和边界结构；
- 不改变融合后的目标图；
- 不改变失败时原图不被部分修改的行为；
- 只识别后续可以逐项验证的简化候选；
- 本轮不修改生产代码、UT 或既有规范文档。

本报告不把“行数更少”本身作为成功标准。若减少行数会降低可读性、隐藏行为边界或改变错误处理，则不属于安全简化。

## 2. 参考基线和范围

### 2.1 行为基线

旧实现只作为外部行为基线，关注：

1. 哪些输入图融合；
2. 哪些输入图不融合；
3. 融合后的外部图结构。

旧代码：

`/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`

当前新代码：

`/mnt/workspace/gitCode/yan_sui/ops-nn/conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`

不把旧 API 调用方式作为新代码的实现模板。

### 2.2 简化约束

每一处后续简化必须满足至少一个条件，并且不能违反其他条件：

- 旧代码明确支持的融合场景仍然融合；
- 旧代码明确拒绝的场景仍然拒绝；
- 新框架目标图仍然可以合法构造；
- 目标 Conv 的 bias input2、输入来源、下游和图输出保持不变；
- R single/double 的输出数量和输出顺序保持不变；
- 中文注释不因减少行数而删除；必要时只允许移动或补充注释；
- 不能修改需求、Pattern 数量、融合白名单或拒绝白名单。

如果无法证明简化前后行为完全一致，则暂不修改。

## 3. 当前规模事实

只读统计结果如下：

| 指标 | 旧 `.cc` | 当前新 `.cpp` |
|---|---:|---:|
| 文件总行数 | 393 | 1084 |
| 显式 `if` 数量 | 17 | 128 |
| `return` 数量 | 45 | 146 |
| `CompliantNodeBuilder` 出现次数 | 0 | 31 |
| 主要函数数量 | 约 7 个 | 约 29 个辅助/主函数 |

注释和空行的增加不能解释整体差异。当前差异的主要来源是新框架把旧 API 隐藏的匹配、边界、构图、属性、描述和 InferShape 操作显式展开，以及后续加入了较多检查和审计逻辑。

历史行数也说明膨胀是逐步形成的：

| 版本 | 行数 |
|---|---:|
| 初始迁移提交 `8c7b7dba1` | 657 |
| 后续进度提交 `9878f4da2` | 1043 |
| 当前工作区 | 1084 |

因此，不能把当前全部 1084 行都视为新框架的最低必要代码；也不能把所有额外代码直接视为无效代码。必须按候选项逐项核对。

## 4. 代码区域归因

### 4.1 Pattern 构造区域：暂不压缩

位置：

- `MakeOrdinaryPattern()`，约 453–503 行；
- `MakeReshapePattern()`，约 504–536 行；
- `Patterns()`，约 963–976 行。

当前 Pattern 数量为八种：

- 三种 Conv × Add/BiasAdd 六种普通 Pattern；
- R single；
- R double。

这里的显式结构是新 PatternFusionPass 必须表达的内容，特别是：

- R 的 Reshape 必须包含 bias 数据输入和 shape 输入；
- R single 和 R double 的输出数量不同；
- 替换图输出顺序必须与 Pattern 输出顺序一致。

结论：不通过减少 Pattern 数量、删除 R double 或把不同输出结构合成一个 Pattern 来压缩代码。

### 4.2 节点、描述和边界辅助函数：只做重复性核查

位置约 100–305 行，主要包括：

- 节点类型和名称读取；
- 节点身份比较；
- 输入源查询；
- TensorDesc 校验和读取；
- Const Tensor 读取；
- 父图 Const 判断；
- MatchResult 捕获节点读取；
- 边界输入和边界端口映射；
- 平台和 FixPipe 查询。

这些函数分别对应新框架中旧 API 没有的显式步骤。当前没有证据可以直接删除其中某个函数。

可后续核对的方向：

1. 是否有只被调用一次且不提供语义命名的包装函数；
2. 是否有两个函数对同一 TensorDesc 做完全相同的检查；
3. 是否有重复的错误处理但返回结果完全一致。

注意：不能因为函数短就删除。`GetBoundaryInputDesc()` 的输入描述和源节点输出描述回退逻辑，可能是边界输入构造所必需的；`SameNode()` 也不能未经验证改为指针比较。

### 4.3 bias 分析区域：不做行数压缩

位置：[AnalyzeBias()](../op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp:549)，约 549–717 行。

该函数包含：

- R 模式 bias/shape 端口处理；
- Variable + BiasAdd 训练路径；
- Const 路径；
- Const-backed Data 路径；
- FixPipe Placeholder 路径；
- shape 规范化；
- 失败原因和日志。

这些分支直接影响 T/C/R/P 融合结果。即使可以把多个分支合并成更短的条件表达式，也可能造成：

- Variable + Add 被错误接受；
- Const-backed Data 错误降级为 P；
- R 的 shape 输入被当成 bias；
- 旧代码明确拒绝的情况进入融合。

结论：当前不以压缩 `AnalyzeBias()` 为目标。若后续需要改善可读性，只能把已经确认独立的分支提取成带明确语义名称的函数；这可能增加少量行数，但不属于本轮“减少行数”的候选。

### 4.4 FusionPlan 构建区域：有候选，但风险较高

位置：[BuildPlan()](../op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp:718)，约 718–899 行。

这里同时处理：

- 捕获节点；
- Pattern 类型识别；
- Conv/Tail 拓扑；
- 已有 bias 和输入检查；
- 边界输入；
- R 的 bias/shape 端口；
- R single/double 输出；
- 描述读取；
- 平台查询；
- bias 分类；
- Add 广播检查。

可以研究的候选是：

#### 候选 S-001：合并 R 输出遍历

当前代码分别遍历 boundary outputs 检查：

- 原 Conv 输出是否是图输出；
- Reshape 输出是否是图输出。

可以研究一次遍历同时收集这些事实。

风险：循环顺序改变可能改变失败优先级和日志顺序。因此只有在保留所有拒绝结果的情况下才可修改。

#### 候选 S-002：统一描述检查入口

`ReadDesc()`、`GetBoundaryInputDesc()` 和 `AnalyzeBias()` 都会调用 `IsStaticDesc()`，但参数略有不同。

可以考虑统一命名和调用方式，但不能把不同的：

- 空 shape 规则；
- 未知维度规则；
- bias 描述规则；
- 边界输入规则；

强行合并为一个门槛。

#### 候选 S-003：属性存在性检查和复制复用

`HasRequiredConvAttrs()` 先检查 `strides`、`pads`，`CopyConvAttrs()` 后续再次读取并复制它们。

理论上可以保存属性值并复用，但需要确认 MeetRequirements 和 Replacement 之间不能安全共享局部状态。当前不直接修改。

### 4.5 Replacement 区域：保留核心流程，只检查局部重复

位置：[Replacement()](../op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp:992)，约 992–1084 行。

以下步骤不能删除：

1. 获取边界输入；
2. 按边界顺序创建替换图输入；
3. 创建目标 Conv；
4. 连接 x、filter、bias 到 input0/input1/input2；
5. 复制 Conv 属性；
6. 恢复目标描述；
7. R double 重建 Reshape 旁路；
8. 按 Pattern 顺序组织输出；
9. BuildAndReset；
10. InferShape；
11. InferShape 后恢复权威描述。

可研究但暂不修改的候选：

#### 候选 S-004：边界描述读取复用

Replacement 会重新读取边界输入描述。不能直接删除，因为 `MeetRequirements()` 创建的局部 `FusionPlan` 不会自动跨框架回调保存到 Replacement。

除非确认框架生命周期允许安全保存计划，否则保留现状。

#### 候选 S-005：`RestoreConvDescs()` 两次调用

第一次调用发生在 InferShape 前，第二次发生在 InferShape 后。两次调用看起来重复，但职责不同：

- InferShape 前：给目标节点提供初始描述；
- InferShape 后：恢复规范化 bias 和外部权威输出描述。

在没有实验或框架证据证明第一次可以删除前，不修改。

#### 候选 S-006：重复的 `plan.isReshapeMode && plan.exposeReshape`

可以提取语义函数，但预计只减少少量代码，且当前中文注释已经清楚表达 R double。优先级低。

## 5. 暂不列为简化对象的内容

以下内容本轮不列为可删除项：

- 八个 Pattern；
- R single/R double 分离；
- `AnalyzeBias()` 的分类分支；
- `BuildPlan()` 的融合判定条件；
- 边界输入和输出处理；
- InferShape；
- TensorDesc 恢复；
- `RejectRequirement()` 日志；
- 中文注释；
- 旧代码没有明确对应关系、但可能影响目标图合法性的检查。

## 6. 初步风险分级

| 编号 | 候选内容 | 风险 | 当前结论 |
|---|---|---|---|
| S-001 | 合并 R boundary output 遍历 | 中 | 只登记，不改 |
| S-002 | 统一描述检查入口 | 中高 | 只整理重复代码，不合并语义 |
| S-003 | 复用 Conv 必选属性读取结果 | 中高 | 先确认回调生命周期 |
| S-004 | 复用边界输入描述 | 高 | 当前不改 |
| S-005 | 删除一次 `RestoreConvDescs()` | 高 | 当前不改 |
| S-006 | 提取 R double 判断函数 | 低 | 收益很小，暂不改 |
| S-007 | 删除中文注释 | 禁止 | 不允许 |
| S-008 | 合并或减少 Pattern | 禁止 | 不允许 |

## 7. 推荐的后续操作顺序

如果后续批准简化，建议严格串行：

1. 先处理风险最低的无用代码和重复局部变量；
2. 再处理 S-001 的输出遍历合并；
3. 再处理 S-002 的描述检查整理；
4. 单独核对 S-003 的属性读取复用；
5. 不在同一轮处理 S-004、S-005 等高风险项目。

每项修改前记录：

```text
候选编号：
代码位置：
旧行为依据：
当前行为：
简化前目标图：
简化后目标图：
融合判断是否变化：
风险：
```

每项修改后必须执行：

1. 编译；
2. BiasAdd-Conv 定向 UT；
3. 正例目标图断言；
4. 反例原图未修改断言；
5. 与旧行为账本对照；
6. `git diff --check`。

若任何一步出现融合结论、目标图、错误返回或输出顺序变化，则立即撤回该项简化。

## 8. 最终结论

当前可以安全开展代码简化，但只能从局部重复和结构整理开始。现阶段没有证据支持大规模删除 `AnalyzeBias()`、`BuildPlan()`、Replacement 或 Pattern 代码。

在保留中文注释和可读性的前提下，第一阶段的合理目标是：

- 不改变功能；
- 不改变 Pattern 数量；
- 不改变拒绝条件；
- 不改变目标图；
- 只清理已证明重复的局部代码。

本报告完成后不自动进入代码修改阶段。任何实际修改都需要先指定一个候选编号并单独审核。
