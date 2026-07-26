# BiasAdd-Conv 融合迁移会话交接文档

## 1. 文档用途

本文档用于保存本次 BiasAdd-Conv 融合 Pass 迁移工作的关键背景、已经作出的决策、冻结材料、当前代码和测试状态，便于以后重新申请 CANN Lab 环境、重新启动 Codex/OpenCode 或更换会话后继续工作。

本文档是**会话交接记录**，不是新的功能需求，也不覆盖任何已经冻结的需求或软件设计。发生冲突时，必须按照第 5 节的权威顺序处理；本文档只能帮助恢复上下文，不能单独改变融合行为。

| 项目 | 内容 |
|---|---|
| 记录日期 | 2026-07-26 |
| 项目仓库 | `yan_sui/ops-nn` 工作区 |
| 工作目录 | `/mnt/workspace/gitCode/yan_sui/ops-nn` |
| 迁移规则 | `BiasaddConvFusionPass` |
| 当前框架 | `PatternFusionPass` |
| 当前状态 | P0 代码和 UT 基线已冻结；尚未表示已提交 Git commit |

---

## 2. 最初任务和范围

目标是把旧仓库中的 BiasAdd-Conv 融合规则迁移到新框架，同时保持旧生产代码的可观察功能行为等价：

- 旧规则：不带 bias 的 `Conv2D`、`DepthwiseConv2D` 或 `Conv3D`，与后面的 `BiasAdd`/`Add` 融合为带 bias 输入的 Conv；
- 新规则位置：
  - `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h`
  - `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`
- 新 UT：
  - `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`
- 旧代码：
  - `../canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`
  - `../canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.h`
  - `../canndev/ops/built-in/tests/ut/graph_fusion/ai_core/biasadd_conv_fusion_test.cpp`

项目约束：

1. 必须使用 `PatternFusionPass`；
2. 新规则与已有的 `conv2d_to_conv2dv2_fusion_pass.{h,cpp}` 独立共存；
3. 不修改已有的 `conv2d_to_conv2dv2_fusion_pass.h` 和 `.cpp`；
4. 不因本规则迁移而修改 CMake；当前目录已有 glob 自动收集规则和 UT；
5. 旧代码不能在当前环境正常编译，因为旧环境缺少未公开下载的 OpenSDK，因此旧代码不能作为可重复运行的黑盒 oracle；旧源代码、旧 UT 和行为证据表仍然保留为历史证据；
6. 安全原则是白名单融合：无法确认满足条件、无法安全构造目标图、可能造成错误图或崩溃时，拒绝融合并保持原图不变；但不得以“过度保守”为理由拒绝旧代码明确支持的正例。

---

## 3. 关键决策时间线

### 3.1 旧代码和设计文档的优先级

早期会议材料是前期设计，不是最终生产标准。经过核对后，确定旧 BiasAdd-Conv Pass 是真实环境中运行的最终行为依据。因此当前工作的判定原则是：

1. 旧生产 Pass 的实际可观察行为；
2. 旧 UT 的构图和断言；
3. 旧仓同类代码的旁证；
4. 前期设计文档只作背景，不能把旧代码明确拒绝的图扩展成融合正例。

新框架不能逐行复制旧 API；需要复制的是“什么图融合、什么图不融合、融合后外部可观察结构”。

### 3.2 两个容易混淆的结论

#### Tail 输入不能交换

早期文档的“BiasAdd 输入 index 顺序调换”曾经引发是否支持交换的疑问。旧 Pattern 只有固定关系：

```text
Tail.input[0] = Conv.output[0]
Tail.input[1] = bias
```

旧代码没有建立交换顺序的第二条 Pattern；旧仓其他 Pass 若支持交换，通常会显式建立两条 Pattern。因此当前冻结结论是：

```text
Conv -> Tail.input0，bias -> Tail.input1：可以进入后续判定
bias -> Tail.input0，Conv -> Tail.input1：不融合
```

#### Data bias 的父图 Const 条件不是当前强制条件

近期会议材料提出“当 bias 为 Data，bias 需要有 Const 输入”。但旧生产代码在 FixPipe 条件下支持非父图 Const 的直接 Data Placeholder。因此当前冻结行为为：

- Data 能确认映射父图 Const：进入 C 模式；
- Data 不是父图 Const 映射、常量读取失败、FixPipe 支持、Conv 为 2D/DW、一维静态 shape：进入 P 模式并融合；
- 如果父图 Const 读取失败：拒绝，不能降级为 P；
- 如果未来要收紧为“Data 必须有父图 Const”，必须提升需求版本，只修改 P 分类、P UT 和版本记录，不能静默修改当前代码行为。

### 3.3 Const bias + Const reshape shape

旧代码在 `Conv3D + Add + Reshape` 中可能因为同时得到 bias 和 shape 两个权重而拒绝。为了稳妥保持旧生产行为，当前冻结结果是：

```text
Const bias + Const reshape shape：不融合
```

以下四种 R 来源组合均拒绝：

1. 直接 Const bias + 直接 Const shape；
2. 直接 Const bias + 父图 Const 映射 Data shape；
3. 父图 Const 映射 Data bias + 直接 Const shape；
4. 父图 Const 映射 Data bias + 父图 Const 映射 Data shape。

如以后确认这些图应融合，必须先提升需求版本，再同步更新行为契约、SD、实现和 UT。

---

## 4. 当前冻结的功能行为

完整权威内容见：

- [biasadd_conv_fusion_behavior_contract.md](biasadd_conv_fusion_behavior_contract.md) v2.3；
- [biasadd_conv_fusion_old_behavior_evidence.md](biasadd_conv_fusion_old_behavior_evidence.md) v1.0。

下面是便于快速恢复上下文的摘要。

### 4.1 公共条件

只有以下结构才有资格进入分类：

- Conv 类型为 `Conv2D`、`DepthwiseConv2D`、`Conv3D`；
- Tail 类型为 `BiasAdd` 或 `Add`；
- Tail.input0 直接来自 Conv，Tail.input1 是 bias 候选；
- Conv 的逻辑输入 x/filter 存在，Conv 的 bias input2 尚未连接；
- Conv 只有一个直接数据消费者，即该 Tail；
- 输入顺序固定，交换顺序拒绝；
- 需要的节点、输入、输出、shape、dtype、format、属性和平台信息可安全读取；
- 未列入白名单的图默认不融合；
- 拒绝时原图必须保持不变。

### 4.2 四种互斥模式

| 模式 | 允许的 bias/拓扑 | 必须拒绝的代表性情况 |
|---|---|---|
| T | bias 直接来自 `Variable`，Tail 必须是 `BiasAdd` | `Add + Variable`、描述缺失、目标连接不安全 |
| C | bias 为直接 `Const`，或可明确读取父图 Const 映射 Data | weight 不唯一/缺失、动态或非法 shape、Cout 不匹配、信息不完整 |
| R | `Conv3D -> Add`，Add.input1 直接为 Reshape 输出；Reshape.input0 为 Const/父图 Const 映射 bias；Reshape.input1 为非 Const-backed Data shape | bias 直接 Data、shape 为 Const/Const-backed Data、rank 非1、dtype 非 fp16/fp32、动态或来源不明 |
| P | FixPipe 支持；Conv 为 Conv2D/DW；Tail.input1 直接为非父图 Const 映射 Data；bias 为一维静态无负数 shape | 非 FixPipe、Conv3D、rank 非1、含 -1/-2/其他负数、父图 Const 读取失败、来源不明 |

四种模式必须互斥分类：R 先单独判断；普通 Variable 进入 T；可读 Const/Const-backed Data 进入 C；只有直接 Data 且常量读取失败时才进入 P。

### 4.3 C 模式 shape 规则

- rank 1：`Conv2D`/`DepthwiseConv2D` 必须按 `NCHW`、`NHWC` 或 `HWCN` 解释 Cout，并要求 bias 长度等于 Cout；`Conv3D` 不执行同样的 2D Cout 映射；
- rank 非 1：不能有负数；至少四个维度等于 1；最后一个非 1 维度作为 C；全 1 时规范化为 `[1]`；
- 规范化后的目标 bias shape 为 `[C]`；
- Variable 和 P 不能套用 C 的高维规范化规则。

### 4.4 R 模式 shape 来源

R shape 输入必须是直接 Data，并且不能是父图 Const 映射；shape 的 Tensor 内容不作为可读取 Const payload 使用。R bias 必须是一维、静态、fp16/fp32。Reshape 的其他消费者必须保留等价旁路；Pass 删除 Add，不主动删除 Reshape。

---

## 5. 融合后的目标图

普通 T/C/P：

```text
原 Conv.x      -> target Conv.input0
原 Conv.filter -> target Conv.input1
确认的 bias    -> target Conv.input2
原 Conv.offset_w（若存在） -> target Conv.input3
target Conv 的 has_bias 语义 = true
target Conv 输出 -> 原 Tail 的全部下游和图输出
原 BiasAdd/Add 删除
```

R：

```text
原 Conv.x/filter/offset_w -> target Conv 的相同逻辑端口
Reshape.input0 的 bias    -> target Conv.input2
target Conv.has_bias      = true
原 Add 删除
```

如果 Reshape 仍有外部消费者或图输出，必须保留语义等价的 Reshape 旁路。融合不能丢失：

- Conv 原有属性、x/filter/offset_w；
- 目标输入和输出的 TensorDesc，包括 shape、origin shape、dtype、format、origin format；
- Tail 的所有下游和图输出；
- 共享 bias、shape、Reshape 来源的其他消费者；
- 能够安全迁移的控制边；无法证明安全迁移时拒绝。

InferShape 可以暂时覆盖新写入的 bias 描述，因此 Replacement 需要在 InferShape 后恢复权威描述，再执行最终目标图验收。

---

## 6. 新框架 SD 的固定实现边界

完整设计见 [biasadd_conv_fusion_sd.md](biasadd_conv_fusion_sd.md) v1.0，核心职责如下。

### 6.1 Pattern

- 使用 `PatternFusionPass`；
- 普通逻辑覆盖三种 Conv × 两种 Tail；
- R 单独表示 `Conv3D + Add + Reshape`；
- 可选 `offset_w` 和 R 单/双输出需要具体端口变体；
- 允许用循环生成 Pattern，不能为了减少 Pattern 数而漏掉冻结正例；
- 不建立 Tail 输入交换的 Pattern；
- Pattern 负责封闭候选拓扑和实际端口，不负责业务 shape/source 分类。

### 6.2 MeetRequirements

- 只读检查节点、端口、消费者、图输出、控制边、属性、TensorDesc、payload 和平台能力；
- 执行 T/C/R/P 互斥分类；
- 生成只读 `FusionPlan`；
- 所有可预期拒绝在 Replacement 前完成；
- 信息不完整或安全性无法确认时返回不融合；
- 不修改主图。

### 6.3 Replacement

- 只消费有效 FusionPlan；
- 按实际 input index 建立语义映射，不能按边界数组顺序猜 bias；
- 构造旧类型 `Conv2D`、`DepthwiseConv2D`、`Conv3D` 时使用 `CompliantNodeBuilder`，不能把 V2 类型当成等价替代；
- 保持必要 Conv 属性和 TensorDesc；
- 设置 bias input2 和 `has_bias=true` 语义，offset_w 保持 input3；
- 构造完成后调用 InferShape，并恢复权威描述；
- R 双输出保留等价 Reshape；
- 正常拒绝不在 Replacement 中实现；构造失败必须保证主图没有半融合状态。

P 模式必须独立分类和独立判断，不能散落到 C 或 Replacement。未来收紧 Data 来源时只修改 P 相关路径、UT 和需求版本。

---

## 7. 当前代码状态

### 7.1 文件和修改范围

当前工作区涉及的主要文件：

- 生产头文件：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h`；
- 生产实现：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`；
- UT：`conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`；
- 冻结/分析/设计文档：`conv/conv2d_v2/docs/` 下的 BiasAdd-Conv 文档；
- 探针：`conv/conv2d_v2/docs/feasibility_experiments/`。

明确未修改范围：

- `conv/conv2d_v2/op_graph/fusion_pass/conv2d_to_conv2dv2_fusion_pass.h`；
- `conv/conv2d_v2/op_graph/fusion_pass/conv2d_to_conv2dv2_fusion_pass.cpp`；
- 仓库源 `CMakeLists.txt`；
- 相邻融合规则的生产实现。

### 7.2 当前实现的已确认路径

当前 `.cpp` 已采用以下总体结构：

1. Pattern 生成普通六类和 R 变体；
2. 读取实际节点和端口，固定 Tail 输入顺序；
3. 公共安全检查；
4. `AnalyzeBias` 进行 T/C/R/P 分类；
5. 创建 FusionPlan；
6. Replacement 按语义端口构造目标 Conv；
7. R 多消费者场景重建等价 Reshape 旁路；
8. InferShape 后恢复描述。

近期 P0 安全修复的行为是：父图 Const 映射 Data 的 payload 读取失败时拒绝，不能错误降级到 P 模式。

### 7.3 当前实现不能被误解为的内容

- “73 项 UT 通过”不等于所有 P1 真实 SoC 特性已经验证；
- 可行性报告的 Go 只证明新框架有能力实现冻结需求，不证明当前代码自动正确；
- 探针是能力证据，不是产品 UT，也不是功能白名单；
- 旧 API 的具体调用方式不是新实现必须逐行复刻的要求；
- 需求文档文末的 ISSUE-001/ISSUE-002 只是后续评估项，不能作为当前正例。

---

## 8. 文档和证据清单

### 8.1 权威功能文档

| 文件 | 状态 | 用途 |
|---|---|---|
| `biasadd_conv_fusion_behavior_contract.md` | v2.3，Frozen，2026-07-25 | 决定哪些图必须融合、哪些图必须拒绝、融合后的目标图 |
| `biasadd_conv_fusion_sd.md` | v1.0，Frozen，2026-07-26 | 决定 Pattern、MeetRequirements、Replacement、T/C/R/P、FusionPlan、InferShape、原子性职责 |

### 8.2 历史证据和可行性材料

| 文件 | 状态 | 用途 |
|---|---|---|
| `biasadd_conv_fusion_old_behavior_evidence.md` | v1.0，Frozen，2026-07-25 | 旧生产 Pass 的行为证据；不把旧 API 变成功能要求 |
| `biasadd_conv_fusion_framework_feasibility.md` | 2026-07-25 增量复核，Go | 证明新框架在理论和隔离实验上可表达目标；不反向改变需求 |
| `biasadd_conv_fusion_feasibility_requirement_consistency_audit.md` | 增量一致性核对 | 核对可行性结论与冻结需求是否一致 |

### 8.3 实现验收材料

| 文件 | 用途 |
|---|---|
| `biasadd_conv_fusion_current_implementation_diff.md` | 当前实现与冻结需求的差异、P0 决策和重写建议历史记录 |
| `biasadd_conv_fusion_ut_gap_matrix.md` | 正例、反例、目标图断言的缺口和优先级 |
| `biasadd_conv_fusion_traceability_matrix.md` | 最终需求追踪、UT 映射、执行结果、代码/UT SHA 和基线冻结记录 |
| `feasibility_experiments/` | F-01、F-05、F-06、F-07 等新框架能力探针和说明 |

### 8.4 新框架技能

`fusion-pass-rebuild` 位于：

```text
.opencode/skills/fusion-pass-rebuild/SKILL.md
```

相关参考资料包括 Pattern、Replacement、InferShape、UT 和构建规范。使用该技能时要服从当前冻结需求，不能让技能说明反向扩大功能范围。

---

## 9. UT 和构建证据

### 9.1 当前 BiasAdd-Conv 相关 UT 数量

- `BiasaddConvFusionPassTest`：69 项；
- 相邻 `Conv2dToConv2dV2FusionPassTest`：4 项；
- 相关合计：73 项；
- 本次相关筛选运行结果：73/73 PASS。

拒绝用例通过通用 `RunPass()` 比较原图快照，成功用例至少检查目标 Conv 的 input0/input1/input2 和 `has_bias`，另有专门测试检查多消费者、图输出、R 旁路、TensorDesc 和属性。

已覆盖的关键安全反例包括：

- Tail 输入交换；
- Conv 已有 bias；
- Conv 多消费者；
- Add + Variable；
- Const payload/描述缺失；
- rank/负数/维度规范化/Cout 不匹配；
- 父图 Const Data 的非法 shape 和 payload 缺失不降级 P；
- R 的直接 Data bias、Const/Const-backed shape、Variable、错误 dtype、动态 shape、输入缺失；
- 非 FixPipe、Conv3D direct Data、控制边、额外 Tail 输入、非直接 Conv-Tail 和 unsupported intermediate。

关键正例包括：

- 三种 Conv 的 Const/Variable 路径代表例；
- Add/BiasAdd；
- C/P/T/R 模式；
- rank4 全 1、高维 bias 规范化、多非 1 维；
- offset_w；
- Tail 多消费者和图输出；
- R 多消费者旁路；
- 属性和 TensorDesc 保持；
- 父图 Const 映射 Data 进入 C；
- FixPipe direct Data 进入 P。

### 9.2 独立干净构建

独立构建目录：

```text
/tmp/ops-nn-biasadd-clean-20260726
```

该目录与仓库内 `build` 分离，没有删除或覆盖仓库原有构建产物。独立构建成功完成 `nn_op_graph_ut` 编译；由于当前环境无网络，临时目录的生成 `Makefile2` 中跳过了 Python wheel 目标，仓库源 CMake 和源文件没有因此修改。

独立构建中手动筛选运行：

```text
BiasaddConvFusionPassTest.*:Conv2dToConv2dV2FusionPassTest.*
```

结果为 73/73 PASS。

### 9.3 全量自动运行的含义

`nn_op_graph_ut` 是整个 op_graph UT 可执行文件，不是只运行 BiasAdd-Conv 的测试。首次全量自动运行共 433 项：

- 425 项通过；
- 8 项失败；
- 8 项均为既有 `QuantBatchMatmulV3TransposeFusionPass` 用例，与本次 BiasAdd-Conv 代码没有直接关系。

失败测试名称记录在 `biasadd_conv_fusion_traceability_matrix.md`，包括 `quant_bmm_v3_with_x1_transpose`、`quant_bmm_v3_with_x2_transpose`、`quant_bmm_v3_with_both_transpose` 等。它们不能被用来判断 BiasAdd-Conv 的 73 项结果失败，但全量回归环境问题必须在提交说明中保留。

### 9.4 P1 尚未闭环的维度

以下属于集成或真实平台特性，不应被“73/73 PASS”隐含宣称完成：

- 外部融合开关关闭；
- 真实 SoC FixPipe 能力矩阵；
- C04/enable_small_channel；
- split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti；
- group>1、Cin/Cout 因子不等；
- fp16/int8 级联；
- 完整 dtype/format 组合。

这些维度应另开集成测试，不要为了提高单元测试数量而随意扩展 P0 代码行为。

---

## 10. 当前工作区和保存注意事项

截至本记录生成前，工作区存在以下类型的变更：

- 生产 `.cpp` 和 BiasAdd-Conv UT 已修改；
- 行为契约、可行性报告和一致性报告有工作区修改；
- 差异表、旧行为证据表、SD、UT 缺口表、追踪表和本交接文档为新增文档；
- `.agents/` 为工作区新增目录；
- 没有要求删除或重置任何已有内容。

不要使用以下破坏性命令恢复工作区：

```text
git reset --hard
git checkout -- .
rm -rf <仓库目录>
```

这些命令可能删除用户已有的迁移代码、文档、探针和测试结果。后续若要提交，应先用只读命令确认变更范围：

```bash
git status --short
git diff --check
git diff -- conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp
git diff -- conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp
```

提交前不要把 `/tmp/ops-nn-biasadd-clean-20260726` 的临时构建文件复制回仓库，也不要把生成的 Python wheel 目标改动写回 CMake。

---

## 11. 未来重新开始时的推荐顺序

### 第一步：恢复环境和上下文

1. 进入 `/mnt/workspace/gitCode/yan_sui/ops-nn`；
2. 确认 `../canndev` 是否仍存在；
3. 打开本文件和第 8 节列出的冻结文档；
4. 检查 `git status --short`，不要先清理工作区；
5. 如果重新申请了 CANN 环境，先确认 CANN、编译器、依赖包和 `build` 是否可用。

### 第二步：恢复判定标准

先读 `behavior_contract.md`，再读 `sd.md`。遇到代码、UT、探针或会议材料不一致时：

- 功能行为以 behavior contract 为准；
- 新框架职责以 SD 为准；
- 旧代码只用于说明历史行为边界；
- 可行性报告只说明框架能力；
- UT 缺口和追踪表用于决定证据是否充分；
- 任何必须改变融合白名单、拒绝白名单或目标图的修改，先提升需求和 SD 版本。

### 第三步：验证而不是反复改动

推荐固定检查顺序：

1. 读代码和文档，建立差异清单；
2. 先运行 69 个 BiasAdd-Conv UT；
3. 再运行 4 个相邻 Pass 回归；
4. 需要时使用 `/tmp` 独立目录做干净构建；
5. 对失败进行归因：本 Pass、UT 期望、构建环境或无关 Pass；
6. 只有证据证明违反冻结需求时才修改生产代码；
7. 修改后更新追踪表和 SHA，重新运行相关 UT；
8. 不因参数组合数量不足而无限增加 UT，先判断它是新代码分支、安全风险，还是普通参数组合。

### 第四步：如果未来收紧 P

若最终要求变为“Data 必须有 Const 输入”：

1. 新建需求版本或提升 behavior contract 版本；
2. 明确当前 P 正例变为反例；
3. 只改 P 来源分类和 P 相关 UT；
4. 保留 C 的父图 Const 映射回归测试；
5. T/C/R、Pattern 端口、Replacement 目标图不应被一并重写；
6. 重新运行 P0 和相关集成测试。

---

## 12. 交接结论

当前已经形成一条可继续工作的基线：

1. 旧生产行为已通过旧代码和旧 UT 证据转化为行为契约；
2. 新框架能力通过可行性调查和隔离探针证明为 Go；
3. SD 已固定 Pattern、MeetRequirements、Replacement 和 T/C/R/P 的职责边界；
4. 当前实现和 UT 已建立追踪关系，P0 相关 UT 73/73 通过；
5. 全量 433 项中的 8 个失败属于无关 QuantBatchMatmulV3TransposeFusionPass，不能误判为本规则失败；
6. P1 真实平台特性仍未闭环；
7. 本交接文档不改变任何冻结行为。

如果下一次会话需要一句话恢复上下文，可使用：

> 继续 `ops-nn` 中的 BiasAdd-Conv 迁移工作；以 `biasadd_conv_fusion_behavior_contract.md` v2.3 和 `biasadd_conv_fusion_sd.md` v1.0 为冻结基线，旧代码只作行为证据；当前 P0 代码/UT 基线为 69 个本规则 UT 加 4 个相邻 Pass UT，73/73 通过，先检查再改动，不扩大融合白名单。

