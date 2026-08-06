# BiasAdd-Conv 当前实现三方封闭核对报告

> 旧代码回查更新日期：2026-07-30

## 1. 报告目的和范围

本报告执行“当前实现独立账本 + 旧账本/contract 双向映射”方法，目标是确认：

1. 当前实现哪些图会融合、哪些图不会融合；
2. 当前实现的融合结果是否符合冻结 contract 的目标图；
3. 当前差异属于功能差异、目标图差异，还是仅仅属于新框架实现方式不同。

本报告只新增本文件，不修改生产代码、UT、CMake、旧账本、behavior contract 或 SD。

## 2. 固定基线

| 基线 | 用途 |
|---|---|
| `biasadd_conv_fusion_old_pass_branch_ledger.md` | 旧 Pass 的唯一行为基线 |
| `biasadd_conv_fusion_behavior_contract.md` | 当前功能验收标准，版本 2.7 |
| `biasadd_conv_fusion_contract_old_pass_comparison.md` | 旧账本与 contract 的既有映射 |
| `biasadd_conv_fusion_sd.md` | Pattern、判断、Replacement 的职责和目标图实现约束 |
| `biasadd_conv_fusion_pass.h/.cpp` | 本次独立提取当前实现行为 |

本次不重新解释旧代码，不重新建立旧行为账本，不重新展开五个已确认的旧 API 未决项，也不遍历 canndev 全仓。

2026-07-30 针对本报告第 8 节的差异进行了限范围旧代码回查。回查只读取旧 Pass `.cc/.h`、旧 UT，以及旧 `.cc` 直接调用的 `PatternFusionUtil::IsUnknownShape` 和 `LinkControlEdge`；没有遍历 canndev 全仓。所用旧 Pass `.cc` 的 SHA-256 为：

```text
b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d
```

## 3. 阶段 0 闸门

阶段 0 结果：通过。

- 旧账本继续作为旧行为唯一来源；
- contract 继续作为功能验收标准；
- SD 未被用来改变融合白名单；
- 本报告中的旧行为引用均使用已有 `OLD-D-xxx`；
- 本报告中的 contract 条款使用本报告定义的 `REQ-D/T-xxx`，不修改 contract 原文。

## 4. Contract 条款编号目录

为便于追踪，本报告将 contract 的规范性内容编号如下。编号只存在于本报告，不回写 contract。

| 编号 | contract 内容 |
|---|---|
| REQ-D-001 | 支持 Conv2D、DepthwiseConv2D、Conv3D；Tail 支持 BiasAdd、Add；Tail.input0 为 Conv，Tail.input1 为 bias |
| REQ-D-002 | Conv input2 未连接、Conv 数据消费者不超过1、Conv 至少有数据输入、必要节点/边/描述可取得 |
| REQ-D-003 | 平台信息成功取得；融合开关由外部调度负责；P 额外要求 FixPipe |
| REQ-D-004 | Variable 只允许 BiasAdd，不允许 Add；Variable 不套普通 Const shape 规则 |
| REQ-D-005 | C bias 只能是直接 Const 或父图 Const 映射 Data，并满足单一可用权重条件 |
| REQ-D-006 | C 一维 bias：2D/Depthwise 按 OriginFormat 检查 Cout；Conv3D 不做同样 Cout 检查 |
| REQ-D-007 | C 非一维 bias：拒绝 -1/-2 和 dim1 少于4；允许多个非1维并取最后一个；规范化为 [C] |
| REQ-D-008 | R 必须是 Conv3D + Add，Add.input1 直接来自 Reshape，Reshape 数据输入 rank 为1 |
| REQ-D-009 | R bias 来源为 Const/父图 Const 映射 Data，bias dtype 为 fp16/fp32，权重满足旧单一 bias 条件 |
| REQ-D-010 | R shape 输入不额外限定为 Data；直接 Const/父图 Const shape 因旧权重数量规则拒绝 |
| REQ-D-011 | P 必须是 FixPipe + 非 Conv3D + 直接 Data，父图 Const 映射 Data 归 C，不归 P |
| REQ-D-012 | P Data 必须 rank1，唯一维不能是 -1/-2；P 不增加 Cout、dtype、format、payload 检查 |
| REQ-D-013 | 除 T/C/R/P 明确成功路径外默认不融合；Tail 输入交换不融合 |
| REQ-T-001 | T/C/P：Conv 原输入保持，bias 到逻辑 input2，has_bias 语义存在，Tail 删除，下游/图输出由 Conv 承接 |
| REQ-T-002 | R：Reshape 数据输入的 bias 源到 Conv3D input2，Add 删除，Add 下游/图输出由 Conv3D 承接，Reshape 旁路保持 |
| REQ-T-003 | 不把 Add 广播、payload、全正数、Conv3D Cout、P 额外检查、未知属性封闭复制等写成新增拒绝条件 |

## 5. 当前实现独立行为账本

以下条目只依据当前 `biasadd_conv_fusion_pass.cpp` 的控制流和直接调用的本地辅助函数提取。相同语义的连续失败分支合并为一个条目；每个影响融合决定或目标图的分支均至少出现在一个条目中。

### 5.1 Pattern 行为

| 编号 | 位置 | 输入图条件 | 当前结果 | 职责 |
|---|---|---|---|---|
| NEW-D-001 | `Patterns` 953–961、`MakeOrdinaryPattern` 465–510 | 3 种 Conv × 2 种 Tail，分别建立无 offset_w 和有 offset_w 的固定顺序普通 Pattern | 建立最多12个普通 Pattern | Pattern |
| NEW-D-002 | `Patterns` 962–965、`MakeReshapePattern` 513–552 | Conv3D + Add + Reshape，建立 single/double 输出和有/无 offset_w 四种 R Pattern | 建立最多4个 R Pattern | Pattern |
| NEW-D-003 | `Patterns` 966–967、`MakeOrdinaryPattern` 477–505、`MakeReshapePattern` 530–547 | Pattern 建图、边连接或 BuildAndReset 失败 | 丢弃该 Pattern，不进入匹配 | Pattern |
| NEW-D-004 | `BuildPatternConv` 447–463、`BuildConvNode` 387–415 | Pattern Conv 的 x/filter 或可选 offset_w 边建立失败 | 该 Pattern 构建失败 | Pattern |

### 5.2 公共 MeetRequirements 行为

| 编号 | 位置 | 输入图条件 | 当前结果 | 职责 |
|---|---|---|---|---|
| NEW-D-005 | `BuildPlan` 707–740 | Capture、Pattern 名称、R capture、算子类型、R 类型组合、Conv 必要 strides/pads 或模式一致性读取失败 | 不融合 | 判断 |
| NEW-D-006 | `BuildPlan` 742–750 | Conv output0 不是唯一且唯一直接消费者为 Tail input0，或 Tail input0/input1 来源缺失/顺序不符 | 不融合 | 判断 |
| NEW-D-007 | `BuildPlan` 752–759 | Conv x/filter 缺失、Conv input2 已连接、实际 offset_w 与 Pattern 不一致 | 不融合 | 判断 |
| NEW-D-008 | `BuildPlan` 744–746、761–767 | Conv output0 描述读取失败，或匹配边界直接暴露原 Conv output0 为图输出 | 不融合 | 判断 |
| NEW-D-009 | `BuildPlan` 769–788 | Boundary 输入/输出读取失败，或匹配边界直接暴露原 Conv output0 为图输出 | 不融合 | 判断 |
| NEW-D-010 | `BuildPlan` 789–834 | x/filter/offset/bias/shape 端口无法唯一映射；R 的 Reshape 类型、拓扑或边界端口不符 | 不融合 | 判断 |
| NEW-D-011 | `BuildPlan` 784–811 | R 的 shape 边界描述不可读；R double 的 Reshape output 描述不可读；输出数量或 Reshape 消费者/图输出关系不满足 single/double Pattern 条件 | 不融合 | 判断 |
| NEW-D-012 | `BuildPlan` 817–824、`GetBoundaryInputDesc` 274–296 | x/filter/bias/offset 边界描述不可读、格式无效或在该使用点要求非空时为空；未知维度按分支允许 | 不融合 | 判断 |
| NEW-D-013 | `BuildPlan` 849–863、`QueryPlatform` 303–307 | 普通路径 bias 来源为 Data 时平台信息读取失败 | 不融合 | 判断 |

### 5.3 当前 T/C/R/P 分类行为

| 编号 | 位置 | 输入图条件 | 当前结果 | 模式 |
|---|---|---|---|---|
| NEW-D-014 | `AnalyzeBias` 563–598 | R 模式不是 Conv3D+Add；shape 来源缺失、被识别为父图 Const、shape dtype 不是 int32/int64、shape 被识别为 Const | 不融合 | R |
| NEW-D-015 | `AnalyzeBias` 598–641 | R bias 来源不是 Const 或 Data；bias 描述/Const Tensor 不完整；bias 不是正 rank1 fp16/fp32 | 不融合 | R |
| NEW-D-016 | `AnalyzeBias` 642–649 | Variable 直接作为 bias，但 Tail 不是 BiasAdd | 不融合 | T |
| NEW-D-017 | `AnalyzeBias` 642–649 | Variable 直接作为 bias，Tail 是 BiasAdd，描述可读 | 融合候选 | T |
| NEW-D-018 | `AnalyzeBias` 651–661 | Const bias 的 Const Tensor 不可读或 `NormalizeConstShape` 失败 | 不融合 | C |
| NEW-D-019 | `AnalyzeBias` 651–661 | Const bias Tensor 可读且 shape 规范化成功 | 融合候选 | C |
| NEW-D-020 | `AnalyzeBias` 663–685 | Data bias 的 Const 状态为成功，且可读取完整 Tensor、shape 规范化成功 | 融合候选 | C |
| NEW-D-021 | `AnalyzeBias` 687–703 | Data bias 不能读为 Const，且不是“无 Const 输入”、不支持 FixPipe 或 Conv3D | 不融合 | P |
| NEW-D-022 | `AnalyzeBias` 694–704 | Data bias 为普通直接 Data，FixPipe 可用、Conv 非 Conv3D、origin shape 为正 rank1 | 融合候选 | P |
| NEW-D-023 | `NormalizeConstShape` 318–352 | 一维 Const bias 为空、含负数、长度非正、2D/DW output OriginFormat 不支持或长度不等于 Cout | 不融合 | C |
| NEW-D-024 | `NormalizeConstShape` 355–377 | 非一维 Const bias 含负数/非正数、出现多个非1维、dim1 少于4 | 不融合 | C |
| NEW-D-025 | `NormalizeConstShape` 355–377 | 非一维 Const bias 全为1或恰有一个非1维且 dim1 至少4 | 融合候选，规范化为 [1] 或 [唯一非1维] | C |
| NEW-D-026 | `BuildPlan` 832–850 | AnalyzeBias 失败；Add 的 bias rank 大于 Conv output rank；R 最终 bias 描述非静态或模式不是 R | 不融合 | 公共/T/C/R/P |
| NEW-D-027 | `BuildPlan` 885–887 | 所有当前检查通过 | MeetRequirements 返回 true，进入 Replacement | 公共/T/C/R/P |

### 5.4 当前 Replacement 和目标图行为

| 编号 | 位置 | 操作/条件 | 当前结果 | 职责 |
|---|---|---|---|---|
| NEW-T-001 | `Replacement` 976–1001 | 重新读取 Boundary 输入描述，创建 replacement graph 输入和 input shape；任一失败返回空图 | 失败时不返回 replacement | Replacement |
| NEW-T-002 | `BuildConvNode` 387–415、`Replacement` 1002–1007 | 创建同类型 Conv，定义 x/filter/bias/offset_w 和有限 IR 属性，保留原 Conv 名称 | 创建目标 Conv | Replacement |
| NEW-T-003 | `Replacement` 1008–1014、`Connect` 926–929 | 按 `FusionPlan` 中记录的 boundaryIndex 连接 x、filter、bias input2、可选 offset_w；复制属性并恢复描述 | 任一连接、属性或描述操作失败返回空图 | Replacement |
| NEW-T-004 | `CopyConvAttrs` 900–910、`RestoreConvDescs` 932–949 | 复制 strides/pads/dilations/data_format/offset_x/groups（Depthwise 排除 groups）/op_impl/padding/auto_pad；设置 `matmul_has_bias=true`；恢复 x/filter/bias/offset/output 描述 | 目标 Conv 带 bias 语义并使用有限属性/描述集合 | Replacement |
| NEW-T-005 | `Replacement` 1017–1030 | R double Pattern 时创建目标 Reshape，连接 bias 源和 shape，复制 axis/num_axes，恢复 Reshape 三项描述 | 保留一个 Reshape 旁路输出 | Replacement |
| NEW-T-006 | `Replacement` 1032–1037 | replacement 输出为 Conv；R double 时额外输出 Reshape | 目标输出数量为1或2 | Replacement |
| NEW-T-007 | `Replacement` 1037–1053 | 先 BuildAndReset，再 InferShape；InferShape 失败返回空图；成功后再次恢复 Conv/R 描述，恢复失败返回空图 | 目标图返回前执行描述恢复 | Replacement |
| NEW-T-008 | `CopyConvAttrs` 900–910、`BuildConvNode` 387–415 | 未列入有限属性集合的原 Conv 属性不复制；Depthwise 不声明 groups | 目标 Conv 可能缺少未列属性，但避免构造不合规 groups 属性 | Replacement |

## 6. 三方映射条款

### 6.1 行为决策映射

| REQ 编号 | OLD-D 依据 | NEW-D 依据 | 分类 | 当前结论 |
|---|---|---|---|---|
| REQ-D-001 | OLD-D-002/003 | NEW-D-001/002/005/006 | MATCH | 类型集合和固定 Tail 输入顺序一致；当前共生成16个 Pattern，数量差异属于实现方式。 |
| REQ-D-002 | OLD-D-035/036/037/038/049–054 | NEW-D-005/006/007/009/010/012 | MATCH/SPLIT | 已有 bias、Conv 消费者、必要输入和端口缺失均拒绝；静态描述按实际使用点拆分，Conv output 和旧代码实际读取的描述仍要求可读，边界未知维度不再被统一拒绝。控制边 blanket reject 已删除并另有串行记录。 |
| REQ-D-003 | OLD-D-004/005/048 | NEW-D-013、NEW-D-027 | CHANGED | contract 要求平台信息是公共条件，当前只在普通 Data 路径查询平台；Const、Variable、R 路径可能不查询。外部开关仍正确由调度负责。 |
| REQ-D-004 | OLD-D-021/022/049 | NEW-D-016/017、NEW-T-001 | MATCH | Variable+BiasAdd 进入 T，Variable+Add 拒绝；Variable bias 不再套用普通边界的统一静态维度门槛，但其输出描述仍需可读。 |
| REQ-D-005 | OLD-D-006/008/009/010/023/031/033/034 | NEW-D-018/019/020 | CHANGED/UNRESOLVED | 直接 Const 基本一致；Data 是否确实按父图 Const 分类依赖 `GetInputConstData` 状态，代码没有显式使用父节点结果；并额外要求完整 payload。 |
| REQ-D-006 | OLD-D-015–019 | NEW-D-023 | MATCH/EXTRA | 2D/DW OriginFormat/Cout 和 Conv3D 不比较 Cout 的主方向一致；当前额外拒绝负数/非正数及 payload 不完整。 |
| REQ-D-007 | OLD-D-011–014 | NEW-D-024/025 | CHANGED | contract 明确允许多个非1维并取最后一个；当前 `nonOneCount > 1` 直接拒绝，且额外拒绝所有非正数。 |
| REQ-D-008 | OLD-D-024–027 | NEW-D-014/015 | MATCH | Conv3D+Add+Reshape 拓扑和 bias 条件一致；shape 来源不再强制 Data，保留 Const/父图 Const 权重候选导致的旧拒绝，shape dtype 只按 Reshape 输入合法类型处理。 |
| REQ-D-009 | OLD-D-006/008/023/026/031 | NEW-D-014/015 | MATCH/UNRESOLVED | R bias rank1、fp16/fp32 和 Const/父图 Const Data 的已确认成功路径一致。无父节点直接 Data 不是旧代码正例；当前来源检查虽不立即拒绝，但后续 `ReadConstTensor` 是否能取得权重取决于框架 API，当前 Pass 文件不能证明最终结果。静态 shape/完整 Tensor 限制另按额外检查处理。 |
| REQ-D-010 | OLD-D-023/026/031 | NEW-D-014 | MATCH | 当前不再以 Data 类型作为 R shape 白名单；直接 Const/父图 Const-backed shape 仍因旧常量候选不唯一而拒绝。 |
| REQ-D-011 | OLD-D-005/008/028/030 | NEW-D-020/021/022 | UNRESOLVED/CHANGED | 当前用 `GetInputConstData` 状态区分 C/P，没有显式根据父节点分类；FixPipe/Conv3D/rank1 主条件存在，但父图 Const 分类不能仅由当前代码证明。 |
| REQ-D-012 | OLD-D-028/029 | NEW-D-021/022 | MATCH/SPLIT | P 的 FixPipe、Conv 类型、rank1、`-1/-2` 检查存在；未知维度的通用边界门槛已拆除，P 自身的旧 shape 规则仍保留。 |
| REQ-D-013 | OLD-D-003/020/031–033/040 | NEW-D-005/006/007/014/016/018/021/026 | EXTRA/CHANGED | 当前仍登记 Add rank、多个非1维和 shape 来源等既有差异；统一静态维度门槛已按 D-012 拆分，不再列为当前实现差异。控制边 blanket reject 已按旧行为恢复。 |

### 6.2 目标图映射

| REQ 编号 | OLD-D 依据 | NEW-T 依据 | 分类 | 当前结论 |
|---|---|---|---|---|
| REQ-T-001 | OLD-D-042–047 | NEW-T-002/003/004/006/007 | MATCH/UNRESOLVED | x/filter/bias/input2/offset_w/has_bias 和 Conv 输出路径在 Replacement 中有对应操作；Tail 下游和图输出的框架边界承接未在当前文件中显式验证。 |
| REQ-T-002 | OLD-D-026/041–047 | NEW-T-002/003/005/006/007 | MATCH/UNRESOLVED | R double Pattern 有显式 Reshape 旁路输出，Add 输出由 Conv 输出替代；具体多消费者边界转接仍依赖 PatternFusionPass 框架。 |
| REQ-T-003 | OLD-D-011/013/018/019/028/029 | NEW-D-008/014/015/020/023/024/026、NEW-T-008 | EXTRA/CHANGED | 当前确实增加了部分静态描述、Add rank、payload、多个非1维、非正数和有限属性复制等限制或行为；R shape 的静态性已按旧行为恢复，控制边 blanket reject 也已恢复旧路径。 |

## 7. 旧账本覆盖索引

以下索引按连续区间说明映射关系；为满足“每个旧账本条目均可检索”的闸门，下面同时给出逐项 ID 清单。未重新解释旧行为。

逐项 ID 清单：

```text
OLD-D-001 OLD-D-002 OLD-D-003 OLD-D-004 OLD-D-005 OLD-D-006 OLD-D-007 OLD-D-008
OLD-D-009 OLD-D-010 OLD-D-011 OLD-D-012 OLD-D-013 OLD-D-014 OLD-D-015 OLD-D-016
OLD-D-017 OLD-D-018 OLD-D-019 OLD-D-020 OLD-D-021 OLD-D-022 OLD-D-023 OLD-D-024
OLD-D-025 OLD-D-026 OLD-D-027 OLD-D-028 OLD-D-029 OLD-D-030 OLD-D-031 OLD-D-032
OLD-D-033 OLD-D-034 OLD-D-035 OLD-D-036 OLD-D-037 OLD-D-038 OLD-D-039 OLD-D-040
OLD-D-041 OLD-D-042 OLD-D-043 OLD-D-044 OLD-D-045 OLD-D-046 OLD-D-047 OLD-D-048
OLD-D-049 OLD-D-050 OLD-D-051 OLD-D-052 OLD-D-053 OLD-D-054 OLD-D-055 OLD-D-056
```

| OLD-D 编号集合 | 对应当前条目 | 对应 REQ |
|---|---|---|
| 001–005 | NEW-D-001/002/003/004/013 | REQ-D-001/003 |
| 006–009 | NEW-D-018/019/020/021/022 | REQ-D-005/009/011 |
| 010–019 | NEW-D-018/019/023/024/025 | REQ-D-006/007 |
| 020–022 | NEW-D-005/014/016/017 | REQ-D-002/004/008 |
| 023–030 | NEW-D-014/015/020/021/022/026 | REQ-D-005/008/009/010/011/012 |
| 031–034 | NEW-D-018/019/020/021/026 | REQ-D-005/007/009/011/013 |
| 035–040 | NEW-D-005/006/007/009/012/013 | REQ-D-002/003/013 |
| 041–047 | NEW-T-002/003/004/005/006/007 | REQ-T-001/002 |
| 048 | NEW-D-013/027 | REQ-D-003 |
| 049–056 | NEW-D-005/008/009/012/014/015/018/021/026/027 | REQ-D-002/004/008/009/013 |

## 8. 当前发现的差异与串行处置状态

本报告按串行核查记录差异和处置状态，不把旧接口细节写成功能要求。2026-07-30 回查后，结论分为“确认的融合决策差异”“确认的目标图风险”和“尚未证明的事项”，不再把三类问题混在一起；已关闭的 D-007 修改详见修改执行报告第 19 节。

### 8.1 已确认的新增判断与旧行为差异

| 编号 | 当前实现 | 旧代码证据 | 最新结论 |
|---|---|---|---|
| DIFF-D-001 | `NEW-D-013/027` 只在普通 Data 路径查询平台信息 | 旧 `Fusion` 在 T/C/R/P 分类前无条件调用 `CheckPlatform`；平台失败立即停止 | 确认差异。平台成功必须是所有模式的公共前置条件；只有 FixPipe 能力只供 P 使用 |
| DIFF-D-002 | `NEW-D-024` 拒绝多个非1维 | 旧 `AdjustShapeOfBiasWeight` 允许多个非1维，在至少四个维度为1时取遍历中最后一个非1维 | 确认差异。当前实现删除了旧代码明确支持的 C 正例 |
| DIFF-D-003 | `NEW-D-014` 强制 R shape 来源为非父图 Const Data | 旧 R 路径不按节点类型检查 shape 来源；最终结果还受 Reshape 权重数量和常量候选影响 | 确认新代码增加了旧代码没有的来源限制；但没有具体图时，不直接断言所有被拒图都是旧代码正例 |
| DIFF-D-004 | `NEW-D-026` 对所有 Add 增加 bias rank 不超过 Conv output rank | 旧 Pattern 和 `GetWeightNode` 均无此检查；合法 `Conv2D rank4 + Add rank5 bias` 会被旧 Pass 融合 | 已用旧 Add 静态广播推导确认：融合前 Add 输出为 rank5，删除 Add 后 Conv 输出仍为 rank4，外部结构不等价。该检查满足“具体合法图证明不等价”的准入条件，保留；UT 已改用真实 rank5 Add 输出并通过 |

### 8.1.1 当前报告遗漏的新增判断

以下分支已经存在于当前实现账本，但此前没有在差异结论中单独列出。它们先登记为“新增判断”或“框架构图候选阻塞”，不直接改写旧融合白名单。

| 编号 | 当前实现 | 旧代码依据 | 分类和结论 |
|---|---|---|---|
| DIFF-D-005 | `HasRequiredConvAttrs` 要求 Conv 存在 `strides`、`pads` | 旧 `.cc` 没有对应检查 | `FRAMEWORK_BLOCKER` 已确认。当前 CANN 9.0.0 的 Conv2D、DepthwiseConv2D、Conv3D IR 均把 `strides`、`pads` 声明为 required；Replacement 重建目标 Conv 且必须复制这两个无默认值属性。源 Conv 缺失任一属性时无法构造语义确定的合法目标 Conv，因此保留当前拒绝，不改变其他融合条件 |
| DIFF-D-006 | 原 Conv output0 直接作为图输出时拒绝 | 旧计算图把图输出表示为 `NetOutput` 数据消费者；此时 Conv output0 同时连接 Tail 和 `NetOutput`，旧 `CheckParam` 的“直接数据消费者数量大于1”检查已经拒绝该图 | `MATCH/CLOSED`。当前 `convConsumers.size() != 1` 与旧行为一致；后续边界输出检查只是同一拒绝边界的二次保护，不删除、不新增融合范围 |
| DIFF-D-007 | 原实现要求 Tail input0 的五项 TensorDesc 与 Conv output0 完全一致；现实现不再执行该相等性拒绝 | 旧 `.cc` 没有描述完全相等检查，描述不一致时仍沿旧融合路径处理 | `MATCH/CLOSED`。F-09 已构造 Conv output 为 NHWC、Tail input0 为 NCHW 的源图，并成功构造使用原 Conv output 描述的带 bias 目标 Conv（`sourceValid=true, replacementValid=true`）；完全相等不是当前 IR 的构图必要条件 |
| DIFF-D-008 | R 原实现额外要求 shape 描述静态、shape dtype 为 int32/int64、shape Const 读取成功时拒绝，并对所有 R 统一要求 Reshape output 描述可读；现实现允许动态 shape 描述，保留合法 dtype/旧 Const 候选边界，且只在 R double 无法保留 Reshape 时要求 output 描述 | 旧代码只读取 Reshape 数据输入 rank；shape 来源和 Reshape output 描述不参与旧 R 成功判断；但 Reshape 的 shape dtype 在旧/新 IR 中均属于算子输入合法性 | `FIXED/SPLIT/CLOSED`。F-10 证明动态 shape 输入可构造 R single/double replacement，且单输出缺少 Reshape output 描述仍可构造；shape dtype 检查属于 LEGALITY，Const-readable shape 拒绝与旧权重数量边界一致；R double 仍需 output 描述以重建外部 Reshape |
| DIFF-D-009 | R 根据 single/double Pattern 区分无旁路和有旁路图：single 只返回 Conv；double 暴露 Add、Reshape 两个输出并重建旁路 | 旧 Pattern 只约束 `Conv -> Add/BiasAdd`，R 的 Reshape 仅作为 Add.input1 的来源；旧 `.cc` 不检查 Reshape 消费者数量或输出数量，成功路径只移除 Add | `IMPLEMENTATION_ONLY/CLOSED`。F-06 证明单输出 Pattern 对有旁路图会被框架判为非自包含，但双输出 Pattern 可保持旁路；正式 UT 证明当前 Pass 的 R single 和 R double 均能融合。当前数量/消费者判断只用于选择能保持外部结构的 Pattern，没有形成旧正例的最终漏融合，因此不修改生产代码。 |
| DIFF-D-010 | 当前 Pattern 的 Conv schema 将 input0（x）和 input1（filter）声明为 required；`BuildPlan` 也要求两者存在 | 旧 `CheckParam` 只要求 Conv 数据输入总数大于0，没有分别检查 x/filter；因此缺任一输入的非完整图会继续进入旧融合流程 | `FRAMEWORK_BLOCKER / NO_ACTION / CLOSED`。F-11 对缺 input0、缺 input1 分别验证：源图可被测试构图器保存，但 Pattern 均在 `MeetRequirements` 前拒绝；手工创建缺任一必选输入的目标 Conv 节点虽成功，`InferShape` 均失败。CANN 9.0.0 的 Conv2D、DepthwiseConv2D、Conv3D IR 均将 x/filter 声明为必选输入，当前拒绝是合法目标图构造的必要条件，不扩大旧合法融合白名单 |

### 8.1.2 DIFF-D-012：统一静态 TensorDesc 门槛

旧 Pass 没有对所有边界输入施加统一的静态维度门槛；C/R/P/Variable 各自只有旧代码明确的
shape 使用点检查。当前实现已将未知维度放行能力拆到 `ReadDesc`、`GetBoundaryInputDesc`
和 Replacement 的实际使用点：x/filter/offset 以及 Variable bias 不再因统一负维度检查提前
拒绝，R shape 也按 D-008 的已关闭结论处理。

Conv output 描述没有整体放宽：旧 C 一维 bias 的 Cout 判断和目标描述恢复仍要求其可读、非空；
`p0ConvOutputDescMissingMustNotFuse` 保持通过。F-12 探针证明目标 Conv 在描述已可读时可以使用
未知维度，且动态 x Pattern 能进入 MeetRequirements（`meetCount=1`）；正式 Pass 对缺失 Conv
output 描述仍拒绝，避免改变旧 `OLD-D-052/054` 边界。

`DIFF-D-012 = FIXED / SPLIT / CLOSED`。正式模块 UT 为 `80/80 passed`；详细修改和 F-12
输出见修改执行报告第 23 节。

### 8.2 额外检查的拆分结论

| 当前检查 | 旧代码行为 | 最新结论 |
|---|---|---|
| 必要节点、OpDesc 或旧代码实际读取的描述不存在时拒绝 | 旧代码有相应空指针/描述检查 | 必须保留，不属于额外收紧 |
| 所有 Boundary/TensorDesc 必须静态且完整 | 旧代码没有统一静态完整性门槛 | 属于额外拒绝；若新框架构图确实必需，必须单独证明为框架阻塞，不能写成旧需求 |
| Const payload 指针、字节数必须完整 | 旧 `.cc` 只显式检查权重数量和权重对象非空，没有显式字节数检查；但 `GetWeights()` 的间接行为未在本次直接对比中展开 | 只能确认新代码增加了显式检查；旧代码最终是否接受某个异常 payload 需通过旧权重解析行为确认，暂不作为确定的漏融合结论 |
| 任意控制边存在即拒绝 | 旧代码调用控制边迁移逻辑；对来自 StreamSwitch 的相关入控制边有明确迁移路径，迁移失败才失败 | 当前 blanket reject 会拒绝旧代码明确处理的 StreamSwitch 路径；这是确认的旧行为差异，其他控制边仍需单独判断 |
| 任意非正数维度都拒绝 | 旧 `IsUnknownShape` 只把 `-1`、`-2` 识别为未知维度 | 对 `0` 或其他负数的统一拒绝是旧代码没有的额外条件；`-1/-2` 的拒绝需按 C 高维和 P 路径保留，不能泛化到所有模式 |
| `shape` 与 `originShape` 不一致时按 `originShape` 判断 | 旧 Const bias 使用已解析 weight Tensor 的 shape；P 使用 Data 输出 shape；不同路径并不统一 | 新代码使用 boundary/input descriptor 的 originShape，且未使用已读 Const Tensor 的 shape 做规范化；当前差异需要具体合法描述才能确认，登记为 `UNRESOLVED-DESC-SOURCE` |

### 8.3 不是已确认融合差异的事项

1. **R bias 为无父节点直接 Data**：旧 `GetConstOrDataInputs` 不把它识别为常量候选，旧代码没有形成该图的成功融合路径。因此它不是必须恢复的旧正例。当前代码最终能否通过 `ReadConstTensor` 仍为新 API 行为未决项，不能直接断言为误融合或漏融合。
2. **Tail 多下游、图输出和 R 旁路映射**：这是目标图是否完整的验证缺口，不是旧融合条件。旧代码连接 bias input2、设置 bias 标志、删除 Tail，R 路径不删除 Reshape；新框架必须保持等价外部结构，但不能为了回避验证而自动新增拒绝条件。

3. **R shape 的静态描述、dtype 和 Const 读取结果**：已拆分处理。静态维度不再作为 R 融合条件；F-10 证明动态 shape 目标图可构造。shape dtype 只保留 Reshape IR 已规定的 int32/int64 合法性，不构成额外业务白名单。shape 可读取 Const 时继续拒绝，对应旧 Pass 的单一权重候选条件。

4. **R single/double Pattern 的输出与消费者分流**：旧 `.cc` 没有这两个显式判断，但旧 Pattern 不把 Reshape 纳入匹配节点；当前实现用 single 处理无旁路图、用 double 处理 Reshape 有其他消费者或图输出的图。F-06 的单输出控制返回 `GRAPH_NOT_CHANGED`、双输出路径返回成功并保持旁路；正式 UT `p0RModeDirectConstBiasDataShapeMustFuse` 和 `p0RModeReshapeMultiConsumerMustFuse` 均通过。因此这是新框架实现方式差异，不是新增业务拒绝条件，D009 关闭。R double 重建 Reshape 的属性完整性仍属于独立的 `DIFF-T-004`，本项不提前关闭。

5. **Conv/Tail 描述完全相等检查**：该检查已按 F-09 证明不是当前 IR 的构图必要条件并删除，旧融合行为已恢复。原 Conv 同时作为图输出的场景已在 DIFF-D-006 中关闭：旧图输出形成额外 `NetOutput` 数据消费者，旧 Pass 已按多消费者拒绝。

6. **Const payload 的最终可读性**：旧代码使用 weight 解析结果，新代码使用 `GetInputConstData` 加显式 payload 检查。仅凭两个 Pass 文件不能证明所有异常 payload 的旧结果，暂不把它升级为确定的旧正例漏融合。

### 8.4 确认的目标图风险

`NEW-T-008` 只复制有限 Conv 属性。旧代码原地修改原 Conv，没有重建 Conv，因此原 Conv 的全部属性自然保留。新实现若重建节点，必须达到相同的属性保持结果；静默丢失未列属性属于目标图风险，不是允许新增拒绝条件的旧行为。

此外，旧账本 `OLD-D-042/045` 明确记录了成功路径中 bias 源描述和目标 Conv input2 描述的外部变化。当前 `RestoreConvDescs` 只恢复 replacement 内部描述，不修改共享 bias 源节点描述，因此需要单独核对：

- bias 源规范化后的 shape/origin shape 是否对外一致；
- bias 源的 format/origin format 是否与旧目标一致；
- 目标 Conv input2 描述是否使用同一来源和同一规范化结果。

该项登记为 `DIFF-T-002 / TARGET_DIFF`：旧代码和新代码对 bias 源及目标 input2 的描述处理不同。是否要求恢复共享源描述的副作用，需要在目标图验收中明确，但不能再把两者描述为完全相同的目标结构。

另外，R 路径存在两项直接目标结构差异：

- R single replacement 只返回 Conv，不在 replacement 中重建 Reshape；旧 Pass 只删除 Add，Reshape 原节点不由该 Pass 主动删除。若框架替换会删除匹配片段内部节点，则两者的 Pass 后节点结构不同，登记为 `DIFF-T-003 / TARGET_DIFF-CANDIDATE`。
- R double replacement 会新建 Reshape，只复制 `axis`、`num_axes` 和三项描述；旧 Pass 保留原 Reshape 的全部属性。未列属性可能改变目标 Reshape 语义，登记为 `DIFF-T-004 / TARGET_DIFF-CANDIDATE`，需具体属性或图证据确认。

上述结论暂不决定“局部修补”还是“主要路径重写”，也不修改 contract。

## 9. 闸门复核

### 9.1 当前实现账本闸门

- Pattern、公共判断、T/C/R/P 分类、Replacement 主要分支均已登记为 `NEW-D/T`；
- 每个影响融合决定或目标图的当前代码分支至少有一个条目；
- 没有把普通 API 调用顺序单独写成功能条款。

结论：通过，进入三方映射。

### 9.2 三方映射闸门

- REQ-D-001～REQ-D-013、REQ-T-001～REQ-T-003 均已出现在映射表；
- OLD-D-001～OLD-D-056 均已出现在覆盖索引；
- NEW-D-001～NEW-D-027、NEW-T-001～NEW-T-008 均已出现在当前账本或映射表；
- 差异均使用固定分类，没有增加新分类。

结论：通过。DIFF-D-001～003 和控制边路径已按逐项复核处理；DIFF-D-004 已由合法图证明属于融合前后不等价保护；DIFF-D-005 已确认为当前 IR 目标图构造阻塞；DIFF-D-006 已确认与旧 Pass 的多消费者拒绝行为一致并关闭；DIFF-D-007 已由 F-09 证明完全相等不是构图必要条件并关闭；DIFF-D-008 已按静态性、dtype、Const 读取和 R single/double output 描述拆分核验并关闭；DIFF-D-009 已由 F-06 和正式 R single/double UT 证明只是新框架的 Pattern 分流并关闭；DIFF-D-010 已由 F-11 确认为必选 Conv 输入导致的框架构图阻塞并关闭。

### 9.3 修改闸门

本审计表不直接执行代码修改。D-007 已通过旧行为预审、F-09 构图探针和定向/完整 UT，生产代码与正式 UT 的实际变更记录在修改执行报告第 19 节；contract、旧账本和 SD 未修改。

## 10. 下一步建议

先按旧代码已经确认的差异制定代码修改方案，不立即改代码：

1. 把平台查询恢复为所有模式的公共前置条件；
2. 恢复高维 C bias“至少四个1、多个非1维取最后一个”的旧行为；
3. 对 R shape 来源新增限制进行具体图确认；在确认前不得把 Data-only 作为旧行为要求；
4. 对 StreamSwitch 控制边路径单独恢复或证明等价迁移；不能用 blanket reject 替代旧行为；
5. Add rank 已由合法图证明不等价，`strides/pads` 已确认为 IR 必要条件，Conv/Tail 描述完全相等已由 F-09 证明不是构图必要条件并关闭；D-008 已完成拆分核验；D-010 已由 F-11 关闭，后续只继续核对 R 输出/消费者限制；
6. 拆分当前统一安全门槛：保留旧代码明确检查，额外静态描述、payload、控制边和非正数检查必须逐项证明必要性；
7. 对照 `OLD-D-042/045` 核对 bias 源描述和目标 input2 描述，避免只检查节点和边而遗漏目标元数据；
8. 核对 R double 的完整 Reshape 属性（D009 的 Pattern 分流已经关闭，不能重新作为融合条件扩大）；
9. 设计能够完整保持原 Conv 属性的目标图构造方式；
10. 单独验证无父节点 Data 的 `ReadConstTensor` 结果，以及 Tail 下游、图输出和 R 旁路映射；验证结果不能反向扩大旧融合条件。

在这些差异获得处置结论前，不修改 contract，不修改生产代码，不修改 UT 期望。
