# BiasAdd-Conv 旧 Pass 与 behavior contract 对照表

## 1. 核对范围

本表只比较：

- 旧 Pass `.cc` 封闭分支账本 `biasadd_conv_fusion_old_pass_branch_ledger.md`；
- 当前 `biasadd_conv_fusion_behavior_contract.md`。

不使用旧 UT、SD、可行性报告、新框架 API 或其他文档来改变分类。

本次对五个未决项的增量状态复核，额外查看了旧 BiasAdd-Conv UT、旧仓中
`LinkControlEdge` 的实现以及少量同类 Pass 的 `RemoveNode` 使用方式；这些材料
只用于判断“未决项是否仍然未决”，不用于新增、删除或改变旧 Pass 的融合白名单。

分类固定为：EXACT、MISSING、EXTRA、CHANGED、TARGET、LEGALITY、BLOCKER。

## 2. 合同条款对照

| 合同位置/内容 | 账本依据 | 分类 | 核对结论 |
|---|---|---|---|
| §3.1 支持 Conv2D、DepthwiseConv2D、Conv3D | OLD-D-002/003 | EXACT | 支持类型集合一致。 |
| §3.1 支持 BiasAdd、Add | OLD-D-002/003 | EXACT | Tail 类型集合一致。 |
| §3.2 Tail.input0=Conv、input1=bias，交换顺序不融合 | OLD-D-002/003 | EXACT | 旧 Pattern 只接受固定顺序。 |
| §3.3 Conv bias input2 必须为空 | OLD-D-038 | EXACT | 已有 bias 时旧 Pass 拒绝。 |
| §4.1 直接 Conv-Tail 拓扑和来源存在 | OLD-D-002/020/035 | EXACT | 候选和必要来源要求一致。 |
| §4.2 Conv 消费者不超过1 | OLD-D-036 | EXACT | 条件和结果一致。 |
| §4.3 Conv 至少一个直接数据输入 | OLD-D-037 | EXACT | 条件和结果一致。 |
| §4.4 平台信息成功取得 | OLD-D-004/005/039 | EXACT | 平台失败停止融合。 |
| §4.4 旧成功路径所需节点、连接和描述能够取得 | OLD-D-020/035/049/050/051/052/053/054 | EXACT | 旧代码在相应分支缺少必要节点或描述时失败/不融合。 |
| §4.5 融合开关由外部调度负责 | OLD-D-048 | EXACT | 旧注册状态和旧 Pass 无内部业务开关判断一致。 |
| §4 Tail 多下游或图输出由目标 Conv 承接 | OLD-D-046/047 | TARGET | 这是成功后的外部结构，不是新增输入图拒绝条件。 |
| §5 Variable + BiasAdd 融合 | OLD-D-022 | EXACT | 三种 Conv 均由同一路径处理。 |
| §5 Variable + Add 不融合 | OLD-D-021 | EXACT | 训练态 Add 明确拒绝。 |
| §5 Variable 不套普通 Const shape 规则 | OLD-D-022 | EXACT | 旧 Variable 直接使用其 bias 描述。 |
| §6 C 直接 Const 或父图 Const 映射 Data | OLD-D-006/008/030/034 | EXACT | 来源分类一致。 |
| §6 C 权重为空或数量不为1不融合 | OLD-D-010/031/033 | EXACT | 权重唯一性和非空条件一致。 |
| §6 C rank1 Conv2D/DW 按 NCHW/NHWC/HWCN 得 Cout | OLD-D-015/016/017/018 | EXACT | 映射、未知格式失败和长度不匹配结果一致。 |
| §6 C rank1 Conv3D 不做同样 Cout 比较 | OLD-D-019 | EXACT | 保留旧 Conv3D 边界。 |
| §6 C 非一维拒绝 -1/-2、至少四个1、多个非1取最后一个 | OLD-D-011/012/013/014 | EXACT | 合同保留旧规范化行为；没有加入“只能一个非1维”的限制。 |
| §6 C 不额外检查 Add 广播、payload、dtype | OLD-D-013/015/018/019 | EXACT | 合同没有把旧代码未执行的检查写成拒绝条件。 |
| §6 Const bias + Const reshape shape 不融合 | OLD-D-023/026/031 | EXACT | 两个常量候选使 R 普通权重唯一性失败。 |
| §7 R 仅 Conv3D + Add + Reshape | OLD-D-024/025/026/027 | EXACT | 特殊拓扑和 Conv/Tail 类型一致。 |
| §7 R Reshape 数据输入 rank 必须1 | OLD-D-025/026 | EXACT | 旧代码明确检查。 |
| §7 R bias 来源 Const/父图 Const Data，dtype fp16/fp32 | OLD-D-006/008/026 | EXACT | 来源和 dtype 边界一致。 |
| §7 R shape 输入没有“必须直接 Data”的旧分支条件 | OLD-D-023/026/031 | EXACT | 旧 `.cc` 没有按 shape 来源节点类型增加 Data 白名单。 |
| §7 Reshape shape 必须是算子合法输入 | 无新增 OLD-D 条件 | LEGALITY | “合法”只说明输入图自身成立，不改变旧 Pass 成功/拒绝分支。 |
| §7 第二个常量候选会使 R 权重数量不为1 | OLD-D-023/026/031 | EXACT | 具体常量解析由旧框架权重解析语义决定，未决边界见 OLD-UNRESOLVED-004。 |
| §8 P 仅 FixPipe、非 Conv3D、直接 Data、rank1、维度非-1/-2 | OLD-D-005/009/028/029/030 | EXACT | P 条件和排他分类一致。 |
| §8 父图 Const Data 不得降级 P | OLD-D-008/030/031/033 | EXACT | 父图 Const 先进入 C，失败不改判为 P。 |
| §9 默认不融合为旧成功路径之外 | OLD-D-003/020/031/032/033/035/040 | EXACT | 合同封闭了旧成功路径。 |
| §10 T/C/P 目标：原 Conv 输入保持，bias 到 input2，Tail 删除，外部下游/图输出承接 | OLD-D-042/043/044/045/046/047 | TARGET | 只描述成功融合后的外部结构，不新增输入图拒绝条件。 |
| §10 R 目标：Reshape 前 bias 到 Conv3D input2，Add 删除，Reshape 旁路保持 | OLD-D-026/041/042/044/045/046/047 | TARGET | 只描述 R 外部目标结构，不复刻旧 API 顺序。 |
| §11 明确不属于合同的 Add 广播、payload、单非1、正数、Conv3D Cout、P 额外检查等 | OLD-D-011/013/018/019/028/029 | EXACT | 合同明确不把这些内容新增为旧行为条件。 |

## 3. 未发现的差异

在本轮仅使用旧 `.cc` 账本核对下：

- 未发现 MISSING：旧 `.cc` 的宏观融合/拒绝分支均已在合同中有对应描述；
- 未发现 EXTRA：合同没有新增旧 `.cc` 未执行的业务拒绝条件；
- 未发现 CHANGED：没有把旧代码明确成功路径改为合同拒绝，或把旧拒绝改为合同成功；
- 未发现 BLOCKER：本表不使用当前 IR 判断目标图可构造性，故不作新框架阻塞结论；
- LEGALITY 仅适用于合同对 Add/BiasAdd/Reshape 输入的算子合法性描述，不改变旧 Pass 白名单；本轮不扩展该类条款。

## 4. 未决项（不混入合同）

以下内容是对旧 `.cc` 行为证据的增量状态记录。它们不改变任何融合结论，也不自动
写入 behavior contract：

| 编号 | 未决内容 | 原因 |
|---|---|---|
| OLD-UNRESOLVED-001 | Tail 为图输出或存在多个下游时，删除 Tail 后所有外部边是否始终由旧图 API 完整转接 | **部分关闭**：旧 UT 已证明 Tail 存在两个数据下游时 Pass 会完成融合决策并删除 Tail；但该 UT 未检查下游边是否最终指向 Conv。旧 `.cc` 也没有逐一枚举图输出和全部控制边。旧仓只公开了有限的控制边迁移逻辑，`RemoveNode` 的底层实现未开放。保留为“完整边转接 API 效果未证实”，不得据此新增拒绝条件。 |
| OLD-UNRESOLVED-002 | 共享 bias/Reshape 来源的其他消费者在 descriptor 更新后的完整外部语义 | **结构效果已关闭，数值副作用仍不单独定义**：旧 `.cc` 不删除共享来源、不解除其他消费者连接，只更新来源节点的 output descriptor 并新增 Conv input2。新需求只需保持其他消费者的外部结构，不需要复刻旧 API 的原地更新方式；不得新增“共享来源不融合”。 |
| OLD-UNRESOLVED-003 | 旧代码成功路径在所有 dtype/format 组合下的数值等价性 | **关闭（不再作为旧行为未决项）**：旧 `.cc` 的融合判定条件已经明确；除 R 的 fp16/fp32 和 Conv2D/DepthwiseConv2D 一维 bias 的既有 OriginFormat/Cout 检查外，没有通用 dtype、广播或舍入等价检查。不得把“未证明所有组合数值等价”改写成新的拒绝条件。 |
| OLD-UNRESOLVED-004 | 旧框架权重解析对 Reshape shape 的全部来源类型如何计数 | **收窄保留**：Reshape 分支重新解析权重，并要求权重数量为1；`GetConstOrDataInputs` 对直接 Const 和父图 Const-backed Data 的收集规则已知。仍无法从开放源码确认 `OpDescUtils::GetWeights` 对所有输入来源的精确计数，未决范围仅限该底层解析细节。已明确的“第二个可解析常量导致数量不为1”不再视为未决。 |
| OLD-UNRESOLVED-005 | R 候选没有任何 Const/Const-backed 候选时的实际运行结果 | **关闭为危险未定义路径**：旧 `.cc` 在检查候选为空之前直接访问第一个候选，存在未定义行为风险，不能归类为融合正例或正常拒绝。新框架必须在建立目标图前确认候选存在；候选为空时安全拒绝。这是防止崩溃/非法目标图所需的实现前提，不是对旧白名单的业务扩张。 |

上述状态更新不是 EXTRA，也不是 CHANGED。除 OLD-UNRESOLVED-005 的安全前提外，均不产生
新的融合或拒绝条件；OLD-UNRESOLVED-005 也已被 behavior contract 的“bias 来源能够解析且存在”
条件覆盖，不需要新增合同条款。

## 5. 当前核对结论

闸门 A：已完成。OLD-D-001～OLD-D-056 已建立并冻结。

闸门 B：已完成。合同条款已按七类固定分类；本轮没有临时增加分类。

闸门 C：未开启。增量 API 调查没有发现 MISSING/EXTRA/CHANGED/BLOCKER，当前不需要修改
behavior contract。contract 已覆盖：R 必须能解析出 bias、C/P 的既有来源条件以及融合后的
下游/图输出目标结构。本次只更新了未决项状态，不改变合同功能内容。
