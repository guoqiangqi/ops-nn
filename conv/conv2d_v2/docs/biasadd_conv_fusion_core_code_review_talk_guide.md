# BiasAdd-Conv Fusion Pass 核心代码审议：宏观讲解攻略

## 1. 这次审议要讲清楚什么

本规则的目标只有一句话：

> 把 `Conv + Add/BiasAdd` 中的 bias 从尾算子输入，前移为 Conv 的 `input2`，删除尾算子，并保持外部图结构和 TensorDesc 语义。

本次讲解以旧代码行为为基线，但不复刻旧接口。旧代码使用 `DefinePatterns()`/`Fusion()`；新代码使用 `PatternFusionPass` 的 `Patterns()`、`MeetRequirements()` 和 `Replacement()`。接口变了，融合语义不能变。

审议对象：

- 旧 Pass：`canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`；
- 新 Pass：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`；
- 新头文件：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h`；
- 新 UT：`conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`。

## 2. 可直接照读的开场白

> 今天审议的是 BiasAdd-Conv 融合规则的框架迁移。旧实现是在一张已有图上找到 Conv 和 BiasAdd/Add，然后原地把 bias 接到 Conv 的第三个逻辑输入 `input2`、设置带 bias 标志、删除尾算子。新实现不再直接修改原图，而是先用 PatternFusionPass 表达候选拓扑，再用只读检查建立融合计划，最后用 ES Graph Builder 重建替换图。我们关注的不是新旧代码长得像不像，而是三件事：同样的图是否融合、同样的反例是否不融合、融合后 x/filter/bias/属性/描述/旁路是否保持正确。

## 3. 先用一张图说明融合前后

### 3.1 普通模式

```text
                bias
                  │
x ───────► Conv ──┴──► Add 或 BiasAdd ───► downstream
                 input0       input1
```

融合后：

```text
                    bias
                      │
x ───────► Conv(input0, filter=input1, bias=input2) ───► downstream
```

固定输入位置是功能的一部分：`Tail.input0` 必须是 Conv 输出，`Tail.input1` 才是 bias。不能因为 `Add` 具有交换性就支持反向输入顺序。

### 3.2 R 模式：Conv3D + Add + Reshape

```text
Conv3D ───────────────► Add.input0

bias ──► Reshape.input0
shape ─► Reshape.input1
Reshape.output0 ──────► Add.input1
```

R 模式的关键语义是：

1. `Reshape.input0` 是 bias 数据；
2. `Reshape.input1` 是 shape；
3. 旧代码在该分支通过 `GetWeights(Reshape)` 间接统计 Reshape 上游可解析的 Const 权重数量；如果 bias 和 shape 都被识别成常量候选，数量可能不再是唯一 bias，因而不能把这类图随意放宽为正例；
4. Reshape 只有 Add 一个消费者时是 R single；还有其他消费者或自身是图输出时，需要 R double 旁路。

## 4. 旧框架到新框架的职责映射

| 旧实现 | 新实现 | 审议重点 |
|---|---|---|
| `DefinePatterns()` | `Patterns()` | Pattern 是否覆盖同一组拓扑，是否自包含，输入顺序是否固定 |
| `CheckParam()`、`GetWeightNode()` | `BuildPlan()`、`AnalyzeBias()` | 旧的融合/不融合条件是否被完整映射 |
| `Fusion()` 原地改图 | `Replacement()` 返回新图 | 替换图是否保留输入、输出、属性和描述，失败是否不改原图 |
| `REG_PASS(...)` | `REG_FUSION_PASS(...).Stage(...)` | 是否注册到迁移所需的兼容阶段 |
| 手动 `AddLinkFrom`、`RemoveNode` | 框架边界重写 | 不要在 `Replacement()` 中重新手动操作原图 |

新头文件只暴露三个重写点：

```cpp
class BiasaddConvFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;
    bool MeetRequirements(const std::unique_ptr<MatchResult>& matchResult) override;
    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& matchResult) override;
};
```

## 5. 新代码的核心骨架

### 5.1 `Patterns()`：只描述“可能是什么图”

当前实现生成：

- 3 种 Conv：`Conv2D`、`DepthwiseConv2D`、`Conv3D`；
- 2 种 Tail：`Add`、`BiasAdd`；
- 6 个普通 Pattern；
- 2 个 R Pattern：single、double；
- 合计 8 个 Pattern。

普通 Pattern 在 `MakeOrdinaryPattern()` 中通过 `CreateInput(0/1/2)` 建立 x、filter、bias，再把 Conv 输出接到 Tail input0、bias 接到 Tail input1。R Pattern 在 `MakeReshapePattern()` 中额外建立 shape 输入，并固定 `Reshape.input0=bias`、`Reshape.input1=shape`。

Pattern 的 `CaptureTensor()` 顺序是后续接口契约：

| capture 下标 | 语义 |
|---:|---|
| 0 | Conv output0 所属节点 |
| 1 | Tail output0 所属节点 |
| 2 | R 模式的 Reshape output0 所属节点 |

这里的 capture 下标不是替换图输入下标。替换图输入下标必须从 `SubgraphBoundary` 的实际节点端口反查。

### 5.2 `MeetRequirements()`：只读判定和建立计划

`MeetRequirements()` 本身只调用 `BuildPlan()`。可以把 `BuildPlan()` 看成审议的“总闸门”，顺序是：

1. 读取 capture 节点、Pattern 名称和 R single/double 标志；
2. 确认 Conv/Tail 类型和 R 的 `Conv3D + Add` 限定；
3. 确认 Conv 有 x/filter、没有已有 bias，Conv 输出只连接匹配的 Tail；
4. 从 `MatchResult::ToSubgraphBoundary()` 取得全部边界输入/输出；
5. 用实际 `(node, inputIndex)` 找出 x、filter、bias、R shape 的边界序号；
6. 读取描述并查询平台；
7. 由 `AnalyzeBias()` 把 bias 分到 T/C/R/P；
8. 通过后返回 `true`，否则返回 `false`，不进入 Replacement。

### 5.3 T/C/R/P 四类 bias 来源

| 模式 | 来源和条件 | FixPipe |
|---|---|---|
| T | bias 直接是 `Variable`，且 Tail 必须是 `BiasAdd`；`Add + Variable` 不融合 | 不要求 |
| C | bias 直接是 `Const`，或 Data 能通过父图 Const 解析为常量；走权重读取和 shape 规范化 | 不要求 |
| R | 仅 `Conv3D + Add + Reshape`；bias 取 `Reshape.input0`，shape 取 `input1`；bias 要能读出、为一维、fp16/fp32 | 不要求 |
| P | 直接 Data、不是父图 Const 映射、Conv 不是 Conv3D、shape 为一维且不是未知维度 | 必须有 `Intrinsic_fix_pipe_l0c2out` |

因此，“Data bias 是否一定需要 FixPipe”的讲法应限定为：

> 普通直接 Data bias 走 P 路径时需要 FixPipe；Const-backed Data 归 C，不以 P 条件判断；Variable 和 R 路径也不因没有 FixPipe 而自动拒绝。

### 5.4 `Replacement()`：只构造目标图

替换阶段的主线是：

1. 再次建立 `FusionPlan`，并取得边界输入；
2. 按边界输入的实际顺序创建 ES 输入占位符；
3. 用 `CompliantNodeBuilder` 创建同类型 Conv；
4. 按计划把 x/filter/bias 连接到目标 Conv 的 input0/input1/input2；
5. 复制 Conv 属性，设置 `matmul_has_bias=true`；
6. 恢复输入和输出 TensorDesc；
7. R double 时重新构造等价 Reshape，连接 bias 和 shape，并作为第二个替换输出；
8. `BuildAndReset()` 后调用 `GeUtils::InferShape()`；
9. InferShape 后再次恢复规范化 bias 和 R 旁路描述；
10. 返回替换图，由框架负责原图边界重连和匹配子图移除。

## 6. 讲核心接口时必须说明的含义

| 接口 | 在本 Pass 中的含义 |
|---|---|
| `PatternFusionPass` | 新框架的三阶段生命周期：匹配、只读过滤、返回替换图 |
| `EsGraphBuilder` | 创建 Pattern/Replacement 图和边界输入 |
| `CompliantNodeBuilder` | 没有可直接使用的 ES 算子封装时，按 IR schema 手工声明节点 |
| `AddEdgeAndUpdatePeerDesc` | 连接节点，同时把生产者描述同步到目标输入 |
| `MatchResult::GetCapturedTensor` | 按 Pattern 的 capture 顺序取匹配节点端口 |
| `ToSubgraphBoundary()->GetAllInputs/Outputs` | 获取要被替换子图的真实边界，不能凭数组位置猜语义 |
| `GNode::GetInDataNodesAndPortIndexs(i)` | 读取某个逻辑输入的真实来源节点和来源输出端口 |
| `GNode::GetInputConstData(i, Tensor&)` | 尝试从消费者的输入读取可解析常量 Tensor；结果用于 C/R/P 分类，不能把旧 `GetWeights` 接口原样搬过来 |
| `TensorDesc` / `UpdateInputDesc` / `UpdateOutputDesc` | 保持 shape、origin shape、dtype、format、origin format 的语义描述 |
| `GeUtils::InferShape` | 对新替换图执行必要的 shape 推导；高维 C bias 的规范化描述应在推导后恢复 |
| `REG_FUSION_PASS(...).Stage(kCompatibleInherited)` | 把迁移规则注册到兼容旧框架的调度阶段 |

## 7. `conv/common/op_graph` 接口如何看

`conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h` 提供的是 Conv 单节点融合通用能力，不是 BiasAdd 语义判定器。可复用性如下：

| 公共接口 | 是否适合本规则 | 说明 |
|---|---|---|
| `GetConvDescInfo()` | 可复用 | 一次性读取 Conv 的 x/filter/bias/output 描述和 dtype/format，适合公共描述快照 |
| `GetConvBaseAttr()` | 谨慎复用 | 会读取更多公共属性并做 pad/default/HF32 转换；不能无条件替代本规则仅要求 `strides/pads` 的旧行为 |
| `UpdateInputDesc()` | 可复用但需检查 bias 规范化 | 适合 x/filter/bias 描述更新；高维 C 的 `[C]` 需要在 InferShape 后按本规则恢复 |
| `IsUnknownShape()` | 可复用作局部工具 | 只判断负维度；不能替代本规则按 T/C/R/P 分支的 shape 条件 |
| `CheckSocSupport()` | 可复用作平台白名单 | 本规则的 FixPipe 判断不是 SOC 白名单，应继续检查 intrinsic map |
| `AddSubgraphInput/Output()` | 一般不直接复用 | 这是手动 `SubgraphBoundary` 构造工具；当前 `PatternFusionPass` 可以直接从 `MatchResult` 读取边界 |
| `ConvFusionBasePass` | 不直接复用 | 它是另一套“遍历 Conv 单节点并手工构造 boundary”的基类，不适合替代本规则的多节点 PatternFusionPass |

一句话总结：公共工具可以复用“描述和属性读取”，不能复用成“BiasAdd 融合判断”；新 Pass 的拓扑和 T/C/R/P 语义必须保留在本规则中。

## 8. 现场审议的五个检查点

1. **Pattern 是否封闭且顺序正确**：Conv 输出只能接 Tail input0，bias 只能接 Tail input1；R 的 input0/input1 不可交换。
2. **判断是否只读**：所有拒绝都应发生在 `MeetRequirements()`；Replacement 失败不应留下原图半修改状态。
3. **来源分类是否互斥**：父图 Const 映射 Data 必须进 C；直接 Data 只有 P 路径需要 FixPipe；不能 C 失败后静默降级 P。
4. **目标图是否等价**：目标 Conv input2、`matmul_has_bias`、Conv 属性、输入/输出描述和 R double 旁路必须逐字段检查。
5. **框架边界是否被误当成业务规则**：Pattern 匹配不到的图与 `MeetRequirements` 主动拒绝的图要分开记录；新增的安全门槛不能倒写成旧代码行为。

## 9. 当前代码审议时建议主动追问的风险

这些是审议问题，不是本攻略替用户预先下结论：

- `AddBroadcastCanPreserveOutputRank()` 当前只比较 rank，是否足以证明 Add 只沿 Conv 输出通道轴广播？应结合真实 data_format 和轴对齐 UT 判断。
- `CopyConvAttrs()` 是有限白名单。重建节点会不会遗漏影响 Conv 语义的属性？应与当前真实 IR 和旧原地修改行为逐字段对照。
- `BuildPlan()` 在 Meet 和 Replacement 各执行一次。两次读取若看到不同边界或描述，是否会产生计划不一致？
- `GetInputConstData()` 的结果与旧 `GetWeights(Reshape)`/`GetConstOrDataInputs()` 的“候选数量”语义是否完全等价？尤其要审 R 的 `input0=bias`、`input1=shape`。
- `offset_w` 历史 UT 已标记为当前输入域外并跳过；讲解时不要把它作为当前规则成功能力。

## 10. 可直接照读的收尾

> 这次迁移的核心不是把旧代码逐行翻译成新 API，而是把旧代码的融合语义拆成三个清晰阶段：Pattern 负责描述拓扑，MeetRequirements 负责只读判定和 bias 来源分类，Replacement 负责按真实边界重建目标图。审议时我会优先确认固定输入顺序、T/C/R/P 分类、Reshape 两个输入的语义、FixPipe 只对直接 Data P 路径生效，以及目标 Conv 的 input2、属性和 TensorDesc 是否完整保留。对 Add 广播、属性白名单、父图 Const 读取和 R 旁路，我会要求用代码和 UT 给出可复现证据；没有证据的地方标记为待确认，不把实现形式差异直接当成功能问题。

## 11. 现场速查

```text
旧：DefinePatterns -> CheckParam/GetWeightNode -> Fusion
新：Patterns -> BuildPlan/AnalyzeBias -> Replacement

普通：Conv2D/DW/Conv3D × (Add/BiasAdd)，Tail[0]=Conv，Tail[1]=bias
R：Conv3D -> Add[0]，Reshape[0]=bias，Reshape[1]=shape，Reshape -> Add[1]

T：Variable + BiasAdd，不要求 FixPipe
C：Const/Const-backed Data，不要求 FixPipe
R：Reshape bias，fp16/fp32，不要求 FixPipe
P：直接 Data + 非 Conv3D + FixPipe，才要求 FixPipe

目标：Conv.input2=bias，matmul_has_bias=true，Tail 删除，R double 保留 Reshape 旁路
```
