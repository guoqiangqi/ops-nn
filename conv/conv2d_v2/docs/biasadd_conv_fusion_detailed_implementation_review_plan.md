# BiasAdd-Conv Fusion Pass 细节实现方案与代码审议清单

## 1. 文档定位

本文是实现级审议方案，不是生产代码修改说明。它把当前新 Pass 的函数、接口、数据流和验收条件拆开，便于逐段阅读源码、逐项提问和补充 UT。

审议基线：

- 旧实现：`/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`；
- 新实现：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`；
- 新声明：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h`；
- UT：`conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`；
- 公共 Conv 工具：`conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h/.cpp`。

本文遵守两个边界：

1. 只核对影响“融合、不融合、融合后结构”的逻辑；不要求新代码复刻旧 API 或旧改图顺序；
2. 文中把“旧行为”“当前代码行为”“新框架安全要求”分开写，三者冲突时先记录证据，不自行扩大融合范围。

## 2. 总体数据流

```text
PatternFusionPass::Run
        │
        ├── Patterns()
        │     ├── 6 个普通 Pattern
        │     └── 2 个 R Pattern(single/double)
        │
        ├── 框架返回 MatchResult
        │
        ├── MeetRequirements()
        │     └── BuildPlan()
        │           ├── capture / pattern flags
        │           ├── topology / existing bias
        │           ├── boundary ports / TensorDesc
        │           ├── platform / FixPipe
        │           └── AnalyzeBias(T/C/R/P)
        │
        └── Replacement()
              ├── 按 boundaryIndex 创建输入
              ├── CompliantNodeBuilder 创建目标 Conv
              ├── 连接 x/filter/bias
              ├── 复制 attr、恢复 desc
              ├── R double 重建 Reshape
              ├── InferShape
              └── 返回 replacement graph
```

框架负责在 Replacement 成功后进行原图边界重连和匹配子图替换；Pass 不应在 `Replacement()` 内使用旧框架的 `RemoveNode` 或直接改原图。

## 3. 旧代码行为的实现依据

### 3.1 Pattern 基线

旧 `DefinePatterns()` 只定义一条拓扑 Pattern：

```text
Tail(BiasAdd/Add).input0 <- Conv(Conv2D/DepthwiseConv2D/Conv3D)
Tail.input1              <- bias candidate
Tail.output               -> pattern output
```

因此必须保留：

- Conv 类型白名单：`Conv2D`、`DepthwiseConv2D`、`Conv3D`；
- Tail 类型白名单：`BiasAdd`、`Add`；
- 固定输入顺序：Tail input0 是 Conv、Tail input1 是 bias；
- Conv 逻辑 input2 在融合前为空。

### 3.2 旧 `GetWeightNode()` 的三类行为

旧代码在 `biasadd_conv_fusion_pass.cc:163-260` 处理 bias：

1. `Variable`：只允许 Tail 是 `BiasAdd`，直接把 Variable 当作目标 bias；
2. 普通推理路径：用 `OpDescUtils::GetWeights()` 得到权重，用 `GetConstOrDataInputs()` 找到直接 `Const` 或父图 `Const` 映射的 Data，并要求权重数量为1；
3. FixPipe Placeholder：平台具备 `Intrinsic_fix_pipe_l0c2out`、Conv 不是 Conv3D、Tail input1 是直接 Data 且没有常量候选时，允许一维静态 Data 直接作为 bias；
4. Conv3D + Add + Reshape：把 bias 语义转移到 Reshape 的数据输入，shape 输入只作为 Reshape 的第二输入存在。此时 `GetWeights(Reshape)` 的可观察语义是统计 Reshape 上游可解析的 Const 权重数量；不能把两个 Const 输入无条件当成一个 bias。

### 3.3 旧 shape 规范化

旧 `AdjustShapeOfBiasWeight()` 的可观察规则：

- rank=1：保持 `[C]`；Conv2D/DepthwiseConv2D 按输出 OriginFormat 的 NCHW/NHWC/HWCN 找 Cout 并要求长度相等；Conv3D 不执行同一 Cout 比较；
- rank>1：拒绝 `-1/-2`；统计 `dim==1` 的数量，至少4个；取遍历中最后一个非1维，目标 shape 为 `[lastNonOneDim]`；全1时目标为 `[1]`；
- 旧函数修改的是融合中使用的 bias 描述；新实现应把规范化结果写进替换图目标 input2，不要为方便而修改共享 Const/Data 节点。

## 4. 新实现逐函数审议

### 4.1 常量、枚举和计划对象

源码 `biasadd_conv_fusion_pass.cpp:43-110` 定义了：

- `kConvTypes`、`kTailTypes`：Pattern 类型集合；
- `kBiasInputIndex=2`：目标 Conv bias 逻辑端口；
- `BiasMode`：`kVariable`、`kConst`、`kReshape`、`kPlaceholder`；
- `BoundaryPort`：语义端口到 `SubgraphBoundary` 输入序号的映射；
- `FusionPlan`：Meet 和 Replacement 共享的只读计划。

审议要求：

- `kBiasInputIndex` 不得与 capture 下标混用；
- `FusionPlan` 只能保存读取结果和计划，不持有待修改的原图边；
- T/C/R/P 必须互斥，尤其是 Const-backed Data 不能在 C 失败后降级成 P。

### 4.2 描述与来源读取辅助函数

| 函数 | 代码职责 | 审议问题 |
|---|---|---|
| `IsStaticDesc` | 过滤 dtype/format 无效描述，并按调用方决定是否允许未知维度 | 是否在每个使用点设置了正确的 `allowUnknownDims` |
| `ReadDesc` | 统一读取输入或输出描述 | 缺失描述应拒绝，不能依靠默认构造的 `TensorDesc` |
| `ReadConstTensor` | 调用 `GetInputConstData` 并确认 payload、size、TensorDesc 可读 | 与旧 `GetWeights` 的可观察行为是否等价，失败码是否能区分 C/P |
| `IsDirectConstBackedData` | 读取 Data 的父节点是否为 Const | 父节点为空、父节点非 Const、父节点不可读必须分别记录 |
| `GetBoundaryInputDesc` | 先读匹配节点输入描述，失败时回退到源节点输出描述 | 回退是否改变 shape/origin shape 语义 |
| `FindBoundaryPort` | 按真实节点和 input index 反查边界序号 | 不得假定 boundary 数组的第0/1/2项就是 x/filter/bias |

关键接口语义：

```cpp
node.GetInDataNodesAndPortIndexs(inputIndex)
// 返回 {sourceNode, sourceOutputIndex}

matchResult->ToSubgraphBoundary()->GetAllInputs(inputs)
// 返回匹配子图的真实边界输入集合

consumer.GetInputConstData(inputIndex, tensor)
// 尝试解析该输入对应的常量 Tensor；不等同于“节点类型一定是 Const”
```

### 4.3 `BuildConvNode`、`BuildBinaryNode`、`BuildReshapeNode`

当前 CANN 环境没有可直接替代旧 `Conv2D`/`DepthwiseConv2D`/`Conv3D` 的统一 ES 构造接口，因此使用 `CompliantNodeBuilder` 声明 IR：

- Conv：x/filter 必选，bias 可选；`DepthwiseConv2D` 不声明 `groups`；其他两种 Conv 声明 `groups`；
- Add：两个必选输入；
- BiasAdd：两个必选输入和可选 `data_format`；
- Reshape：两个必选输入，`input0`（IR 名称 `x`，本规则承载 bias 数据）和 `input1=shape`，并声明 `axis/num_axes` 可选属性。

审议时不要只看“节点建出来了”，还要核对：

1. 输入 schema 是否与实际边界数量一致；
2. Depthwise 是否误写 `groups`；
3. 目标 Conv 是否真的连接 bias input2；
4. R double 的等价 Reshape 是否连接同一 bias/shape 来源。

### 4.4 `Patterns()`

普通 Pattern 的构造顺序是：

```text
CreateInput(0) -> Conv.input0
CreateInput(1) -> Conv.input1
CreateInput(2) -> Tail.input1
Conv.output0   -> Tail.input0
Tail.output0   -> Pattern output
```

R Pattern 的构造顺序是：

```text
CreateInput(0) -> Conv3D.input0
CreateInput(1) -> Conv3D.input1
CreateInput(2) -> Reshape.input0
CreateInput(3) -> Reshape.input1
Conv3D.output0 -> Add.input0
Reshape.output0-> Add.input1
```

R single 的 Pattern 输出只有 Add；R double 的 Pattern 输出为 `[Add, Reshape]`。Pattern 输出数量必须和 Replacement 返回输出数量严格一致。

### 4.5 `AnalyzeBias()` 分支审议

#### R 分支

1. 只接受 `Conv3D + Add`；
2. 把 `biasConsumer` 改为 Reshape，`biasInputIndex=0`；
3. 固定 `Reshape.input1` 为 shape；
4. 读取 shape 描述和 dtype；
5. bias 仅接受 Const 或符合当前规则的 Data；
6. bias Tensor 必须可读取、rank=1、长度为正、dtype 为 fp16/fp32；
7. 将 bias shape 写入 `normalizedShape`，模式置为 `kReshape`。

审议重点：用户要求的两个端口必须在代码和 UT 同时出现：`input0=bias`、`input1=shape`。`GetWeights(Reshape)` 的旧语义是权重候选数量约束，不是把 shape 自动变成 bias。

#### T 分支

```text
biasType == Variable && tailType == BiasAdd -> kVariable
biasType == Variable && tailType == Add     -> reject
```

不要把 Variable 套用 Const 的高维 shape 规范化；只需确认目标 bias 描述可用。

#### C 分支

1. 直接 Const：读取常量 Tensor；
2. 调 `NormalizeConstShape()`；
3. 规范化成功后置 `kConst`；
4. Data 若能解析为父图 Const，仍进入 C，不进入 P；
5. 常量读取失败不能静默转 P。

#### P 分支

只有以下条件全满足才进入：

```text
Data 不是父图 Const 映射
FixPipe intrinsic 存在
Conv != Conv3D
bias shape rank == 1
dim 不为 -1/-2/0
```

这里正是 FixPipe 的边界：普通直接 Data bias 需要 FixPipe；Const-backed Data、Variable 和 R 不需要用 FixPipe 作为公共门槛。

### 4.6 `BuildPlan()` 的审议顺序

建议逐段打勾，而不是从函数末尾反推：

| 阶段 | 必查事实 | 失败结果 |
|---|---|---|
| 1 | capture、Pattern flags、Conv/Tail 类型 | 不融合 |
| 2 | Conv 输出唯一连接 Tail、Tail 两个输入存在、Conv x/filter 存在、Conv input2 为空 | 不融合 |
| 3 | boundary 输入/输出可读，原 Conv output 不被额外暴露 | 不融合 |
| 4 | x/filter/bias/shape 按真实节点端口映射，R single/double 与 Reshape 消费者一致 | 不融合 |
| 5 | x/filter/bias/shape 描述可读取，平台信息成功，完成 `AnalyzeBias` | 不融合 |
| 6 | Add 的广播证明、R 最终 bias 描述和模式一致性 | 不融合或进入 Replacement |

注意：Pattern 无法匹配的图不会进入 `MeetRequirements()`，因此不能期待所有反例都有 `RejectRequirement` 日志；反例要看“未匹配”还是“匹配后主动拒绝”。

### 4.7 属性迁移

`CopyConvAttrs()` 当前复制：

```text
required: strides, pads
optional: dilations, data_format, offset_x, groups(非Depthwise),
          _op_impl_mode_enum, padding, auto_pad
target:   matmul_has_bias = true
```

`CopyReshapeAttrs()` 当前复制 `axis`、`num_axes`。审议要把“旧代码原地修改所以属性天然保留”和“新代码重建所以只复制白名单”对照起来；未列属性不能默认为无语义。

### 4.8 `Replacement()` 的实现顺序

建议按以下顺序检查日志或断点：

1. `GetBoundaryInputs()` 成功；
2. 每个 boundary input 都能取得 dtype/format/shape；
3. `CreateInput(index, name, dtype, format, dims)` 使用连续 boundary index；
4. 目标 Conv 类型与源 Conv 一致；
5. x/filter/bias 分别连接到目标 input0/input1/input2；
6. 属性复制和 `RestoreConvDescs()` 成功；
7. R double 重建 Reshape，并连接 bias/shape；
8. 输出列表为普通/R single `[Conv]`，R double `[Conv, Reshape]`；
9. `GeUtils::InferShape()` 成功；
10. InferShape 后恢复目标 Conv input2 规范化 shape、Conv output desc 和 R double 旁路 desc；
11. 返回 replacement graph。

## 5. `conv/common/op_graph` 的复用决策

### 5.1 可以直接借鉴的接口

`ConvFusionUtilsPass` 中以下接口可作为读取/更新模板：

- `GetConvDescInfo()`：读取 fmap/filter/bias/output 的 `TensorDesc`、dtype、format；
- `GetConvBaseAttr()`：读取 Conv 公共属性并处理 pad/default/HF32；
- `UpdateInputDesc()`：统一更新 Conv 的 input0/input1/input2 描述；
- `IsUnknownShape()`：局部判断负维度；
- `CheckSocSupport()`：按 SOC 白名单筛选。

但它们不能替代当前规则的 `BuildPlan()` 和 `AnalyzeBias()`。特别是 `GetConvBaseAttr()` 的读取范围比旧 BiasAdd Pass 的最低条件更宽，直接无条件调用可能把旧代码未检查的属性变成新的拒绝条件。

### 5.2 不建议直接套用的接口

- `ConvFusionBasePass`：面向单 Conv 节点遍历和手动 SubgraphBoundary，不是多节点 PatternFusionPass；
- `AddSubgraphInput/Output()`：当前新 Pass 已从 `MatchResult` 取得真实边界，不需重新手工创建边界；
- `es::Conv2DV2`/`es::Conv3DV2`：这些是目标 V2 算子 wrapper，会引入新算子 schema 和额外可选输入，不等价于当前旧 `Conv2D`/`Conv3D` 节点重建。

## 6. 详细验收矩阵

### 6.1 必须有的成功路径

| 路径 | 最小图 | 目标断言 |
|---|---|---|
| T | Conv2D/DepthwiseConv2D/Conv3D + BiasAdd + Variable | Variable -> Conv.input2，Tail 删除 |
| C | Conv2D/DepthwiseConv2D/Conv3D + Add/BiasAdd + Const | Const -> Conv.input2，shape 规则保留 |
| C-Data | Tail bias 是父图 Const 映射 Data | 按 C 规则融合，不按 P 规则判断 |
| R-single | Conv3D + Add + Reshape，Reshape 只有 Add 消费 | 只返回 Conv 输出 |
| R-double | R 图中 Reshape 有旁路消费者或图输出 | `[Conv, Reshape]` 输出顺序和旁路保持 |
| P | FixPipe + 2D/DW + 直接 Data bias | Data -> Conv.input2 |

### 6.2 必须有的拒绝路径

- Tail 输入交换；
- Conv 已有 bias；
- Conv 多直接消费者、缺 x/filter、缺必要属性；
- Variable + Add；
- 非 FixPipe 的直接 Data、Conv3D 直接 Data、Data rank 非1、未知维度；
- Const/C-Data payload 或 TensorDesc 不可读；
- 一维 2D/DW bias 长度不等于 Cout；
- 高维 Const `dim==1` 少于4、含未知维度；
- R 不是 Conv3D+Add，Reshape input0/input1 缺失或端口错位；
- R bias 不是正的一维 fp16/fp32；
- R single/double 与 Reshape 消费者不一致；
- 替换图无法保留外部输出、旁路、属性或描述。

### 6.3 当前 UT 中可直接定位的用例

主类 `BiasaddConvFusionPassTest` 已覆盖大量基础和 P0 场景，重点用例包括：

```text
conv2dBiasAddDataNoFixpipeFail
conv2dBiasAddDataFixpipeSuccess
conv2dAddVariableFail
conv2dBiasAddVariableSuccess
p0ParentConstDataRankOneMustFuseAsConst
p0ParentConstDataCoutMismatchMustNotFuse
p0RModeReshapeMultiConsumerMustFuse
p0RModeReshapeBothConstMustNotFuse
p0FixpipeAddDataMustFuse
p0Conv3dDirectDataMustNotFuse
p0TensorDescFieldsMustBePreserved
```

验收类还覆盖旧行为反例、固定 Pattern 正例、R single/double 和非 FixPipe 场景；`conv2dWithOffsetWBiasAddSuccess` 是当前输入域外历史用例，已 `GTEST_SKIP`，不能计入当前规则的成功集合。

## 7. 代码审议记录模板

每个问题都按下面格式记录，避免把风格差异写成功能问题：

```text
问题编号：
代码位置：
输入图条件：
旧代码依据：
当前代码行为：
目标图影响：误融合 / 漏融合 / 结构不等价 / 无影响
证据：最小图、UT 名称、节点端口或 TensorDesc 断言
结论：确认问题 / 证据不足 / 实现差异但功能等价
```

## 8. 当前实现的重点追问

1. `AddBroadcastCanPreserveOutputRank()` 目前只比较 rank，是否真正证明了通道轴广播？如果不能，应在审议中把它标为“语义证明缺口”，不要只凭函数名通过。
2. `NormalizeConstShape()` 与旧代码在多个非1维时取最后一个非1维；UT 是否同时覆盖“多个非1维”而不是误写成拒绝？
3. R 模式是否严格保持 `Reshape.input0=bias`、`input1=shape`，以及 `GetWeights(Reshape)` 的唯一候选语义？
4. Data 来源的 `GetInputConstData()` 状态是否能区分父图 Const、普通 Data 和读取失败？读取失败是否可能错误降级 P？
5. `CopyConvAttrs()` 白名单是否覆盖真实 Conv 语义属性？缺失属性时是明确拒绝还是静默丢失？
6. InferShape 是否覆盖了规范化的 bias 描述？当前代码通过 InferShape 后再次 `RestoreConvDescs()`，UT 必须逐字段检查。
7. R double 是否按 Pattern 输出顺序返回 `[Conv, Reshape]`，并保持共享 bias/shape 来源的其他消费者？
8. 失败路径是否只返回“不融合/空替换图”，而没有修改源节点或共享 Const/Data 描述？

## 9. 建议的审议顺序

```text
先看目标图和输入顺序
  -> 再看 Patterns 是否能表达目标集合
  -> 再看 BuildPlan 是否只读且覆盖旧条件
  -> 再看 AnalyzeBias 的 T/C/R/P 互斥分类
  -> 再看 Replacement 的边界映射、属性和描述
  -> 最后用 UT 逐个证明正例、反例和外部结构
```

不要从 Replacement 的“节点是否成功创建”直接推导功能正确；融合规则的正确性首先由 `MeetRequirements` 的白名单和目标图的外部可观察结构决定。

## 10. 本地运行建议

首次构建并执行 `conv2d_v2` op_graph UT：

```bash
cd /mnt/workspace/gitCode/yan_sui/ops-nn && \
CCACHE_DIR=/tmp/biasadd_conv_ccache \
bash build.sh --opgraph -u --ops=conv2d_v2
```

只运行 BiasAdd-Conv 相关测试：

```bash
cd /mnt/workspace/gitCode/yan_sui/ops-nn
repoRoot="$PWD"
cannRoot=/home/developer/Ascend/cann-9.0.0
export LD_LIBRARY_PATH="$repoRoot/build/tests/ut/op_host:\
$repoRoot/build/es_packages_math/lib64:\
$repoRoot/build/es_packages/lib64:\
$cannRoot/lib64:\
$cannRoot/aarch64-linux/lib64:\
${LD_LIBRARY_PATH}"
"$repoRoot/build/tests/ut/op_graph/nn_op_graph_ut" \
  --gtest_filter='BiasaddConvFusionPassTest.*:BiasaddConvFusionAcceptanceTest.*:BiasaddConvFusionAcceptanceNonFixpipeTest.*' \
  --gtest_color=yes
```

## 11. 审议结束标准

满足以下条件，才可以说“迁移实现可审议通过”：

- 旧代码的融合白名单、拒绝条件和 R 端口语义都有对应代码或明确标记；
- T/C/R/P 分类互斥，FixPipe 只约束直接 Data P 路径；
- Replacement 的目标 Conv input2、属性、描述、输出和 R 旁路有逐项断言；
- 正例、反例和拒绝后原图不变均有 UT 证据；
- 任何新增检查都能说明是旧行为、目标图等价性或新框架合法性所必需，不能只以“更安全”作为理由。

在上述证据不齐时，结论应写成“待核验/证据不足”，而不是“功能已完整迁移”。
