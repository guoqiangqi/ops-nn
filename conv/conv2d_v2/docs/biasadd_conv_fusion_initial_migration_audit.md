# BiasAdd-Conv 融合 Pass 迁移初步核验

**核验日期**：2026-08-05

**核验范围**：旧版 `PatternFusionBasePass` 实现、当前 `PatternFusionPass` 实现、两套 UT，以及 `conv/common/op_graph` 和本机 CANN ES 接口。

**变更范围**：本次只新增本文档；没有修改 `.cpp`、`.h`、UT、CMake 或其他已有文件。

## 1. 结论摘要

当前迁移已经完成了新框架接入和主要融合路径重建，具备继续收敛的基础，但从“严格保持旧行为”的角度还不能直接认定为一比一迁移完成。

- **框架接入已具备**：新实现继承 `PatternFusionPass`，注册为 `BiasaddConvFusionPass`，使用 `CompliantNodeBuilder`、`es::AddEdgeAndUpdatePeerDesc` 和 `GeUtils::InferShape` 构造替换图；普通模式覆盖 3 种 Conv 与 2 种尾节点组合，另有 Conv3D + Add + Reshape 的 R single/double 两种模式。
- **旧功能主线基本覆盖**：T（Variable）、C（Const/Const-backed Data）、R（Conv3D + Reshape）和 P（FixPipe 下直接 Data）均能在新实现中找到对应分支；控制边、旁路输出、描述恢复和平台查询也有对应处理。
- **验证结果为正，但不等同于旧版等价证明**：当前命令运行 95 个测试，94 个通过，1 个跳过。BiasAdd-Conv 相关用例共 91 个，其中 1 个历史 `offset_w` 用例显式跳过；旧版 UT 只有 11 个测试，且主要检查节点是否保留/删除，未系统断言属性、描述和控制边。
- **已确认或需要决策的差异**：新实现增加了 Add 广播秩门槛、对 P 形状负值的判断范围更宽、对常量 payload/shape 有更严格的静态门槛；替换图的 TensorDesc 更新策略和 Conv 属性复制范围也与旧版不同。这些差异有的属于安全性增强，有的可能改变旧模型的融合边界，需在后续验收中明确是否接受。
- **`conv/common/op_graph` 不存在可无条件替换本 Pass 的现成接口**：其中的描述、属性、SoC 白名单和旧式 `FusionBasePass` 工具可以局部借鉴，但直接调用会引入额外约束或改变 T/C/R/P 语义。可安全复用的主要是命名/索引常量，以及当前已经使用的 ES 通用建图与连边接口。

## 2. 对照文件与核验方法

| 类别 | 文件 |
| --- | --- |
| 旧实现 | `/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`（393 行） |
| 旧头文件 | `/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.h`（51 行） |
| 旧 UT | `/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/tests/ut/graph_fusion/ai_core/biasadd_conv_fusion_test.cpp`（11 个 `TEST_F/TEST_P`） |
| 新实现 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`（当前 1146 行） |
| 新头文件 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h` |
| 新 UT | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`（91 个 `TEST_F/TEST_P`） |
| 公共 Conv 接口 | `conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h/.cpp`、`conv_fusion_base_pass.h/.cpp` |
| CANN ES 头文件 | `$ASCEND_HOME_PATH/aarch64-linux/include/es/es_math`、`es_nn`，当前环境为 `/home/developer/Ascend/cann-9.0.0` |

核验采用逐段源码对照、测试名/夹具统计、CMake 接入检查和一次目标构建/UT 命令。没有以工作区已有的其他说明文档代替源码证据。

## 3. 旧版行为基线

旧版 `DefinePatterns` 只匹配一条结构：`Conv2D/DepthwiseConv2D/Conv3D` 的输出连接到 `BiasAdd/Add` 的输入 0，尾节点输入 1 为 bias 候选，尾节点输出作为融合输出（旧 `.cc` 约第 57–70 行）。融合前还会检查 Conv 输出不能有多个数据消费者、Conv 至少有数据输入、原 Conv bias 输入不能已连接，并在融合时迁移控制边（旧 `.cc` 约第 262–288、292–389 行）。

旧版 bias 来源及 shape 规则可归纳为：

| 模式 | 旧版进入条件 | 旧版结果 |
| --- | --- | --- |
| T / Variable | 只有 `BiasAdd + Variable`；`Add + Variable` 不融合 | 直接以 Variable 作为 Conv bias，使用 Variable 输出 shape |
| C / Const | `OpDescUtils::GetWeights` 找到唯一权重，并由 `GetConstOrDataInputs` 找到 Const 或“父节点为 Const 的 Data” | 一维 bias 要按 Conv2D/Depthwise 的输出 OriginFormat 检查 Cout；高维 shape 要求至少四个 `1`，非 `1` 维取遍历时最后一个值；Conv3D 一维不做同样的 Cout 检查 |
| R / Reshape | 仅 Conv3D + Add；Add 的 bias 输入来自 Reshape，Reshape 的输入 0 必须是一维；候选 dtype 为 fp16/fp32 | 取 Reshape 前的 bias 权重，删除尾 Add；Reshape 的旁路是否仍有外部消费者由图结构决定 |
| P / Placeholder | 仅 FixPipe 平台、非 Conv3D、尾输入 1 为直接 Data，且未找到 Const 候选；Data shape 必须是一维，旧 `PatternFusionUtil::IsUnknownShape` 只拒绝 `-1/-2` | 直接以 Data 连接 Conv bias |

旧版平台检查通过 `GetPlatformInfoWithOutSocVersion` 获取平台；`Intrinsic_fix_pipe_l0c2out` 只用于决定 P 分支，并不把普通 C/T/R 分支限制到 FixPipe。旧版还会修改选中的 bias 源节点输出描述，并只对原 Conv input 2 的部分 origin 字段做更新；这是后续描述对照的重要基线。

## 4. 新实现迁移现状

### 4.1 框架和构建接入

- 新头文件将类改为 `ops::BiasaddConvFusionPass : PatternFusionPass`，覆盖 `Patterns`、`MeetRequirements`、`Replacement`。
- `Patterns` 构造 6 个普通组合（3 种 Conv × `Add/BiasAdd`）和 2 个 R 组合（Conv3D + Add + Reshape，single/double）。
- `MeetRequirements` 只读构建 `FusionPlan`；`Replacement` 按边界输入顺序构造 ES 替换图、连接 x/filter/bias、复制属性、执行 `InferShape`，然后恢复目标描述。
- `conv/conv2d_v2/op_graph/CMakeLists.txt` 已调用 `add_graph_plugin_sources()`；对应 UT CMake 已将 `test_biasadd_conv_fusion_pass.cpp` 纳入 `nn_op_graph_ut_cases_obj`。
- 注册为 `REG_FUSION_PASS(BiasaddConvFusionPass).Stage(CustomPassStage::kCompatibleInherited)`。

### 4.2 当前测试证据

执行命令：

```bash
CCACHE_DIR=/tmp/biasadd_conv_ccache bash build.sh --opgraph -u --ops=conv2d_v2
```

结果：

- 目标构建和链接完成，命令返回码为 `0`。
- 共运行 `95` 个测试：`94 PASSED`、`1 SKIPPED`。
- BiasAdd-Conv 相关测试为 `91` 个（主夹具 76 个、验收夹具 15 个）；另有 4 个 Conv2D→Conv2DV2 测试。
- 唯一跳过项为 `BiasaddConvFusionPassTest.conv2dWithOffsetWBiasAddSuccess`，测试自身说明该历史 `offset_w` 图超出当前 BiasAdd-Conv 输入域；因此不能把它算作已验证的迁移路径。

新 UT 的覆盖面明显大于旧 UT，除旧版的成功/失败主例外，还检查了：平台查询失败、Pattern 输入顺序、缺失描述、Conv 必需属性、Const payload、父 Const Data、不同 format/Cout、T/C/R/P、R 旁路多消费者、控制边、目标属性/描述恢复和图输出等。测试通过证明“当前实现与当前测试契约一致”，不能单独证明与旧源码所有边界完全相同。

## 5. 旧新语义差异与风险

下表按“源码已确认”与“需要验收决策”区分，避免把安全门槛直接误报成缺陷。

| 编号 | 对照结果 | 证据与影响 | 当前判断 |
| --- | --- | --- | --- |
| D-01 | 新增 Add 广播秩门槛 | 新版 `AddBroadcastCanPreserveOutputRank`（新 `.cpp` 约第 199–204 行）在 `BuildPlan`（约第 937–938 行）拒绝 bias rank 大于 Conv 输出 rank 的 Add。旧版 `GetWeightNode/AdjustShapeOfBiasWeight` 没有等价的 Add 专用秩检查；其高维 Const shape 只看 `1` 的数量和最后一个非 `1` 维。当前 UT `conv2dMultiDimAddBroadcastMustNotFuse` 明确覆盖该拒绝。 | **已确认源码差异**。它可能是防止非法广播的安全约束，也可能缩小旧版可融合边界；需用真实合法图确认是否应纳入迁移契约。 |
| D-02 | P 形状负值判断更宽 | 旧版 P 只调用 `IsUnknownShape`，源码实际只把 `-1/-2` 当未知；新版 `AnalyzeBias` 约第 751–767 行拒绝所有 `<0`，并额外拒绝 `0`。当前 UT 覆盖 `-1` 和动态形状，但没有 FixPipe 直接 Data `[-3]` 的旧行为对照。 | **已确认源码差异，功能影响待确认**。`[-3]` 可能在更早的框架层就不合法，不能仅凭该差异要求放宽。 |
| D-03 | Const payload/静态描述门槛更严格 | 新版 `ReadConstTensor`（约第 214–220 行）要求 `GetInputConstData` 成功、payload 非空且描述静态；`NormalizeConstShape`（约第 341–399 行）拒绝任意负维和非正非 `1` 维。旧版依赖 `GetWeights`/节点描述，本文未把其内部 payload 读取行为假设为已知。 | **新增门槛，需契约确认**。当前测试覆盖缺 payload、负 shape 和多非一维，但尚未证明这些输入在旧框架中是可执行的合法模型。 |
| D-04 | 替换图不再修改共享 bias 源节点描述 | 旧版会把选中的 `weightNode` 输出 shape/originShape/format/originFormat 改成融合 bias 描述；新版 `RestoreConvDescs`（约第 1006–1021 行）只更新替换图 target 的 input 0/1/2 和 output，不更新原 Const/Data/Variable 节点。 | **已确认目标元数据策略差异**。对共享 bias 源、下游读取源描述或要求源/目标描述一致的场景，需要专门验收；当前 `p0TensorDescFieldsMustBePreserved` 主要验证 target。 |
| D-05 | Conv 属性复制是白名单 | 旧版在原 Conv 上原地融合，未主动丢弃已有属性；新版 `CopyConvAttrs`（约第 969–980 行）只复制 strides、pads、dilations、data_format、offset_x、groups（非 Depthwise）、`_op_impl_mode_enum`、padding、auto_pad，并设置 `matmul_has_bias=true`。 | **目标属性风险**。当前未证明存在白名单外且影响语义的 Conv 属性；后续应按实际 Conv IR 属性清单补齐对照。历史 `offset_w` UT 目前跳过，不能作为已支持证据。 |
| D-06 | Replacement 失败路径返回 `nullptr` | 新版 `Replacement` 在二次 `BuildPlan`、边界描述、建点/连边、`InferShape` 或描述恢复失败时返回 `nullptr`（约第 1054–1142 行）。按新框架约定，业务“不融合”应在 `MeetRequirements` 返回 `false`；Replacement 阶段的 `nullptr` 更接近框架错误路径。 | **框架合规风险**，不是正常融合条件差异。需确认当前 PatternFusionPass 对 Replacement `nullptr` 的处理和日志/回滚语义。 |

已确认保持的主线包括：平台查询仍在 bias 分类前执行；Variable 仍只接受 BiasAdd；P 仍限制 FixPipe、非 Conv3D 和一维 Data；一维 Const 的 Conv2D/Depthwise Cout/format 检查、Conv3D 不做同样检查、高维 shape 的“至少四个 1/最后非一维”规则、Conv 输出消费者约束和控制边迁移均能在新代码中找到对应实现或测试。

## 6. `conv/common/op_graph` 接口复用核验

公共代码位于 `conv/common/op_graph/fusion_pass`，命名空间为 `Ops::NN::Conv::ConvFusionUtils`。结论不是“完全不能复用”，而是需要按语义边界选择：

| 公共接口 | 能做什么 | 是否建议直接用于本 Pass |
| --- | --- | --- |
| `ConvFusionUtilsPass::GetConvDescInfo` | 读取 Conv 的 fmap/filter/bias/output 描述、dtype、format、名称和 `hasBias` | **不建议直接替换**。该接口按公共 Conv 结构读取固定输入，带有 bias/输入数量假设；本 Pass 还要处理 R 的 Reshape 边界、P 的直接 Data 和 Variable 动态描述。可借鉴字段读取方式。 |
| `ConvFusionUtilsPass::GetConvBaseAttr` | 读取 strides/pads/dilations/groups/offset_x/data_format/pad 等公共属性，并做默认值/枚举转换 | **不建议直接替换**。它要求和规范化更多 Conv 属性；旧 BiasAdd 规则明确只把 strides/pads 作为最低必需条件，直接调用可能缩小旧行为。 |
| `ConvFusionUtilsPass::CheckSocSupport` | 依据 SoC 白名单判断平台 | **不建议直接替换**。旧版只要求平台查询成功，并用 FixPipe intrinsic 决定 P；白名单会改变普通 C/T/R 的平台覆盖面。 |
| `ConvFusionUtilsPass::IsUnknownShape` | 任意维度 `<0` 即视为未知 | **不建议用于保持旧行为**。旧版 P 的实际 helper 只拒绝 `-1/-2`；公共实现会扩大拒绝集合。 |
| `ConvFusionUtilsPass::UpdateInputDesc` | 更新公共 Conv 的 x/filter/bias 输入描述 | **仅可局部借鉴**。本 Pass 还需要更新 output、R 旁路描述，并对 C bias 做 shape 规范化；旧版还涉及源 bias 节点描述。 |
| `AddSubgraphInput/Output` | 手工维护 `FusionBasePass` 的子图边界 | **当前 PatternFusionPass 不直接需要**。当前实现从 `MatchResult` 获取 `SubgraphBoundary`，边界顺序由 Pattern 框架提供。 |
| `ConvFusionBasePass` | 旧式 `ge::fusion::FusionBasePass` 的 Run/匹配/替换流程 | **不建议复用**。其基类和生命周期不是当前 `PatternFusionPass`；强行套用会跨框架迁移。 |
| 公共常量（Conv 类型、属性名、input/output index） | 统一字符串和索引命名 | **可安全复用候选**，前提是只复用常量值，不连带调用上述带额外语义的校验函数。 |
| ES `CompliantNodeBuilder`、`AddEdgeAndUpdatePeerDesc`、`GeUtils::InferShape` | 新框架替换图建点、连边、推导 shape | **当前已在使用，建议继续使用**。这些是框架层通用接口，不等同于 `conv/common` 的旧式业务 helper。 |

### 6.1 CANN ES 算子封装

在当前 CANN 9.0.0 头文件中确认存在：

- `es_math/es_Add.h` / `es_Add_c.h`：`ge::es::Add` / `EsAdd`；
- `es_math/es_BiasAdd.h` / `es_BiasAdd_c.h`：`ge::es::BiasAdd` / `EsBiasAdd`；
- `es_nn/es_Conv2DV2.h` / `es_Conv2DV2_c.h`：`ge::es::Conv2DV2` / `EsConv2DV2`；
- `es_nn/es_Conv3DV2.h` / `es_Conv3DV2_c.h`：`ge::es::Conv3DV2` / `EsConv3DV2`。

这些是“前向建图”接口，不是融合规则判断接口。当前迁移使用 `CompliantNodeBuilder` 是合理的：它可以声明当前 Pattern 所需的 IR 输入/属性，适配 `DepthwiseConv2D` 的不同属性集合，并保留 R double 的旁路输出。直接把 `Conv2DV2/Conv3DV2` wrapper 当成现有 Replacement 的替代品会带来额外输入（例如 `offset_w`，Conv3D 还有 scale/offset 等）和算子 schema 假设；本次搜索也没有发现 `es_DepthwiseConv2D*.h` 封装。因此 ES wrapper 只能作为后续建图场景的候选，不能作为本迁移的无条件复用接口。

## 7. 建议的后续验收清单（本次未改代码）

1. 用真实可执行图明确 D-01：高维 Add bias 的广播是否在旧框架中被允许；若不允许，将其记录为新框架合法性门槛，而不是迁移缺陷。
2. 增加或单独运行 P `[-3]`、P `0`、Const payload 缺失/描述缺失的旧新对照，确认 D-02/D-03 是框架非法输入过滤还是可观察的融合回归。
3. 对共享 Const/Data/Variable 源节点保存融合前后描述，核对 D-04 是否需要兼容旧版的源节点更新副作用。
4. 枚举现有 Conv IR 中白名单外属性，针对 D-05 做目标属性快照；不要仅以 `_op_impl_mode_enum` 一个属性代表全部属性保留。
5. 确认 PatternFusionPass 对 Replacement 返回 `nullptr` 的错误处理，补充构造失败/InferShape 失败时的框架级测试或约束说明。
6. 对 `offset_w` 历史图单独决定“当前输入域不支持”还是需要扩展 Pattern/IR；在决定前不要把跳过测试计入迁移完成度。

## 8. 当前状态判定

**判定：迁移框架已落地，主路径已重建，当前测试通过；语义一比一等价仍待 D-01～D-06 的契约确认和针对性验收。**

本报告不建议在没有上述决策的情况下直接删除旧实现或宣布迁移完成。
