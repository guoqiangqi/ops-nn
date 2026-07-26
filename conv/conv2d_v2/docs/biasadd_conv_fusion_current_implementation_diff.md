# BiasAdd-Conv 当前实现与冻结需求差异表

## 1. 审查基线

| 项目 | 内容 |
|---|---|
| 需求基线 | `biasadd_conv_fusion_behavior_contract.md` 2.3，已冻结 |
| 旧行为证据 | `biasadd_conv_fusion_old_behavior_evidence.md` 1.0，已冻结 |
| 可行性基线 | `biasadd_conv_fusion_framework_feasibility.md`，基于需求 2.3 的增量复核 |
| 当前实现 | `op_graph/fusion_pass/biasadd_conv_fusion_pass.{h,cpp}` 工作区版本 |
| 当前 UT | `tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` 工作区版本 |
| 审查日期 | 2026-07-25 |
| 本文动作 | 只读分析；不修改生产 C++、UT、CMake 或相邻 Pass |

本表只判断三件事：哪些图应融合、哪些图应不融合、融合后的外部可观察图是否正确。旧 API 只作为行为证据，不能作为新框架的实现约束。

结论标签：

| 标签 | 含义 |
|---|---|
| 符合 | 静态代码和已有证据与冻结目标一致 |
| 漏融合 | 冻结白名单正例当前无法匹配或会被拒绝 |
| 误融合 | 冻结反例当前可能进入 Replacement |
| 目标图差异 | 决策正确，但输入、属性、描述、下游或图输出不符合目标 |
| 未证实 | 代码不足以保证安全，验收前必须补 UT |
| 外部责任 | 属于调度/系统开关，不是本 Pass 内部业务判断 |

## 2. 总体结论

**当前实现不能按 2.3 冻结需求验收。**

固定顺序的简单 T/C/P 图以及部分 R 图可以进入融合，但整体不是功能等价实现。主要 P0 差异如下：

1. `DataHasConstParent()` 固定返回 `false`，父图 Const 映射 Data 没有按 C 模式分类；这会造成合法 C 正例漏融合，也可能在 FixPipe 下绕过 C 的 Cout 约束。
2. R 模式允许 `Reshape.input[0]` 为直接 Data，冻结需求要求 bias 必须是 Const 或 Const 映射 Data；直接 Data 应拒绝。
3. R 模式完全不检查 `Reshape.input[1]` 的来源，因此 `Const shape` 或父图 Const 映射 shape 可能误融合。
4. R 模式复用普通 C 的 shape 规范化，没有把 bias rank 限定为 1；rank4 全 1 等 R 反例可能误融合。
5. R 的 Pattern 只有 Add 一个边界输出；Reshape 存在 Add 之外的消费者时，合法正例会漏融合，且无法保持旁路。
6. 普通高维 bias 在 InferShape 前设置规范化 `[C]`，InferShape 后没有恢复；F-05 已证明目标 Conv 的 bias 描述可能不再是 `[C]`。
7. Replacement 用 `SubgraphInput` 的数组下标猜测 x/filter/bias/offset_w/shape，没有建立源 IR 端口到边界输入的显式映射，存在错接风险。
8. Const 只检查节点类型和 TensorDesc，没有确认恰好一个完整、非空的 Const Tensor；缺失 payload 可能误融合。
9. Variable、Conv 输入输出和必要描述没有统一的静态性/完整性门槛；动态或缺失信息可能进入 Replacement。
10. 只复制显式列出的少量 Conv 属性，已知 `_op_impl_mode_enum` 未复制；属性和类型特定 IR 不能视为完整保持。
11. Replacement/InferShape 的读取失败路径不统一；有的结果被忽略，有的直接返回空图，尚不能证明失败时原图无部分修改。

Tail 输入顺序方面，当前固定 `Tail.input[0]=Conv、Tail.input[1]=bias` 与旧代码及冻结需求一致；交换顺序不是当前差异，也不应改为正例。

## 3. Pattern 与公共条件

当前 `Patterns()` 生成 13 个 Pattern：3 种 Conv × 2 种 Tail 的普通路径、带 `offset_w` 路径各 6 个，以及 `Conv3D + Add + Reshape` 1 个。所有 Pattern 都固定：

```text
Tail.input[0] = Conv 输出
Tail.input[1] = bias 候选或 Reshape 输出
```

这一点符合冻结需求。当前 Pattern 能表达支持类型和直接边，但不能单独保证：

- 父图 Const 映射识别；
- Const payload 完整性；
- 静态 shape、Cout、dtype/format；
- R shape 来源；
- 多输出边界和旁路；
- Replacement 的语义输入映射。

`MeetRequirements()` 检查了 Conv 直接数据消费者数、Conv input2 是否已有 bias、平台查询、Add/Tail 控制边和部分 bias 分类；没有统一拒绝全部必要信息缺失或歧义的图。

## 4. 融合白名单差异

### 4.1 T：Variable 训练态

| 冻结图 | 当前结论 | 差异 |
|---|---|---|
| 三种 Conv + BiasAdd + Variable，固定顺序 | 部分符合 | Pattern 和 Tail 类型判断正确；仅 Conv2D 有代表性 UT，三种 Conv、目标描述和属性未完整证明 |
| 三种 Conv + Add + Variable | 符合 | 当前拒绝 Add+Variable；已有 Conv2D 反例 |
| Variable 动态/描述缺失 | 未证实，存在误融合风险 | 当前只读取输出描述并直接接受，未统一拒绝未知维度和缺失描述 |
| Tail 输入交换 | 不属于冻结正例 | 当前不匹配是正确行为，不应新增交换 Pattern |

### 4.2 C：直接 Const bias

| 冻结图 | 当前结论 | 差异 |
|---|---|---|
| 一维 `[C]`，Conv2D/Depthwise 且 C==Cout | 部分符合 | 直接 Const 路径有代表性正例；payload、format、完整描述未全验 |
| 一维 `[C]`，Conv3D | 部分符合 | 不执行 2D Cout 比较的方向正确；缺少完整静态和描述门槛 |
| 非一维，至少 4 个维度为 1，规范化为最后非1维 `[C]` | 目标图差异 | 判定算法方向与旧代码一致，但 InferShape 后未恢复 `[C]` |
| 非一维，值为1的维度少于4或含非法负数 | 基本符合 | 通用 shape 检查覆盖部分情况；缺少 rank/负数矩阵 |
| rank4 全1 | 当前应可融合 | 这是旧代码明确可由计数规则通过的场景；现有 UT 将它写成“不融合”，属于 UT 期望冲突，不是需求要求 |
| 父图 Const 映射 Data | 漏融合/误分类 | `DataHasConstParent()` 恒 false；没有进入 C 的完整 Tensor、shape、Cout 判定 |
| 一维 C!=Cout，FixPipe + 父图 Const Data | 误融合风险 | 被当作直接 P Data，绕过 C 的 Cout 比较 |
| Tail 输入交换 | 当前不匹配 | 与冻结需求一致；不应视作漏融合 |

### 4.3 P：FixPipe 直接 Data Placeholder

| 冻结图 | 当前结论 | 差异 |
|---|---|---|
| FixPipe + Conv2D/Depthwise + BiasAdd/Add + 直接 Data，一维已知 | 部分符合 | rank 和负数检查存在，Conv2D BiasAdd 有正例；Depthwise/Add/属性描述未完整验证 |
| 非 FixPipe、Conv3D、非一维或未知 Data | 基本符合 | 直接 Data 分支有平台、Conv3D、rank 和负数判断 |
| Data 映射父图 Const | 误分类 | 因父图识别恒 false，不能按 C 处理；合法 C 会漏，非法 C 可能放行 |
| Tail 输入交换 | 当前不匹配 | 与冻结需求一致；不应添加交换正例 |

### 4.4 R：Conv3D + Add + Reshape

| 冻结图 | 当前结论 | 差异 |
|---|---|---|
| Const bias，rank1，fp16/fp32；shape 输入为合规非 Const-mapped Data | 部分符合 | 拓扑和 dtype 可检查；缺少 shape 来源检查和严格 rank1 门槛 |
| Reshape 数据输入为直接 Data | 误融合 | 当前允许 Const/Data，冻结要求 R bias 必须 Const 或 Const 映射 Data |
| shape 输入为直接 Const 或父图 Const Data | 误融合 | 当前完全不读 shape 来源 |
| bias rank0/2/3/4 或高维 | 误融合风险 | R 复用 C 的规范化函数，未严格限定 rank1 |
| bias rank1 含未知/非法维度 | 误融合风险 | Conv3D 一维路径不做 Cout 检查，且当前动态 shape 检查不完整 |
| Reshape 有 Add 之外消费者 | 漏融合 | Pattern 只暴露 Add 输出；没有多输出 Pattern/Replacement |
| Add 输入交换 | 当前不匹配 | 与冻结需求一致，不是漏融合 |

## 5. 明确不融合条件差异

| 冻结条件 | 当前实现 | 判定 |
|---|---|---|
| 不支持的 Conv/Tail、非直接边 | Pattern 白名单和直接边约束 | 基本符合 |
| Conv input2 已有 bias | `GetInputSourceNode(conv,2)` 检查 | 符合 |
| Conv 额外直接数据消费者 | 只检查输出0消费者数 | 符合数据边，控制边未完整处理 |
| Conv 无合法必要输入/描述 | Pattern 要求 x/filter，但没有统一完整性检查 | 未证实 |
| Add+Variable | 明确拒绝 | 符合 |
| 普通 Const payload/描述缺失 | 未读取完整 payload，部分 Get 失败被忽略 | 误融合风险 |
| 一维 2D/DW C!=Cout | 直接 Const 路径检查；父图 Data/P 路径绕过 | 误融合风险 |
| 非一维 unknown/非法维度、dim1<4 | 通用 Const 检查部分覆盖 | 部分符合 |
| R bias 非 rank1、R shape 来源非法 | 未完整检查 | 误融合 |
| 非 FixPipe 直接 Data、Conv3D 直接 Data | 直接 P 分支拒绝 | 基本符合；R Data 例外路径过宽 |
| 必要平台/属性/Tensor 信息缺失 | 平台有检查，其他信息读取失败未统一拒绝 | 误融合/失败风险 |
| 融合开关关闭 | 由外部调度控制，Pass 无业务开关 | 外部责任，符合调查结论 |
| Tail 输入交换 | Pattern 不匹配 | 符合冻结需求 |

## 6. 融合后目标图差异

冻结目标必须满足：原 Conv 的 x/filter/其他合法输入保持；确认的 bias 接逻辑 input2；Conv 有 `has_bias=true` 语义；Tail 删除；Tail 的全部下游和图输出改接新 Conv；R 的 Reshape 旁路保留；属性、输入/输出 TensorDesc 和共享来源不被破坏。

当前 Replacement 的差异：

| 目标项目 | 当前实现 | 风险 |
|---|---|---|
| x/filter/bias/offset_w 映射 | 按边界数组下标 0/1/2/最后一个猜测 | 交换可选输入或 R shape 时可能错接 |
| bias 输入 | 普通图接 boundary 2；R 也按 boundary 2，且 bias desc 取 Add input1 | 可能把 Reshape 输出描述错误地当作 bias 描述 |
| `has_bias` | 设置 `matmul_has_bias=true` | 方向正确，但未覆盖所有目标类型/失败路径 |
| Conv 属性 | 只复制 strides/pads/dilations/groups/data_format/offset_x | `_op_impl_mode_enum` 等计算属性可能丢失；Depthwise IR 不能无条件复制 groups |
| 输入/输出描述 | 部分更新，Get 失败多被忽略 | 不能证明完整保持 |
| 高维 bias `[C]` | InferShape 后未恢复 | F-05 已证明目标 shape 差异 |
| Tail 多下游/图输出 | 依赖框架边界替换，但当前仅返回单 Conv 输出 | 多下游、图输出和旁路未充分证明 |
| R Reshape 其他消费者 | Pattern 未暴露 | 合法旁路漏融合 |
| 失败原子性 | Replacement 返回空指针或忽略读取失败 | 需确保不产生部分改图，当前未证明 |

## 7. P0 决策

在实现修改前必须以 UT 证明以下决策，否则不能判断“局部修补”是否足够：

1. T：三种 Conv 的 BiasAdd+Variable 正例，Add+Variable 反例，动态/缺失描述安全拒绝。
2. C：直接 Const 的一维、高维、rank0/2/3/4、未知维度、Cout 不匹配、payload 缺失。
3. C/P：无父图、非 Const 父图、Const 父图三种 Data 来源分类；尤其验证 FixPipe 不绕过 C 的 Cout 规则。
4. P：Conv2D/Depthwise、Add/BiasAdd、FixPipe、rank/未知维度及固定输入顺序。
5. R：Const bias + 非 Const-mapped Data shape 正例；Data bias、Const shape、父图 Const shape、非 rank1、动态 bias、Reshape 多消费者反例/正例。
6. Replacement：input2、`has_bias`、高维 `[C]`、所有 Tail 下游、图输出、R 旁路、属性和描述保持。

当前已有两个与冻结需求冲突的 UT 期望：交换 Tail 输入的测试写成必须融合；rank4 全1测试写成必须不融合。它们不能作为当前验收依据，后续应在 UT 修订阶段改为固定顺序正例/交换顺序反例，以及 rank4 全1正例。

## 8. 修补还是重写：只给建议

**建议优先按“主要路径重写/局部保留辅助逻辑”处理，而不是继续在当前 Replacement 上逐个打补丁。**理由是 P0 差异同时跨越 Pattern 边界、来源分类、R/C/P 判定、边界输入映射和多输出 Replacement；这些不是一个独立条件的修复，继续叠加容易产生新的顺序耦合和误融合。

可保留的内容：

- `PatternFusionPass` 注册和目录接入；
- 固定顺序的基础 Pattern 构建思路；
- 已验证的 shape 规范化算法（但要在 InferShape 后恢复并加完整性判断）；
- 平台 FixPipe 查询和基础类型白名单。

建议重建的内容：

- 以源 IR 端口建立明确的语义映射，不按边界数组下标猜测；
- 独立的 T/C/R/P 分类和安全拒绝函数；
- R 的 shape 来源、bias rank/dtype 和多输出边界；
- 统一的完整 Tensor/描述/属性读取失败即拒绝；
- Replacement 原子性和完整目标图断言。

这只是基于 P0 差异的专业建议，不替用户决定是否重写，也没有修改生产代码。
