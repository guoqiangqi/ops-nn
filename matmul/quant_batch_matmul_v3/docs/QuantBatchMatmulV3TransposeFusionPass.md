# QuantBatchMatmulV3TransposeFusionPass

## 融合模式

该融合规则将 `QuantBatchMatmulV3` 的 `x1` 或 `x2` 输入支路中的显式转置合入矩阵乘计算，也可以同时处理两条支路。可识别的转置节点类型为 `Transpose` 和 `TransposeD`。融合 `x1` 支路时，将 `QuantBatchMatmulV3` 节点的 `transpose_x1` 属性取反；融合 `x2` 支路时，将该节点的 `transpose_x2` 属性取反。取反是指将 `false` 改为 `true`，或将 `true` 改为 `false`。

本文用“旁路”表示以下连接调整：将转换节点的输入直接连接到该转换节点的后继节点，使当前支路不再经过该转换节点。旁路后，转换节点仍有其他数据使用者时保留，否则删除。后继节点可以是 `QuantBatchMatmulV3`，也可以是保留的 `Bitcast`。

以下图示均以满足[输入与转置要求](#输入与转置要求)及[维度与平台限制](#维度与平台限制)为前提。图中变量说明如下：

- **输入对应关系**：分别展示 `x1`、`x2` 及两路 `scale`。`x1_scale` 表示输入 `pertoken_scale`（IR 索引 5），`x2_scale` 表示输入 `scale`（IR 索引 2）；这两个名称是图示别名，不是新增算子参数，也不是算子属性。
- **符号定义**：`t1`、`t2` 分别表示融合前 `QuantBatchMatmulV3` 的 `transpose_x1`、`transpose_x2` 属性值；`!` 表示逻辑取反。
- **源张量**：融合前后的同名源张量表示同一个张量。
- **省略内容**：图中省略 `bias`、`offset`、`Transpose` 的 `perm` 输入及 `Reshape` 的 `shape` 输入，只展示与融合相关的数据连接。

### 仅融合x1侧转置

`x1` 支路和 `x1_scale` 支路中各存在一个转置节点时，分别旁路这两个转置节点，将它们的输入直接连接到 `QuantBatchMatmulV3` 的 `x1` 和 `pertoken_scale` 输入端口。同时，将 `QuantBatchMatmulV3` 节点的 `transpose_x1` 属性取反。`x2` 和 `scale` 输入的连接，以及该节点的 `transpose_x2` 属性保持不变。

![仅融合x1及x1_scale转置，四路输入独立连接](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_1.png)

### 仅融合x2侧转置

`x2` 支路和 `x2_scale` 支路中各存在一个转置节点时，分别旁路这两个转置节点，将它们的输入直接连接到 `QuantBatchMatmulV3` 的 `x2` 和 `scale` 输入端口。同时，将 `QuantBatchMatmulV3` 节点的 `transpose_x2` 属性取反。`x1` 和 `pertoken_scale` 输入的连接，以及该节点的 `transpose_x1` 属性保持不变。

![仅融合x2及x2_scale转置，四路输入独立连接](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_2.png)

### 同时融合两侧转置

`x1`、`x2`、`x1_scale` 和 `x2_scale` 四条支路中各存在一个转置节点，且 `x1`、`x2` 两侧均满足本节开头所列使用约束时，分别旁路四个转置节点。四个转置节点的输入分别连接到 `QuantBatchMatmulV3` 的 `x1`、`x2`、`pertoken_scale` 和 `scale` 输入端口；`QuantBatchMatmulV3` 节点的 `transpose_x1` 和 `transpose_x2` 属性均取反。仅匹配图中结构不足以触发融合，还需满足数据类型、维度和平台能力等约束。

![两路数据和两路scale的四个转置分别融合](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_3.png)

### 普通scale的Reshape融合

`x1`、`x2` 支路中各存在一个转置节点，两路 `scale` 支路中各存在一个等价于所需转置的 `Reshape` 时，分别旁路两个转置节点和两个 `Reshape`。四条支路连接到各自对应的 `QuantBatchMatmulV3` 输入端口，`QuantBatchMatmulV3` 节点的 `transpose_x1` 和 `transpose_x2` 属性均取反。静态普通 `scale` 的识别要求见[scale的Reshape要求](#scale的reshape要求)。图中展示两侧均可融合的情形，也可仅处理满足约束的一侧。

![两路普通scale的Reshape分别随对应数据转置融合](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_4.png)

### MX scale的Reshape融合

以`x2`侧为例：`x2`输入前为`Transpose` 或 `TransposeD`，`x2_scale`为`FLOAT8_E8M0`，其`Reshape`将(1, N, 2)变为(N, 1, 2)。融合时旁路 `x2` 支路的转置节点和 `x2_scale` 支路的 `Reshape`，将二者的输入分别连接到 `QuantBatchMatmulV3` 的 `x2` 和 `scale` 输入端口，并将 `QuantBatchMatmulV3` 节点的 `transpose_x2` 属性取反；`x1` 及 `x1_scale` 保持原连接。`x1`侧满足相应条件时采用相同的处理逻辑。

![MX场景分别展示x1、x2及两个scale和三维Reshape](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_5.png)

### 保留Bitcast的转置融合

四路输入各自通过`Transpose` 或 `TransposeD`和`Bitcast`连接`QuantBatchMatmulV3`时，分别将四个转置节点的输入直接连接到各自后继的 `Bitcast`，保留四个 `Bitcast` 及其到 `QuantBatchMatmulV3` 的连接，并将 `QuantBatchMatmulV3` 节点的 `transpose_x1` 和 `transpose_x2` 属性取反。实现更新`Bitcast`和`QuantBatchMatmulV3`的输入描述，保留`Bitcast`输出侧的数据类型。

![四路输入的转置分别融合并各自保留Bitcast](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_6.png)

各路输入不要求同时存在`Bitcast`，可以分别为直接输入或`Bitcast`输入。识别到`Bitcast`模式后，各路最多向前越过一个`Bitcast`查找候选节点；`scale`在`Bitcast`之前为满足条件的`Reshape`时，也按照对应的`scale`识别条件处理。平台限制和动态`Reshape`的适用边界见使用约束。

### 动态scale的Reshape融合

`x1`或`x2`存在未知维度时，按动态场景处理。以`x2`侧为例，融合时旁路 `x2` 支路的转置节点和 `x2_scale` 支路的 `Reshape`，将二者的输入分别连接到 `QuantBatchMatmulV3` 的 `x2` 和 `scale` 输入端口，并将 `QuantBatchMatmulV3` 节点的 `transpose_x2` 属性取反；`x1` 和 `x1_scale` 保持原连接。动态场景不执行静态 `Reshape` 的维度条件检查，但输入图仍须保证该 `Reshape` 与所需的 `scale` 转置等价。

![动态场景中四路输入独立展示，仅处理x2侧转置与Reshape](../../../docs/zh/figures/QuantBatchMatmulV3TransposeFusionPass_7.png)

各图中的`scale`转换节点是所示场景的具体结构，不要求每一路`scale`都存在转换节点。只有相应数据输入的`Transpose` 或 `TransposeD`被融合时，才处理该路`scale`；`pertoken_scale`未连接时不处理该输入。被旁路的节点仍有其他数据使用者时保留，否则从图中删除。

## 使用约束

### 输入与转置要求

- `x1`和`x2`的原始`shape`维数均不得小于2，至少一路数据输入存在`Transpose` 或 `TransposeD`，否则不触发融合。数据输入前仅有`Reshape`不能触发融合。
- `x1`、`x2`的数据类型均支持`INT8`、`INT4`、`FLOAT8_E4M3FN`、`FLOAT8_E5M2`、`HIFLOAT8`、`FLOAT4_E2M1`；输出数据类型支持`INT8`、`FLOAT16`、`BF16`、`INT32`、`FLOAT32`。实际组合还需满足目标产品的算子约束。
- 支持动态`shape`；`x1`或`x2`的`shape`存在未知维度时，按动态场景处理。
- 数据转置应表达矩阵最后两维的交换，`scale`转换应与该路量化布局对应。当前实现按节点类型识别`Transpose` 或 `TransposeD`，没有额外校验`perm`，不能据此认为任意维度置换均可等价融合。
- `pertoken_scale`是可选输入，未连接时不处理该路`scale`。
- 平台的`Intrinsic_mmad`支持`s8s4`，且四路输入中识别到`Bitcast`前接`Transpose` 或 `TransposeD`或符合识别条件的`scale` `Reshape`时，跳过整个`QuantBatchMatmulV3`节点的本次融合。仅存在与这些模式无关的`Bitcast`不会触发该限制。
- 当前实现先识别`Bitcast`模式，再更新当前`QuantBatchMatmulV3`的动态标志。因此，仅`scale`支路为动态`Reshape`接`Bitcast`、且没有其他支路触发`Bitcast`模式识别时，不能保证该`Reshape`被融合；图中的动态`Reshape`示例不包含`Bitcast`。

### scale的Reshape要求

`scale`输入前的`Reshape`按以下条件识别。静态场景还要求能够读取`Reshape`的输入、输出描述，以及对应`QuantBatchMatmulV3`输入`shape`至少为2维。

| 场景 | 识别条件 |
| ---- | ---- |
| 条件 A：静态通用条件 | 对应`QuantBatchMatmulV3`输入`shape`的最后两维至少一维为1，此判断不限制`scale`的数据类型 |
| 条件 B：静态 MX 条件 | 数据类型为`FLOAT8_E8M0`，`Reshape`输入、输出均为3维，前两维互换且其中至少一维为1，例如(1, N, 2)变为(N, 1, 2) |
| 动态`shape` | 实现将对应`scale`输入前的`Reshape`作为候选，不执行上述静态`shape`条件检查 |

静态场景满足上表条件 A 或条件 B 中的任意一项即可。条件 B 指 `FLOAT8_E8M0` 三维 `scale` 的前两维交换条件；不满足条件 B 时，仍可通过条件 A 识别。动态场景按上表“动态`shape`”行处理。图中MX示例的末维2来自量化布局，当前`Reshape`识别分支本身不额外校验末维为2。上述条件是候选识别逻辑，输入图仍需保证`Reshape`与量化`scale`的转置语义一致。该规则不单独匹配或删除`Shape`、`Gather`、`Pack`等动态`shape`计算链。

### 维度与平台限制

令`outer`为融合前`QuantBatchMatmulV3`对应数据输入原始`shape`的倒数第二维，`inner`为最后一维。普通规则分别判断`x1`和`x2`，可只融合其中一路。

| 输入 | 允许融合转置的条件，满足任一项即可 |
| ---- | ---- |
| `x1` | `outer` ≤ 65535；平台的`Intrinsic_data_move_l12bt`支持 `BF16` |
| `x2` | `outer` ≤ 65535；平台的`Intrinsic_data_move_l12bt`支持 `BF16`；`x2`格式为`FRACTAL_NZ` |

`QuantBatchMatmulV3TransposeFusionPass` 是普通转置融合规则，`QuantBatchMatmulV3TransposeLimitFusionPass` 是针对特定维度场景的补充规则。两者分别注册，共用转置节点识别、`scale` 检查、输入连接调整和属性取反逻辑，但采用不同的维度与平台准入条件。Limit 规则的作用是：在普通规则被关闭时，仍为符合其准入条件的支路提供转置融合处理；它不是所有转置融合都必须经过的额外步骤。

在本文列出的产品范围内，两个规则的处理关系如下。表中条件仅描述维度与平台准入，实际融合还须满足前文的输入、转置节点及 `scale` 等使用约束。

| 产品 | 普通规则 | Limit 补充规则 |
| ---- | ---- | ---- |
| Ascend 950PR/Ascend 950DT | 平台支持上述 `BF16` 能力，`x1`、`x2` 均通过上表的维度与平台检查，满足其他使用约束时执行转置融合 | 跳过本补充规则，转置融合由普通规则处理 |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品、Atlas A3 训练系列产品/Atlas A3 推理系列产品 | `x1` 要求 `outer` ≤ 65535；`x2` 要求 `outer` ≤ 65535 或格式为 `FRACTAL_NZ` | 分别检查 `x1`、`x2`；仅处理满足 0 < `outer` ≤ 65535 且 `inner` > 65535 的支路 |

Ascend 950PR/Ascend 950DT 跳过 Limit 补充规则，不表示该产品不执行转置融合。普通规则会将符合条件的显式转置合入矩阵乘计算，旁路对应转置节点并取反 `QuantBatchMatmulV3` 的相应转置属性。

Limit 规则没有普通规则中 `x2` 为 `FRACTAL_NZ` 时的放行条件，仍须满足其维度要求。参与判断的 `outer` 或 `inner` 为未知值 `-1` 时，该支路不满足 Limit 规则的维度条件。

实现通过 `Intrinsic_data_move_l12bt` 是否支持 `BF16` 区分上述平台，实际执行以平台能力配置为准；配置中的数据类型字符串为 `bf16`。该能力并非芯片型号判断，也不限定仅用于上述产品。

### 版本要求

- 编译时`GE_COMPILER_VERSION_NUM`需不小于90100000，两个转置规则才会注册。
- 运行时查询到的`ge-compiler`版本号需不小于90100000，否则返回`GRAPH_NOT_CHANGED`。
- 满足版本要求时，规则在`kCompatibleInherited`阶段执行。

## 支持的型号

产品的数据类型与格式支持范围参见[QuantBatchMatmulV3算子说明](../README.md)。本规则按平台指令能力判断融合条件，算子支持某产品并不表示该产品支持本规则的全部融合模式。

<!-- npu="910b" id1 -->
Atlas A2 训练系列产品/Atlas A2 推理系列产品
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 训练系列产品/Atlas A3 推理系列产品
<!-- end id2 -->

<!-- npu="950" id3 -->
Ascend 950PR/Ascend 950DT
<!-- end id3 -->
