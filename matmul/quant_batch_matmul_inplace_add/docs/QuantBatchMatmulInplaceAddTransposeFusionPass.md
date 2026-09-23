# QuantBatchMatmulInplaceAddTransposeFusionPass

## 融合模式

该规则迁移原`QuantBatchMatmulInplaceAddTransposeFusionPass`的转置融合行为，识别`Transpose`或`TransposeD`直接连接目标算子，以及经一个`Bitcast`连接目标算子的两类结构。只匹配`x1`侧结构，并处理可识别的`x1_scale`转换。`x2`和`x2_scale`前的节点不参与模式匹配或转换处理，连接、描述及`transpose_x2`保持原状。

本文用“旁路”表示将转换节点的输入直接连接到该转换节点的后继节点，使当前支路不再经过该转换节点。后继节点可以是目标算子，也可以是保留的`Bitcast`。旁路后的转换节点仍有其他数据使用者时保留，否则删除；删除时同步清理不再被使用的常量输入，共享常量保留。

图示约定如下：

- 五路输入分别为`x1`（IR索引0）、`x2`（IR索引1）、`x1_scale`（IR索引4）、`x2_scale`（IR索引2）和`yRef`（IR索引3）。`yRef`是图示名称，对应算子输入`y`。
- `t1`、`t2`分别表示目标算子的`transpose_x1`、`transpose_x2`属性；`!t1`表示将`true`改为`false`或将`false`改为`true`。
- 融合前后的同名源张量为同一个张量；`yRef`、目标算子输出`y`及其消费者保持原连接。
- 图中省略指定转置维度顺序及重塑目标形状的输入。输入图仍须满足算子本身的语义和产品规格。

本规则保留原实现的属性处理方式：旁路`x1`转置时取反`transpose_x1`，`transpose_x2`保持原值；不将属性固定为`(true, false)`。x2侧处理边界见[共享节点与兼容行为](#共享节点与兼容行为)。

### 仅融合x1侧转置

旁路`x1`转置；如果`x1_scale`也存在可识别的转置，则一起旁路。更新`x1`及被处理的`x1_scale`输入信息，取反`transpose_x1`。`x2`及其`scale`保持原连接。

![仅融合x1侧，transpose_x1取反](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_1.png)

### 仅x2侧存在转置时不融合

仅`x2`或`x2_scale`前存在转换节点时，不触发本规则，整图保持原状。

![x2侧不触发融合，原图保持不变](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_2.png)

### 两侧存在转置时仅融合x1侧

两路数据各有转置时，仅旁路`x1`转置及可识别的`x1_scale`转换，取反`transpose_x1`。`x2`和`x2_scale`的Transpose、TransposeD、Reshape、Bitcast及其连接全部保留。

![仅处理x1和x1_scale，x2侧完整保留](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_3.png)

### MX scale的Reshape融合

静态MX场景下，`FLOAT8_E8M0`的三维`scale`输入、输出前两维互换且其中至少一维为1时，可以识别为转置等价转换。例如`(1, M, 2)`变为`(M, 1, 2)`。`x1`转置被旁路时，符合条件的`x1_scale` Reshape也被旁路；图中的`x2_scale` Reshape保持不变。

![仅x1_scale的Reshape随x1转置处理](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_4.png)

### 保留Bitcast的转置融合

在“转置节点→`Bitcast`→目标算子”的结构中，旁路转置并保留`Bitcast`。`x1`和`x1_scale`独立允许这一结构，不要求同时具有`Bitcast`；B侧结构不参与识别。x1侧更新保留的`Bitcast`输入信息及目标算子输入信息，目标输入的数据类型保持不变。

![x1侧转置被旁路，B侧及Bitcast保留](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_5.png)

### 保留Bitcast的scale Reshape融合

`x1_scale`支路可以为“`Reshape`→`Bitcast`→目标算子”。当x1侧被识别为带`Bitcast`的模式，且该`Reshape`满足相应识别条件时，旁路`Reshape`并保留`Bitcast`。动态组合的识别顺序限制见[Bitcast与平台限制](#bitcast与平台限制)。

![x1转置和x1_scale的Reshape被旁路，B侧保持不变](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_6.png)

### 标量scale保持原连接

以HIFLOAT8标量量化为例，两路`scale`没有转换节点时，只处理x1侧转置。图示使用形状`(1)`的FLOAT32标量，但规则本身不按HIFLOAT8单独建立融合分支。

![x1转置被旁路，x2及两路标量scale保持连接](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_7.png)

### 动态scale的Reshape融合

数据输入形状存在未知维度时，按动态场景识别对应`x1_scale`的`Reshape`，不执行静态单例维条件检查，也不要求重塑目标为常量。仍须由输入图保证`Reshape`与所需转换的语义一致。

![动态场景的数据转置和scale Reshape处理](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_8.png)

### 普通scale的Reshape融合

静态场景中，对应`x1_scale`输入形状至少二维、末两维之一为1时，也可识别其前方的`Reshape`。这一通用条件不限制`scale`的数据类型。例如`(8, 1)`变为`(1, 8)`。满足通用条件或前述MX条件中的任意一项即可。

![普通scale满足单例维条件时旁路Reshape](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_9.png)

### scale没有转换节点

对应`x1_scale`直接输入、前方不是可识别转换，或者可选的`x1_scale`未连接时，保持该路不变，不因此阻止数据侧转置融合。`x2_scale`仍要求存在输入连接。

![数据侧融合不要求scale必须包含转换节点](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_10.png)

## 使用约束

### 输入与形状要求

- `x1`输入存在可识别的`Transpose`或`TransposeD`，否则不融合。数据输入前只有`Reshape`不能触发融合。
- `x1`、`x2`的原始形状至少二维。规则保留动态形状处理，不额外限制为静态二维ND，也不增加分组大小、矩阵维度、`yRef`形状等算子参数校验。
- 原规则的数据类型准入见下表；这仅表示融合规则的检查范围，不代表产品或算子支持表中任意组合。实际输入须满足[QuantBatchMatmulInplaceAdd算子说明](../README.md)。

| 对象 | 融合规则检查的数据类型 |
| ---- | ---- |
| `x1`、`x2` | `INT8`、`INT4`、`FLOAT8_E4M3FN`、`FLOAT8_E5M2`、`HIFLOAT8`、`FLOAT4_E2M1` |
| 输出 | `INT8`、`FLOAT16`、`BF16`、`INT32`、`FLOAT32` |

- 数据转置必须与矩阵乘转置语义一致，`scale`转换必须保持量化系数与数据的对应关系。规则沿用原实现的节点类型识别，不额外校验转置维度常量或`Reshape`目标常量；不能据此构造任意维度置换。
- 保留原框架对匹配节点流标签和图融合约束的检查。`yRef`及目标算子的控制连接不因本规则改变；删除转换节点时沿用原删除逻辑处理其控制连接。

### Bitcast与平台限制

- 平台支持INT8与INT4混合输入的矩阵乘指令，且x1或x1_scale包含可识别的带`Bitcast`结构时，跳过该目标的融合。该限制由平台能力及图结构决定，不仅针对当前输入恰好为INT8与INT4的情况。
- 本规则不额外要求平台具备BF16的L1到BiasTable搬运能力，也不引入QBMM普通规则或Limit规则的65535维度限制。
- 保留原规则的单层`Bitcast`识别，不新增8位同宽、同形状或单消费者限制；是否为合法的类型解释仍由输入图及算子语义保证。
- 原规则先识别带`Bitcast`的模式，再更新当前目标的动态形状状态。只有“动态`Reshape`→`Bitcast`”时，不保证首次就识别为可越过`Bitcast`的结构；前序目标的动态状态也可能影响识别。本次保留该顺序，动态示例采用不含`Bitcast`的结构。

### 共享节点与兼容行为

- 本次明确修正原规则的B侧处理：不再旁路或删除`x2`及`x2_scale`前的转换节点，二者不参与模式匹配。
- `x1`侧保留原规则的Bitcast描述更新方式：更新Bitcast输入及目标输入，不额外更新Bitcast输出，并沿用对原转换节点输入数据类型的更新。
- 若待改写的Bitcast或其转换节点同时被`x2`或`x2_scale`的数据支路依赖，跳过该目标的融合，避免共享节点改写影响B侧。普通不含Bitcast的共享转置仅旁路A侧连接，B侧仍使用原节点。
- 规则的结构识别范围不代表算子支持范围，输入及融合结果仍应遵守算子规格。

### 版本要求

- 编译和运行时的图编译器版本号均须不小于90100000，才启用迁移后的规则。
- 编译版本不满足要求时不注册；注册时按运行版本选择兼容继承阶段或形状推导后阶段，旧版本在执行入口跳过。
- 通过同名兼容继承注册接入原规则的调度位置。融合上报接口采用弱符号引用，版本入口保护与注册方式保持兼容。

## 支持的型号

产品的数据类型与格式支持范围参见[QuantBatchMatmulInplaceAdd算子说明](../README.md)，融合规则不扩展算子产品支持范围。

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
