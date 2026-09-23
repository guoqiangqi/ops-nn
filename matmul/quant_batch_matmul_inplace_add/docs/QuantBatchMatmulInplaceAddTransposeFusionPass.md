# QuantBatchMatmulInplaceAddTransposeFusionPass

## 融合模式

该融合规则将`QuantBatchMatmulInplaceAdd`输入支路中的显式转置合入矩阵乘计算，保持矩阵乘结果与`yRef`原地累加的语义。可识别的转置节点类型为`Transpose`和`TransposeD`。MX量化场景同时处理被融合数据支路对应的`scale`转换；HIFLOAT8量化场景保持两路标量`scale`的连接。

本文用“旁路”表示以下连接调整：将转换节点的输入直接连接到该转换节点的后继节点，使当前支路不再经过该转换节点。旁路后，转换节点仍有其他数据使用者时保留，否则删除。后继节点可以是`QuantBatchMatmulInplaceAdd`，也可以是保留的`Bitcast`。

以下图示均以满足[输入与转置要求](#输入与转置要求)及[维度与平台限制](#维度与平台限制)为前提。图中变量说明如下：

- **输入对应关系**：五路输入分别为`x1`（IR索引0）、`x2`（IR索引1）、`x1_scale`（IR索引4）、`x2_scale`（IR索引2）和`yRef`（IR索引3）。图中的`yRef`对应算子输入`y`，两路`scale`独立连接。
- **转置属性**：图中`transpose_x1`、`transpose_x2`均属于`QuantBatchMatmulInplaceAdd`节点。融合后固定为`true`、`false`，并非对任意输入组合都执行属性取反。
- **源张量**：融合前后的同名源张量表示同一个张量。`yRef`输入、输出`y`及其消费者保持原有连接和原地累加关系。
- **省略内容**：图中省略指定转置维度顺序的输入及指定重塑后形状的输入；这些输入仍须满足使用约束。

本规则按照融合前的转置属性选择需要处理的支路：

| 融合前transpose_x1 | 融合前transpose_x2 | 需要融合的数据支路 | 融合后属性 |
| ---- | ---- | ---- | ---- |
| `false` | `false` | 仅`x1` | `(true, false)` |
| `true` | `true` | 仅`x2` | `(true, false)` |
| `false` | `true` | `x1`和`x2` | `(true, false)` |
| `true` | `false` | 不执行本规则 | 保持不变 |

需要处理的全部支路均满足条件时才执行融合。例如，属性为`(false, true)`时，任一侧不满足条件都保持整个目标节点及其输入支路不变，不单独融合另一侧。

### 仅融合x1侧转置

MX量化场景下，融合前属性为`(false, false)`，`x1`及`x1_scale`支路各存在一个转置节点。分别旁路这两个节点，将其源张量连接到`x1`和`x1_scale`输入端口；`transpose_x1`改为`true`。`x2`、`x2_scale`和`yRef`保持原连接，`transpose_x2`保持`false`。

![仅融合x1及x1_scale转置，五路输入独立连接](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_1.png)

### 仅融合x2侧转置

MX量化场景下，融合前属性为`(true, true)`，`x2`及`x2_scale`支路各存在一个转置节点。分别旁路这两个节点，将其源张量连接到`x2`和`x2_scale`输入端口；`transpose_x2`改为`false`。`x1`、`x1_scale`和`yRef`保持原连接，`transpose_x1`保持`true`。

![仅融合x2及x2_scale转置，五路输入独立连接](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_2.png)

### 同时融合两侧转置

MX量化场景下，融合前属性为`(false, true)`，两路数据及各自对应的`scale`支路中各存在一个转置节点。分别旁路四个转置节点，将其输入连接到各自对应的算子输入端口；转置属性改为`(true, false)`。四路转换须同时满足要求，`yRef`不参与转换。

![两路数据和两路scale的四个转置分别融合](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_3.png)

### MX scale的Reshape融合

数据支路仍要求存在`Transpose`或`TransposeD`；对应的`scale`支路可以使用与所需转置等价的`Reshape`。例如，当`Q=ceil(K/64)=1`时，两路源`scale`形状分别为`(1, M, 2)`和`(1, N, 2)`，经过`Reshape`后分别成为`(M, 1, 2)`和`(N, 1, 2)`。融合时旁路两路数据转置及两路`Reshape`，恢复源张量连接并将转置属性改为`(true, false)`。

![两路MX scale的Reshape分别随对应数据转置融合](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_4.png)

图中展示双侧融合，也可按照前述属性条件仅处理一侧。两路`scale`可分别选择转置或满足约束的`Reshape`，不要求节点类型相同。不能仅凭输入、输出元素总数相同就判定`Reshape`可以融合。

### 保留Bitcast的转置融合

`Bitcast`按目标数据类型重新解释数据的位表示。数据或`scale`支路按“转置节点 → `Bitcast` → `QuantBatchMatmulInplaceAdd`”连接时，将转置节点的输入直接连接到后面的`Bitcast`，保留`Bitcast`及其到目标算子的连接。融合后，`Bitcast`的输入、输出形状随旁路后的源张量更新，输出数据类型保持不变。

![旁路四路转置并分别保留Bitcast，yRef保持原连接](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_5.png)

各路输入不要求同时存在`Bitcast`；每条待融合支路独立允许一个`Bitcast`。单侧和双侧场景仍按前述属性条件处理，不支持越过连续多个`Bitcast`。

### 保留Bitcast的MX scale Reshape融合

`scale`支路按“`Reshape` → `Bitcast` → `QuantBatchMatmulInplaceAdd`”连接，且`Reshape`满足三维形状交换要求时，旁路`Reshape`并保留后面的`Bitcast`。对应数据支路中的转置同时被旁路。图中以`Q=1`的双侧场景为例，数据支路也各保留一个`Bitcast`。

![旁路数据转置和scale的Reshape，各路Bitcast继续保留](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_6.png)

### HIFLOAT8标量量化的转置融合

`x1`和`x2`均为`HIFLOAT8`，两路`scale`均为形状`(1)`的`FLOAT32`标量时，只旁路需要处理的数据支路中的转置，不处理两路`scale`。下图展示属性从`(false, true)`变为`(true, false)`的双侧场景；单侧场景分别按`(false, false)`或`(true, true)`处理。数据转置后存在满足约束的单个`Bitcast`时，同样保留该`Bitcast`。

![HIFLOAT8仅融合数据转置，两路标量scale和yRef保持原连接](../../../docs/zh/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_7.png)

## 使用约束

### 输入与转置要求

- 五路输入均须连接，包括`x1_scale`。融合前后的生产者输出与消费者输入须具有一致的形状、格式和数据类型信息。
- 数据类型组合见下表。MX场景下，两路数据可独立选择两种FLOAT8类型，共四种组合；不支持FLOAT8与HIFLOAT8混合输入。

| 量化方式 | x1、x2数据类型 | 两路scale数据类型 | yRef及输出数据类型 |
| ---- | ---- | ---- | ---- |
| MX量化 | 各自为`FLOAT8_E4M3FN`或`FLOAT8_E5M2` | `FLOAT8_E8M0` | `FLOAT32` |
| HIFLOAT8标量量化 | 均为`HIFLOAT8` | `FLOAT32` | `FLOAT32` |

- 待融合的数据转置须交换二维输入的两个维度，维度顺序为`(1, 0)`。MX场景中，对应`scale`转置须只交换三维输入的前两维，维度顺序为`(1, 0, 2)`，末维固定为2。
- `Transpose`指定维度顺序的输入必须为长度正确的`INT32`或`INT64`常量向量；`TransposeD`的转置维度顺序也须满足上述条件。
- 数据输入前仅有`Reshape`不能触发融合。MX场景中，每条待融合数据支路都必须有对应的可融合`scale`转换；不需要处理的数据侧及其`scale`保持原连接。
- 转换节点须只有一个输出且无控制依赖。共享转置或共享`Reshape`被旁路后，仍为其他消费者保留。目标算子的控制依赖、`yRef`输入及输出连接保持不变；图编译器判定不可融合时不改写该目标节点。

### Bitcast场景的限制

- 只允许位宽相同且不改变形状的8位类型转换。`Bitcast`的输入、输出类型须属于`FLOAT8_E4M3FN`、`FLOAT8_E5M2`、`HIFLOAT8`、`FLOAT8_E8M0`、`INT8`或`UINT8`；其最终输出还须满足上表中对应算子输入的数据类型要求。例如，数据支路可以将`INT8`位表示解释为FLOAT8，但不能因此将算子的输入类型扩展为INT8。
- `Bitcast`须只有一个输出且该输出只有一个数据使用者，同时不能有控制依赖。共享`Bitcast`不参与融合。
- 只处理紧邻待融合转置或`Reshape`之后的一层`Bitcast`；不跨越其他转换链。`yRef`支路不参与本规则的`Bitcast`处理。

### scale的Reshape要求

- 仅适用于MX量化的`scale`支路。`Reshape`输入、输出均为静态ND三维张量，末维为2，前两维交换且至少一维为1，例如`(1, N, 2)`变为`(N, 1, 2)`。
- 指定目标形状的输入须为长度3的`INT32`或`INT64`常量向量，且等于上述交换后的形状。不支持动态目标形状、未知维度或使用`-1`推导维度。
- 融合后的`scale`还须满足下一节与矩阵维度的对应关系。若前两维均大于1，普通`Reshape`不能替代转置，不执行融合。

### 维度与平台限制

本规则只支持静态ND输入，要求形状与原始形状一致、格式与原始格式均为ND，所有维度均为正数。`x1`、`x2`和`yRef`均须为二维，不支持批次维度、动态形状或FRACTAL_NZ输入。

令`M`、`N`为输出的两个维度，`K`为矩阵乘的归约维度，`Q=ceil(K/64)`。融合后输入须满足下表形状关系：

| 输入 | MX量化 | HIFLOAT8标量量化 |
| ---- | ---- | ---- |
| `x1` | `(K, M)` | `(K, M)` |
| `x2` | `(K, N)` | `(K, N)` |
| `x1_scale` | `(Q, M, 2)` | `(1)` |
| `x2_scale` | `(Q, N, 2)` | `(1)` |
| `yRef`及输出`y` | `(M, N)` | `(M, N)` |

融合保留`group_size`属性，不改写量化分组配置。合法输入须满足[QuantBatchMatmulInplaceAdd算子说明](../README.md)：MX量化的M、N、K分组大小分别为1、1、32；HIFLOAT8标量量化的`group_size`为0。转置融合不代替算子自身的参数校验，也不将不合法的分组配置修正为合法配置。

对于MX量化中使用0表示推导分组大小的配置，本规则接受M、N分组字段为0或1，K分组字段为32；K为64的倍数时，K分组字段也可为0。属性高16位须为0。上述配置仍保持原属性值，并须通过后续算子校验；本规则不会将推导结果写回属性。

规则还根据目标平台能力判断是否启用；平台不支持或无法获取平台信息时保持输入图不变。本规则不包含`QuantBatchMatmulV3`的动态形状处理、INT8与INT4输入处理或Limit补充规则。

### 版本要求

- 编译和运行时的图编译器版本号均须不小于90100000。
- 编译版本不满足要求时不注册本规则；运行版本不满足要求时保持输入图不变。
- 使用满足要求的编译版本构建时，根据运行版本选择注册阶段：满足要求时采用兼容继承阶段，旧版本采用形状推导后阶段并在执行入口跳过融合。
- 融合检查及结果上报接口采用弱符号引用。运行环境缺少任一接口或无法获取版本时，保持输入图不变。

## 支持的型号

产品的数据类型与格式支持范围参见[QuantBatchMatmulInplaceAdd算子说明](../README.md)。融合还须满足上述输入、形状及平台约束。

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
