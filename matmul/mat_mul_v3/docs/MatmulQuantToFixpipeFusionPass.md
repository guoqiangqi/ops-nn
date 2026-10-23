# MatmulQuantToFixpipeFusionPass

## 融合模式

该融合规则将矩阵乘及其后的反量化、重量化操作合并到带Fixpipe后处理的矩阵乘算子中。源矩阵乘支持`MatMul`、`MatMulV2`、`BatchMatMul`和`BatchMatMulV2`，不匹配`MatMulV3`或`BatchMatMulV3`。

当矩阵乘第一个输入为INT8、第二个输入为INT8时，融合目标为`QuantBatchMatmulV3`；第一个输入为FLOAT16或FLOAT32、第二个输入为INT8时，走weight-only分支，融合目标为`WeightQuantBatchMatmulV2`。这是本规则的图匹配范围，实际数据类型、scale和shape组合还须符合目标算子的规格。

以下三图以INT8输入、INT32矩阵乘输出的常见组合展示数据连接。框中的数据类型表示对应张量或节点输出的数据类型；`bias`为可选输入，未连接时不会新增该输入。图中端口号为融合后算子的IR输入索引。

### MatMul与AscendDequant融合

矩阵乘输出直接连接`AscendDequant`时，将二者融合为一个目标矩阵乘。`AscendDequant`的scale输入改为连接融合节点；融合输出的数据类型设为FLOAT16。

![MatMul与AscendDequant融合，scale和可选bias直连融合节点](../../../docs/zh/figures/matmul_quant_to_fixpipe_fusion_pass_1.png)

### MatMul与AscendRequant融合

矩阵乘输出直接连接`AscendRequant`时，将二者融合为一个目标矩阵乘。scale改为连接融合节点，输出数据类型采用原`AscendRequant`输出的数据类型。图中展示输出为INT8的组合。

![MatMul与AscendRequant融合，保留原输出数据类型](../../../docs/zh/figures/matmul_quant_to_fixpipe_fusion_pass_2.png)

### MatMul、AscendDequant与AscendQuant融合

矩阵乘后依次连接`AscendDequant`和`AscendQuant`，且目标平台支持本模式时，将三个节点融合为一个目标矩阵乘。此时末端`AscendQuant`的输出须为INT8。

融合时读取`AscendDequant`的scale常量权重，以及`AscendQuant`的`scale`、`offset`属性，在编译期重新编码UINT64 scale，生成新的`Const`并连接到融合节点。图中的`scale_fused`表示这份重新编码后的常量，不是新增的运行期算子输入参数。

![三节点融合，编译期重新编码UINT64 scale并生成Const](../../../docs/zh/figures/matmul_quant_to_fixpipe_fusion_pass_3.png)

scale重新编码包括以下处理：从原UINT64元素的低32位提取浮点scale的有效位，与`AscendQuant.scale`相乘；按原规则截取乘积有效位，再与`AscendQuant.offset`四舍五入后的偏移位、偏移符号位和标志位组装为UINT64。新常量为一维张量，元素数取原权重字节数除以8。不新增运行期的scale乘法或offset加法节点。

原scale权重须能在编译期读取；常见情况为`Const`或`Constant`，也包括原规则支持的直接常量输入或子图`Data`取常量路径。仅通过内部`parentNode`引用、没有本地`value`的`PlaceHolder`取权重不在本次迁移范围内。不能完成三节点融合时，仍可尝试前述两节点模式；此时保留末端`AscendQuant`，不能将这种回退视为完成三节点融合。

### 融合后的输入及属性

三种模式均按下表连接融合节点。weight-only分支采用相同的端口位置，但输入名称与INT8全量化分支不同。

| IR输入索引 | QuantBatchMatmulV3输入 | WeightQuantBatchMatmulV2输入 | 来源 |
| ---- | ---- | ---- | ---- |
| 0 | `x1` | `x` | 原矩阵乘第一个输入 |
| 1 | `x2` | `weight` | 原矩阵乘第二个输入 |
| 2 | `scale` | `antiquant_scale` | 两节点模式取原Dequant/Requant的scale；三节点模式使用重新编码的Const |
| 3 | `offset` | `antiquant_offset` | 本规则不连接 |
| 4 | `bias` | `bias` | 原矩阵乘bias，未提供时不连接 |
| 5 | `pertoken_scale` | `pertoken_scale` | 本规则不连接 |

`MatMul`、`MatMulV2`的`transpose_x1`、`transpose_x2`，或`BatchMatMul`、`BatchMatMulV2`的`adj_x1`、`adj_x2`，分别传递到目标节点的两路转置属性。weight-only目标对应`transpose_x`、`transpose_weight`。本规则不新增转置节点，也不取反这些属性。

融合输出shape采用原矩阵乘输出shape，format及origin format设为ND，origin shape与输出shape一致；dtype及origin dtype采用本节各模式规定的输出类型。原末端节点的后继数据边重连到融合输出。被替换节点及不再使用的直接Const输入按原规则清理，仍被其他节点使用的Const保留。

## 使用约束

### 数据类型及连接要求

| 检查项 | 要求 |
| ---- | ---- |
| 源矩阵乘输入 | 第一个输入为INT8、FLOAT16或FLOAT32，第二个输入为INT8；有效输入描述数量不得大于3 |
| INT8全量化分支的format | 第一个输入为ND、NCHW、NHWC、HWCN、CHWN、NDHWC、NCDHW、DHWCN或DHWNC；第二个输入支持这些format及FRACTAL_NZ |
| weight-only分支的format | 两个数据输入均为ND |
| 矩阵乘输出连接 | 输出0只能有一个后继数据连接，且连接到匹配的Dequant/Requant节点 |
| 两节点模式输出 | Dequant/Requant原输出须为INT8、FLOAT16或FLOAT32；其中Dequant融合后固定输出FLOAT16，Requant沿用原输出类型 |
| 三节点模式输出 | AscendQuant输出为INT8，且所需scale权重和量化属性可读取 |

上述表格描述pass准入条件，不表示表中所有数据类型、format和目标输入名称可以任意组合。输入组合还须满足[QuantBatchMatmulV3](../../quant_batch_matmul_v3/README.md)或[WeightQuantBatchMatmulV2](../../weight_quant_batch_matmul_v2/README.md)的算子约束。特别是三节点重新编码得到的UINT64 scale，不能因此视为任意weight-only组合均可在设备上执行。

不将静态维度作为本规则的统一准入条件；动态shape能否执行仍受目标算子及图编译能力约束。参与融合节点的显式流标签、编译属性须满足融合校验条件。匹配节点数据输出直接连到后继控制输入的特殊依赖不在本次迁移覆盖范围内。

### 平台能力要求

- 平台须具有`Intrinsic_fix_pipe_l0c2out`能力，且不具有`Intrinsic_data_move_l0c2ub`能力。
- 若平台具有`Intrinsic_fix_pipe_l0c2ub`能力，还须具有支持BF16的`Intrinsic_data_move_l12bt`能力。
- 三节点模式和weight-only分支另要求平台能力表中的`Intrinsic_mmad`包含`s8s4`。这是沿用原规则的平台判断，不表示本pass新增INT4输入支持。未满足此条件的平台不能执行这两个分支；INT8两节点模式不受此项额外限制。

### 版本与接口兼容

CANN安装包版本与GE组件版本是两个独立的版本信息。代码中的`GE_COMPILER_VERSION_NUM`来自GE组件头文件，`aclsysGetVersionNum("ge-compiler", ...)`查询运行时GE组件版本；二者都不是CANN安装包版本。

开源实现接管原规则须同时满足以下条件：

- 编译时GE组件版本和运行时GE组件版本均不低于9.2，对应数值`90200000`。
- 编译头文件声明公开方法`TensorDesc::GetOriginDataType`和`TensorDesc::SetOriginDataType`，运行库也导出这两个方法。

`PublicOriginApiAvailable()`检查上述公开方法的编译期声明和运行期导出是否可用，不判断CANN包是否为9.3。版本不满足或缺少所需公开接口时，不由开源实现接管，继续使用原有融合规则。

已验证安装包的实际情况如下。同一CANN版本的其他构建或weekly包仍须按实际GE组件及接口情况判断，不能仅凭安装包名称推断支持情况。

| 已验证的CANN安装包 | GE组件版本 | 所需公开origin dtype接口 | 版本与接口判断结果 |
| ---- | ---- | ---- | ---- |
| 旧CANN 9.2.0包 | 9.2.0，`90200000` | 缺少 | 保留原有融合规则 |
| CANN 9.3.0 weekly.20261014.01 | 仍为9.2.0，`90200000` | 具备 | 可接管，仍须通过平台能力及图模式校验 |

因此，当前接管条件是“GE组件版本不低于9.2且公开接口可用”，不能将其写成“CANN版本不低于9.2即可”，也不能把GE门槛改为9.3来表示依赖CANN 9.3包。完整验证所用的CANN包基线为表中的9.3 weekly构建。

## 支持的型号

以下型号列出INT8两节点基本模式的适用产品。三节点模式和weight-only分支还须满足前述额外平台能力要求，不能仅凭型号名称判断所有模式均可融合。

<!-- npu="910b" id1 -->
Atlas A2系列产品
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3系列产品
<!-- end id2 -->

<!-- npu="950" id3 -->
Ascend 950PR&950DT系列产品
<!-- end id3 -->
