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

三种模式均按下表连接输入，保留原输入的数据角色。目标节点的IR声明与仓内算子注册保持一致，bias按目标IR中的输入名称定位。

| IR输入索引 | QuantBatchMatmulV3输入 | WeightQuantBatchMatmulV2输入 | 来源 |
| ---- | ---- | ---- | ---- |
| 0 | `x1` | `x` | 原矩阵乘第一个输入 |
| 1 | `x2` | `weight` | 原矩阵乘第二个输入 |
| 2 | `scale` | `antiquant_scale` | 两节点模式取原Dequant/Requant的scale；三节点模式使用重新编码的Const |
| 3 | `offset` | `antiquant_offset` | 本规则不连接 |
| 4 | `bias` | `quant_scale` | QuantBatchMatmulV3连接原矩阵乘bias；weight-only的quant_scale不连接 |
| 5 | `pertoken_scale` | `quant_offset` | 本规则不连接 |
| 6 | 无 | `bias` | WeightQuantBatchMatmulV2连接原矩阵乘bias，未提供时不连接 |

`WeightQuantBatchMatmulV2`的当前注册IR依次为`x`、`weight`、`antiquant_scale`、`antiquant_offset`、`quant_scale`、`quant_offset`、`bias`。原pass动态构造描述时将名为bias的输入放在端口4；迁移到标准七输入IR后，不能沿用该数字索引，否则会误接到quant_scale。实现通过公开`GetInputIndexByName("bias", ...)`定位目标输入：QuantBatchMatmulV3为端口4，WeightQuantBatchMatmulV2为端口6。未提供bias时两者均保持该输入未连接；weight-only的quant_scale、quant_offset及antiquant_offset不连接。本次只修正bias角色的映射，其他准入、scale编码和输出dtype规则继续沿用原pass行为。

`MatMul`、`MatMulV2`的`transpose_x1`、`transpose_x2`，或`BatchMatMul`、`BatchMatMulV2`的`adj_x1`、`adj_x2`，分别传递到目标节点的两路转置属性。weight-only目标对应`transpose_x`、`transpose_weight`。本规则不新增转置节点，也不取反这些属性。

融合输出shape采用原矩阵乘输出shape，format及origin format设为ND，origin shape与输出shape一致；dtype及origin dtype采用本节各模式规定的输出类型。原末端节点的后继数据边重连到融合输出。被替换节点及不再使用的直接Const输入按原规则清理，仍被其他节点使用的Const保留。

## 开源框架实现

本版本继承公开的`ge::fusion::PatternFusionPass`，通过SDK提供的头文件、ES构图接口和NN仓现有融合pass构建流程编译。生产代码不包含`fe::PatternFusionBasePass`，也不依赖GE源码头文件、内部节点对象或内部删除接口。

| 接口或阶段 | 具体职责 |
| ---- | ---- |
| `Patterns()` | 定义三节点和两节点图模式。四种源矩阵乘分别覆盖bias连接、bias未连接两种情况，共8个三节点模式和16个两节点模式；先尝试三节点，再尝试两节点回退。 |
| `MeetRequirements()` | 从捕获结果读取矩阵乘、Dequant/Requant及Quant，检查平台、dtype、format、可选输入、输出连接数、量化属性与scale可读取性；随后由公开框架执行通用融合校验。 |
| `Replacement()` | 构造独立替换子图，连接目标算子的输入、输出和重新编码的scale。边界输入按A、B、可选bias、scale的角色索引映射，即使A与B共用一个源张量也不混淆端口。执行及编译属性均交给公开替换接口继承，pass只补充下表列明的输出映射和直接Const清理。 |
| `Run()`及运行状态 | 执行版本与接口准入后直接调用公开框架；不再预扫描匹配，不检查额外的`_stream_label`，也不因一个匹配的属性而取消其他匹配。每次运行仅记录直接Const清理候选，结束后释放状态。 |
| 替换后清理 | 只清理实际融合后已无数据和控制消费者的直接Const输入，不递归清理其他节点；所有数据边重连、控制依赖继承和旧节点删除交给公开框架。 |

三节点模式只声明末端Quant的一个输出。Dequant若还有其他数据消费者，不满足该三节点子图的封闭边界要求，随后尝试两节点模式：将MatMul与Dequant融合为输出FLOAT16的节点，继续给原Quant和其他消费者提供反量化结果。原Quant及其scale、offset属性保留，不将共享消费者接到A、B或scale生产节点。多个Quant共享Dequant时也按此规则回退。

公开框架与本pass的职责如下：

| 职责 | 实现位置及处理方式 |
| ---- | ---- |
| 通用融合准入 | `PatternFusionPass`调用`GraphFuseInspectorUtils::CanFuse()`；pass不再重复实现用户流标签、SuperKernel、核数及确定性属性的通用一致性检查，也不额外校验`_stream_label`；公开框架按当前匹配执行`CanFuse`，一个匹配不通过不会取消其他匹配。 |
| 通用属性继承 | `SubgraphRewriter::Replace()`继承`_recompute`、`_optimizer`、`_op_debug_compile`、`_backward`、自定义实现模式，以及框架支持的其他编译属性。pass不再自行实现这些继承规则。 |
| 编译属性的来源选择 | `_op_compile_strategy`、`_keep_dtype`等属性直接由公开替换接口继承，不预设Dequant、MatMul、Quant的优先级；节点收集顺序和首有效值选择均采用框架当前实现。`_stream_label`不再单独校验或复制，pass不干预该属性的框架处理结果。 |
| 控制依赖继承 | 直接采用`SubgraphRewriter::Replace()`的默认处理：由框架继承子图外部控制依赖，必要时引入NoOp，再隔离并删除旧节点。pass不记录控制边快照、不模拟控制旁路，也不删除框架生成的NoOp或重建控制边。不再要求控制后继接到首个非常量输入，亦不复刻旧删除过程产生的平行边数量和入边顺序；验证入控制前驱到融合节点、融合节点到出控制后继的依赖路径，并检查无关节点连接保持不变。 |
| 输出映射及直接Const清理 | 保留末端输出dump映射，只清理实际已融合匹配的无用直接Const输入；没有数据连接快照、删除顺序模拟或额外数据旁路。 |

### 框架行为及对照验证边界

公开框架自动生成唯一节点名，因此融合节点的完整名称可以与原规则不同。比较新旧融合的数据通路时，归一化该名称后再比较数据端口、描述、量化属性和数据连接。控制依赖采用公开框架默认语义：允许框架生成NoOp，检查前驱到融合节点、融合节点到后继的依赖路径，不要求控制边结构与旧pass逐条一致。

`_op_compile_strategy`和`_keep_dtype`的来源选择同样采用框架默认行为，不复刻旧框架按模式ID字典序形成的节点顺序。不同节点配置冲突值时，融合节点最终取值可能与旧规则不同；单来源、同值和冲突值均与直接调用公开替换接口的参考图进行对照，不在测试中固化框架内部遍历顺序。`_stream_label`没有pass内的独立校验、继承或补偿逻辑。

公开框架还会自动继承`_super_kernel_scope`、`_super_kernel_options`、`_op_aicore_num`、`_op_vectorcore_num`、`_deterministic`和`_deterministic_level`等编译属性。安装包原规则没有相同的属性继承结果。这会改变带这些属性的图在融合节点上的编译配置，不能归入节点名称差异，也不能据此宣称所有属性行为完全等价。当前公开框架没有关闭该继承的配置，公开节点接口也没有删除属性的方法；本版本保留框架行为，该差异需在合入前单独评审。

以下既有差异和范围限制继续保留：原框架对`_dump_able`的额外匹配限制不在本次补齐；仅有内部`parentNode`引用的PlaceHolder，以及数据输出直接连接控制输入的特殊边不在覆盖范围内。缺少必选scale的非法图在新版本中不匹配、保持不变；不复现原规则先修改部分节点再失败的行为。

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

不将静态维度作为本规则的统一准入条件；动态shape能否执行仍受目标算子及图编译能力约束。参与融合节点的用户流标签及编译属性须满足公开`CanFuse`的融合校验条件；`_stream_label`不再单独作为拒绝条件。匹配节点数据输出直接连到后继控制输入的特殊依赖不在本次迁移覆盖范围内。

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
