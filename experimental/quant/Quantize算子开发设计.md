### 背景信息

基于Quantize算子历史TBE版本使用Ascend C编程语言进行优化。Quantize算子用于将浮点数据量化为整数数据，支持逐通道量化。

### TBE源码分析

通过对Quantize算子TBE版本的功能分析，当前支持的能力如下：

1. **输入输出支持**

1. 输入x：支持float16、float32、bfloat16三种浮点数据类型
2. 输入scales：支持float32、float16、bfloat16三种浮点数据类型
3. 输入zero_points：可选输入，支持int8、uint8、int32、bfloat16四种数据类型
4. 输出y：量化后的整数数据，支持torch.qint8、torch.quint8、torch.qint32三种量化类型
5. axis参数：指定量化处理的维度，默认为1（tbe中未实际使用）

2. **主要计算流程**

1. 数据类型转换：将输入统一转换为float32进行计算
2. 广播处理：将scales和zero_points广播到与x相同的形状
3. 量化计算：
   - 如果提供zero_points：`x = x / scales + zero_points`
   - 如果不提供zero_points：`x = x / scales`
4. 裁剪处理：对于torch.quint8类型，如果支持float32的clip api则使用clip限制在[0, 255]范围内
5. 取整操作：使用round进行四舍五入
6. 类型转换：根据dtype参数转换为对应的整数类型

Quantize算子TBE版本的整体流程图如下图所示：

![quantize_tbe](.\quantize_tbe.png)

### 算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
| ---- | ---- | ----- | ------ | ----- | ---- |
| x | 输入 | fp16 / fp32 / bf16 | ND | all | 待量化的浮点输入 |
| scales | 输入 | fp32 / fp16 / bf16 | ND | 1D或与x相同维度 | 量化比例因子 |
| zero_points | 输入（可选） | int8 / uint8 / int32 / bf16 | ND | 1D或与x相同维度 | 量化零点 |
| y | 输出 | int8 / uint8 / int32 | ND | 同x | 量化后的整数输出 |
| dtype | 属性 | torch.qint8 / torch.quint8 / torch.qint32 | - | - | 量化类型 |
| axis | 属性(可选) | int | - | - | 量化处理的维度 |

### 算子支持型号

Atlas A2 训练系列产品/Atlas 800I A2推理产品

### host侧设计方案

根据任务书说明，不考虑广播的情况。算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

#### 1) 分核策略
优先使用满核的原则。

如果核间能均分，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

#### 2) 数据分块和内存优化策略
充分使用UB空间的原则。

需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM和不同类型下的ubDataNum，计算出每个Tile块的数据数量。

数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到QuantizeTilingData对象中。

这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

#### 3) tilingkey规划策略
不进行tilingkey划分，在kernel侧根据输入数据类型和量化类型选择不同的计算路径

### kernel侧设计方案

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**步骤1：数据类型转换**

- 如果输入x不是float32，转换为float32
- 如果scales不是float32，转换为float32
- 如果存在zero_points且不是float32，转换为float32

**步骤2：广播处理（按任务书说明，不需处理）**

- 将scales广播到与x相同的形状
- 如果存在zero_points，将其广播到与x相同的形状

**步骤3：量化计算**

- 带零点量化：Div, Add

- 无零点量化：Div

**步骤4：裁剪处理（仅torch.quint8）**

dtype为torch.quint8时，裁剪处理到0到255：Min, Max

**步骤5：取整和类型转换**: Cast

Ascend C的Quantize算子流程见下图: 

![quantize_ascendc](.\quantize_ascendc.png)



