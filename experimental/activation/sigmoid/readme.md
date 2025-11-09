### 背景信息

基于Sigmoid算子历史TBE版本使用Ascend C编程语言进行优化。

### TBE源码分析

通过对Sigmoid算子TBE版本的功能分析，当前支持的能力如下：

① 输入支持float16、float32、bfloat16三种数据类型。

② Sigmoid计算流程：

1. 检测平台是否支持Intrinsic_vsigmoid指令，支持则直接调用tbe.vsigmoid

2. 平台专用分支：
   - Ascend310P高性能模式：使用5次多项式近似，结果通过min(结果,1)和max(最小值,0)限制在[0,1]范围
   - tiny/nano小核平台float16：e^min(0, x) / (1 + e^(-|x|))
   - Ascend910平台：对输入进行截断处理，防止指数计算溢出

3. 数据类型适配：
   - 非卷积/矩阵运算且需要高精度时，将float16/bf16转换为float32计算
   - 当输入为float32但平台不支持float32指数计算时，临时转换为float16进行指数运算，再转回float32

4. 标准计算：1 / (1 + e^(-x))，根据平台特性选择：
   - 支持无穷和NaN的平台使用vdiv指令
   - 其他平台使用vrec倒数指令

③ 4个主要函数：

1. `sigmoid_high_performance_compute()` - 高性能计算
2. `sigmoid_fp16_tiny_nano_compute()` - 小核专用计算
3. `sigmoid_compute()` - 主计算函数
4. `sigmoid()` - 算子入口函数

Sigmoid算子TBE版本的整体流程图如下图所示：

<img src=".\sigmoid_tbe.png" alt="sigmoid_tbe"  />


### 算子原型

| 名称 | 类别 | dtype              | format | shape | 介绍 |
| ---- | ---- | ------------------ | ------ | ----- | ---- |
| x    | 输入 | fp16 / fp32 / bf16 | ND     | all   | 输入 |
| y    | 输出 | fp16 / fp32 / bf16 | ND     | 同x   | 输出 |

### 算子支持型号

Atlas A2 训练系列产品/Atlas 800I A2推理产品

### host侧设计方案

算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

任务均分：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。
批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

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
设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到SigmoidTilingData对象中。
这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

#### 3) tilingkey规划策略

不进行tilingkey划分，在kernel侧利用输入数据的类型和硬件平台特性来走不同的计算分支。

### kernel侧设计方案

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. 输入数据类型转换：如果是bfloat16类型则AscendC::Cast转换为float32

2. 分支计算选择：根据平台类型选择计算路径
   - Ascend310B：分三步计算e^min(0, x) / (1 + e^(-|x|))，先计算绝对值和指数运算，再计算最小值和指数运算，最后进行除法(AscendC::Abs、Muls、Exp、Adds、Mins、Exp、Div)
   - 其他：直接调用高级API AscendC::Sigmoid

3. 数据类型恢复：如果之前进行过数据类型转换，将计算结果Cast转回原始输入类型


Ascend C的Sigmoid算子流程见下图

<img src=".\sigmoid_ascendc.png" alt="sigmoid_ascendc"  />
