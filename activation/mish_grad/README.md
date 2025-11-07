# 需求背景（required）

## 需求来源背景介绍

### MishGrad算子实现优化

基于MishGrad算子历史TBE版本使用Ascend C编程语言进行优化。

MishGrad算子（TBE）实现路径和相关API路径

MishGrad算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl

MishGrad算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

### MishGrad算子现状分析

通过对MishGrad算子TBE版本的功能分析，当前支持的能力如下：

①输出参数为output_grad，输入参数有5个，其中kernel_name和impl_mode是可选入参，有默认值对于输出结果不会造成影响，为字符串类型。input_grad、input_x和input_tanhx是参与计算的参数，支持float16，float32，bfloat16三种格式的输入，其中input_tanhx为可选入参。

②根据input_tanhx是否输入，分为两种计算模式，如果该参数输入，mishgrad的计算公式为：

x_grad = tanhx - x\*(tanh<sup>2</sup>x - 1) / (1+e<sup>x</sup>) \* e<sup>x</sup>

如果该参数没有输入，那么直接根据input_x进行完整的计算，具体表达式为：

x_grad(x)=tanh(ln(e<sup>x</sup>+1))+s\*(1-tanh<sup>2</sup>(ln(e<sup>x</sup>+1)))(注：s=(x\*e<sup>x</sup>)/(e<sup>x</sup>+1))，直接算e<sup>x</sup>，x>0时，数值会过大，x<0时数值会过小；所以做下列近似处理：

X>0时，tanh(ln(e<sup>x</sup>+1))≈(2\*e^(-x) + 1) / (2\*e^(-2x) + 2\*e^(-x) + 1)，s=x / (1 + e^(-x))

X≤0时，tanh(ln(e<sup>x</sup>+1)) = (2\*e<sup>x</sup> + e<sup>2x</sup>) / (2 + 2\*e<sup>x</sup> + e<sup>2x</sup>)，s=(x\*e<sup>x</sup>)/(e<sup>x</sup>+1)

x_grad计算出后，与input_grad相乘得output_grad。

MishGrad算子TBE版本的整体流程图如下图所示：

![TBE_MishGrad](https://openi.pcl.ac.cn/attachments/24e6556b-28af-4c86-8958-a04414f050ab?type=0)

# 需求分析

## 外部组件依赖

不涉及外部组件依赖。

## 内部适配模块

适配Aclnn接口和图模式调用。

## 需求模块设计

### 算子原型

1. 原型设计


|             |      |                |        |        |                              |
| ----------- | ---- | -------------- | ------ | ------ | ---------------------------- |
| 名称        | 类别 | dtype          | format | shape  | 介绍                         |
| input_x     | 输入 | fp16/fp32/bf16 | ND     | all    | 输入                         |
| input_grad  | 输入 | 同上           | ND     | 同上   | 输入                         |
| input_tanhx | 输入 | 同上           | ND     | 同上   | 可选输入                     |
| kernel_name | 输入 | str            |        |        | 可选，默认为：mish_grad      |
| impl_mode   | 输入 | str            |        |        | 可选，默认为high_performance |
| output_grad | 输出 | fp16/fp32/bf16 | ND     | 同输入 | 输出                         |

1. 相关约束

Atlas A2 训练系列产品/Atlas 800I A2推理产品float16、float32、bfloat16

# 需求详细设计

## 使能方式


| **上层框架**     | **涉及的框架勾选** |
| ---------------- | ------------------ |
| TF训练/推理      |                    |
| Pytorch训练/推理 |                    |
| ATC推理          | √                 |
| Aclnn直调        | √                 |
| OPAT调优         |                    |
| SGAT子图切分     |                    |

## 需求总体设计

**3.2.1 host侧设计：**

**tiling策略：**

当不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

任务均分：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

1. 分核策略

优先使用满核的原则。

如果核间能均分，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

1. 数据分块和内存优化策略

充分使用UB空间的原则。

需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。

数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到MishGradTilingData对象中。

这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

1. tilingkey规划策略

需要tilingkey的情况：需要感知host侧信息对kernel侧走不同分支。在host侧获取value输入的大小，当input_tanh输入时，选用含tanh的表达式计算，tilingkey=0，当该参数不输入时，tilingkey=1

**数据检测**：

对不支持AscendC::Cast()bfloat16向float32转换的硬件进行直接在tiling策略时返回Get Operator Workspace failed. error code is 561002报错。

**3.2.2 kernel侧设计：**

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. 由于支持Ascend C开发的硬件中AscendC::Mishgrad支持float16、float32和bfloat16数据的输入，可以将bfloat16、float16的数据都转成float32进行计算，计算完成后在将精度转换回去。
2. 根据不同的tilingkey执行不同的核函数。
3. 会用到的API有：Cast、Exp、Add、Div、Mul、Sub、Adds、Muls、Compare、Reciprocal。
4. Ascend C的mishgrad算子流程见下图。
   ![mishgrad](https://openi.pcl.ac.cn/attachments/5d42e2a0-371e-4c06-9701-9324fa831500?type=0)

## 支持硬件


| **支持的芯片版本**        | **涉及勾选** |
| ------------------------- | ------------ |
| 香橙派OrangePi AIpro      |              |
| Atlas 200I/500 A2推理产品 |              |
| Atlas 800I/T A2           | √           |

## 算子约束限制

不支持广播。

# 特性交叉分析可维可测分析

## 精度标准/性能标准


| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
| ------------ | ------------------------ | ------------ |
| 精度标准     | 不低于TBE版本            |              |
| 性能标准     | 不低于TBE版本            |              |

## 兼容性分析

新算子，不涉及兼容性分析
