# 1 需求背景

## 1.1 需求来源
参考昇腾版本内置Selu算子的 TBE 实现，在昇腾 NPU 上基于 Ascend C 编程语言实现功能一致的算子，完成算子设计、开发、测试全流程工作，验收通过后将算子提交至昇腾算子开源仓。

## 1.2 背景介绍

**1.2.1 Selu算子实现优化**

目标：

基于Selu算子历史TBE版本，在AscendC语言下完成功能等价实现，同时在保持TBE版本功能/精度不回退的前提下，充分利用AscendC及硬件特性，优化性能与资源占用。

主要工作:
- 根据 TBE 实现梳理 Selu 算子的功能边界、数据类型、形状及属性支持范围
- 在 Host 侧完成 tiling 策略设计
- 在 Kernel 侧基于 Ascend C 实现Selu计算逻辑，并支持host侧的tiing策略

Selu算子（TBE）实现路径:
- kernel 实现：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/selu.py
- 算子原型：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
- 算子信息库：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b

**1.2.2 Selu算子现状分析**

通过对Selu算子TBE版本的功能分析，当前支持的能力如下：

- 功能实现      SELU 激活函数：y = scale * x (if x > 0) 或 y = scale * alpha * (exp(x) - 1) (if x ≤ 0) 其中 alpha = 1.67326324235，scale = 1.05070098736
- 数据类型支持  输入变量 x 和 输出变量 y 支持float16，float32，int8, int32 格式
- 形状支持      Atan算子不涉及到对输入数据进行广播（输入数据的shape和输入数据相同）
- 架构自适应    支持昇腾V200前后的架构，V200之后的架构float16和float32类型使用V2版本代码（vcmp/vsel），int8和int32类型使用V1版本代码(vmin/vmax),V200及以前的架构所有数据类型使用V1版本代码(vmin/vmax)
- 算子融合      支持动态shape和算子融合优化


Selu算子TBE版本的整体流程图如下图所示：
![mermaid-diagram-2026-03-05-213751.png](https://raw.gitcode.com/user-images/assets/9260751/16dddecd-5d81-4bbf-8e10-b92a07e40c62/mermaid-diagram-2026-03-05-213751.png 'mermaid-diagram-2026-03-05-213751.png')

# 2 需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配Aclnn接口和图模式调用。

## 2.3 需求模块设计

**2.3.1 算子原型**

1.  原型设计

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
| 名称  | 类别  | dtype | format | shape | 介绍  |
| x  | 输入  | fp16/fp32/int8/int32 | ND  | all | 输入  |
| y   | 输出  | fp16/fp32/int8/int32 | ND  | 同输入 | 输出  |

2.  相关约束

Atlas A2 训练系列产品float16、float32、int8、 int32

# 3 需求详细设计

## 3.1 使能方式

| **上层框架** | **涉及的框架勾选** |
| --- | --- |
| TF训练/推理 |     |
| Pytorch训练/推理 |     |
| ATC推理 | √   |
| Aclnn直调 | √   |
| OPAT调优 |     |
| SGAT子图切分 |     |

## 3.2 需求总体设计

**3.2.1 host侧设计：**

**tiling策略：**

当不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

任务均分：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

1.  分核策略

优先使用满核的原则。

如果核间能均分，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

2.  数据分块和内存优化策略

充分使用UB空间的原则。

需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。

数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到SeluTilingData对象中。

这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

3.  tilingkey规划策略

float16，float32，int8, int32数据类型kernel侧都走tilingkey0, 用if constexpr区分编译。

**3.2.2 kernel侧设计：**

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1.  由于支持Ascend C开发的硬件中AscendC::Selu支持float16、float32和int32数据的输入，可以直接将bfloat16的数据都转成float32进行计算，其余数据类型保持原类型计算。
2.  在kernel侧的copyin阶段完成广播数据的填充，首先获取host侧存储各个输入shape的一维数组以及按照广播规则获得的最终广播shape，通过特定的函数完成指定数组元素的地址映射。
3.  根据不同的tilingkey执行不同的核函数。
4.  Ascend C的Selu算子流程见下图。

因为Atlas A2训练系列产品属于昇腾V200后的架构，流程如下：
![mermaid-diagram-2026-03-05-213932.png](https://raw.gitcode.com/user-images/assets/9260751/d090adc4-4a6c-4125-ab49-42a6f4575c6b/mermaid-diagram-2026-03-05-213932.png 'mermaid-diagram-2026-03-05-213932.png')
 
## 3.3 支持硬件

| **支持的芯片版本** | **涉及勾选** |
| --- | --- |
| 香橙派OrangePi AIpro |     |
| Atlas 200I/500 A2推理产品 |     |
| Atlas 800I/T A2 | √   |

## 3.4 算子约束限制

不支持广播。
