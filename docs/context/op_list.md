# 算子清单

> 说明：
> - 算子目录：每个目录承载每个算子所有的交付件，包括代码实现、example、文档等。
> - 算子IR（Intermediate Representation）：表示算子原型，描述了算子输入、输出、属性等信息，包括数据类型、shape、数据格式等。算子清单中有部分算子定义了IR，表明可通过IR构图方式调用算子。
> - 算子执行位置：算子库中大部分算子运行在AI Core上，少部分算子运行在AI CPU上。默认情况下，项目中提到的算子一般指AI Core算子。
> - 关于AI Core和AI CPU的介绍请参见[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中“概念原理和术语 > 硬件架构与数据处理原理”。

算子清单如下：

|  算子分类 |  算子目录   |    算子IR    |   算子执行位置   |     说明     |
| -------- |--------------|----------|-------|-----------------|
| conv   | [conv3d_v2](../../conv/conv3d_v2/README.md)  | [Conv3DV2](../../conv/conv3d_v2/op_graph/conv3d_v2_proto.h)   | AI Core  | 简单说明各个算子的描述  |
| control   |      |     |           |            |
| foreach   |      |     |           |            |
| fusedop   |      |     |           |            |
| index   |      |     |           |            |
| loss   |      |     |           |            |
| matmul   |      |     |           |            |
| norm   |      |     |           |            |
| optim   |      |     |           |            |
| pooling   |      |     |           |            |
| quant   |      |     |           |            |
| rnn   |      |     |           |            |


