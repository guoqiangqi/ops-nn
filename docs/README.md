# 项目文档


## 基本概念
-   [两段式接口](./context/两段式接口.md)
-   [数据结构](./context/数据结构.md)
-   [数据类型](./context/数据类型.md)
-   [数据格式](./context/数据格式.md)
-   [非连续的Tensor](./context/非连续的Tensor.md)
-   [broadcast关系](./context/broadcast关系.md)
-   [互推导关系](./context/互推导关系.md)
-   [互转换关系](./context/互转换关系.md)
-   [量化介绍](./context/量化介绍.md)
-   [sparse模式介绍](./context/sparse_mode参数说明.md)

## 算子清单

本项目提供的所有算子清单如下：

- 算子目录：每个目录承载了该算子所有的交付件，包括代码实现、算子example、算子文档等。

- 算子IR（Intermediate Representation）：表示算子原型，描述了算子输入、输出、属性等信息，包括数据类型、shape、数据格式等。算子清单中有部分算子定义了IR，表明可通过IR构图方式调用算子。

| 算子分类    | 算子目录                                     | 算子IR                                                                                           | 说明                             |
|---------|------------------------------------------|------------------------------------------------------------------------------------------------|---------------------------------|
|conv      | [conv3d_backprop_filter_v2](../conv/conv3d_backprop_filter_v2/README.md)  |  [Conv3DBackpropFilterV2](../conv/conv3d_backprop_filter_v2/op_graph/conv3d_backprop_filter_v2_proto.h)  |计算三维卷积核权重张量$w$的梯度|
|conv      | [conv3d_backprop_input_v2](../conv/conv3d_backprop_input_v2/README.md) |  [Conv3DBackpropInputV2](../conv/conv3d_backprop_input_v2/op_graph/conv3d_backprop_input_v2_proto.h)  |计算三维卷积正向的输入张量$x$对损失函数$L$的梯度|
|conv      | [conv3d_transpose_v2](../conv/conv3d_transpose_v2/README.md)|  [Conv3DTransposeV2](../conv/conv3d_transpose_v2/op_graph/conv3d_transpose_v2_proto.h)  |计算三维卷积的转置（反卷积）相对于输入的梯度|
|conv     | [convolution_backward](../conv/convolution_backward/README.md) | [ConvolutionBackward](../conv/convolution_backward/docs/aclnnConvolutionBackward.md) | 实现卷积的反向传播 |
|matmul      | gemm_v2                               |  [GemmV2](../matmul/gemm_v2/op_graph/gemm_v2_proto.h) |实现张量的矩阵乘运算|
|matmul      | mat_mul_v3                            |  [MatMulV3](../matmul/mat_mul_v3/op_graph/mat_mul_v3_proto.h) |实现张量的矩阵乘运算|
|norm        | [kv_rms_norm_rope_cache](../norm/kv_rms_norm_rope_cache/README.md)      |  [KvRmsNormRopeCache](../norm/kv_rms_norm_rope_cache/op_graph/kv_rms_norm_rope_cache_proto.h) |对输入张量(kv)的尾轴，拆分出左半边用于rms_norm计算，右半边用于rope计算，再将计算结果分别scatter到两块cache中。|
|norm        | [masked_softmax_with_rel_pos_bias](../norm/masked_softmax_with_rel_pos_bias/readme.md)      |  [MaskedSoftmaxWithRelPosBias](../norm/masked_softmax_with_rel_pos_bias/graph_plugin/masked_softmax_with_rel_pos_bias_proto.h) |替换在swinTransformer中使用window attention计算softmax的部分|
|xxxx        | xxxx                                  |  [XXXX](../XXX/XXX/XXX/XXX_proto.h)  |XXXX|


## 算子接口（aclnn）

为方便调用算子，提供一套基于C的API（以aclnn为前缀API），无需提供IR（Intermediate Representation）定义，方便高效构建模型与应用开发，该方式也被称为“单算子API调用”，其详细介绍请参见[《AOL算子加速库接口》](https://hiascend.com/document/redirect/CannCommunityOplist)。

本项目提供的所有算子接口清单如下：

|    接口名   |      说明     |
|-----------|------------|
| [aclnnAddmm](../matmul/mat_mul_v3/docs/aclnnAddmm&aclnnInplaceAddmm.md) |计算α 乘以mat1与mat2的乘积，再与β和self的乘积求和|
| [aclnnMatmul](../matmul/mat_mul_v3/docs/aclnnMatmul.md) |完成张量self与张量mat2的矩阵乘计算|
| [aclnnMatmulWeightNz](../matmul/mat_mul_v3/docs/aclnnMatmulWeightNz.md) |完成张量self与张量mat2的矩阵乘计算|
| [aclnnMnnMm](../matmul/mat_mul_v3/docs/aclnnMm.md) |完成张量self与张量mat2的矩阵乘计算。|
| [aclnnMaskedSoftmaxWithRelPosBias](../norm/masked_softmax_with_rel_pos_bias/docs/aclnnMaskedSoftmaxWithRelPosBias.md) |替换在swinTransformer中使用window attention计算softmax的部分|
| [aclnnConvolutionBackward](../conv/convolution_backward/docs/aclnnConvolutionBackward.md) |实现卷积的反向传播。|
| [aclnnConvTbcBackward](../conv/convolution_backward/docs/aclnnConvTbcBackward.md) |用于计算时序卷积的反向传播|
| [aclnnKvRmsNormRopeCache](../norm/kv_rms_norm_rope_cache/docs/aclnnKvRmsNormRopeCache.md) |对输入张量(kv)的尾轴，拆分出左半边用于rms_norm计算，右半边用于rope计算，再将计算结果分别scatter到两块cache中。|


## 图融合规则

使用图方式描述网络时，可采用图融合提升算子性能。图融合是指[GE（Graph Engine）](https://www.hiascend.com/cann/graph-engine)按融合规则进行改图的过程，使用融合后的算子替换融合前的算子。图融合详细介绍请参见[《图融合和UB融合规则参考》](https://hiascend.com/document/redirect/CannCommunitygraphubfusionref)。

本项目提供的所有融合规则清单如下：

|  规则名  |    说明    |
|---------|------------|
| [xxPass](../matmul/xxx/xx.md) | xxxx。 |


## 算子开发指南

本章以`AddExample`算子为例，介绍算子具体的开发过程和交付件，开发者请根据实际算子功能自行修改代码实现。
- [AI Core算子开发指南](../docs/context/AI%20Core算子开发指南.md)
- [AI CPU算子开发指南](../docs/context/AI%20CPU算子开发指南.md)
## 算子调用

以`AddExample`算子为例，提供如下算子调用方式，开发者按需选择，算子详细调用流程参见[算子调用](./context/算子调用.md)。

- aclnn调用算子 **（推荐）**：以aclnnXxx接口方式调用算子。
- 图模式调用算子：以IR构图方式调用算子。

## 算子调试调优

以`AddExample`算子为例，简单介绍常见算子调试、调优方法，开发者按需选择，使用方法参见[算子调试调优](./context/算子调试调优.md)。


## 参考文档

开发者学习过程中，可以访问如下产品文档，了解更多与算子开发、调用相关的知识。

- [《CANN 软件安装指南》](https://hiascend.com/document/redirect/CannCommunityInstSoftware)
- [《应用开发（C&C++）》](https://hiascend.com/document/redirect/CannCommunityInferWizard)
- [《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)
- [《AOL算子加速库接口》](https://hiascend.com/document/redirect/CannCommunityOplist)
- [《Ascend Graph开发指南》](https://hiascend.com/document/redirect/CannCommunityAscendGraph)
- [《图融合和UB融合规则参考》](https://hiascend.com/document/redirect/CannCommunitygraphubfusionref)

## 附录

[build参数说明](context/build参数说明.md)
