# 算子接口（aclnn）

为方便调用算子，提供一套基于C的API（以aclnn为前缀API），无需提供IR（Intermediate Representation）定义，方便高效构建模型与应用开发，该方式被称为“单算子API调用”，简称aclnn调用。

算子接口列表如下：

|    接口名   |      说明     |
|-----------|------------|
| [aclnnAddmm](../../matmul/mat_mul_v3/docs/aclnnAddmm&aclnnInplaceAddmm.md) |计算α 乘以mat1与mat2的乘积，再与β和self的乘积求和|
| [aclnnBinaryCrossEntropyWithLogitsTargetBackward](../../activation/logsigmoid/docs/aclnnBinaryCrossEntropyWithLogitsTargetBackward.md) |将输入self执行logits计算，将得到的值与标签值target一起进行BECLoss关于target的反向传播计算。|
| [aclnnCelu&aclnnInplaceCelu](../../activation/celu_v2/docs/aclnnCelu&aclnnInplaceCelu.md) |aclnnCelu对输入张量self中的每个元素x调用连续可微指数线性单元激活函数CELU，并将得到的结果存入输出张量out中。|
| [aclnnConvolution](../../conv/convolution_forward/docs/aclnnConvolution.md) |实现卷积功能，支持1D/2D/3D、转置卷积、空洞卷积、分组卷积。|
| [aclnnConvolutionBackward](../../conv/convolution_backward/docs/aclnnConvolutionBackward.md) |实现卷积的反向传播。|
| [aclnnConvDepthwise2d](../../conv/convolution_forward/docs/aclnnConvDepthwise2d.md) |实现二维深度卷积（DepthwiseConv2D）计算。|
| [aclnnConvTbc](../../conv/convolution_forward/docs/aclnnConvTbc.md) |实现时序（TBC）一维卷积。|
| [aclnnConvTbcBackward](../../conv/convolution_backward/docs/aclnnConvTbcBackward.md) |用于计算时序卷积的反向传播|
| [aclnnElu&aclnnInplaceElu](../../activation/elu/docs/aclnnElu&aclnnInplaceElu.md) |对输入张量self中的每个元素x调用指数线性单元激活函数ELU，并将得到的结果存入输出张量out中。|
| [aclnnEluBackward](../../activation/elu_grad_v2/docs/aclnnEluBackward.md) |aclnnElu激活函数的反向计算，输出ELU激活函数正向输入的梯度。|
| [aclnnErfinv&aclnnInplaceErfinv](../../activation/erfinv/docs/aclnnErfinv&aclnnInplaceErfinv.md) |erfinv是高斯误差函数erf的反函数。返回输入Tensor中每个元素对应在标准正态分布函数的分位数。|
| [aclnnFastGelu](../../activation/fast_gelu/docs/aclnnFastGelu.md) |快速高斯误差线性单元激活函数。|
| [aclnnFastGeluBackward](../../activation/fast_gelu_grad/docs/aclnnFastGeluBackward.md) |FastGelu的反向计算。|
| [aclnnFatreluMul](../../activation/fatrelu_mul/docs/aclnnFatreluMul.md) |将输入Tensor按照最后一个维度分为左右两个Tensor：x1和x2，对左边的x1进行Threshold计算，将计算结果与x2相乘。|
| [aclnnGeGlu](../../activation/ge_glu_v2/docs/aclnnGeGlu.md) |高斯误差线性单元激活函数。|
| [aclnnGeGluBackward](../../activation/ge_glu_grad_v2/docs/aclnnGeGluBackward.md) |完成aclnnGeGlu的反向。|
| [aclnnGeGluV3](../../activation/ge_glu_v2/docs/aclnnGeGluV3.md) |高斯误差线性单元激活门函数，针对aclnnGeGlu，扩充了设置激活函数操作数据块方向的功能。|
| [aclnnGeGluV3Backward](../../activation/ge_glu_grad_v2/docs/aclnnGeGluV3Backward.md) |完成aclnnGeGluV3的反向。|
| [aclnnGelu](../../activation/gelu/docs/aclnnGelu.md) |高斯误差线性单元激活函数。|
| [aclnnGeluBackward](../../activation/gelu_grad/docs/aclnnGeluBackward.md) |完成aclnnGelu的反向。|
| [aclnnGeluBackwardV2](../../activation/gelu_grad_v2/docs/aclnnGeluBackwardV2.md) |完成aclnnGeluV2的反向。|
| [aclnnGeluMul](../../activation/gelu_mul/docs/aclnnGeluMul.md) |将输入Tensor按照最后一个维度分为左右两个Tensor：x1和x2，对左边的x1进行Gelu计算，将计算结果与x2相乘。|
| [aclnnGeluQuant](../../activation/gelu_quant/docs/aclnnGeluQuant.md) |将GeluV2与DynamicQuant/AscendQuantV2进行融合，对输入的数据self进行gelu激活后，对激活的结果进行量化，输出量化后的结果。|
| [aclnnGeluV2](../../activation/gelu_v2/docs/aclnnGeluV2.md) |高斯误差线性单元激活函数。|
| [aclnnGlu](../../activation/sigmoid/docs/aclnnGlu.md) |GLU是一个门控线性单元函数，它将输入张量沿着指定的维度dim平均分成两个张量，并将其前部分张量与后部分张量的Sigmoid函数输出的结果逐元素相乘。|
| [aclnnGluBackward](../../activation/sigmoid/docs/aclnnGluBackward.md) |完成aclnnGlu的反向。|
| [aclnnHardshrink](../../activation/hard_shrink/docs/aclnnHardshrink.md) |以元素为单位，强制收缩λ范围内的元素。|
| [aclnnHardshrinkBackward](../../activation/hard_shrink_grad/docs/aclnnHardshrinkBackward.md) |aclnnHardshrink计算反向传播的梯度gradInput。|
| [aclnnHardsigmoid&aclnnInplaceHardsigmoid](../../activation/hard_sigmoid/docs/aclnnHardsigmoid&aclnnInplaceHardsigmoid.md) |激活函数变种，根据公式返回一个新的tensor。结果的形状与输入tensor相同。|
| [aclnnHardsigmoidBackward](../../activation/hard_sigmoid_grad/docs/aclnnHardsigmoidBackward.md) |aclnnHardsigmoid的反向传播。|
| [aclnnHardswishBackward](../../activation/hard_swish_grad/docs/aclnnHardswishBackward.md) |aclnnHardswish的反向传播，完成张量self的梯度计算。|
| [aclnnHardswish&aclnnInplaceHardswish](../../activation/hard_swish/docs/aclnnHardswish&aclnnInplaceHardswish.md) |激活函数，返回与输入tensor shape相同的输出tensor，输入的value小于-3时取0，大于3时取该value，其余时刻取value加3的和乘上value再除以6。|
| [aclnnHardtanhBackward](../../activation/hardtanh_grad/docs/aclnnHardtanhBackward.md) |激活函数aclnnHardtanh的反向。|
| [aclnnHeaviside](../../activation/heaviside/docs/aclnnHeaviside.md) |计算输入input中每个元素的Heaviside阶跃函数，作为模型的激活函数。|
| [aclnnKvRmsNormRopeCache](../../norm/kv_rms_norm_rope_cache/docs/aclnnKvRmsNormRopeCache.md) |对输入张量(kv)的尾轴，拆分出左半边用于rms_norm计算，右半边用于rope计算，再将计算结果分别scatter到两块cache中。|  
| [aclnnLeakyRelu&aclnnInplaceLeakyRelu](../../activation/leaky_relu/docs/aclnnLeakyRelu&aclnnInplaceLeakyRelu.md) |激活函数，用于解决Relu函数在输入小于0时输出为0的问题，避免神经元无法更新参数。|
| [aclnnLeakyReluBackward](../../activation/leaky_relu_grad/docs/aclnnLeakyReluBackward.md) |LeakyRelu激活函数反向。|
| [aclnnLogSigmoid](../../activation/logsigmoid/docs/aclnnLogSigmoid.md) |对输入张量逐元素实现LogSigmoid运算。|
| [aclnnLogSigmoidBackward](../../activation/logsigmoid_grad/docs/aclnnLogSigmoidBackward.md) |aclnnLogSigmoid的反向传播，根据上一层传播的梯度与LogSigmoid正向输入计算其梯度输入。|
| [aclnnLogSigmoidForward](../../activation/logsigmoid/docs/aclnnLogSigmoidForward.md) |对输入张量逐元素实现LogSigmoid运算。|
| [aclnnLogSoftmax](../../activation/logsoftmax_v2/docs/aclnnLogSoftmax.md) |对输入张量计算logsoftmax值。|
| [aclnnLogSoftmaxBackward](../../activation/logsoftmax_grad/docs/aclnnLogSoftmaxBackward.md) |完成aclnnLogSoftmax的反向传播。|
| [aclnnMaskedSoftmaxWithRelPosBias](../../norm/masked_softmax_with_rel_pos_bias/docs/aclnnMaskedSoftmaxWithRelPosBias.md) |替换在swinTransformer中使用window attention计算softmax的部分|
| [aclnnMatmul](../../matmul/mat_mul_v3/docs/aclnnMatmul.md) |完成1到6维张量self与张量mat2的矩阵乘计算。|
| [aclnnMatmulWeightNz](../../matmul/mat_mul_v3/docs/aclnnMatmulWeightNz.md) |完成张量self与张量mat2的矩阵乘计算，mat2仅支持昇腾亲和数据排布格式。|
| [aclnnMm](../../matmul/mat_mul_v3/docs/aclnnMm.md) |完成2维张量self与张量mat2的矩阵乘计算。|
| [aclnnMish&aclnnInplaceMish](../../activation/mish/docs/aclnnMish&aclnnInplaceMish.md) |一个自正则化的非单调神经网络激活函数。|
| [aclnnMishBackward](../../activation/mish_grad/docs/aclnnMishBackward.md) |计算aclnnMish的反向传播过程。|
| [aclnnPrelu](../../activation/prelu/docs/aclnnPrelu.md) |激活函数，Tensor中value大于0，取该value，小于0时取权重与value的乘积。|
| [aclnnPreluBackward](../../activation/prelu_grad_update/docs/aclnnPreluBackward.md) |完成aclnnPreluBackward的反向函数。|
| [aclnnQuantConvolution](../../conv/convolution_forward/docs/aclnnQuantConvolution.md) |完成per-channel量化的2D/3D卷积计算。|
| [aclnnRelu&aclnnInplaceRelu](../../activation/relu/docs/aclnnRelu&aclnnInplaceRelu.md) |激活函数，返回与输入tensor shape相同的tensor, tensor中value大于等于0时，取值该value，小于0，取0。|
| [aclnnRReluWithNoise&aclnnInplaceRReluWithNoise](../../activation/leaky_relu/docs/aclnnRReluWithNoise&aclnnInplaceRReluWithNoise.md) |实现了带噪声的随机修正线性单元激活函数，它在输入小于等于0时，斜率为a；输入大于0时斜率为1。|                                  
| [aclnnSelu&aclnnInplaceSelu](../../activation/selu/docs/aclnnSelu&aclnnInplaceSelu.md) |对输入tensor逐元素进行Selu符号函数的运算并输出结果tensor。|
| [aclnnSeluBackward](../../activation/selu_grad/docs/aclnnSeluBackward.md) |完成aclnnSelu的反向。|
| [aclnnShrink](../../activation/shrink/docs/aclnnShrink.md) |对输入张量进行非线性变换，根据输入值self与阈值lambd的关系，对输入通过偏移量bias进行缩放和偏移处理。|
| [aclnnSigmoid&aclnnInplaceSigmoid](../../activation/sigmoid/docs/aclnnSigmoid&aclnnInplaceSigmoid.md) |对输入Tensor完成sigmoid运算。|
| [aclnnSigmoidBackward](../../activation/sigmoid_grad/docs/aclnnSigmoidBackward.md) |完成sigmoid的反向传播，根据sigmoid反向传播梯度与正向输出计算sigmoid的梯度输入。|
| [aclnnSilu](../../activation/swish/docs/aclnnSilu.md) |该算子也被称为Swish函数。|
| [aclnnSiluBackward](../../activation/silu_grad/docs/aclnnSiluBackward.md) |aclnnSilu的反向传播，根据silu反向传播梯度与正向输出计算silu的梯度输入。|
| [aclnnSoftmax](../../activation/softmax_v2/docs/aclnnSoftmax.md) |对输入张量计算softmax值。|
| [aclnnSoftmaxBackward](../../activation/softmax_grad/docs/aclnnSoftmaxBackward.md) |完成softmax的反向传播。|
| [aclnnSoftplus](../../activation/softplus_v2/docs/aclnnSoftplus.md) |激活函数softplus。|
| [aclnnSoftplusBackward](../../activation/softplus_v2_grad/docs/aclnnSoftplusBackward.md) |aclnnSoftplus的反向传播。|
| [aclnnSoftshrink](../../activation/softshrink/docs/aclnnSoftshrink.md) |以元素为单位，强制收缩λ范围内的元素。|
| [aclnnSoftshrinkBackward](../../activation/softshrink_grad/docs/aclnnSoftshrinkBackward.md) |完成Softshrink函数的反向接口。|
| [aclnnSquaredRelu](../../activation/squared_relu/docs/aclnnSquaredRelu.md) |SquaredReLU 函数是一个基于标准ReLU函数的变体，其主要特点是对ReLU函数的输出进行平方，常作为模型的激活函数。|
| [aclnnSwiGlu](../../activation/swi_glu/docs/aclnnSwiGlu.md) |Swish门控线性单元激活函数，实现x的SwiGlu计算。|
| [aclnnSwiGluGrad](../../activation/swi_glu_grad/docs/aclnnSwiGluGrad.md) |完成aclnnSwiGlu的反向计算，完成x的SwiGlu反向梯度计算。|
| [aclnnSwish](../../activation/swish/docs/aclnnSwish.md) |Swish激活函数，对输入Tensor逐元素进行Swish函数运算并输出结果Tensor。|
| [aclnnSwishBackward](../../activation/swish_grad/docs/aclnnSwishBackward.md) |aclnnSwishBackward是aclnnSwish激活函数的反向传播，用于计算Swish激活函数的梯度。 |
| [aclnnThreshold&aclnnInplaceThreshold](../../activation/threshold/docs/aclnnThreshold&aclnnInplaceThreshold.md) |对输入x进行阈值操作。当x中的elements大于threshold时，返回elements；否则，返回value。 |
| [aclnnThresholdBackward](../../activation/threshold_grad_v2_d/docs/aclnnThresholdBackward.md) |完成aclnnThreshold的反向。 |