# ops-nn 全量算子一览表

> 正式算子共 **609** 个，分布于 **14** 个分类；另有 `experimental` 实验性算子 **143** 个（见文末）。每个算子的详细定义（aclnn 接口、规格、约束）见各算子目录下的 README.md。
> 仓库官方自带的完整清单（含 op_kernel/op_host/op_api/op_graph 交付情况和硬件单元）见 [docs/zh/op_list.md](docs/zh/op_list.md)。

## 分类总览

| 分类 | 说明 | 算子数 |
|:---|:---|---:|
| activation | 激活函数（relu/gelu/sigmoid 等及其反向、变体） | 85 |
| index | 索引与散射（gather/scatter、排序去重、top-k 采样） | 96 |
| norm | 归一化（LayerNorm/RMSNorm/BatchNorm/GroupNorm 及融合变体） | 87 |
| foreach | Foreach 列表运算（Tensor 列表批量逐元素运算） | 67 |
| optim | 优化器（Adam/Ada*/FTRL/Momentum/LAMB/SGD 等） | 65 |
| quant | 量化（量化/反量化、伪量化、动态量化、MX 块量化） | 47 |
| loss | 损失函数（交叉熵、BCE、focal、CTC、NLL 及反向） | 44 |
| pooling | 池化（平均/最大/自适应池化、ROI/PSROI 池化） | 36 |
| matmul | 矩阵乘（通用/批量/量化/融合矩阵乘） | 32 |
| conv | 卷积（2D/3D 卷积、反卷积、可变形卷积） | 23 |
| rnn | 循环神经网络（LSTM/GRU/RNN） | 9 |
| vfusion | 融合算子（多模态/检测类） | 7 |
| hash | 哈希（Embedding 哈希表管理） | 5 |
| control | 流程控制（NPU 状态管理与流程控制辅助算子） | 6 |
| **合计** | | **609** |

---

### activation — 激活函数（85 个）

> relu / gelu / sigmoid 等激活函数及其反向、变体

| 算子 | 功能简介 |
|:---|:---|
| [`bnll`](activation/bnll) | 激活函数BNLL（Binomial Normal Log Likelihood），即数值稳定版本的softplus。 |
| [`celu`](activation/celu) | Celu |
| [`celu_v2`](activation/celu_v2) | 激活函数Celu（Continuously Differentiable Exponential Linear Units）。 |
| [`clipped_swiglu`](activation/clipped_swiglu) | 带截断的Swish门控线性单元激活函数，实现x的SwiGlu计算。本算子相较于SwiGlu算子，新增了部分输入参数：groupIndex、a… |
| [`clipped_swiglu_grad`](activation/clipped_swiglu_grad) | aclnnClippedSwiglu的反向算子，计算输入x的梯度`gradXOut`。 |
| [`confusion_softmax_grad`](activation/confusion_softmax_grad) | 融合算子，将mul、sum、sub进行融合。 |
| [`elu`](activation/elu) | 对输入张量self中的每个元素x调用指数线性单元激活函数ELU，并将得到的结果存入输出张量out中。 |
| [`elu_grad`](activation/elu_grad) | 对应Elu操作的反向传播梯度。 |
| [`elu_grad_v2`](activation/elu_grad_v2) | 激活函数的反向计算，输出ELU激活函数正向输入的梯度。 |
| [`erfinv`](activation/erfinv) | erfinv是高斯误差函数erf的反函数。返回输入Tensor中每个元素对应在标准正态分布函数的分位数。 |
| [`fast_gelu`](activation/fast_gelu) | FastGelu |
| [`fast_gelu_grad`](activation/fast_gelu_grad) | FastGeluGrad |
| [`fast_gelu_v2`](activation/fast_gelu_v2) | 计算FastGelu激活函数。 |
| [`fatrelu_mul`](activation/fatrelu_mul) | FatreluMul |
| [`fused_bias_leaky_relu`](activation/fused_bias_leaky_relu) | 对输入张量x加上偏置bias后，应用带缩放因子的LeakyReLU激活函数。 |
| [`fused_bias_leaky_relu_grad`](activation/fused_bias_leaky_relu_grad) | BiasAdd + LeakyReLU + Scale三合一反向梯度算子，来自MMCV框架的FusedBiasLeakyReLU反向。给定上… |
| [`ge_glu_grad_v2`](activation/ge_glu_grad_v2) | GeGluGradV2 |
| [`ge_glu_v2`](activation/ge_glu_v2) | 高斯误差线性单元激活门函数，针对aclnnGeGlu，扩充了设置激活函数操作数据块方向的功能。 |
| [`gelu`](activation/gelu) | 高斯误差线性单元激活函数。 |
| [`gelu_grad`](activation/gelu_grad) | [Gelu](gelu/README.md)激活函数的反向传播算子，用于计算Gelu激活函数的梯度。 |
| [`gelu_grad_v2`](activation/gelu_grad_v2) | GeluGradV2 |
| [`gelu_mul`](activation/gelu_mul) | GeluMul |
| [`gelu_quant`](activation/gelu_quant) | 将GeluV2与DynamicQuant/AscendQuantV2进行融合，对输入的数据self进行GELU激活后，对激活的结果进行量化，… |
| [`gelu_v2`](activation/gelu_v2) | GeluV2 |
| [`glu`](activation/glu) | GLU是一个门控线性单元函数，它将输入张量沿着指定的维度dim平均分成两个张量，并将其前部分张量与后部分张量的Sigmoid函数输出的结果逐… |
| [`glu_grad`](activation/glu_grad) | GLU的反向梯度计算。将输入张量self沿着指定的维度dim平均分成两个张量a和b，根据gradOut计算梯度。 |
| [`hard_shrink`](activation/hard_shrink) | 完成HardShrink激活函数计算，将输入张量中绝对值小于等于阈值lambd的元素置零，大于阈值的元素保持不变。 |
| [`hard_shrink_grad`](activation/hard_shrink_grad) | [HardShrink](hard_shrink/README.md)的反向算子，计算反向传播的梯度gradInput。 |
| [`hard_sigmoid`](activation/hard_sigmoid) | 激活函数，对输入张量self逐元素进行HardSigmoid变换，输出与输入shape相同的张量。 |
| [`hard_sigmoid_grad`](activation/hard_sigmoid_grad) | [HardSigmoid](hard_sigmoid/README.md)的反向算子，计算反向传播的梯度grad_input。 |
| [`hard_swish`](activation/hard_swish) | HardSwish |
| [`hard_swish_grad`](activation/hard_swish_grad) | HardSwish激活函数的反向传播，完成张量self的梯度计算。 |
| [`hard_swish_grad_v2`](activation/hard_swish_grad_v2) | [aclnnHardswish](hard_swish/docs/aclnnHardswish&aclnnInplaceHardswi… |
| [`hardtanh_grad`](activation/hardtanh_grad) | 激活函数Hardtanh的反向。 |
| [`heaviside`](activation/heaviside) | Heaviside |
| [`leaky_relu`](activation/leaky_relu) | 激活函数，用于解决Relu函数在输入小于0时输出为0的问题，避免神经元无法更新参数。 |
| [`leaky_relu_grad`](activation/leaky_relu_grad) | LeakyReluGrad |
| [`log_sigmoid`](activation/log_sigmoid) | Logsigmoid |
| [`log_softmax_grad`](activation/log_softmax_grad) | LogsoftmaxGrad |
| [`log_softmax_v2`](activation/log_softmax_v2) | LogsoftmaxV2 |
| [`logsigmoid_grad`](activation/logsigmoid_grad) | [LogSigmoid](log_sigmoid/docs/aclnnLogSigmoid.md)的反向传播，根据上一层传播的梯度与L… |
| [`mish`](activation/mish) | 一个自正则化的非单调神经网络激活函数。 |
| [`mish_grad`](activation/mish_grad) | MishGrad |
| [`p_relu`](activation/p_relu) | 一种激活函数，当Tensor中value大于0，取该value，小于0时取权重与value的乘积。 |
| [`p_relu_grad_reduce`](activation/p_relu_grad_reduce) | 激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。 |
| [`p_relu_grad_update`](activation/p_relu_grad_update) | 激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。 |
| [`relu`](activation/relu) | 激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。 |
| [`relu6`](activation/relu6) | 激活函数Relu6，按元素对输入张量进行激活计算，将每个元素值限制在`[0, 6]`区间内。 |
| [`relu6_d`](activation/relu6_d) | 带缩放系数的ReLU6激活函数（Relu6D），对输入张量逐元素先做下截断（负值置0）、再做上截断（限制到`6*scale`），输出值域为`… |
| [`relu6_grad`](activation/relu6_grad) | 激活函数Relu6的反向，计算对应Relu6操作的反向传播梯度。对前向输入落在开区间`(0, 6)`的位置透传上游梯度，其余位置（含端点`f… |
| [`relu_grad`](activation/relu_grad) | 对应Relu操作的反向传播梯度。 |
| [`relu_grad_v2`](activation/relu_grad_v2) | 对应Relu操作的反向传播梯度。 |
| [`relu_v2`](activation/relu_v2) | 激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。 |
| [`selu`](activation/selu) | 对输入Tensor逐元素计算SELU（Scaled Exponential Linear Unit）激活函数。 |
| [`selu_grad`](activation/selu_grad) | 对输入Tensor计算SELU（Scaled Exponential Linear Unit）激活函数的反向梯度。 |
| [`shrink`](activation/shrink) | Shrink |
| [`sigmoid`](activation/sigmoid) | 对输入Tensor完成Sigmoid运算。 |
| [`sigmoid_grad`](activation/sigmoid_grad) | 完成[sigmoid](sigmoid/docs/aclnnSigmoid&aclnnInplaceSigmoid.md)的反向传播，… |
| [`silu_grad`](activation/silu_grad) | [aclnnSilu](swish/docs/aclnnSilu.md)的反向传播，根据silu反向传播梯度与正向输出计算silu的梯… |
| [`situ_glu`](activation/situ_glu) | SiTU门控线性单元（SiTU Gated Linear Unit）激活函数。对输入张量x沿指定维度切分为门控（gate）与上路径（up）两… |
| [`situ_glu_grad`](activation/situ_glu_grad) | SiTU门控线性单元（SiTU Gated Linear Unit）激活函数的反向梯度计算。根据上游梯度grad_y和前向输入x，计算输入x… |
| [`soft_shrink_grad`](activation/soft_shrink_grad) | [Softshrink](softshrink/README.md)的反向算子，计算反向传播的梯度。含NaN保护：当input_x为N… |
| [`softmax_cross_entropy_with_logits`](activation/softmax_cross_entropy_with_logits) | 计算softmax和cross entropy的交叉熵损失，并给出对输入logits的反向梯度。 |
| [`softmax_grad`](activation/softmax_grad) | 完成[softmax](softmax_v2/README.md)的反向传播。 |
| [`softmax_grad_ext`](activation/softmax_grad_ext) | 融合算子：将 Mul、ReduceSum、Sub 融合为 SoftmaxGradExt（图融合 Pass） |
| [`softmax_v2`](activation/softmax_v2) | 对输入张量计算Softmax值。 |
| [`softplus`](activation/softplus) | 激活函数，用于将任意实数映射到正数区间。 |
| [`softplus_grad`](activation/softplus_grad) | SoftplusGrad |
| [`softplus_v2`](activation/softplus_v2) | Softplus激活函数，当$\beta \cdot x$不超过阈值时输出$\frac{1}{\beta}\log(1+\exp(\beta… |
| [`softplus_v2_grad`](activation/softplus_v2_grad) | [aclnnSoftplus](softplus_v2/docs/aclnnSoftplus.md)的反向传播，根据前向输入self和… |
| [`softshrink`](activation/softshrink) | 对输入张量应用Softshrink激活函数。 |
| [`softsign`](activation/softsign) | 完成 Softsign 激活函数计算，对输入张量的每个元素逐元素计算 softsign 值。 |
| [`softsign_grad`](activation/softsign_grad) | 完成Softsign激活函数的反向梯度计算。给定上游梯度gradients和前向输入特征features，按元素计算输出梯度。 |
| [`squared_relu`](activation/squared_relu) | SquaredRelu |
| [`swi_glu`](activation/swi_glu) | Swish门控线性单元激活函数，实现x的SwiGlu计算。 |
| [`swi_glu_grad`](activation/swi_glu_grad) | 完成[aclnnSwiGlu](swi_glu/docs/aclnnSwiGlu.md)的反向计算，完成x的SwiGlu反向梯度计算。 |
| [`swiglu_group`](activation/swiglu_group) | 实现SwiGLU激活。输入`x`的最后一维被均分为`A`和`B`，计算`silu(A) * B`，直接输出与输入`x`相同数据类型的激活结果… |
| [`swiglu_group_grad`](activation/swiglu_group_grad) | SwigluGroupGrad |
| [`swiglu_group_quant`](activation/swiglu_group_quant) | SwigluGroupQuant |
| [`swiglu_group_quant_grad`](activation/swiglu_group_quant_grad) | SwigluGroupQuantGrad算子实现SwiGLU激活函数分组量化的反向梯度计算，用于计算输入梯度`grad_x`和权重梯度`gr… |
| [`swish`](activation/swish) | 计算Swish激活函数值。 |
| [`swish_grad`](activation/swish_grad) | Swish激活函数的反向传播，用于计算Swish激活函数的梯度。 |
| [`threshold`](activation/threshold) | 对输入x进行阈值操作。当x中的elements大于threshold时，返回1；否则，返回0。 |
| [`threshold_grad_v2_d`](activation/threshold_grad_v2_d) | 完成threshold正向操作的反向传播梯度计算。当threshold==0时等价于ReluGrad。 |
| [`threshold_v2`](activation/threshold_v2) | 对输入x进行阈值操作。当x中的elements大于threshold时，返回elements；否则，返回value。 |

### control — 流程控制（6 个）

> NPU 状态管理与流程控制辅助算子

| 算子 | 功能简介 |
|:---|:---|
| [`assert`](control/assert) | 断言给定条件为true，如果输入张量input_condition判定为false，则打印input_data中的张量列表。 |
| [`npu_alloc_float_status`](control/npu_alloc_float_status) | NPUAllocFloatStatus |
| [`npu_clear_float_status`](control/npu_clear_float_status) | 清除NPU每个AI core的浮点溢出状态寄存器，输出固定为8个float32零值。 |
| [`npu_get_float_status`](control/npu_get_float_status) | NPUGetFloatStatus |
| [`sleep`](control/sleep) | 在当前执行流中插入设备侧可控延时片段。该算子通过SIMT`clock()`忙等待实现精确的延时控制，语义与CUDA`spin_kernel`… |
| [`update_tensor_desc`](control/update_tensor_desc) | UpdateTensorDesc |

### conv — 卷积（23 个）

> 2D/3D 卷积、反卷积、反向滤波、可变形卷积等

| 算子 | 功能简介 |
|:---|:---|
| [`conv2d_backprop_filter`](conv/conv2d_backprop_filter) | 2D 卷积反向滤波器梯度计算（Conv2DBackpropFilterToV3FusionPass） |
| [`conv2d_backprop_input`](conv/conv2d_backprop_input) | 2D 卷积反向输入梯度计算 |
| [`conv2d_transpose`](conv/conv2d_transpose) | 2D 转置卷积（反卷积） |
| [`conv2d_v2`](conv/conv2d_v2) | 实现2D卷积功能。 |
| [`conv3d_backprop_filter`](conv/conv3d_backprop_filter) | 3D 卷积反向滤波器梯度计算 |
| [`conv3d_backprop_filter_v2`](conv/conv3d_backprop_filter_v2) | 计算三维卷积核权重张量$w$的梯度 $\frac{\partial L}{\partial w}$。 |
| [`conv3d_backprop_input`](conv/conv3d_backprop_input) | 3D 卷积反向输入梯度计算 |
| [`conv3d_backprop_input_v2`](conv/conv3d_backprop_input_v2) | 计算三维卷积正向的输入张量$x$对损失函数$L$的梯度 $\frac{\partial L}{\partial x}$。 |
| [`conv3d_transpose`](conv/conv3d_transpose) | 3D 转置卷积（反卷积） |
| [`conv3d_transpose_v2`](conv/conv3d_transpose_v2) | 计算三维卷积的转置（反卷积）相对于输入的梯度。 |
| [`conv3d_v2`](conv/conv3d_v2) | 实现3D卷积功能。 |
| [`convolution_backward`](conv/convolution_backward) | 卷积的反向传播。根据输出掩码设置计算输入、权重和偏差的梯度。此函数支持1D、2D和3D卷积。 |
| [`convolution_forward`](conv/convolution_forward) | 实现卷积功能，支持1D卷积、2D卷积、3D卷积，同时支持转置卷积、空洞卷积、分组卷积。 |
| [`deformable_conv2d`](conv/deformable_conv2d) | 实现卷积功能，支持2D卷积，同时支持可变形卷积、分组卷积。 |
| [`deformable_offsets`](conv/deformable_offsets) | 用于计算变形卷积（Deformable Convolution）输出的函数。通过引入偏移参数offsets，使得卷积核在输入特征图上的位置可… |
| [`deformable_offsets_grad`](conv/deformable_offsets_grad) | DeformableOffsets算子的目的是根据offsets（kernel采样点的偏移值）来收集用于卷积的特征采样点，并对其进行重组，方… |
| [`depthwise_conv2d_backprop_filter`](conv/depthwise_conv2d_backprop_filter) | 深度卷积反向滤波器梯度计算 |
| [`depthwise_conv2d_backprop_input`](conv/depthwise_conv2d_backprop_input) | 深度卷积反向输入梯度计算 |
| [`extend_conv2d`](conv/extend_conv2d) | 实现2D卷积功能。 |
| [`extend_conv_transpose`](conv/extend_conv_transpose) | 计算三维转置卷积（反卷积），用于量化推理场景。 |
| [`extend_conv_transpose_v2`](conv/extend_conv_transpose_v2) | 扩展转置卷积 V2（DLink/大卷积场景优化版） |
| [`quant_conv2d`](conv/quant_conv2d) | 实现2D量化卷积功能。 |
| [`quant_conv3d`](conv/quant_conv3d) | 实现3D量化卷积功能。 |

### foreach — Foreach 列表运算（67 个）

> 对 Tensor 列表批量执行的逐元素运算（add/mul/exp…）

| 算子 | 功能简介 |
|:---|:---|
| [`foreach_a_cos_inplace`](foreach/foreach_a_cos_inplace) | 对输入张量列表中的每个张量执行逐元素反余弦运算（原地）。 |
| [`foreach_abs`](foreach/foreach_abs) | 对输入张量列表中的每个张量执行逐元素绝对值运算。 |
| [`foreach_acos`](foreach/foreach_acos) | 对输入张量列表中的每个张量执行逐元素反余弦运算。 |
| [`foreach_add_list`](foreach/foreach_add_list) | 两个Tensor列表中的元素逐个相加，并可以通过alpha参数调整相加系数。 |
| [`foreach_add_list_inplace`](foreach/foreach_add_list_inplace) | 对两个张量列表执行逐元素x1+alpha*x2，结果原地写回第一个列表。 |
| [`foreach_add_scalar`](foreach/foreach_add_scalar) | 将指定的张量值加到张量列表中的每个张量中。 |
| [`foreach_add_scalar_list`](foreach/foreach_add_scalar_list) | 输入张量列表和输入标量列表执行逐元素相加运算。 |
| [`foreach_addcdiv_list`](foreach/foreach_addcdiv_list) | 对多个张量进行逐元素加、乘、除操作，$x2_{i}$和$x3_{i}$进行逐元素相除，并将结果乘以scalars，再与$x1_{i}$相加。 |
| [`foreach_addcdiv_scalar`](foreach/foreach_addcdiv_scalar) | 对多个张量进行逐元素加、乘、除操作，$x2_{i}$和$x3_{i}$进行逐元素相除，并将结果乘以scalar，再与$x1_{i}$相加。 |
| [`foreach_addcdiv_scalar_list`](foreach/foreach_addcdiv_scalar_list) | 对多个张量进行逐元素加、乘、除操作，$x2_{i}$和$x3_{i}$进行逐元素相除，并将结果乘以$scalars_{i}$，再与$x1_{… |
| [`foreach_addcmul_list`](foreach/foreach_addcmul_list) | 先对张量列表x2和张量列表x3执行逐元素乘法，并将结果乘以张量scalars，最后将之前计算的结果与张量列表x1执行逐元素相加。 |
| [`foreach_addcmul_scalar`](foreach/foreach_addcmul_scalar) | 先对张量列表x2和张量列表x3执行逐元素乘法，再乘以张量scalar，最后将之前计算的结果与张量列表x1执行逐元素相加。 |
| [`foreach_addcmul_scalar_list`](foreach/foreach_addcmul_scalar_list) | 先对张量列表x2和张量列表x3执行逐元素乘法，再与张量scalars进行逐元素乘法，最后将之前计算的结果与张量列表x1执行逐元素相加。 |
| [`foreach_asin`](foreach/foreach_asin) | 按元素进行反正弦函数运算。 |
| [`foreach_atan`](foreach/foreach_atan) | 按元素进行反正切函数运算。 |
| [`foreach_binary_op`](foreach/foreach_binary_op) | 图融合内部算子：按 op_code 对两个 Tensor 列表做 add/sub/mul/div（仅 GEIR 使用） |
| [`foreach_copy`](foreach/foreach_copy) | 用于实现两个张量列表内容的复制。 |
| [`foreach_cos`](foreach/foreach_cos) | 按元素进行余弦函数运算。 |
| [`foreach_cosh`](foreach/foreach_cosh) | 按元素进行双曲余弦函数运算。 |
| [`foreach_div_list`](foreach/foreach_div_list) | 对张量列表x1和张量列表x2执行逐元素除法。 |
| [`foreach_div_list_inplace`](foreach/foreach_div_list_inplace) | 对两个张量列表执行逐元素相除，结果原地写回第一个列表。 |
| [`foreach_div_scalar`](foreach/foreach_div_scalar) | 计算张量列表x除以张量scalar。 |
| [`foreach_div_scalar_list`](foreach/foreach_div_scalar_list) | 对张量列表x和标量列表scalars执行逐元素除法。 |
| [`foreach_erf`](foreach/foreach_erf) | 按元素进行误差函数运算（也称之为高斯误差函数，error function or Gaussian error function）。 |
| [`foreach_erfc`](foreach/foreach_erfc) | 按元素执行从x到无穷大积分的互补误差函数运算。 |
| [`foreach_exp`](foreach/foreach_exp) | 对输入张量列表的每个张量进行指数运算。 |
| [`foreach_expm1`](foreach/foreach_expm1) | 对输入张量列表的每个张量执行指数运算，然后将得到的结果减1。 |
| [`foreach_lerp_list`](foreach/foreach_lerp_list) | 对两个张量列表对应位置元素执行插值计算，其中张量列表weight是插值系数。 |
| [`foreach_lerp_scalar`](foreach/foreach_lerp_scalar) | 对两个张量列表对应位置元素执行插值计算，其中标量weight是插值系数。 |
| [`foreach_log`](foreach/foreach_log) | 对张量列表执行逐元素自然对数运算（ln(x)）。 |
| [`foreach_log10`](foreach/foreach_log10) | 对张量列表中的每一个元素执行以10为底的对数函数运算。 |
| [`foreach_log1p`](foreach/foreach_log1p) | 对张量列表中的每一个元素执行先加一再以e为底的对数函数运算。 |
| [`foreach_log2`](foreach/foreach_log2) | 对张量列表中的每一个元素执行以2为底的对数函数运算。 |
| [`foreach_log_inplace`](foreach/foreach_log_inplace) | 对输入张量列表中的每个张量执行逐元素自然对数运算（原地）。 |
| [`foreach_maximum_list`](foreach/foreach_maximum_list) | 对张量列表x1和张量列表x2执行逐元素比较，计算每个元素对应的最大值。 |
| [`foreach_maximum_scalar`](foreach/foreach_maximum_scalar) | 对张量列表和张量scalar执行逐元素比较，计算每个元素对应的最大值。 |
| [`foreach_maximum_scalar_list`](foreach/foreach_maximum_scalar_list) | 对张量列表x和标量列表scalars执行逐元素比较，计算每个元素对应的最大值。 |
| [`foreach_minimum_list`](foreach/foreach_minimum_list) | 对张量列表x1和张量列表x2执行逐元素比较，计算每个元素对应的最小值。 |
| [`foreach_minimum_scalar`](foreach/foreach_minimum_scalar) | 对张量列表x和张量scalar执行逐元素比较，计算每个元素对应的最小值。 |
| [`foreach_minimum_scalar_list`](foreach/foreach_minimum_scalar_list) | 对张量列表x和标量列表scalars执行逐元素比较，计算每个元素对应的最小值。 |
| [`foreach_mul_list`](foreach/foreach_mul_list) | 对两个输入张量列表执行逐元素相乘。 |
| [`foreach_mul_list_inplace`](foreach/foreach_mul_list_inplace) | 对两个张量列表执行逐元素相乘，结果原地写回第一个列表。 |
| [`foreach_mul_scalar`](foreach/foreach_mul_scalar) | 对输入张量列表的每个张量与张量scalar执行相乘运算。 |
| [`foreach_mul_scalar_inplace`](foreach/foreach_mul_scalar_inplace) | 对输入张量列表中的每个张量逐元素乘以同一个标量（原地）。 |
| [`foreach_mul_scalar_list`](foreach/foreach_mul_scalar_list) | 对输入张量列表与标量列表执行逐元素相乘运算。 |
| [`foreach_neg`](foreach/foreach_neg) | 计算输入张量列表中每个张量的相反数。 |
| [`foreach_non_finite_check_and_unscale`](foreach/foreach_non_finite_check_and_unscale) | 遍历scaledGrads中的所有Tensor，检查是否存在Inf或NaN，如果存在则将foundInf设置为1.0，否则foundInf的… |
| [`foreach_norm`](foreach/foreach_norm) | 对输入张量列表的每个张量进行范数运算。 |
| [`foreach_pow_list`](foreach/foreach_pow_list) | 对输入张量列表的每个张量进行幂运算（底数为x1，指数为x2）。 |
| [`foreach_pow_scalar`](foreach/foreach_pow_scalar) | 对输入张量列表的每个张量进行n次方运算。 |
| [`foreach_pow_scalar_and_tensor`](foreach/foreach_pow_scalar_and_tensor) | 对输入张量列表x中的每个张量进行指数运算，底数为输入的标量scalar。 |
| [`foreach_pow_scalar_list`](foreach/foreach_pow_scalar_list) | 对输入张量列表x中的每个张量进行指数运算，指数为标量列表exponent中对应的标量。 |
| [`foreach_reciprocal`](foreach/foreach_reciprocal) | 对输入张量列表的每个张量进行倒数运算。 |
| [`foreach_round_off_number`](foreach/foreach_round_off_number) | 对输入张量列表的每个张量执行指定精度的四舍五入运算，可通过roundMode指定舍入方式。 |
| [`foreach_sigmoid`](foreach/foreach_sigmoid) | 对输入张量列表的每个张量进行Sigmoid函数运算。 |
| [`foreach_sign`](foreach/foreach_sign) | 计算输入张量列表中每个张量的符号值。 |
| [`foreach_sin`](foreach/foreach_sin) | 对输入张量列表的每个张量进行正弦函数运算。 |
| [`foreach_sinh`](foreach/foreach_sinh) | 对输入张量列表的每个张量进行双曲正弦函数运算。 |
| [`foreach_sqrt`](foreach/foreach_sqrt) | 对输入张量列表的每个张量进行平方根运算。 |
| [`foreach_sub_list`](foreach/foreach_sub_list) | 对输入的两个张量列表执行逐元素相减运算，并可以通过alpha参数调整相减系数。 |
| [`foreach_sub_list_inplace`](foreach/foreach_sub_list_inplace) | 对两个张量列表执行逐元素x1-alpha*x2，结果原地写回第一个列表。 |
| [`foreach_sub_scalar`](foreach/foreach_sub_scalar) | 对输入张量列表的每个张量与张量scalar执行相减运算。 |
| [`foreach_sub_scalar_inplace`](foreach/foreach_sub_scalar_inplace) | 对输入张量列表中的每个张量逐元素减去同一个标量（原地）。 |
| [`foreach_sub_scalar_list`](foreach/foreach_sub_scalar_list) | 对输入张量列表的每个张量与标量列表scalars的每个标量逐元素执行相减运算。 |
| [`foreach_tan`](foreach/foreach_tan) | 对输入张量列表的每个张量进行正切函数运算。 |
| [`foreach_tanh`](foreach/foreach_tanh) | 对输入张量列表的每个张量进行双曲正切函数运算。 |
| [`foreach_zero_inplace`](foreach/foreach_zero_inplace) | 原地更新输入张量列表，输入张量列表的每个张量置为0。 |

### hash — 哈希（5 个）

> Embedding 哈希表相关（初始化、查询、导入导出、AdamW 更新）

| 算子 | 功能简介 |
|:---|:---|
| [`embedding_hash_table_apply_adam_w`](hash/embedding_hash_table_apply_adam_w) | 查询hash表是否存在key，如果存在，则更新其value，如果不存在，则插入key。 |
| [`embedding_hash_table_export`](hash/embedding_hash_table_export) | 导出整个table表。 |
| [`embedding_hash_table_import`](hash/embedding_hash_table_import) | 将输入的key和value插入hash表。 |
| [`embedding_hash_table_lookup_or_insert`](hash/embedding_hash_table_lookup_or_insert) | 根据key值查看table中是否存在key；如果存在则不插入value值，并且导出key当前位置上的值；如果不存在则对对key进行hash，… |
| [`init_embedding_hash_table`](hash/init_embedding_hash_table) | 初始化hash表。 |

### index — 索引与散射（96 个）

> gather/scatter、排序去重、top-k 采样等索引类算子

| 算子 | 功能简介 |
|:---|:---|
| [`add_row_ranges`](index/add_row_ranges) | 对矩阵x的每一行r，将矩阵src中由indices指定的行范围`[start, end)`进行按列求和，并累加到x的对应行上。该算子源自Ka… |
| [`apply_top_k_top_p_with_sorted`](index/apply_top_k_top_p_with_sorted) | 对输入sorted_value和sorted_indices进行top-k和top-p采样过滤。p和k为可选输入，二者至少传入一个，支持仅t… |
| [`arg_max_grad`](index/arg_max_grad) | ArgMax的反向。沿`dimension`指定的轴，把`updates`写入`indices`指定的位置，其余位置保留`var`的原值。 |
| [`broadcast_gradient_args`](index/broadcast_gradient_args) | BroadcastGradientArgs |
| [`bucketize`](index/bucketize) | 根据属性`boundaries`为输入张量中的每个元素计算所属区间下标。 |
| [`bucketize_v2`](index/bucketize_v2) | 用于将张量中的值按照给定的边界进行离散化,根据给定的边界将输入张量中的每个值映射到对应的分箱区间，并返回该值所属区间索引。 |
| [`concat_offset`](index/concat_offset) | 计算 concat 各输入在输出中的偏移量 |
| [`data_format_dim_map`](index/data_format_dim_map) | 根据源数据格式和目标数据格式的维度映射关系，将输入的维度索引转换为目标格式下的对应维度索引。 |
| [`embedding`](index/embedding) | 把数据集合映射到向量空间，进而将数据进行量化。embedding的二维权重张量为weight(m+1行，n列)，对于任意输入索引张量indi… |
| [`embedding_bag`](index/embedding_bag) | 根据indices从weight中获得一组被聚合的数，然后根据offsets的偏移和mode指定的聚合模式对获取的数进行max、sum、me… |
| [`embedding_dense_grad`](index/embedding_dense_grad) | EmbeddingDenseBackward |
| [`embedding_dense_grad_v2`](index/embedding_dense_grad_v2) | 实现Embedding的反向计算，将相同索引indices对应grad的一行累加到out上。 |
| [`expand_into_jagged_permute`](index/expand_into_jagged_permute) | 将稀疏数据置换索引从表维度扩展到批次维度，适用于稀疏特征在不同rank中具有不同批次大小的情况。 |
| [`gather_elements`](index/gather_elements) | GatherElements |
| [`gather_elements_v2`](index/gather_elements_v2) | 对输入tensor中指定的维度dim进行数据聚集。 |
| [`gather_nd`](index/gather_nd) | 对于维度为**r≥1**的输入张量`self`，和维度**q≥1**的输入张量`indices`，将数据切片收集到维度为 **(q-1) +… |
| [`gather_v2`](index/gather_v2) | 从输入Tensor的指定维度dim，按index中的下标序号提取元素，保存到out Tensor中。 |
| [`gather_v3`](index/gather_v3) | 按索引采集张量元素 V3 |
| [`index`](index/index) | 按 `indices` 指定的下标对输入 `x` 进行多维高级索引（advanced indexing），取出对应坐标的数据得到输出 `y`… |
| [`index_check`](index/index_check) | 检查索引是否越界。当索引超出边界值范围时，算子会通过assert报错终止程序。 |
| [`index_fill`](index/index_fill) | 沿输入x的给定轴dim，将indices指定位置的值使用value进行非原地填充替换。 |
| [`index_fill_d`](index/index_fill_d) | 沿输入self的给定轴dim，将index指定位置的值使用value进行替换。 |
| [`index_put`](index/index_put) | 按索引写入/更新张量元素 |
| [`index_put_v2`](index/index_put_v2) | 根据索引indices将输入self对应坐标的数据与输入values进行替换或累加。 |
| [`index_put_with_sort`](index/index_put_with_sort) | 执行scatter操作，根据pos_idx的值循环对应的values，累加/替换到linear_index指向的self的位置。 |
| [`index_put_with_sort_v2`](index/index_put_with_sort_v2) | 执行scatter操作，根据pos_idx的值循环对应的values，累加/替换到linear_index指向的self的位置。 |
| [`index_to_addr`](index/index_to_addr) | 根据块索引、原始矩阵shape、块shape和基地址信息，生成块内每一行对应的地址表。 |
| [`inplace_add`](index/inplace_add) | 根据`indices`指定的第0维位置，将`v`中的切片加到`x`的对应切片，并将更新结果输出到`y`。接口不声明`x`与`y`共享存储。 |
| [`inplace_index_add`](index/inplace_index_add) | 按索引原位累加 |
| [`inplace_index_add_with_sorted`](index/inplace_index_add_with_sorted) | 将alpha和value相乘，并按照sorted_indices中的顺序，累加到var张量的指定axis维度中。 |
| [`inplace_index_fill`](index/inplace_index_fill) | 沿输入x的给定轴dim，将indices指定位置的值使用value进行原地填充替换。 |
| [`inplace_scatter_add`](index/inplace_scatter_add) | 根据给定的indices，将updates中的值加到输入张量var的第一维度上。 |
| [`inplace_sub`](index/inplace_sub) | 根据indices指定的第0维位置，将v中的值从x的对应切片中减去，返回更新后的y。 |
| [`inplace_update`](index/inplace_update) | 根据indices将updates中的值更新到x中，实现原地更新操作。 |
| [`kth_value`](index/kth_value) | 返回输入张量x在指定维度dim上的第k个最小值及其在原输入中的索引。 |
| [`linear_index`](index/linear_index) | 将多维数组 / 矩阵的元素位置映射为单一整数的索引方式。 |
| [`linear_index_v2`](index/linear_index_v2) | 将多维数组 / 矩阵的元素位置映射为单一整数的索引方式。 |
| [`map_index`](index/map_index) | MapIndex |
| [`masked_scatter`](index/masked_scatter) | MaskedScatter |
| [`masked_scatter_with_position`](index/masked_scatter_with_position) | 根据掩码(mask)张量进行模拟广播到x的shape，mask中为True位置，复制对应（updates）到输入(x)对应位置。其中posi… |
| [`matrix_inverse`](index/matrix_inverse) | MatrixInverse |
| [`median`](index/median) | 返回输入张量x在指定维度dim上的中位数及其在原输入中的索引；元素个数为偶数时取两个中间值中较小的值。 |
| [`median_dim`](index/median_dim) | 沿指定维度求中位数 |
| [`nan_median`](index/nan_median) | 忽略NaN后，返回输入张量x在指定维度dim上的中位数及其在原输入中的索引；有效元素个数为偶数时取两个中间值中较小的值。 |
| [`non_zero`](index/non_zero) | NonZero |
| [`non_zero_with_value`](index/non_zero_with_value) | 找出2D输入`x`的非零元素，静态max-size一次返回`value`、`index`、`count`三个输出，有效长度由`count`给… |
| [`non_zero_with_value_shape`](index/non_zero_with_value_shape) | 根据`NonZeroWithValue`的`count`输入更新`value`和`index`输出shape。 |
| [`non_zero_with_value_shape_v2`](index/non_zero_with_value_shape_v2) | 根据`NonZeroWithValue`的`count`输入更新`value`和`index`输出shape。 |
| [`quant_update_scatter`](index/quant_update_scatter) | QuantUpdateScatter |
| [`repeat_interleave`](index/repeat_interleave) | RepeatInterleave |
| [`repeat_interleave_grad`](index/repeat_interleave_grad) | 算子RepeatInterleave的反向,将y_grad tensor的axis维度按repeats进行ReduceSum。 |
| [`reverse_sequence`](index/reverse_sequence) | 按序列长度反转张量序列 |
| [`reverse_v2`](index/reverse_v2) | ReverseV2 |
| [`scatter`](index/scatter) | Scatter |
| [`scatter_add`](index/scatter_add) | 将src tensor中的值按指定的轴方向和index tensor中的位置关系逐个填入self tensor中，若有多于一个src值被填入… |
| [`scatter_add_with_sorted`](index/scatter_add_with_sorted) | ScatterAddWithSorted |
| [`scatter_div`](index/scatter_div) | 实现兼容tf.compat.v1.scatter_div的功能，将tensor updates中的值按指定的索引tensor indices… |
| [`scatter_elements`](index/scatter_elements) | ScatterElements |
| [`scatter_elements_v2`](index/scatter_elements_v2) | ScatterElementsV2 |
| [`scatter_list`](index/scatter_list) | 将稀疏矩阵更新应用到变量引用中。 |
| [`scatter_max`](index/scatter_max) | 实现兼容tf.compat.v1.scatter_max的功能，将tensor updates中的值按指定的索引tensor indices… |
| [`scatter_max_with_argmax`](index/scatter_max_with_argmax) | 沿第0维执行scatter max操作，同时记录每个位置最大值来自哪个update(argmax 索引)。 |
| [`scatter_min`](index/scatter_min) | 实现兼容tf.compat.v1.scatter_min的功能，将tensor updates中的值按指定的索引tensor indices… |
| [`scatter_mul`](index/scatter_mul) | 实现兼容tf.compat.v1.scatter_mul的功能，将tensor updates中的值按指定的索引tensor indices… |
| [`scatter_nd`](index/scatter_nd) | ScatterNd |
| [`scatter_nd_add`](index/scatter_nd_add) | 按索引散射累加（ScatterNd 的加法变体） |
| [`scatter_nd_max`](index/scatter_nd_max) | 根据indices在给定变量内，在updates和单个值或切片之间求最大值。 |
| [`scatter_nd_min`](index/scatter_nd_min) | 根据indices在给定变量内，在updates和单个值或切片之间求最小值。 |
| [`scatter_nd_sub`](index/scatter_nd_sub) | ScatterNdSub根据indices指定的索引位置，将updates中的值从var中逐元素减去，并将结果写回var（in-place）… |
| [`scatter_nd_update`](index/scatter_nd_update) | 根据indices在给定变量内，将updates应用于变量的单个值或切片。 |
| [`scatter_non_aliasing_add`](index/scatter_non_aliasing_add) | ScatterNonAliasingAdd执行"先拷贝、后散射累加"操作。将输入tensor x全量拷贝到输出y，然后根据indices指定… |
| [`scatter_sub`](index/scatter_sub) | 按索引散射减法 |
| [`scatter_update`](index/scatter_update) | ScatterUpdate |
| [`segment_sum`](index/segment_sum) | 对输入tensor按分段索引求和。 |
| [`sorted_sparse_segment_mean_grad`](index/sorted_sparse_segment_mean_grad) | 有序稀疏段均值的反向梯度 |
| [`sparse_fill_empty_rows`](index/sparse_fill_empty_rows) | 对稀疏张量的第0维逐行检查，当某一行没有任何非零元素时，在输出稀疏张量中为该行补充一个位置为`[row, 0, ...]`、取值为`defa… |
| [`sparse_segment_mean`](index/sparse_segment_mean) | 根据`indices`和有序的`segment_ids`从`x`中选取若干行，并对同一个 segment 内的行按第0维求平均。 |
| [`sparse_segment_mean_grad`](index/sparse_segment_mean_grad) | 计算SparseSegmentMean的反向梯度。正向SparseSegmentMean按`segment_ids`对被`indices`选… |
| [`sparse_segment_sum`](index/sparse_segment_sum) | 沿 `segment_ids` 指定的稀疏分段对 `x` 的切片求和。 |
| [`sparse_segment_sum_grad`](index/sparse_segment_sum_grad) | SparseSegmentSumGrad 是 SparseSegmentSum 的反向传播算子，用于计算稀疏分段求和操作的梯度。 |
| [`sparse_slice`](index/sparse_slice) | 稀疏张量切片 |
| [`sparse_to_dense`](index/sparse_to_dense) | 将一个稀疏表示（Sparse Representation）转换为一个稠密张量。 |
| [`tensor_scatter_update`](index/tensor_scatter_update) | 稀疏更新算子，根据索引更新张量的指定元素或切片。它接受一个输入张量、索引张量和更新值张量，并输出更新后的张量。常用于局部修改、稀疏梯度更新或… |
| [`tf_scatter_add`](index/tf_scatter_add) | TfScatterAdd |
| [`top_k_top_p_sample`](index/top_k_top_p_sample) | 根据输入词频logits、topK/topP采样参数、随机采样权重分布q，进行topK-topP-sample采样计算，输出每个batch的… |
| [`top_k_top_p_sample_v2`](index/top_k_top_p_sample_v2) | 根据输入词频logits、topK/topP/minP采样参数、随机采样权重分布q，进行topK-topP-minP-sample采样计算。… |
| [`unique`](index/unique) | Unique |
| [`unique_consecutive`](index/unique_consecutive) | 去除每一个元素后的重复元素。当dim不为空时，去除对应维度上的每一个张量后的重复张量。 |
| [`unique_dim`](index/unique_dim) | 沿指定维度去重 |
| [`unique_with_counts_and_sorting`](index/unique_with_counts_and_sorting) | 去重并返回计数与排序索引 |
| [`unique_with_counts_ext2`](index/unique_with_counts_ext2) | UniqueWithCountsExt2 |
| [`unsorted_segment_max`](index/unsorted_segment_max) | 分段计算输入tensor的最大值。 |
| [`unsorted_segment_min`](index/unsorted_segment_min) | 分段计算输入tensor的最小值。 |
| [`unsorted_segment_prod`](index/unsorted_segment_prod) | UnsortedSegmentProd |
| [`unsorted_segment_sum`](index/unsorted_segment_sum) | UnsortedSegmentSum |
| [`where`](index/where) | Where |

### loss — 损失函数（44 个）

> 交叉熵、BCE、focal、CTC、NLL 等损失函数及其反向

| 算子 | 功能简介 |
|:---|:---|
| [`binary_cross_entropy`](loss/binary_cross_entropy) | 计算x和y的二元交叉熵。 |
| [`binary_cross_entropy_grad`](loss/binary_cross_entropy_grad) | 求二元交叉熵反向传播的梯度值。 |
| [`chamfer_distance`](loss/chamfer_distance) | 计算两组二维点集之间的倒角距离（Chamfer Distance）。对第一组中的每个点，在第二组中找到距它最近的点，输出该最近距离与最近点的… |
| [`chamfer_distance_grad`](loss/chamfer_distance_grad) | ChamferDistance（倒角距离）的反向算子，根据正向的输入对输出的贡献及初始梯度求出输入对应的梯度。 |
| [`cosine_embedding_loss`](loss/cosine_embedding_loss) | 计算两个输入张量的余弦嵌入损失。`x1` 和 `x2` 先按 ND 规则广播到共同 shape，固定按第 1 维（0-based `axis… |
| [`cross_entropy_loss`](loss/cross_entropy_loss) | 计算输入的交叉熵损失。 |
| [`cross_entropy_loss_grad`](loss/cross_entropy_loss_grad) | CrossEntropyLossGrad |
| [`cross_entropy_sum_exp_and_index_logit`](loss/cross_entropy_sum_exp_and_index_logit) | 面向vocab并行（Tensor Parallel）场景的CrossEntropy本地计算融合算子。对按vocab维切分后的TP rank本… |
| [`cross_v2`](loss/cross_v2) | 用于计算x1和x2张量在维度dim上的向量叉积。 |
| [`ctc_loss_v2`](loss/ctc_loss_v2) | 计算连接时序分类损失值。 |
| [`ctc_loss_v2_grad`](loss/ctc_loss_v2_grad) | 计算连接时序分类损失值的反向。 |
| [`ctc_loss_v3`](loss/ctc_loss_v3) | 计算连续（未分段）时间序列与目标序列之间的损失。 |
| [`ctc_loss_v3_grad`](loss/ctc_loss_v3_grad) | 计算连续（未分段）时间序列与目标序列之间的损失的反向。 |
| [`fused_cross_entropy_loss_with_max_sum`](loss/fused_cross_entropy_loss_with_max_sum) | 本算子是词汇表并行场景下交叉熵计算模块的一部分，解决超大规模词汇表下的显存和计算效率问题，当前部分为计算loss与softMax的结果。 |
| [`kl_div_loss_grad`](loss/kl_div_loss_grad) | KlDivLossGrad |
| [`kl_div_target_loss_grad`](loss/kl_div_target_loss_grad) | 进行[aclnnKlDiv](https://gitcode.com/cann/ops-math/blob/master/math/kl_d… |
| [`l1_loss_grad`](loss/l1_loss_grad) | 计算[aclnnL1Loss](lp_loss/docs/aclnnL1Loss.md)的反向传播。reduction指定损失函数的计… |
| [`l2_loss`](loss/l2_loss) | 计算输入x中所有元素平方和的一半，即L2正则化损失。输出y为标量。 |
| [`logit`](loss/logit) | Logit |
| [`logit_grad`](loss/logit_grad) | LogitGrad |
| [`lp_loss`](loss/lp_loss) | 计算输入self和目标target中每个元素之间的平均绝对误差（Mean Absolute Error，简称MAE）。reduction指定… |
| [`mse_loss`](loss/mse_loss) | 计算输入和目标中每个元素之间的均方误差。 |
| [`mse_loss_grad`](loss/mse_loss_grad) | 均方误差函数[aclnnMseLoss](mse_loss/docs/aclnnMseLoss.md)的反向传播。 |
| [`mse_loss_grad_v2`](loss/mse_loss_grad_v2) | MseLossV2Grad |
| [`mse_loss_v2`](loss/mse_loss_v2) | MseLossV2 |
| [`multilabel_margin_loss`](loss/multilabel_margin_loss) | 计算输入`x`（预测分数）与`target`（多标签下标）之间的多标签间隔损失（multilabel margin loss），并输出`is… |
| [`nll_loss`](loss/nll_loss) | NllLoss |
| [`nll_loss_grad`](loss/nll_loss_grad) | 负对数似然损失反向。 |
| [`poisson_nll_loss`](loss/poisson_nll_loss) | 计算泊松分布的负对数似然损失（Poisson negative log likelihood loss），常用于计数数据回归，对标PyTor… |
| [`sigmoid_cross_entropy_with_logits`](loss/sigmoid_cross_entropy_with_logits) | 计算输入logits与标签target之间的Sigmoid Cross Entropy损失。 |
| [`sigmoid_cross_entropy_with_logits_grad`](loss/sigmoid_cross_entropy_with_logits_grad) | Sigmoid与二元交叉熵（BCELoss）融合损失的反向梯度计算。将输入`predict`经`sigmoid`计算，与标签`target`… |
| [`sigmoid_cross_entropy_with_logits_grad_v2`](loss/sigmoid_cross_entropy_with_logits_grad_v2) | SigmoidCrossEntropyWithLogitsGradV2 |
| [`sigmoid_cross_entropy_with_logits_v2`](loss/sigmoid_cross_entropy_with_logits_v2) | 计算输入logits与标签target之间的BCELoss损失。 |
| [`sigmoid_focal_loss`](loss/sigmoid_focal_loss) | SigmoidFocalLoss面向目标检测等二分类或逐类别独立二分类训练场景，将logits的Sigmoid二元交叉熵、类别平衡因子和难样… |
| [`sigmoid_focal_loss_grad`](loss/sigmoid_focal_loss_grad) | SigmoidFocalLossGrad |
| [`smooth_l1_loss`](loss/smooth_l1_loss) | 计算预测值与标签值之间的平滑 L1 损失（element-wise，无 reduction）。 |
| [`smooth_l1_loss_grad`](loss/smooth_l1_loss_grad) | 计算SmoothL1Loss的反向传播梯度。reduction='none'，仅输出逐元素梯度；mean/sum归约由前向SmoothL1L… |
| [`smooth_l1_loss_grad_v2`](loss/smooth_l1_loss_grad_v2) | 计算[aclnnSmoothL1Loss](smooth_l1_loss_v2/docs/aclnnSmoothL1Loss.md) … |
| [`smooth_l1_loss_v2`](loss/smooth_l1_loss_v2) | 计算SmoothL1损失函数。 |
| [`soft_margin_loss`](loss/soft_margin_loss) | 计算输入self和目标target的二分类逻辑损失函数。 |
| [`soft_margin_loss_grad`](loss/soft_margin_loss_grad) | 求SoftMarginLoss反向传播的梯度值。 |
| [`softmax_focal_loss`](loss/softmax_focal_loss) | 计算多分类场景下的Softmax Focal Loss。Focal Loss在交叉熵的基础上引入调制因子$(1-p)^\gamma$，降低易… |
| [`softmax_focal_loss_grad`](loss/softmax_focal_loss_grad) | 计算SoftmaxFocalLoss的反向梯度。输入pred为已完成softmax的概率，输出对pred的梯度。 |
| [`sparse_softmax_cross_entropy_with_logits`](loss/sparse_softmax_cross_entropy_with_logits) | 计算稀疏类标签场景下的Softmax交叉熵损失，并同步输出反向传播所需的梯度。与稠密标签不同，labels直接给出每个样本的类别索引，无需进… |

### matmul — 矩阵乘（32 个）

> 通用矩阵乘、批量矩阵乘、量化矩阵乘及融合矩阵乘

| 算子 | 功能简介 |
|:---|:---|
| [`addmv`](matmul/addmv) | Addmv |
| [`batch_mat_mul_v3`](matmul/batch_mat_mul_v3) | 完成带batch的矩阵乘计算。 |
| [`batch_matmul_quant`](matmul/batch_matmul_quant) | BatchMatmulQuant |
| [`convert_weight_to_int4_pack`](matmul/convert_weight_to_int4_pack) | ConvertWeightToInt4Pack |
| [`dual_level_quant_batch_matmul`](matmul/dual_level_quant_batch_matmul) | 完成二级量化mxfp4的矩阵乘计算 |
| [`flat_quant`](matmul/flat_quant) | 该融合算子为输入矩阵x一次进行两次小矩阵乘法，即右乘输入矩阵kroneckerP2，左乘输入矩阵kroneckerP1，然后针对矩阵乘的结果… |
| [`fused_linear_cross_entropy_loss_grad`](matmul/fused_linear_cross_entropy_loss_grad) | 本算子是词汇表并行场景下交叉熵损失计算模块中的一部分，解决超大规模词汇表下的显存和计算效率问题，当前部分为梯度计算实现，用于计算叶子节点`i… |
| [`fused_linear_online_max_sum`](matmul/fused_linear_online_max_sum) | 功能等价Megatron的matmul与fused\_vocab\_parallel\_cross\_entropy的实现，支持vocabu… |
| [`fused_mat_mul`](matmul/fused_mat_mul) | 矩阵乘与通用向量计算融合。 |
| [`fused_quant_mat_mul`](matmul/fused_quant_mat_mul) | 完成量化矩阵乘和Gelu的融合计算。 |
| [`gemm`](matmul/gemm) | Gemm |
| [`gemm_v2`](matmul/gemm_v2) | 计算α乘以A与B的乘积，再与β和input C的乘积求和。 |
| [`gemm_v3`](matmul/gemm_v3) | 计算α乘以A与B的乘积，再与β和input C的乘积求和。 |
| [`mat_mul_v3`](matmul/mat_mul_v3) | 完成通用矩阵乘计算。 |
| [`matmul_compress`](matmul/matmul_compress) | MatMulCompress |
| [`matmul_emu_split_weight`](matmul/matmul_emu_split_weight) | 使用双路BF16 GEMM融合模拟FP32精度矩阵乘法。离线将FP32权重拆分为高位BF16与低位残差BF16，推理阶段执行两次BF16 G… |
| [`matmul_v2_compress_dequant`](matmul/matmul_v2_compress_dequant) | MatMulV2CompressDequant |
| [`mv`](matmul/mv) | Mv |
| [`quant_batch_matmul_inplace_add`](matmul/quant_batch_matmul_inplace_add) | 在micro-batch训练场景中，需要做micro-batch的梯度累计，会存在大量QuantBatchMatmul后接InplaceAd… |
| [`quant_batch_matmul_v3`](matmul/quant_batch_matmul_v3) | 完成量化的矩阵乘计算，最小支持输入维度为2维，最大支持输入维度为6维。 |
| [`quant_batch_matmul_v4`](matmul/quant_batch_matmul_v4) | 完成量化的矩阵乘计算。 |
| [`quant_matmul`](matmul/quant_matmul) | 完成量化的矩阵乘计算。 |
| [`quant_matmul_activation_quant`](matmul/quant_matmul_activation_quant) | 融合量化的矩阵乘、激活以及动态量化，当前支持激活为gelu、MX [量化模式](docs/zh/context/quant_mo… |
| [`quant_matmul_dequant`](matmul/quant_matmul_dequant) | QuantMatmulDequant |
| [`quant_matmul_reduce_sum`](matmul/quant_matmul_reduce_sum) | 完成量化的分组矩阵计算，然后所有组的矩阵计算结果相加后输出 |
| [`rotate_quant`](matmul/rotate_quant) | 对张量x进行旋转变换，然后执行可选的clamp操作，最后执行对称动态量化（目的数据类型为int8或者quint4x2）或者MX量化（目的数据… |
| [`sparse4to2quant_matmul`](matmul/sparse4to2quant_matmul) | 完成稀疏4:2量化的矩阵乘计算。 |
| [`sparse_tensor_dense_mat_mul`](matmul/sparse_tensor_dense_mat_mul) | 稀疏矩阵乘法，将由x1\_indices、x1\_values、x1\_shape表示的稀疏矩阵x1乘以稠密矩阵x2，得到结果矩阵y。要求x… |
| [`transpose_batch_mat_mul`](matmul/transpose_batch_mat_mul) | 完成张量x1与张量x2的矩阵乘计算。仅支持三维的Tensor传入。Tensor支持转置，转置序列根据传入的序列进行变更。permX1代表张量… |
| [`transpose_quant_batch_mat_mul`](matmul/transpose_quant_batch_mat_mul) | 完成张量x1与张量x2量化的矩阵乘计算，支持K-C、MX[量化模式](docs/zh/context/quant_mode_in… |
| [`weight_quant_batch_matmul`](matmul/weight_quant_batch_matmul) | 完成一个输入为伪量化场景的矩阵乘计算，并可以实现对于输出的量化计算。 |
| [`weight_quant_batch_matmul_v2`](matmul/weight_quant_batch_matmul_v2) | WeightQuantBatchMatmulV2 |

### norm — 归一化（87 个）

> LayerNorm/RMSNorm/BatchNorm/GroupNorm/InstanceNorm 及融合变体

| 算子 | 功能简介 |
|:---|:---|
| [`ada_layer_norm`](norm/ada_layer_norm) | AdaLayerNorm算子将LayerNorm和下游的Add、Mul融合起来，通过自适应参数scale和shift来调整归一化过程。 |
| [`ada_layer_norm_grad`](norm/ada_layer_norm_grad) | [AdaLayerNormV2](ada_layer_norm_v2/README.md)的反向传播。用于计算输入张量的梯度，以便在反… |
| [`ada_layer_norm_quant`](norm/ada_layer_norm_quant) | AdaLayerNormQuant算子将AdaLayerNorm和下游的量化（目前仅支持DynamicQuant）融合起来。该算子主要是用于… |
| [`ada_layer_norm_v2`](norm/ada_layer_norm_v2) | AdaLayerNormV2算子将LayerNorm和下游的Add、Mul融合起来，通过自适应参数scale和shift来调整归一化过程。相… |
| [`add_layer_norm`](norm/add_layer_norm) | 实现AddLayerNorm功能。 |
| [`add_layer_norm_grad`](norm/add_layer_norm_grad) | LayerNorm是一种归一化方法，可以将网络层输入数据归一化为均值为0、方差为1的分布。LayerNormGrad算子是深度学习中用于反向… |
| [`add_layer_norm_quant`](norm/add_layer_norm_quant) | LayerNorm算子是大模型常用的归一化操作。AddLayerNormQuant算子将LayerNorm前的Add算子和LayerNorm… |
| [`add_layer_norm_quant_v2`](norm/add_layer_norm_quant_v2) | LayerNorm算子是大模型常用的归一化操作。AddLayerNormQuantV2算子将LayerNorm前的Add算子和LayerNo… |
| [`add_rms_norm`](norm/add_rms_norm) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。AddRmsNorm算子将RmsNorm前的… |
| [`add_rms_norm_cast`](norm/add_rms_norm_cast) | RmsNorm算子是大模型常用的归一化操作，AddRmsNormCast算子将AddRmsNorm后的Cast算子融合起来，减少搬入搬出操作… |
| [`add_rms_norm_dynamic_mx_quant`](norm/add_rms_norm_dynamic_mx_quant) | 将Add算子、RmsNorm归一化（相比LayerNorm算子去掉了减去均值的部分）与DynamicMxQuant动态MX量化融合为一次计算… |
| [`add_rms_norm_dynamic_quant`](norm/add_rms_norm_dynamic_quant) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicQuant算子则是为输入张量进… |
| [`add_rms_norm_dynamic_quant_v2`](norm/add_rms_norm_dynamic_quant_v2) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicQuant算子则是为输入张量进… |
| [`add_rms_norm_quant`](norm/add_rms_norm_quant) | RmsNorm是大模型常用的标准化操作，相比LayerNorm，其去掉了减去均值的部分。AddRmsNormQuant算子将RmsNorm前… |
| [`add_rms_norm_quant_v2`](norm/add_rms_norm_quant_v2) | RmsNorm是大模型常用的标准化操作，相比LayerNorm，其去掉了减去均值的部分。AddRmsNormQuant算子将RmsNorm前… |
| [`batch_norm`](norm/batch_norm) | 对一个批次的数据做正则化处理，正则化之后生成的数据的统计结果为0均值、1标准差。 |
| [`batch_norm3_d`](norm/batch_norm3_d) | BatchNorm3D |
| [`batch_norm3_d_grad`](norm/batch_norm3_d_grad) | BatchNorm3DGrad |
| [`batch_norm_elemt`](norm/batch_norm_elemt) | BatchNormElemt |
| [`batch_norm_ext2`](norm/batch_norm_ext2) | 对4D输入张量按通道维做批量归一化（Batch Normalization）。 |
| [`batch_norm_grad`](norm/batch_norm_grad) | BatchNorm 反向梯度计算 |
| [`batch_norm_grad_ext2`](norm/batch_norm_grad_ext2) | BatchNormGradExt2 |
| [`batch_norm_grad_v3`](norm/batch_norm_grad_v3) | BatchNormGradV3 |
| [`batch_norm_v3`](norm/batch_norm_v3) | 对一个批次的数据做正则化处理，正则化之后生成的数据的统计结果为0均值、1标准差。 |
| [`bn3_d_training_reduce_grad`](norm/bn3_d_training_reduce_grad) | BN3DTrainingReduceGrad是3D Batch Normalization（BN3D，对5D张量按通道归一化）训练反向传播的… |
| [`bn3_d_training_update`](norm/bn3_d_training_update) | BN3DTrainingUpdate算子用于3D BatchNorm训练流程中的"更新"环节。算子接收前驱 |
| [`bn3d_training_reduce`](norm/bn3d_training_reduce) | BN3DTrainingReduce用于三维Batch Normalization（批归一化）训练前向的规约阶段，与BN3DTraining… |
| [`bn_infer`](norm/bn_infer) | 在推理场景下，使用给定的均值`mean`和方差`variance`对输入`x`进行批归一化，得到输出`y`。 |
| [`bn_infer_grad`](norm/bn_infer_grad) | 计算Batch Normalization推理模式下输入的反向梯度。 |
| [`bn_inference`](norm/bn_inference) | 对输入特征图执行推理态批归一化，输出`y`的shape、数据类型和数据格式均与`x`一致。 |
| [`bn_training_reduce`](norm/bn_training_reduce) | 保留输入的C轴并归约其余所有轴，输出每个通道的元素和与平方和。Ascend 950 支持 |
| [`bn_training_reduce_grad`](norm/bn_training_reduce_grad) | 批归一化训练反向的reduce-grad阶段（Batch Normalization Training Reduce Grad）。给定上层梯… |
| [`bn_training_update_grad`](norm/bn_training_update_grad) | 批归一化训练反向的update-grad阶段（Batch Normalization Training Update Grad）。给定上游梯… |
| [`bn_training_update_v2`](norm/bn_training_update_v2) | 批归一化训练前向的update阶段（Batch Normalization Training Update V2）。给定BNTraining… |
| [`bn_training_update_v3`](norm/bn_training_update_v3) | 批归一化训练前向的update阶段（Batch Normalization Training Update V3）。给定BNTraining… |
| [`centralization`](norm/centralization) | 计算输入张量在指定轴上的均值，并从输入对应元素中逐元素减去。 |
| [`deep_norm`](norm/deep_norm) | 对输入张量x的元素进行深度归一化，通过计算其均值和标准差，将每个元素标准化为具有零均值和单位方差的输出张量。 |
| [`deep_norm_grad`](norm/deep_norm_grad) | [DeepNorm](deep_norm/README.md)的反向传播，完成张量x、张量gx、张量gamma的梯度计算，以及张量dy… |
| [`dua_quantize_add_layer_norm`](norm/dua_quantize_add_layer_norm) | DuaQuantizeAddLayerNorm是一个复杂的计算，结合了量化、加法和层归一化（Layer Normalization）的功能。 |
| [`euclidean_norm`](norm/euclidean_norm) | EuclideanNorm |
| [`gemma_rms_norm`](norm/gemma_rms_norm) | GemmaRmsNorm算子是大模型常用的归一化操作，相比RmsNorm算子，在计算时对gamma执行了+1操作。 |
| [`group_norm`](norm/group_norm) | GroupNorm将输入`x`的通道轴划分为`num_groups`组，对每个样本、每个组独立计算总体均值和总体方差。 |
| [`group_norm_grad`](norm/group_norm_grad) | GroupNorm用于计算输入张量的组归一化结果，均值，标准差的倒数，该算子是对GroupNorm的反向计算。用于计算输入张量的梯度，以便在… |
| [`group_norm_silu`](norm/group_norm_silu) | 计算输入self的组归一化结果out，均值meanOut，标准差的倒数rstdOut，以及silu的输出。 |
| [`group_norm_silu_quant`](norm/group_norm_silu_quant) | 计算输入self的组归一化，输出均值meanOut，标准差的倒数rstdOut，以及对silu的输出结果进行量化的结果out。 |
| [`group_norm_swish`](norm/group_norm_swish) | 计算输入x的组归一化结果out，均值meanOut，标准差的倒数rstdOut，以及Swish的输出。 |
| [`group_norm_swish_grad`](norm/group_norm_swish_grad) | [aclnnGroupNormSwish](norm/group_norm_swish/docs/aclnnGroupNormS… |
| [`group_norm_v2`](norm/group_norm_v2) | 计算输入x的组归一化结果out，均值meanOut，以及标准差的倒数rstdOut。 |
| [`in_infer_v2`](norm/in_infer_v2) | 根据外部提供的均值和方差执行实例归一化推理，并可选进行缩放和平移； |
| [`in_training_reduce_grad`](norm/in_training_reduce_grad) | 实现 Instance Normalization 训练反向梯度计算。在深度学习训练中，前向阶段计算 normalization 的方差和均… |
| [`in_training_reduce_v2`](norm/in_training_reduce_v2) | 作为实例归一化（Instance Normalization）训练前向的规约阶段， |
| [`in_training_update_grad`](norm/in_training_update_grad) | InstanceNorm训练反向传播的第一阶段（对空间维归约、保留per-(N, C)的部分和）。先用输入的`mean`/`variance… |
| [`inplace_add_layer_norm`](norm/inplace_add_layer_norm) | 是一种结合了原位加法和层归一化的算法。输出参数`x1`（对应公式中的`y`）、`x2`（对应公式中的`x`）复用了输入参数`x1`、`x2`… |
| [`inplace_add_rms_norm`](norm/inplace_add_rms_norm) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。AddRmsNorm算子将RmsNorm前的… |
| [`instance_norm`](norm/instance_norm) | 用于执行Instance Normalization（实例归一化）操作。与[BatchNorm](batch_norm_v3/READ… |
| [`instance_norm_grad`](norm/instance_norm_grad) | Instance Normalization的反向传播。给定上游梯度`dy`与前向的`x`、`variance`、`mean`、`gamma… |
| [`instance_norm_v3`](norm/instance_norm_v3) | InstanceNormV3 |
| [`l2_normalize_grad`](norm/l2_normalize_grad) | 前向L2Normalize（`y = x/max(sqrt(sum(x^2, dim)), eps)`）的反向算子。三输入`x`（前向输入）… |
| [`layer_norm`](norm/layer_norm) | LayerNorm |
| [`layer_norm_grad`](norm/layer_norm_grad) | LayerNorm的反向传播。用于计算输入张量的梯度，以便在反向传播过程中更新模型参数。 |
| [`layer_norm_grad_v3`](norm/layer_norm_grad_v3) | [LayerNormV4](layer_norm_v4/README.md)的反向传播。用于计算输入张量的梯度，以便在反向传播过程中更… |
| [`layer_norm_quant`](norm/layer_norm_quant) | LayerNorm算子是大模型常用的归一化操作。LayerNormQuant算子将LayerNorm归一化输出和下游的量化算子融合起来，减少… |
| [`layer_norm_v3`](norm/layer_norm_v3) | LayerNormV3 |
| [`layer_norm_v4`](norm/layer_norm_v4) | LayerNormV4 |
| [`lp_norm_update`](norm/lp_norm_update) | 计算 Lp 范数的"开 p 次根"步骤。输入 x 为 LpNormReduce 的输出（即 $\sum |
| [`lp_norm_update_v2`](norm/lp_norm_update_v2) | LpNormUpdateV2是Lp范数两步计算的"更新"（Update）阶段算子。接收LpNormReduceV2的归约结果`x = Σ |
| [`lp_norm_v2`](norm/lp_norm_v2) | 返回给定张量的矩阵范数或者向量范数。 |
| [`masked_softmax_with_rel_pos_bias`](norm/masked_softmax_with_rel_pos_bias) | 替换在swinTransformer中使用window attention计算softmax的部分。 |
| [`multi_add_rms_norm_dynamic_quant`](norm/multi_add_rms_norm_dynamic_quant) | RmsNorm算子是大模型常用的归一化操作。DynamicQuant算子则是为输入张量进行对称动态量化的算子。MultiAddRmsNorm… |
| [`mvn_v2`](norm/mvn_v2) | 对ND输入张量沿指定axes计算均值与标准差，执行均值方差归一化，使输出在规约轴上均值为0、方差近似为1。 |
| [`quantize_add_layer_norm`](norm/quantize_add_layer_norm) | 是一种结合了量化、加法和层归一化的操作。依次完成以下操作： |
| [`quantized_batch_norm`](norm/quantized_batch_norm) | 将输入Tensor执行一个反量化的计算，再根据输入的weight、bias、epsilon执行归一化，最后根据输入的outputScale以… |
| [`renorm`](norm/renorm) | 返回一个张量，其中输入张量self沿维度dim的每个子张量都经过归一化，使得子张量的p范数低于maxnorm值。 |
| [`rms_norm`](norm/rms_norm) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。 |
| [`rms_norm_dynamic_mx_quant`](norm/rms_norm_dynamic_mx_quant) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicMxQuant算子则是在尾轴上… |
| [`rms_norm_dynamic_quant`](norm/rms_norm_dynamic_quant) | RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicQuant算子则是为输入张量进… |
| [`rms_norm_grad`](norm/rms_norm_grad) | [RmsNorm](rms_norm/README.md)的反向计算。用于计算RmsNorm的梯度，即在反向传播过程中计算输入张量的梯… |
| [`rms_norm_grad_quant`](norm/rms_norm_grad_quant) | RmsNormGrad是用于计算RmsNorm的梯度，即在反向传播过程中计算输入张量的梯度的算子。RmsNormGradQuant算子将Rm… |
| [`rms_norm_quant`](norm/rms_norm_quant) | RmsNorm算子是大模型常用的标准化操作，相比LayerNorm算子，其去掉了减去均值的部分。RmsNormQuant算子将RmsNorm… |
| [`rms_norm_quant_v2`](norm/rms_norm_quant_v2) | RmsNorm算子是大模型常用的标准化操作，相比LayerNorm算子，其去掉了减去均值的部分。RmsNormQuantV2算子将RmsNo… |
| [`rms_norm_quant_v3`](norm/rms_norm_quant_v3) | RmsNorm算子是大模型常用的标准化操作，相比LayerNorm算子，其去掉了减去均值的部分。RmsNormQuantV3算子将RmsNo… |
| [`sync_batch_norm_backward_elemt`](norm/sync_batch_norm_backward_elemt) | SyncBatchNormBackwardElemt算子用于计算输入张量的元素级梯度，以便在反向传播过程中更新模型参数。 |
| [`sync_batch_norm_backward_reduce`](norm/sync_batch_norm_backward_reduce) | SyncBatchNormBackwardReduce用于反向传播过程中计算BatchNorm操作的所需的权重梯度gradWeight和中间… |
| [`sync_batch_norm_gather_stats`](norm/sync_batch_norm_gather_stats) | SyncBatchNormGatherStats算子用于收集所有device的均值和方差，更新全局的均值和方差。 |
| [`sync_batch_norm_gather_stats_fused`](norm/sync_batch_norm_gather_stats_fused) | SyncBatchNormGatherStatsFused算子用于计算在BatchNormTraining过程中的全局的均值和全局标准差倒数… |
| [`sync_batch_norm_gather_stats_with_counts`](norm/sync_batch_norm_gather_stats_with_counts) | SyncBatchNormGatherStatsWithCounts |
| [`sync_bn_training_update`](norm/sync_bn_training_update) | SyncBNTrainingUpdate算子用于更新在BatchNormTraining过程中的全局的均值。 |

### optim — 优化器（65 个）

> Adam/Ada*/FTRL/Momentum/LAMB/SGD 等优化器 apply 类算子

| 算子 | 功能简介 |
|:---|:---|
| [`adam_apply_one`](optim/adam_apply_one) | 对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。 |
| [`adam_apply_one_assign`](optim/adam_apply_one_assign) | 执行Adam优化器的一次参数更新，10输入3输出，支持broadcast。输出端口名 input1、input2、input3 与输入同名（… |
| [`adam_apply_one_with_decay`](optim/adam_apply_one_with_decay) | 对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。 |
| [`adam_apply_one_with_decay_assign`](optim/adam_apply_one_with_decay_assign) | 对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。 |
| [`advance_step`](optim/advance_step) | AdvanceStep |
| [`apply_adadelta`](optim/apply_adadelta) | ApplyAdadelta |
| [`apply_adagrad`](optim/apply_adagrad) | ApplyAdagrad是自适应梯度算法的核心更新操作，主要用于在优化器（如随机梯度下降）中更新模型参数。 |
| [`apply_adagrad_d`](optim/apply_adagrad_d) | ApplyAdagrad是自适应梯度算法的核心更新操作，主要用于在优化器（如随机梯度下降）中更新模型参数。 |
| [`apply_adam`](optim/apply_adam) | 根据Adam算法更新变量"var"。 |
| [`apply_adam_d`](optim/apply_adam_d) | 根据Adam算法更新变量"var"。此算子与ApplyAdam计算逻辑相同，但额外输出更新后的m和v。 |
| [`apply_adam_v2`](optim/apply_adam_v2) | 实现 Adam 优化器的参数更新，支持标准 Adam 和 mBART Adam 两种模式，可选梯度裁剪，用于深度学习训练中反向传播后的参数更… |
| [`apply_adam_w`](optim/apply_adam_w) | 实现adamW优化器功能。 |
| [`apply_adam_w_quant`](optim/apply_adam_w_quant) | aclnnApplyAdamWQuant |
| [`apply_adam_w_v2`](optim/apply_adam_w_v2) | ApplyAdamWV2 |
| [`apply_adamax`](optim/apply_adamax) | ApplyAdaMax |
| [`apply_came_part1`](optim/apply_came_part1) | 计算CAME（Confidence-guided Adaptive Memory Efficient）优化器第一阶段的平方梯度归约值。 |
| [`apply_came_part2`](optim/apply_came_part2) | CAME（Confidence-guided Adaptive Memory Efficient Stochastic Optimizer，… |
| [`apply_came_part3`](optim/apply_came_part3) | ApplyCamePart3 |
| [`apply_came_part4`](optim/apply_came_part4) | ApplyCamePart4 |
| [`apply_centered_rms_prop`](optim/apply_centered_rms_prop) | 实现带"中心化"修正的RMSProp优化器更新步骤，用于深度学习训练阶段的模型参数更新。在标准RMSProp基础上，额外维护一阶梯度的指数移… |
| [`apply_ftrl`](optim/apply_ftrl) | 根据Ftrl-proximal方案更新变量"var"。 |
| [`apply_ftrl_v2`](optim/apply_ftrl_v2) | ApplyFtrlV2 |
| [`apply_fused_ema_adam`](optim/apply_fused_ema_adam) | ApplyFusedEmaAdam |
| [`apply_gradient_descent`](optim/apply_gradient_descent) | 用于在梯度下降训练过程中更新模型参数。 |
| [`apply_keras_momentum`](optim/apply_keras_momentum) | ApplyKerasMomentum |
| [`apply_momentum`](optim/apply_momentum) | 根据动量方案更新变量"var"。若设置use_nesterov=True，则使用Nesterov动量。 |
| [`apply_proximal_adagrad`](optim/apply_proximal_adagrad) | ApplyProximalAdagrad是结合Adagrad自适应学习率与FOBOS（Forward-Backward Splitting）… |
| [`apply_proximal_gradient_descent`](optim/apply_proximal_gradient_descent) | 完成带L1/L2正则的近端梯度下降（Proximal Gradient Descent）一步更新。给定待更新权重var、学习率alpha、L… |
| [`apply_rms_prop`](optim/apply_rms_prop) | ApplyRMSProp |
| [`fused_adam`](optim/fused_adam) | FusedAdam |
| [`fused_adamw`](optim/fused_adamw) | FusedAdamw |
| [`fused_mul_apply_keras_momentum`](optim/fused_mul_apply_keras_momentum) | Keras风格Momentum SGD优化器的融合算子。先融合一次梯度乘法得到梯度，再按Momentum SGD公式原地（in-place）… |
| [`fused_mul_apply_momentum`](optim/fused_mul_apply_momentum) | 实现 SGD with Momentum 优化器的参数更新，融合梯度乘法（`grad = x1 * x2`），用于深度学习训练中反向传播后的… |
| [`fused_mul_apply_momentum_extern`](optim/fused_mul_apply_momentum_extern) | FusedMulApplyMomentumExtern |
| [`fused_sgd`](optim/fused_sgd) | FusedSgd |
| [`inplace_apply_ada_max`](optim/inplace_apply_ada_max) | InplaceApplyAdaMax |
| [`inplace_apply_adadelta`](optim/inplace_apply_adadelta) | 执行Adadelta优化器的单步参数更新（三显式inplace输出）。根据当前梯度、梯度平方累积accum和更新量平方累积accum_upd… |
| [`inplace_apply_adagrad_da`](optim/inplace_apply_adagrad_da) | InplaceApplyAdagradDA |
| [`inplace_apply_adagrad_v2`](optim/inplace_apply_adagrad_v2) | InplaceApplyAdagradV2 |
| [`inplace_apply_adam_with_amsgrad`](optim/inplace_apply_adam_with_amsgrad) | InplaceApplyAdamWithAmsgrad |
| [`inplace_apply_add_sign`](optim/inplace_apply_add_sign) | InplaceApplyAddSign |
| [`inplace_apply_centered_rms_prop`](optim/inplace_apply_centered_rms_prop) | 实现Centered RMSProp优化器的参数更新。在模型训练过程中，根据当前梯度、学习率和衰减系数，原地更新模型参数`var`、梯度一阶… |
| [`inplace_apply_ftrl`](optim/inplace_apply_ftrl) | InplaceApplyFtrl |
| [`inplace_apply_ftrl_v2`](optim/inplace_apply_ftrl_v2) | InplaceApplyFtrlV2 |
| [`inplace_apply_keras_momentum`](optim/inplace_apply_keras_momentum) | 执行Keras Momentum优化器的单步参数更新。根据动量系数 momentum、学习率 lr 和梯度 grad 更新动量累积量 acc… |
| [`inplace_apply_momentum`](optim/inplace_apply_momentum) | 根据动量方案更新变量"var"。若设置use_nesterov=True，则使用Nesterov动量。 |
| [`inplace_apply_power_sign`](optim/inplace_apply_power_sign) | InplaceApplyPowerSign |
| [`inplace_apply_proximal_adagrad`](optim/inplace_apply_proximal_adagrad) | InplaceApplyProximalAdagrad是结合Adagrad自适应学习率与FOBOS（Forward-Backward Spl… |
| [`inplace_apply_proximal_gradient_descent`](optim/inplace_apply_proximal_gradient_descent) | InplaceApplyProximalGradientDescent |
| [`inplace_apply_rms_prop`](optim/inplace_apply_rms_prop) | InplaceApplyRMSProp |
| [`lamb_apply_optimizer_assign`](optim/lamb_apply_optimizer_assign) | 对模型中的一个参数完成LAMB优化器的Adam矩更新与偏差校正后的update计算（含可选权重衰减），并原地更新一阶矩inputm与二阶矩i… |
| [`lamb_apply_weight_assign`](optim/lamb_apply_weight_assign) | 完成LAMB优化器的信任比(trust ratio)权重更新：依据权重范数input0与梯度范数input1计算信任比，再用学习率input… |
| [`lamb_next_m_v`](optim/lamb_next_m_v) | BERT LAMB优化器图融合算子：基于上游已算好的中间量（g^2、一/二阶矩、偏差校正分母等），完成Adam矩更新与偏差校正后的updat… |
| [`lamb_next_m_v_with_decay`](optim/lamb_next_m_v_with_decay) | BERT LAMB优化器图融合算子（含权重衰减）：与LambNextMV相同，但y4额外加上权重衰减项input_mul4*mul4_x。 |
| [`lamb_next_right`](optim/lamb_next_right) | BERT LAMB优化器图融合算子：计算二阶矩next_v及其偏差校正后的分母sqrt(v_unbiased)+epsilon。 |
| [`lamb_update_with_lr`](optim/lamb_update_with_lr) | BERT LAMB优化器图融合算子（信任比权重更新，含裁剪）：计算信任比并用minimum_y/greater_y做上下界裁剪后更新参数in… |
| [`lamb_update_with_lr_v2`](optim/lamb_update_with_lr_v2) | BERT LAMB优化器图融合算子（信任比权重更新，无裁剪）：以阈值greater_y与回退值select_e计算信任比，再用学习率x3更新… |
| [`lars_v2_update`](optim/lars_v2_update) | LARS-V2 优化器梯度更新，根据权重的 L2 范数自适应调整梯度的信任系数，用于大 batch 训练场景。 |
| [`sgd`](optim/sgd) | 按照带动量的随机梯度下降（Stochastic Gradient Descent，SGD）算法更新权重， |
| [`sparse_apply_adadelta`](optim/sparse_apply_adadelta) | SparseApplyAdadelta是AdaDelta优化算法的稀疏版本，用于在训练过程中对Embedding等稀疏参数进行自适应学习率更… |
| [`sparse_apply_adagrad_v2`](optim/sparse_apply_adagrad_v2) | SparseApplyAdagradV2是稀疏版本的AdagradV2优化器算子，根据稀疏梯度和索引向量原地更新参数变量和累加器。 |
| [`sparse_apply_ftrl`](optim/sparse_apply_ftrl) | SparseApplyFtrl是FTRL-Proximal（Follow The Regularized Leader）优化器的稀疏更新算子… |
| [`sparse_apply_ftrl_v2`](optim/sparse_apply_ftrl_v2) | SparseApplyFtrlV2 |
| [`sparse_apply_proximal_adagrad`](optim/sparse_apply_proximal_adagrad) | SparseApplyProximalAdagrad |
| [`sparse_apply_rms_prop`](optim/sparse_apply_rms_prop) | SparseApplyRMSProp |

### pooling — 池化（36 个）

> 平均池化、最大池化、自适应池化、ROI/PSROI 池化

| 算子 | 功能简介 |
|:---|:---|
| [`adaptive_avg_pool2d`](pooling/adaptive_avg_pool2d) | 在指定二维输出shape信息的情况下，完成输入张量的2D自适应平均池化计算。 |
| [`adaptive_avg_pool2d_grad`](pooling/adaptive_avg_pool2d_grad) | AdaptiveAvgPool2d的反向计算。 |
| [`adaptive_avg_pool3d`](pooling/adaptive_avg_pool3d) | 在指定三维输出shape信息的情况下，完成输入张量的3D自适应平均池化计算。 |
| [`adaptive_avg_pool3d_grad`](pooling/adaptive_avg_pool3d_grad) | AdaptiveAvgPool3d的反向计算。 |
| [`adaptive_max_pool2d`](pooling/adaptive_max_pool2d) | 根据输入的output_size计算每次kernel的大小，对输入x进行3维最大池化操作，输出池化后的值y和索引indices。 |
| [`adaptive_max_pool3d`](pooling/adaptive_max_pool3d) | 根据输入的output_size计算每次kernel的大小，对输入x进行3维最大池化操作，输出池化后的值y和索引indices。 |
| [`adaptive_max_pool3d_grad`](pooling/adaptive_max_pool3d_grad) | 正向自适应最大池化的反向传播，将梯度回填到每个自适应窗口最大值的坐标处，相同坐标处累加。 |
| [`avg_pool`](pooling/avg_pool) | 对输入Tensor进行窗口为$kH * kW$、步长为$sH * sW$的二维平均池化操作，其中$k$为kernelSize，表示池化窗口的… |
| [`avg_pool1_d`](pooling/avg_pool1_d) | 对输入tensor的最后一维做一维平均池化（1D average pooling），支持不对称padding、ceil_mode输出长度修正… |
| [`avg_pool1d_avg_matrix`](pooling/avg_pool1d_avg_matrix) | 为1DAvgPool反向传播场景生成平均矩阵权重。 |
| [`avg_pool3_d`](pooling/avg_pool3_d) | 对输入Tensor进行窗口为$kD * kH * kW$、步长为$sD * sH * sW$的三维平均池化操作，其中$k$为kernelSi… |
| [`avg_pool3_d_grad`](pooling/avg_pool3_d_grad) | 三维平均池化的反向传播，计算三维平均池化正向传播的输入梯度。 |
| [`avg_pool_grad`](pooling/avg_pool_grad) | 平均池化反向梯度计算 |
| [`avg_pool_update`](pooling/avg_pool_update) | 计算平均池化的更新值。将求和池化结果除以池化窗口实际覆盖的有效元素个数，得到平均值。x1为求和池化输出，x2为原始输入feature map… |
| [`avg_pool_v2`](pooling/avg_pool_v2) | 对输入Tensor进行窗口为$kH * kW$、步长为$sH * sW$的二维平均池化操作，其中$k$为kernelSize，表示池化窗口的… |
| [`avg_pool_v2_grad`](pooling/avg_pool_v2_grad) | AvgPoolV2Grad |
| [`dilation2_d`](pooling/dilation2_d) | 形态学膨胀（Morphological Dilation）操作的二维实现。对输入图像的每个通道独立执行滑窗操作：在每个窗口位置，取输入值与滤… |
| [`global_lp_pool`](pooling/global_lp_pool) | 对输入张量的空间维度进行全局Lp池化计算，公式为`y = (sum( |
| [`max_pool3_d`](pooling/max_pool3_d) | MaxPool3D |
| [`max_pool3d_grad`](pooling/max_pool3d_grad) | MaxPool3DGrad |
| [`max_pool3d_grad_with_argmax`](pooling/max_pool3d_grad_with_argmax) | MaxPool3DGradWithArgmax |
| [`max_pool3d_with_argmax_v2`](pooling/max_pool3d_with_argmax_v2) | 对于输入信号的输入通道，提供3维最大池化（Max pooling）操作，输出池化后的值y和索引argmax。 |
| [`max_pool_3d_grad_grad`](pooling/max_pool_3d_grad_grad) | MaxPool3DGradGrad计算三维最大池化一次反向传播对其上游梯度的梯度。算子按D→H→W顺序扫描每个池化窗口中的有效输入位置；存在… |
| [`max_pool_ext2`](pooling/max_pool_ext2) | MaxPoolExt2 |
| [`max_pool_grad`](pooling/max_pool_grad) | MaxPoolGrad |
| [`max_pool_grad_grad_with_argmax`](pooling/max_pool_grad_grad_with_argmax) | 最大池化（MaxPool）的二阶梯度反向传播算子。固定局部索引模式（include_batch_in_index=false），根据`arg… |
| [`max_pool_grad_with_argmax`](pooling/max_pool_grad_with_argmax) | 正向最大池化MaxPoolWithArgmax的反向梯度计算。 |
| [`max_pool_grad_with_argmax_v3`](pooling/max_pool_grad_with_argmax_v3) | 正向最大池化MaxPoolGradWithArgmaxV3的反向。 |
| [`max_pool_v2`](pooling/max_pool_v2) | MaxPoolV2 |
| [`max_pool_v3`](pooling/max_pool_v3) | MaxPoolV3 |
| [`max_pool_v3_grad`](pooling/max_pool_v3_grad) | MaxPoolV3Grad是MaxPoolV3（最大池化）算子的反向传播（梯度计算）算子，用于在神经网络训练过程中将损失函数对池化输出的梯度… |
| [`max_pool_with_argmax`](pooling/max_pool_with_argmax) | MaxPoolWithArgmax |
| [`max_pool_with_argmax_v3`](pooling/max_pool_with_argmax_v3) | 对于输入数据计算2维最大池化操作。 |
| [`psroi_pooling_grad_v2_d`](pooling/psroi_pooling_grad_v2_d) | PSROIPoolingGradV2D |
| [`psroi_pooling_v2`](pooling/psroi_pooling_v2) | PSROIPoolingV2 |
| [`roi_pooling`](pooling/roi_pooling) | 对输入特征图按ROI（Region of Interest）区域进行最大池化，输出固定尺寸的池化结果，用于目标检测等任务。 |

### quant — 量化（47 个）

> 量化/反量化、伪量化、动态量化、MX 块量化等

| 算子 | 功能简介 |
|:---|:---|
| [`act_ulq_clamp_max_grad`](quant/act_ulq_clamp_max_grad) | 用于ULQ（Ultra-Low-bit Quantization，超低比特量化）量化感知训练中，计算clamp上界截断的反向梯度。该算子对输… |
| [`act_ulq_clamp_min_grad`](quant/act_ulq_clamp_min_grad) | 用于ULQ（Ultra-Low-bit Quantization，超低比特量化）量化感知训练中，计算clamp下界截断的反向梯度。该算子对输… |
| [`acts_ulq`](quant/acts_ulq) | ActsUlq（Activations Universal Linear Quantization）实现均匀线性量化模拟（Fake Quan… |
| [`acts_ulq_input_grad`](quant/acts_ulq_input_grad) | ActsULQInputGrad是ActsULQ（Activations Universal Linear Quantization，均匀线… |
| [`anti_mx_quant`](quant/anti_mx_quant) | 将调用`DynamicMxQuant`量化得到的FLOAT4/FLOAT8的Tensor反量化为FLOAT16/BFLOAT16/FLOAT… |
| [`ascend_anti_quant`](quant/ascend_anti_quant) | 根据属性`scale`和`offset`对输入`x`进行反量化（per-tensor标量反量化）。 |
| [`ascend_anti_quant_v2`](quant/ascend_anti_quant_v2) | 根据输入的scale和offset对输入x进行反量化。 |
| [`ascend_dequant`](quant/ascend_dequant) | AscendDequant |
| [`ascend_quant`](quant/ascend_quant) | 对输入x进行量化操作，且scale和offset的size需要是x的最后一维或1。 |
| [`ascend_quant_v2`](quant/ascend_quant_v2) | 对输入x进行量化操作，支持设置axis以指定scale和offset对应的轴，scale和offset的shape需要满足和axis指定x的… |
| [`ascend_requant`](quant/ascend_requant) | AscendRequant |
| [`dequant_bias`](quant/dequant_bias) | 对输入x反量化操作，将输入的int32的数据转化为FLOAT16/BFLOAT16输出。 |
| [`dequant_situ_quant`](quant/dequant_situ_quant) | 在Situ激活函数前后添加dequant和quant操作，实现x的DequantSituQuant计算。 |
| [`dequant_swiglu_quant`](quant/dequant_swiglu_quant) | 在Swish门控线性单元激活函数前后添加dequant和quant操作，实现x的DequantSwigluQuant计算。 |
| [`dequantize`](quant/dequantize) | 对量化后的整数张量进行反量化，将其转换回浮点数。 |
| [`dynamic_block_mx_quant`](quant/dynamic_block_mx_quant) | 对输入变量，以数据块（32\*32）为基本块进行MX量化转换为目的数据类型。在每个基本块中，根据scale_alg的取值采取不同的scale… |
| [`dynamic_block_quant`](quant/dynamic_block_quant) | 对输入张量，通过给定的row_block_size和col_block_size将输入划分成多个数据块，以数据块为基本粒度进行量化。在每个块… |
| [`dynamic_dual_level_mx_quant`](quant/dynamic_dual_level_mx_quant) | 目的数据类型为FLOAT4类的MX量化。只对尾轴进行量化，前面所有的轴都合轴处理，通过给定的level0_block_size将输入划分成多… |
| [`dynamic_mx_quant`](quant/dynamic_mx_quant) | 在给定的轴axis上，根据每blocksize个数，计算出这组数对应的量化尺度mxscale，然后对这组数每一个除以mxscale，根据ro… |
| [`dynamic_mx_quant_with_dual_axis`](quant/dynamic_mx_quant_with_dual_axis) | 在-1轴和-2轴上同时进行目的数据类型为FLOAT4类、FLOAT8类的MX量化。在给定的-1轴和-2轴上，每32个数，计算出这两组数对应的… |
| [`dynamic_quant`](quant/dynamic_quant) | 为输入张量进行per-token对称动态量化。 |
| [`dynamic_quant_update_scatter`](quant/dynamic_quant_update_scatter) | 融合DynamicQuant+scatter+scatter为DynamicQuantUpdateScatter算子提升性能。 |
| [`dynamic_quant_update_scatter_v2`](quant/dynamic_quant_update_scatter_v2) | 将DynamicQuantV2和ScatterUpdate单算子自动融合为DynamicQuantUpdateScatterV2融合算子，以… |
| [`dynamic_quant_v2`](quant/dynamic_quant_v2) | 为输入张量进行pertoken/pertensor/perchannel对称/非对称动态量化。在MOE场景下，每个专家的smooth_sca… |
| [`fake_quant_affine_cachemask`](quant/fake_quant_affine_cachemask) | 对于输入数据x，使用scale和zero_point对输入x在指定轴axis上进行伪量化处理，并根据quant_min和quant_max对… |
| [`fake_quant_with_min_max_args`](quant/fake_quant_with_min_max_args) | 对输入`x`进行per-tensor假量化（Fake Quantization），通过Nudge算法将`min`/`max`调整为量化步长的… |
| [`fake_quant_with_min_max_args_gradient`](quant/fake_quant_with_min_max_args_gradient) | FakeQuantWithMinMaxArgs的反向梯度算子，通过Nudge后的`nudgedMin`/`nudgedMax`构建0/1ma… |
| [`fake_quant_with_min_max_vars`](quant/fake_quant_with_min_max_vars) | 对输入`x`进行per-tensor假量化（Fake Quantization），通过Nudge算法将`min`/`max`调整为量化步长的… |
| [`fake_quant_with_min_max_vars_gradient`](quant/fake_quant_with_min_max_vars_gradient) | FakeQuantWithMinMaxVars的反向梯度算子，用于量化感知训练（QAT）的反向传播。通过Nudge后的`nudgedMin`… |
| [`fake_quant_with_min_max_vars_per_channel`](quant/fake_quant_with_min_max_vars_per_channel) | 对输入`x`进行per-channel假量化（Fake Quantization），沿最后一轴（channel轴）的每个通道使用各自的`mi… |
| [`fake_quant_with_min_max_vars_per_channel_gradient`](quant/fake_quant_with_min_max_vars_per_channel_gradient) | FakeQuantWithMinMaxVarsPerChannel的反向梯度算子，用于per-channel量化感知训练（QAT）的反向传播… |
| [`group_quant`](quant/group_quant) | 对输入x进行分组量化操作。 |
| [`grouped_dynamic_block_quant`](quant/grouped_dynamic_block_quant) | 根据传入的分组索引的起始值（group_list）对各个group以基本块的粒度进行量化，量化为（FP8/HiFP8），并输出量化参数sca… |
| [`grouped_dynamic_mx_quant`](quant/grouped_dynamic_mx_quant) | 根据传入的分组索引的起始值，对各个group以基本块的粒度进行目标数据类型为float4/float8的动态MX量化。 |
| [`grouped_dynamic_mx_quant_with_dual_axis`](quant/grouped_dynamic_mx_quant_with_dual_axis) | 根据 group_index 描述的分组，对二维输入 x 一次性完成最后一维和倒数第二维两个方向的动态 MX 量化，分别输出两个方向的 FP… |
| [`grouped_quant_max`](quant/grouped_quant_max) | 根据输入的scale对输入x进行分组量化，并分组计算输入x的绝对值的最大值amax。 |
| [`ifmr`](quant/ifmr) | IFMR |
| [`mx_to_block_mx_quant`](quant/mx_to_block_mx_quant) | 将调用`DynamicMxQuant`量化得到的FLOAT4的Tensor结合FLOAT8_E8M0缩放系数，转换为FLOAT8分块量化格式… |
| [`quant_max`](quant/quant_max) | 根据输入的scale对输入x进行量化，并计算输入x的绝对值的最大值amax。 |
| [`quantize`](quant/quantize) | 对输入张量x进行量化处理。 |
| [`situ_mx_quant`](quant/situ_mx_quant) | 将Situ激活函数与动态MX（Microscaling）量化融合为一个算子。 |
| [`swi_glu_quant`](quant/swi_glu_quant) | 在SwiGlu激活函数后添加quant操作，实现输入x的SwiGluQuant计算，支持int8或int4量化输出。 |
| [`swiglu_backward_mx_quant_with_dual_axis`](quant/swiglu_backward_mx_quant_with_dual_axis) | 融合算子，实现SwiGLU激活函数反向梯度计算与双轴动态块量化的组合计算。先对输入x和梯度yGrad计算SwiGLU反向梯度，然后对梯度结果… |
| [`swiglu_mx_quant`](quant/swiglu_mx_quant) | 融合算子，实现SwiGLU激活函数与动态块量化的组合计算。先对输入计算SwiGLU激活函数，然后对结果进行基于块的动态量化，输出低精度的FP… |
| [`swiglu_mx_quant_with_dual_axis`](quant/swiglu_mx_quant_with_dual_axis) | 融合算子，实现SwiGLU激活函数与双轴动态块量化的组合计算。先对输入计算SwiGLU激活函数，然后对结果同时在-1轴和-2轴进行基于块的动… |
| [`trans_quant_param`](quant/trans_quant_param) | TransQuantParam |
| [`trans_quant_param_v2`](quant/trans_quant_param_v2) | 完成量化计算参数scale数据类型的转换，将FLOAT32的数据类型转换为硬件需要的UINT64类型。 |

### rnn — RNN（9 个）

> LSTM/GRU/RNN 相关算子

| 算子 | 功能简介 |
|:---|:---|
| [`bidirection_lstm`](rnn/bidirection_lstm) | LSTM（Long Short-Term Memory，长短时记忆）网络是一种特殊的循环神经网络（RNN）模型。进行LSTM网络计算，接收输… |
| [`bidirection_lstmv2`](rnn/bidirection_lstmv2) | LSTM（Long Short-Term Memory，长短时记忆）网络是一种特殊的循环神经网络（RNN）模型。进行LSTM网络计算，接收输… |
| [`dynamic_rnn`](rnn/dynamic_rnn) | 基础循环神经网络(Recurrent Neural Network)算子，用于处理序列数据。它通过隐藏状态传递时序信息，适合处理具有时间/顺… |
| [`dynamic_rnnv2`](rnn/dynamic_rnnv2) | 基础循环神经网络(Recurrent Neural Network)算子，用于处理序列数据。它通过隐藏状态传递时序信息，适合处理具有时间/顺… |
| [`gru`](rnn/gru) | 实现门控循环单元（Gated Recurrent Unit, GRU）计算，支持多层堆叠、双向、定长序列和不定长序列（PackedSeque… |
| [`gru_grad`](rnn/gru_grad) | 门控循环单元（GRU）的**反向算子**，对应 [Gru](gru/README.md) 前向。给定前向的输入与各门控中间结果，以及来… |
| [`single_layer_lstm_grad`](rnn/single_layer_lstm_grad) | 单层单向LSTM的反向传播，计算正向输入x、权重w、偏置b、初始隐藏状态initH与初始细胞状态initC的梯度。 |
| [`thnn_fused_lstm_cell`](rnn/thnn_fused_lstm_cell) | 实现长短期记忆网络单元（LSTM Cell）的单步前向计算中，矩阵乘法后的后续计算。 |
| [`thnn_fused_lstm_cell_grad`](rnn/thnn_fused_lstm_cell_grad) | LSTMCell中四个门中matmul后剩余计算的反向传播，计算正向输出四个门激活前的值gates、输入cx、偏置b的梯度。 |

### vfusion — 融合算子（7 个）

> 多模态/检测类融合算子

| 算子 | 功能简介 |
|:---|:---|
| [`modulate`](vfusion/modulate) | 实现特征的自适应缩放（scale）和平移（shift） |
| [`modulate_grad`](vfusion/modulate_grad) | Modulate（FiLM 调制）反向梯度计算 |
| [`multi_scale_deformable_attention_grad`](vfusion/multi_scale_deformable_attention_grad) | MultiScaleDeformableAttentionGrad |
| [`multi_scale_deformable_attn_function`](vfusion/multi_scale_deformable_attn_function) | MultiScaleDeformableAttnFunction |
| [`normalize_bbox`](vfusion/normalize_bbox) | 根据每幅图像的高度和宽度，将目标检测框的绝对坐标换算为相对尺度。 |
| [`scaled_masked_softmax_grad_v2`](vfusion/scaled_masked_softmax_grad_v2) | softmax的反向传播，并对结果进行缩放以及掩码。 |
| [`scaled_masked_softmax_v2`](vfusion/scaled_masked_softmax_v2) | 将输入的数据x先进行scale缩放和mask，然后执行softmax的输出。 |

---

## experimental — 实验性算子（143 个，不随正式版本交付）

- **activation**（62 个）：`celu`、`celu_v2`、`celu_v3`、`elu`、`elu_grad`、`elu_grad_v2`、`elu_v2`、`fast_gelu_v2`、`fused_bias_leaky_relu`、`gelu`、`gelu_grad`、`gelu_grad_v2`、`hard_shrink`、`hard_shrink_grad`、`hard_sigmoid_grad`、`hard_sigmoid_grad_v2`、`hard_sigmoid_grad_v3`、`hard_sigmoid_v2`、`hard_swish_grad`、`hard_swish_v2`、`hardtanh_grad`、`leaky_relu_grad_v2`、`leakyrelu_v2`、`log_softmax_grad`、`log_softmax_v2`、`logsigmoid_v2`、`mish`、`mish_grad`、`mish_grad_v2`、`prelu`、`relu`、`relu6`、`relu_grad`、`relu_grad_v2`、`relu_grad_v3`、`relu_grad_v4`、`relu_v2`、`relu_v3`、`selu`、`selu_grad`、`shrink`、`sigmoid`、`sigmoid_grad`、`sigmoid_v2`、`silu_grad`、`silu_mul`、`soft_plus_v2`、`softmax_v2`、`softplus`、`softplus_v2`、`softplus_v2_grad`、`softshrink`、`softshrink_grad`、`softsign`、`softsign_grad`、`swiglu_clamp`、`swish`、`swish_grad`、`swish_v2`、`tanh_grad`、`threshold_grad_v2_d`、`threshold_v2`

- **control**（1 个）：`sleep`

- **foreach**（1 个）：`foreach_div_scalar`

- **index**（11 个）：`data_format_dim_map`、`embedding_dense_grad`、`gather_elements_v3`、`gather_v2`、`index`、`index_fill`、`index_fill_d`、`masked_scatter`、`median`、`nonzero`、`scatterupdate_v2`

- **loss**（25 个）：`binary_cross_entropy_grad_v2`、`binary_cross_entropy_v2`、`cross_entropy_grad`、`gaussian_nll_loss`、`gaussian_nll_loss_grad`、`hinge_embedding_loss`、`hinge_loss`、`hinge_loss_grad`、`huber_loss`、`huber_loss_grad`、`kl_div_loss_grad`、`l1_loss_grad`、`l2_loss`、`lp_loss`、`mse_loss`、`mse_loss_grad`、`nll_loss`、`nll_loss_grad`、`sigmoid_cross_entropy_with_logits_grad_v2`、`sigmoid_cross_entropy_with_logits_v2`、`smooth_l1_loss_grad_v2`、`smooth_l1_loss_v2`、`soft_margin_loss`、`soft_margin_loss_grad`、`softmax_grad`

- **matmul**（7 个）：`fast_hadamard`、`fast_hadamard_dynamic_quant`、`fast_hadamard_quant`、`fused_matmul_gelu`、`fused_patch_mlp`、`matmul_fp32`、`weight_quant_batch_matmul_experiment`

- **norm**（13 个）：`batch_normalization_grad`、`bn_infer_grad`、`fused_add_rms_norm`、`group_norm`、`group_normalization_grad`、`layer_normalization_grad`、`layernorm_stride`、`lp_norm_v3`、`renorm_v2`、`sync_batch_norm_backward_elemt`、`sync_batch_norm_backward_reduce`、`sync_batch_norm_gather_stats`、`sync_bn_training_update_v2`

- **optim**（15 个）：`adam_apply_one`、`adam_apply_one_with_decay`、`adam_apply_one_with_decay_assign`、`apply_adadelta`、`apply_adagrad_d`、`apply_adam_d`、`apply_adam_w`、`apply_adamax`、`apply_centered_rms_prop`、`apply_ftrl`、`apply_gradient_descent`、`apply_proximal_adagrad`、`apply_proximal_gradient_descent`、`apply_rms_prop`、`optimized_transducer`

- **pooling**（5 个）：`average_pooling_grad`、`max_pool3_d`、`max_pool_v3`、`max_pool_with_argmax_v3`、`max_pooling_grad`

- **quant**（3 个）：`ascend_anti_quant_v2`、`quantize`、`turbo_quant_compress_latent`
