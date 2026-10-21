# Operator List

<!-- md-trans-meta sourceCommit=1c655dcd79f7aa4a4a10d66c09810576779a0c65 translatedAt=2026-11-03T13:03:11Z -->

> Notes:
>
> - **Operator Directory**: The directory name is the lowercase underscore form of the operator name. Each directory contains all deliverables of the operator, including the code implementation, examples, and documentation. For details about the directories, see [Project Directories](./install/dir_structure.md).
>
> - **Hardware Execution Unit**: Most operators run on AI Core, while a few run on AI CPU. By default, the operators mentioned in this project generally refer to AI Core operators. For details about AI Core and AI CPU, see "Concepts and Terminology > Hardware Architecture and Data Processing Principles" in [Ascend C Operator Development](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC).
> - **Operator API List**: To make it easier to call operators, CANN provides a set of C APIs for executing operators, generally prefixed with aclnn. For the full list of APIs, see [aclnn List](op_api_list.md).
> - **V Version Evolution**: Note that some operators have multiple V versions. Simply select the highest V version. (Operators of a later version are compatible with all capabilities of earlier versions.)

The operator categories and operator lists provided by this project are as follows:

<table><thead>
  <tr>
    <th rowspan="2">Operator Category</th>
    <th rowspan="2">Operator Directory</th>
    <th colspan="2">Operator Implementation</th>
    <th>aclnn Invocation</th>
    <th>Graph Mode Invocation</th>
    <th rowspan="2">Hardware Execution Unit</th>
    <th rowspan="2">Description</th>
  </tr>
  <tr>
    <th>op_kernel</th>
    <th>op_host</th>
    <th>op_api</th>
    <th>op_graph</th>
  </tr></thead>
<tbody>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/celu/README.md">celu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Ascend hardware-optimized implementation of the standard CeLU activation function, used for nonlinear network modeling to ensure stable training and improve running efficiency.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/celu_v2/README.md">celu_v2</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Outputs positive values directly and maps negative values through a smooth exponential curve.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/cla_gate_quant/README.md">cla_gate_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses two-way head-wise gate weighting of CLA with MX dynamic block quantization, supporting FP8/FP4 quantized output on one or two axes.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/cla_gate_backward/README.md">cla_gate_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward operator of ClaGateQuant; gradients are not quantized.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/clipped_swiglu/README.md">clipped_swiglu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Swish-gated linear unit activation function with clipping, which computes SwiGlu on x. Compared with the SwiGlu operator, this operator adds several input parameters: groupIndex, alpha, limit, bias, and interleaved, to support the variant SwiGlu used by GPT-OSS models and the grouped scenarios used by MoE models.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/clipped_swiglu_grad/README.md">clipped_swiglu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operator of the Swish-gated linear unit activation function with clipping, which computes the gradient gradXOut of the input x.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/confusion_softmax_grad/README.md">confusion_softmax_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused operator that combines mul, sum, and sub into one operator.</td>
  </tr>
    <tr>
    <td>activation</td>
    <td><a href="../../activation/bnll/README.md">bnll</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the BNLL (Binomial Normal Log Likelihood) activation function, that is, the numerically stable version of softplus: y = ln(1 + exp(x)).</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/elu/README.md">elu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Applies the exponential linear unit activation function ELU to each element x of the input tensor self and stores the results in the output tensor out.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/elu_grad/README.md">elu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the Elu operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/elu_grad_v2/README.md">elu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of the activation function, outputting the gradient of the forward input of the ELU activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/erfinv/README.md">erfinv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inverse of the Gaussian error function erf.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fast_gelu/README.md">fast_gelu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fast Gaussian error linear unit activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fast_gelu_grad/README.md">fast_gelu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>FastGelu backward propagation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fast_gelu_v2/README.md">fast_gelu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies nonlinear activation to the input features, replacing the complex computation of the original GELU with clipping plus polynomial approximation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fatrelu_mul/README.md">fatrelu_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Splits the input tensor into left and right tensors x1 and x2 along the last dimension, applies Threshold to x1, and multiplies the result by x2.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fused_bias_leaky_relu/README.md">fused_bias_leaky_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Three-in-one forward operator of BiasAdd + LeakyReLU + Scale, corresponding to the MMCV FusedBiasLeakyReLU forward pass.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fused_bias_leaky_relu_grad/README.md">fused_bias_leaky_relu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Three-in-one backward gradient operator of BiasAdd + LeakyReLU + Scale, corresponding to the MMCV FusedBiasLeakyReLU backward pass.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/ge_glu_grad_v2/README.md">ge_glu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward pass of aclnnGeGlu and aclnnGeGluV3.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/ge_glu_v2/README.md">ge_glu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Gaussian error linear unit activation gate function; based on aclnnGeGlu, it extends the capability of setting the data block direction for the activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu/README.md">gelu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Gaussian error linear unit activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_grad/README.md">gelu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation operator of the activation function, used to compute the gradient of the Gelu activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_grad_v2/README.md">gelu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_mul/README.md">gelu_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Splits the input tensor into left and right tensors x1 and x2 along the last dimension, applies GELU to x1, and multiplies the result by x2.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_quant/README.md">gelu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses GeluV2 with DynamicQuant/AscendQuantV2: it applies GELU activation to the input self, quantizes the activation result, and outputs the quantized result.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_v2/README.md">gelu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/glu/README.md">glu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GLU is a gated linear unit function. It splits the input tensor evenly into two tensors along the specified dimension dim and multiplies the first half element-wise by the Sigmoid output of the second half.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/glu_grad/README.md">glu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward pass of Glu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_shrink/README.md">hard_shrink</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sets elements whose absolute values are less than or equal to the threshold lambd to zero, and keeps elements greater than the threshold unchanged.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_shrink_grad/README.md">hard_shrink_grad</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_sigmoid/README.md">hard_sigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Activation function that applies the HardSigmoid transformation element-wise to the input tensor self and outputs a tensor with the same shape as the input.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_sigmoid_grad/README.md">hard_sigmoid_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the Hardsigmoid operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_swish/README.md">hard_swish</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_swish_grad/README.md">hard_swish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Gradient function of the piecewise linear activation function HardSwish; see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_swish_grad_v2/README.md">hard_swish_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnHardswish, which computes the gradient of the tensor self.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hardtanh_grad/README.md">hardtanh_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward pass of the activation function aclnnHardtanh.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/heaviside/README.md">heaviside</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Heaviside step function of each element in the input input, used as an activation function for models.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/leaky_relu/README.md">leaky_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/leaky_relu_grad/README.md">leaky_relu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/log_sigmoid/README.md">logsigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/logsigmoid_grad/README.md">logsigmoid_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the logsigmoid operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/log_softmax_grad/README.md">log_softmax_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/log_softmax_v2/README.md">log_softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/mish/README.md">mish</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A self-regularizing non-monotonic neural network activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/mish_grad/README.md">mish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/p_relu/README.md">p_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>An activation function that outputs the value when the value in the tensor is greater than 0, and the product of the weight and the value when it is less than 0.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/p_relu_grad_reduce/README.md">p_relu_grad_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Vector computation part of the backward gradient implementation of PRelu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/p_relu_grad_update/README.md">p_relu_grad_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reduce computation part of the backward gradient implementation of PRelu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu/README.md">relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu_grad/README.md">relu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the Relu operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu_grad_v2/README.md">relu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the ReluV2 operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu_v2/README.md">relu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Activation function that returns a tensor with the same shape as the input: it keeps the value where the value in the tensor is greater than or equal to 0, and outputs 0 where it is less than 0.</td>
  </tr>
    <tr>
    <td>activation</td>
    <td><a href="../../activation/relu6/README.md">relu6</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ReLU6 is a bounded version of the ReLU activation function that clamps the output to the range [0, 6]. It is numerically stable, overflow-resistant, and friendly to quantization and on-device inference, and is widely used in lightweight convolutional neural networks.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu6_grad/README.md">relu6_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the ReLU6 operation: positions whose forward input falls in the open interval (0, 6) pass the upstream gradient through, and positions outside the interval (including the endpoints 0 and 6) output 0.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu6_d/README.md">relu6_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ReLU6 activation function with a scaling factor, which computes y = min(max(x, 0), 6*scale) element-wise and clamps the output to the range [0, 6*scale]; with the default scale of 1.0 it is equivalent to standard ReLU6, suitable for activation layers in lightweight networks and low-precision quantization scenarios.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/selu/README.md">selu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the SELU (Scaled Exponential Linear Unit) activation function element-wise on the input tensor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/selu_grad/README.md">selu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward gradient computation of the SELU activation function. Given the upstream gradient gradients and the forward output outputs, it computes the output gradient element-wise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/shrink/README.md">shrink</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies a nonlinear transformation to the input tensor: according to the relation between the input value self and the threshold lambd, it scales and shifts the input by the offset bias.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/sigmoid/README.md">sigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/sigmoid_grad/README.md">sigmoid_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/silu_grad/README.md">silu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/situ_glu/README.md">situ_glu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SiTU gated linear unit activation function, which splits the input tensor into a gate half and an upper-path half along the specified dimension and computes the output with the SiTU formula.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/situ_glu_grad/README.md">situ_glu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient computation of the SiTU gated linear unit activation function, which computes the input gradient from the upstream gradient and the forward input.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_cross_entropy_with_logits/README.md">softmax_cross_entropy_with_logits</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the cross-entropy loss over softmax and cross entropy, and provides the backward gradient with respect to the input logits.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_grad/README.md">softmax_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward propagation of softmax.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_v2/README.md">softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Computes the Softmax of the input tensor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus/README.md">softplus</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Activation function used to map any real number to a positive interval.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus_grad/README.md">softplus_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation operator of the Softplus activation function. Formula: backprops = gradients × sigmoid(features).</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus_v2/README.md">softplus_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Softplus activation function, which outputs (1/beta)×log(1+exp(beta×x)) when the product of beta and x does not exceed threshold, and outputs x otherwise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus_v2_grad/README.md">softplus_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward propagation of softplus.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softshrink/README.md">softshrink</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the Softshrink activation function to the input tensor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/soft_shrink_grad/README.md">soft_shrink_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward gradient computation of the SoftShrink activation function. Given the upstream gradient and the forward input, it checks element-wise whether the absolute value exceeds the threshold lambd and passes the gradient through if so, or sets it to zero otherwise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softsign/README.md">softsign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the Softsign activation function to the input tensor: y = x / (1 + |x|), with the output range (-1, 1).</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softsign_grad/README.md">softsign_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward gradient computation of the Softsign activation function. Given the upstream gradient gradients and the forward input features features, it computes the output gradient element-wise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/squared_relu/README.md">squared_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SquaredRelu is a variant based on the standard Relu function. Its main feature is squaring the output of Relu, and it is commonly used as an activation function in models.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swi_glu/README.md">swi_glu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Swish-gated linear unit activation function, which computes SwiGlu on x.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swi_glu_grad/README.md">swi_glu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward computation of aclnnSwiGlu, that is, the backward gradient computation of SwiGlu on x.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group/README.md">swiglu_group</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies SwiGLU activation, computing SwigluGroup on the input x, and outputs the activation result with the same data type as x.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_grad/README.md">swiglu_group_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward gradient computation of the ClampedSwiglu activation function. It recomputes the clamp mask and sigmoid from the upstream gradient grad_y and the forward input x, outputs grad_x and the optional grad_weight, and supports dynamic grouping by group_index and gradient computation for the weight in MoE scenarios.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_quant/README.md">swiglu_group_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouped low-bit quantization after the SwiGlu activation function, computing SwigluGroupQuant on the input x, and supports FP8 quantized output.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_quant_with_dual_axis/README.md">swiglu_group_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses ClippedSwiGLU with MX quantization on two axes, outputting FP8 results and E8M0 scale factors for the last axis and the second-to-last axis.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_quant_grad/README.md">swiglu_group_quant_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward gradient computation of the grouped-quantization SwiGLU activation function, used to compute the gradients of the input x and the input weight.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_backward_group_quant_with_dual_axis/README.md">swiglu_backward_group_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses the backward computation of SwiGLU with Clamp and weight with dual-axis MX quantization, supporting FP16/BF16 inputs, FP16/BF16/FP32 weights, and FP8 E4M3FN/E5M2 outputs. Only Ascend 950 is supported.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swish/README.md">swish</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swish_grad/README.md">swish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the Swish activation function, used to compute the gradient of the Swish activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold/README.md">threshold</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies a threshold operation to the input x: returns 1 when an element in x is greater than threshold, and 0 otherwise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold_v2/README.md">threshold_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies a threshold operation to the input x: returns the elements when they are greater than threshold, and value otherwise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold_grad_v2/README.md">threshold_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward computation of the threshold forward pass: out = (features > threshold) ? gradients : 0, where threshold is an input tensor broadcast with the other inputs.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold_grad_v2_d/README.md">threshold_grad_v2_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the backward computation of the threshold forward pass: out = (self > threshold) ? gradOutput : 0; it is equivalent to ReluGrad when threshold==0.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/assert/README.md">assert</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Asserts that the given condition is true. If the input tensor input_condition evaluates to false, the list of tensors in input_data is printed.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/assert_async/README.md">assert_async</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Asserts that the single-element condition tensor is non-zero; prints the message and fails the operator when it is 0, semantically aligned with PyTorch's torch._assert_async.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/npu_get_float_status/README.md">npu_get_float_status</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reads the NPU hardware floating-point overflow status register and outputs a fixed all-zero tensor.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/sleep/README.md">sleep</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Puts the NPU device to sleep for the specified number of clock cycles, implementing precise delay control through busy waiting, semantically consistent with CUDA's torch.cuda._sleep.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/npu_alloc_float_status/README.md">npu_alloc_float_status</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Allocates a tensor of 8 float32 zeros for NPU overflow status detection.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/npu_clear_float_status/README.md">npu_clear_float_status</a></td>
    <td>√</td>
    <td>×</td>
    <td>×</td>
    <td>√</td>
    <td>√</td>
    <td>AI Core</td>
    <td>Clears the NPU floating-point overflow status register and outputs a fixed value of 8 float32 zeros.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/update_tensor_desc/README.md">update_tensor_desc</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the descriptor (tensor_desc) of the output tensor: writes the target number of dimensions and the size of each dimension into the fixed slots of a 128×int64 descriptor buffer, while the other slots keep their original values. It is used for TensorDesc updates in dynamic-shape scenarios.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_backprop_filter_v2/README.md">conv3d_backprop_filter_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the 3D convolution kernel weight tensor w: ∂L/∂w.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_backprop_input_v2/README.md">conv3d_backprop_input_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the input tensor x with respect to the loss function L in the 3D convolution forward pass: ∂L/∂x.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_transpose_v2/README.md">conv3d_transpose_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the transposed 3D convolution (deconvolution) with respect to the input.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_v2/README.md">conv3d_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements 3D convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv2d_v2/README.md">conv2d_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements 2D convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d/README.md">conv3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the 3D convolution feature of rt1.0.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv2d/README.md">conv2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the 2D convolution feature of rt1.0.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/convolution_backward/README.md">convolution_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of convolution. Computes the gradients of the input, weight, and bias according to the output mask settings. This function supports 1D, 2D, and 3D convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/convolution_forward/README.md">convolution_forward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements convolution, supporting 1D, 2D, and 3D convolution, as well as transposed convolution, dilated convolution, and grouped convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/deformable_conv2d/README.md">deformable_conv2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements convolution, supporting 2D convolution, as well as deformable convolution and grouped convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/deformable_offsets/README.md">deformable_offsets</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Function for computing the output of deformable convolution. By introducing the offset parameter offsets, the positions of the convolution kernel on the input feature map can be adjusted dynamically to adapt to irregular geometric variations.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/deformable_offsets_grad/README.md">deformable_offsets_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The DeformableOffsets operator collects the feature sampling points used for convolution according to offsets (the offset values of the kernel sampling points) and reorganizes them so that the Conv2d operator can perform convolution. DeformableOffsetsGrad is the backward of this process.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_abs/README.md">foreach_abs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the element-wise absolute value operation to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_acos/README.md">foreach_acos</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the element-wise arccosine operation to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_a_cos_inplace/README.md">foreach_a_cos_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the element-wise arccosine operation to each tensor in the input tensor list, updating the results in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_list/README.md">foreach_add_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds elements of two tensor lists pairwise, with the add coefficient adjustable through the alpha parameter.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_list_inplace/README.md">foreach_add_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes x1+alpha*x2 element-wise on two tensor lists, writing the results back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_scalar/README.md">foreach_add_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds the specified tensor value to each tensor in a tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_scalar_list/README.md">foreach_add_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise addition between an input tensor list and an input scalar list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcdiv_list/README.md">foreach_addcdiv_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise add, multiply, and divide operations on multiple tensors: x2_i and x3_i are divided element-wise, the result is multiplied by scalars, and then added to x1_i.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcdiv_scalar/README.md">foreach_addcdiv_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise add, multiply, and divide operations on multiple tensors: x2_i and x3_i are divided element-wise, the result is multiplied by scalar, and then added to x1_i.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcdiv_scalar_list/README.md">foreach_addcdiv_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise add, multiply, and divide operations on multiple tensors: x2_i and x3_i are divided element-wise, the result is multiplied by scalars_i, and then added to x1_i.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcmul_list/README.md">foreach_addcmul_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First performs element-wise multiplication of the tensor list x2 and the tensor list x3, multiplies the result by the tensor scalars, and finally adds the previous result to the tensor list x1 element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcmul_scalar/README.md">foreach_addcmul_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First performs element-wise multiplication of the tensor list x2 and the tensor list x3, multiplies the result by the tensor scalar, and finally adds the previous result to the tensor list x1 element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcmul_scalar_list/README.md">foreach_addcmul_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First performs element-wise multiplication of the tensor list x2 and the tensor list x3, then multiplies element-wise by the tensors scalars, and finally adds the previous result to the tensor list x1 element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_asin/README.md">foreach_asin</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise arcsine operation.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_atan/README.md">foreach_atan</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise arctangent operation.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_binary_op/README.md">foreach_binary_op</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a binary operation on two tensor lists, tensor by tensor and element by element, with the operation type selected by the attribute op_code. It unifies multiple binary foreach operations into one operator for easier graph fusion.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_copy/README.md">foreach_copy</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Copies the contents of one tensor list to another.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_cos/README.md">foreach_cos</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise cosine operation.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_cosh/README.md">foreach_cosh</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise hyperbolic cosine operation.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_list/README.md">foreach_div_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise division of the tensor list x1 by the tensor list x2.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_list_inplace/README.md">foreach_div_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Divides two tensor lists element-wise, writing the results back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_scalar/README.md">foreach_div_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Divides the tensor list x by the tensor scalar.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_scalar_list/README.md">foreach_div_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise division of the tensor list x by the scalar list scalars.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_erf/README.md">foreach_erf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise error function operation (also known as the Gaussian error function).</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_erfc/README.md">foreach_erfc</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise complementary error function operation, which integrates from x to infinity.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_exp/README.md">foreach_exp</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the exponentiation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_expm1/README.md">foreach_expm1</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the exponentiation on each tensor in the input tensor list and then subtracts 1 from the results.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_lerp_list/README.md">foreach_lerp_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs interpolation on the elements at corresponding positions of two tensor lists, where the tensor list weight holds the interpolation coefficients.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_lerp_scalar/README.md">foreach_lerp_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs interpolation on the elements at corresponding positions of two tensor lists, where the scalar weight is the interpolation coefficient.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log/README.md">foreach_log</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise natural logarithm (ln(x)) on a tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log_inplace/README.md">foreach_log_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the element-wise natural logarithm to each tensor in the input tensor list, updating the results in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log10/README.md">foreach_log10</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the base-10 logarithm to each element in the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log1p/README.md">foreach_log1p</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the logarithm to base e after adding 1 to each element in the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log2/README.md">foreach_log2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the base-2 logarithm to each element in the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_maximum_list/README.md">foreach_maximum_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compares the tensor list x1 and the tensor list x2 element-wise and computes the maximum of each pair of corresponding elements.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_maximum_scalar/README.md">foreach_maximum_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compares a tensor list and the tensor scalar element-wise and computes the maximum of each pair of corresponding elements.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_maximum_scalar_list/README.md">foreach_maximum_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compares the tensor list x and the scalar list scalars element-wise and computes the maximum of each pair of corresponding elements.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_minimum_list/README.md">foreach_minimum_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compares the tensor list x1 and the tensor list x2 element-wise and computes the minimum of each pair of corresponding elements.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_minimum_scalar/README.md">foreach_minimum_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compares a tensor list and the tensor scalar element-wise and computes the minimum of each pair of corresponding elements.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_minimum_scalar_list/README.md">foreach_minimum_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compares the tensor list x and the scalar list scalars element-wise and computes the minimum of each pair of corresponding elements.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_list/README.md">foreach_mul_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies two input tensor lists element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_list_inplace/README.md">foreach_mul_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies two tensor lists element-wise, writing the results back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_scalar/README.md">foreach_mul_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies each tensor in the input tensor list by the tensor scalar.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_scalar_inplace/README.md">foreach_mul_scalar_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies each tensor in the input tensor list by the same scalar element-wise, updating the results in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_scalar_list/README.md">foreach_mul_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication between an input tensor list and a scalar list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_neg/README.md">foreach_neg</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Negates each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_non_finite_check_and_unscale/README.md">foreach_non_finite_check_and_unscale</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Iterates over all tensors in scaledGrads, checking whether Inf or NaN exists. If so, foundInf is set to 1.0; otherwise, foundInf keeps its value. All tensors in scaledGrads are then descaled.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_norm/README.md">foreach_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the norm operation to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_list/README.md">foreach_pow_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the power operation to each tensor in the input tensor list (with base x1 and exponent x2).</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_scalar/README.md">foreach_pow_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Raises each tensor in the input tensor list to the power of n.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_scalar_and_tensor/README.md">foreach_pow_scalar_and_tensor</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the exponentiation to each tensor in the input tensor list x, with the input scalar scalar as the base.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_scalar_list/README.md">foreach_pow_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the exponentiation to each tensor in the input tensor list x, with the corresponding scalar in the scalar list exponent as the exponent.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_reciprocal/README.md">foreach_reciprocal</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the reciprocal operation to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_round_off_number/README.md">foreach_round_off_number</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Rounds each tensor in the input tensor list to the specified precision, with the rounding mode selectable through roundMode.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sigmoid/README.md">foreach_sigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the Sigmoid function to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sign/README.md">foreach_sign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the sign of each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sin/README.md">foreach_sin</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the sine function to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sinh/README.md">foreach_sinh</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the hyperbolic sine function to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sqrt/README.md">foreach_sqrt</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the square root operation to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_list/README.md">foreach_sub_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts two input tensor lists element-wise, with the subtraction coefficient adjustable through the alpha parameter.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_list_inplace/README.md">foreach_sub_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes x1-alpha*x2 element-wise on two tensor lists, writing the results back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_scalar/README.md">foreach_sub_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts the tensor scalar from each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_scalar_inplace/README.md">foreach_sub_scalar_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts the same scalar from each tensor in the input tensor list element-wise, updating the results in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_scalar_list/README.md">foreach_sub_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts each scalar in the scalar list scalars from the corresponding tensor in the input tensor list element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_tan/README.md">foreach_tan</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the tangent function to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_tanh/README.md">foreach_tanh</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the hyperbolic tangent function to each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_zero_inplace/README.md">foreach_zero_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the input tensor list in place, setting every tensor in the list to 0.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/add_row_ranges/README.md">add_row_ranges</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For each row r of the matrix x, accumulates the column-wise sum of the row range of the matrix src specified by indices onto the corresponding row of x.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/apply_top_k_top_p_with_sorted/README.md">apply_top_k_top_p_with_sorted</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Applies top-k and top-p sampling filtering to the raw input logits.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/broadcast_gradient_args/README.md">broadcast_gradient_args</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Receives two input shapes and outputs two integer vectors, using the broadcast mechanism to determine along which dimensions each input shape needs to be reduced during gradient computation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/bucketize/README.md">bucketize</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Computes the interval index each element of the input tensor belongs to, according to the attribute boundaries.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_fill_empty_rows/README.md">sparse_fill_empty_rows</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Fills empty rows of a sparse tensor with default values, and outputs the empty-row flags and the mapping from original elements to output positions.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/bucketize_v2/README.md">bucketize_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Discretizes the values in a tensor according to the given boundaries: each value in the input tensor is mapped to the corresponding binning interval, and the index of the interval it belongs to is returned.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/data_format_dim_map/README.md">data_format_dim_map</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts an input dimension index to the corresponding dimension index in the target format according to the dimension mapping between the source and target data formats.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding/README.md">embedding</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Maps a data collection into a vector space and then quantizes the data. The 2D weight tensor of embedding is weight (m+1 rows, n columns); for any input index tensor indices (for example, 1 row and 3 columns), the output out is a 3-row by n-column tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding_bag/README.md">embedding_bag</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fetches a group of numbers to be aggregated from weight according to indices, and then aggregates them with max, sum, or mean according to the offsets and the aggregation mode specified by mode. The other parameters provide finer control over the computation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding_dense_grad/README.md">embedding_dense_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward computation of Embedding: rows of grad sharing the same index in indices are accumulated onto out.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding_dense_grad_v2/README.md">embedding_dense_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward computation of Embedding: rows of grad sharing the same index in indices are accumulated onto out.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/expand_into_jagged_permute/README.md">expand_into_jagged_permute</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Extends the permutation index of sparse data from the table dimension to the batch dimension, applicable when sparse features have different batch sizes across ranks.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_elements/README.md">gather_elements</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_elements_v2/README.md">gather_elements_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Gathers data along the specified dimension dim of the input tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_nd/README.md">gather_nd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For the input tensor self and the input tensor indices, gathers data slices into the output tensor out.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_v2/README.md">gather_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index/README.md">index</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fetches the data of the input x at the coordinates specified by the indices.</td>
  </tr>
   <tr>
    <td>index</td>
    <td><a href="../../index/index_fill/README.md">index_fill</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Along the given axis dim of the input x, fills the positions specified by indices with value in a non-in-place manner.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_fill/README.md">index_fill</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>On a copy of the input tensor, fills the specified dimension dim with the specific value according to index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_check/README.md">index_check</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Checks whether the indices are out of range.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_fill_d/README.md">index_fill_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Along the given axis dim of the input self, replaces the values at the positions specified by index with value.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_put_v2/README.md">index_put_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces the data of the input self at the coordinates specified by indices with the input values, or accumulates them.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_put_with_sort/README.md">index_put_with_sort</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs a scatter operation: according to the value of pos_idx, loops over the corresponding values and accumulates/replaces them at the position of self pointed to by linear_index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_put_with_sort_v2/README.md">index_put_with_sort_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs a scatter operation: according to the value of pos_idx, loops over the corresponding values and accumulates/replaces them at the position of self pointed to by linear_index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_to_addr/README.md">index_to_addr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Generates the address table for each row within a block according to the block index, the original matrix shape, the block shape, and the base address.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_add/README.md">inplace_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds the values in v to the corresponding slices of x at the positions specified by indices along dimension 0, and outputs the updated tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_index_add_with_sorted/README.md">inplace_index_add_with_sorted</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Multiplies alpha by value and accumulates the products into the specified axis of the tensor var in the order given by sorted_indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_index_fill/README.md">inplace_index_fill</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Along the specified dimension dim of the input tensor, fills in the specific value according to index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_scatter_add/README.md">inplace_scatter_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Adds the values in updates to the first dimension of the input tensor var according to the given indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_sub/README.md">inplace_sub</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts the values in v from the corresponding slices of x at the positions specified by indices along dimension 0, and outputs the updated tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_update/README.md">inplace_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates x with the values in updates according to indices, in place.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/kth_value/README.md">kth_value</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Returns the k-th smallest value of the input tensor along the specified dimension and its index in the original input.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/linear_index/README.md">linear_index</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>An indexing scheme that maps element positions of a multi-dimensional array/matrix to a single integer.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/linear_index_v2/README.md">linear_index_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>An indexing scheme that maps element positions of a multi-dimensional array/matrix to a single integer.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/map_index/README.md">map_index</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/masked_scatter/README.md">masked_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Copies elements of source to the corresponding positions of selfRef where the mask tensor is True.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/masked_scatter_with_position/README.md">masked_scatter_with_position</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Simulatedly broadcasts the mask tensor to the shape of x; at positions where mask is True, the corresponding updates are copied to the corresponding positions of the input x. position is the prefix-sum tensor of mask before broadcasting.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/matrix_inverse/README.md">matrix_inverse</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/median/README.md">median</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Returns the median of the input tensor along the specified dimension and its index; when the number of elements is even, the smaller of the two middle values is taken.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/nan_median/README.md">nan_median</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Ignores NaN and returns the median of the input tensor along the specified dimension and its index; returns NaN when all elements are NaN.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero/README.md">non_zero</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Finds the positions of non-zero elements in `self`. Let D be the number of dimensions of self and N the number of non-zero elements; the returned `out` has the shape N * D, and each column gives the position coordinates of a non-zero element.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero_with_value/README.md">non_zero_with_value</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Finds the non-zero elements of the 2D input x. With a static max-size, it returns in one pass the values value, the coordinates index (in coordinate-major order [2, numel], with row numbers in the first half and column numbers in the second half), and the count of non-zero elements; the valid length is given by count.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero_with_value_shape/README.md">non_zero_with_value_shape</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Updates the output shapes of `value` and `index` according to the `count` input of `NonZeroWithValue`.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero_with_value_shape_v2/README.md">non_zero_with_value_shape_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Updates the output shapes of `value` and `index` according to the `count` input of `NonZeroWithValue`, and checks that `index` and `count` are INT32.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/quant_update_scatter/README.md">quant_update_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First quantizes updates along the quantAxis axis: quantScales scales updates and quantZeroPoints shifts them. Then the values in the quantized updates are used to update the values at the corresponding positions of selfRef one by one along the specified axis according to the index tensor indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/repeat_interleave/README.md">repeat_interleave</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Flattens the tensor self and repeats it the corresponding number of times given in the tensor repeats.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/repeat_interleave_grad/README.md">repeat_interleave_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward of the RepeatInterleave operator, which performs ReduceSum on the axis dimension of the y_grad tensor according to repeats.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/reverse_v2/README.md">reverse_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/arg_max_grad/README.md">arg_max_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward of ArgMax: writes updates at the positions specified by indices along the specified axis, and the other positions keep the original values of var.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter/README.md">scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the values in the tensor data one by one with the values in the tensor updates along the specified axis according to the indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_add/README.md">scatter_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces/accumulates/multiplies the values of the tensor src into the tensor self one by one, according to the specified axis, direction, and position relation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_add_with_sorted/README.md">scatter_add_with_sorted</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Replaces/accumulates/multiplies the values of the tensor src into the tensor self one by one, according to the specified axis, direction, and position relation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_div/README.md">scatter_div</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements a function compatible with tf.scatter_div, dividing updates slice by slice into var according to the indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_elements/README.md">scatter_elements</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_elements_v2/README.md">scatter_elements_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces/accumulates/multiplies the values of the tensor src into the tensor self one by one, according to the specified axis, direction, and position relation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_list/README.md">scatter_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies sparse matrix updates to a variable reference.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_max/README.md">scatter_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements a function compatible with tf.scatter_max, taking the maximum of var and updates slice by slice according to the indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_max_with_argmax/README.md">scatter_max_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a scatter max operation along dimension 0, while recording from which update the maximum at each position comes (the argmax index).</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_min/README.md">scatter_min</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements a function compatible with tf.scatter_min, taking the minimum of var and updates slice by slice according to the indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_mul/README.md">scatter_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements a function compatible with tf.scatter_mul, multiplying updates slice by slice into var according to the indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd/README.md">scatter_nd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Operator function: copies the data of data to out, and updates the data in out according to updates at the specified indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_max/README.md">scatter_nd_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Operator function: within the given variable, takes the maximum between updates and a single value or slice according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_min/README.md">scatter_nd_min</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Operator function: within the given variable, takes the minimum between updates and a single value or slice according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_update/README.md">scatter_nd_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Operator function: within the given variable, applies updates to a single value or slice of the variable according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_update/README.md">scatter_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/segment_sum/README.md">segment_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sums the input tensor by segments according to the sorted segment_ids, outputting, for each segment, the element-wise accumulated result of all rows in that segment.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_mean/README.md">sparse_segment_mean</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Selects rows from x according to indices and the sorted segment_ids, and averages the rows within the same segment along dimension 0.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_mean_grad/README.md">sparse_segment_mean_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>SparseSegmentMeanGrad is the backward operator of SparseSegmentMean, used to compute the gradient of the sparse segment mean operation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_sum/README.md">sparse_segment_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>SparseSegmentSum sums slices of the input tensor along sparse segments.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_sum_grad/README.md">sparse_segment_sum_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SparseSegmentSumGrad is the backward operator of SparseSegmentSum, used to compute the gradient of the sparse segment sum operation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_to_dense/README.md">sparse_to_dense</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Converts a sparse representation into a dense tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/tensor_scatter_update/README.md">tensor_scatter_update</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Updates the data in updates to the corresponding positions of the input tensor x according to the positions specified by indices, generating the output tensor y.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/tf_scatter_add/README.md">tf_scatter_add</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/top_k_top_p_sample/README.md">top_k_top_p_sample</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs topK-topP-sample sampling based on the input word-frequency logits, the topK/topP sampling parameters, and the random sampling weight distribution q. It outputs the maximum word-frequency logitsSelectIdx of each batch, and the word-frequency distribution after topK-topP sampling, logitsTopKPSelect.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/top_k_top_p_sample_v2/README.md">top_k_top_p_sample_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs topK-topP-minP-sample sampling based on the input word-frequency logits, the topK/topP/minP sampling parameters, and the random sampling weight distribution q. When the input isNeedSampleResult is false, it outputs the maximum word-frequency logitsSelectIdx of each batch and the word-frequency distribution after topK-topP-minP sampling, logitsTopKPSelect; when isNeedSampleResult is true, it outputs the intermediate results after topK-topP-minP sampling, logitsIdx and logitsSortMasked, where logitsSortMasked is the intermediate result of the word-frequency logits after the topK-topP-minP sampling computation, and logitsIdx is the index of logitsSortMasked in logits.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_consecutive/README.md">unique_consecutive</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Removes the duplicate elements.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_with_counts_and_sorting/README.md">unique_with_counts_and_sorting</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Flattens the input tensor and removes duplicates globally; it can also return the inverse indices and the counts of occurrences.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_with_counts_ext2/README.md">unique_with_counts_ext2</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/where/README.md">where</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Finds the positions of non-zero or True elements in the tensor `x`. Let D be the number of dimensions of the tensor `x` and N the number of non-zero elements; the returned `y` has the shape D * N, and each column gives the position coordinates of a non-zero element.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/binary_cross_entropy/README.md">binary_cross_entropy</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the binary cross entropy of x and y.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/binary_cross_entropy_grad/README.md">binary_cross_entropy_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the binary cross entropy backward propagation.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/chamfer_distance/README.md">chamfer_distance</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the chamfer distance between two sets of 2D points, outputting, for each point, the squared Euclidean distance to the nearest point in the other set and the index of that nearest point.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/chamfer_distance_grad/README.md">chamfer_distance_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operator of ChamferDistance, which computes the gradient of the inputs from the contribution of the forward inputs to the output and the initial gradient.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_entropy_loss/README.md">cross_entropy_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the cross-entropy loss of the input.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_entropy_loss_grad/README.md">cross_entropy_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnCrossEntropyLoss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_entropy_sum_exp_and_index_logit/README.md">cross_entropy_sum_exp_and_index_logit</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused operator for local CrossEntropy computation in vocab-parallel (Tensor Parallel) scenarios.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/fused_cross_entropy_loss_with_max_sum/README.md">fused_cross_entropy_loss_with_max_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Part of the cross-entropy computation module in vocab-parallel scenarios, addressing memory and computation efficiency issues with extremely large vocabularies. This part computes the loss and the softMax result.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits/README.md">sigmoid_cross_entropy_with_logits</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Function for computing the cross-entropy loss after Sigmoid activation.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits_grad/README.md">sigmoid_cross_entropy_with_logits_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient computation of the fused Sigmoid + binary cross-entropy loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_focal_loss_grad/README.md">sigmoid_focal_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the Sigmoid Focal Loss with respect to the forward logits.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_v2/README.md">cross_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the vector cross product of the tensors x1 and x2 along dimension dim.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v2/README.md">ctc_loss_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Connectionist Temporal Classification (CTC) loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v2_grad/README.md">ctc_loss_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of ctcLoss, which computes the CTC loss gradient.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cosine_embedding_loss/README.md">cosine_embedding_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the cosine embedding loss from two input tensors and the target label, supporting the none, sum, and mean reduction modes.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v3/README.md">ctc_loss_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the loss between a continuous (unsegmented) time series and a target sequence.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v3_grad/README.md">ctc_loss_v3_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward of the loss between a continuous (unsegmented) time series and a target sequence.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/inplace_cross_entropy_sum_exp_and_index_logit/README.md">inplace_cross_entropy_sum_exp_and_index_logit</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused operator for local CrossEntropy computation in vocab-parallel (Tensor Parallel) scenarios (in-place update version).</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/kl_div_loss_grad/README.md">kl_div_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/kl_div_target_loss_grad/README.md">kl_div_target_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs the target backward computation of KL divergence.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/l1_loss_grad/README.md">l1_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/logit/README.md">logit</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator is a mathematical operation that converts probabilities to log-odds, commonly used for the inverse transformation of probability values. It converts a probability value between 0 and 1 into a real value.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/logit_grad/README.md">logit_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnLogit.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/l2_loss/README.md">l2_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes half of the sum of squares of all elements in the input, that is, the L2 regularization loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/lp_loss/README.md">lp_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss/README.md">mse_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the mean squared error between each element of the input and the target.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss_grad/README.md">mse_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the mean squared error function aclnnMseLoss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss_grad_v2/README.md">mse_loss_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the mean squared error loss with respect to the predicted value self, supporting broadcasting of the three inputs gradOutput, self, and target.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss_v2/README.md">mse_loss_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the mean squared error between each element of the input x and the target y.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/multilabel_margin_loss/README.md">multilabel_margin_loss</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the margin loss for multi-label classification.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/nll_loss/README.md">nll_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/nll_loss_grad/README.md">nll_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/poisson_nll_loss/README.md">poisson_nll_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Poisson negative log likelihood loss, commonly used for count data regression.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits_grad_v2/README.md">sigmoid_cross_entropy_with_logits_grad_v2</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits_v2/README.md">sigmoid_cross_entropy_with_logits_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the BCELoss between the input logits and the label target.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_focal_loss/README.md">sigmoid_focal_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Sigmoid binary classification loss with class-balancing and hard-example focusing factors, supporting the none, sum, and mean reductions.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss_grad/README.md">smooth_l1_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of SmoothL1Loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss/README.md">smooth_l1_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the smooth L1 loss between the predicted values and the label values (element-wise, without reduction).</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss_grad_v2/README.md">smooth_l1_loss_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss_v2/README.md">smooth_l1_loss_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the SmoothL1 loss function.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/soft_margin_loss/README.md">soft_margin_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/soft_margin_loss_grad/README.md">soft_margin_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the gradient of soft_margin_loss backward propagation.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/softmax_focal_loss/README.md">softmax_focal_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Softmax Focal Loss for multi-class scenarios, introducing a modulating factor on top of cross entropy to reduce the loss weight of easy samples.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/softmax_focal_loss_grad/README.md">softmax_focal_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of softmax_focal_loss backward propagation.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sparse_softmax_cross_entropy_with_logits/README.md">sparse_softmax_cross_entropy_with_logits</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Used to compute the Softmax cross-entropy loss for sparse-label scenarios, while outputting the gradient required for backward propagation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/addmv/README.md">addmv</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/batch_mat_mul_v3/README.md">batch_mat_mul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs batched matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/confidence_head_fused/README.md">confidence_head_fused</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Fuses feature concatenation, matrix-vector multiplication, optional bias, temperature scaling, clipping, and Sigmoid, outputting a confidence score per row.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/convert_weight_to_int4_pack/README.md">convert_weight_to_int4_pack</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/dual_level_quant_batch_matmul/README.md">dual_level_quant_batch_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs matrix multiplication with two-level mxfp4 quantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_linear_cross_entropy_loss_grad/README.md">fused_linear_cross_entropy_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implementation of gradient computation for the cross-entropy loss in vocab-parallel scenarios.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_linear_online_max_sum/README.md">fused_linear_online_max_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Functionally equivalent to the Megatron implementation of matmul with fused_vocab_parallel_cross_entropy.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_mat_mul/README.md">fused_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses matrix multiplication with general vector computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_quant_mat_mul/README.md">fused_quant_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses quantized matrix multiplication with general vector computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm/README.md">gemm</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_v2/README.md">gemm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the sum of α times the product of A and B and β times the input C.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_v3/README.md">gemm_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the sum of α times the product of A and B and β times the input C.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_syrk/README.md">gemm_syrk</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the sum of α times the product of A and A-transpose and β times the input C, updating the symmetric matrix C in place.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/mat_mul_v3/README.md">mat_mul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs general matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/matmul_compress/README.md">matmul_compress</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs lossless decompression and matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/matmul_emu_split_weight/README.md">matmul_emu_split_weight</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Emulates FP32-precision matrix multiplication using a dual-path BF16 GEMM fusion. The FP32 weights are split offline into a high-order BF16 part and a low-order residual BF16 part; during inference, two BF16 GEMMs are executed and linearly combined, the activation values remain BF16 throughout, and both matrix multiplications run on the Cube.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/matmul_v2_compress_dequant/README.md">matmul_v2_compress_dequant</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs lossless decompression, matrix multiplication, and dequantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/mv/README.md">mv</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_batch_matmul_v3/README.md">quant_batch_matmul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication, supporting input dimensions from 2D (minimum) to 6D (maximum).</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_batch_matmul_v4/README.md">quant_batch_matmul_v4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_batch_matmul_inplace_add/README.md">quant_batch_matmul_inplace_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication with in-place accumulation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul/README.md">quant_matmul</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul_dequant/README.md">quant_matmul_dequant</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication followed by dequantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul_activation_quant/README.md">quant_matmul_activation_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication followed by GELU, SwiGLU, or SiLU activation, and then dynamic MX quantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul_reduce_sum/README.md">quant_matmul_reduce_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantized grouped matrix multiplication, then sums the matrix multiplication results of all groups and outputs the result.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/rotate_quant/README.md">rotate_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies a rotation transformation to the tensor x, then an optional clamp operation, and finally symmetric dynamic quantization (target data type int8 or quint4x2) or MX quantization (target data types FLOAT4 types and FLOAT8 types). Grouped quantization of the input x is supported.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/sparse_tensor_dense_mat_mul/README.md">sparse_tensor_dense_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies the sparse matrix x1 by the dense matrix x2, where x1 is expressed by three tensors x1_indices, x1_values, and x1_shape, and x2 is a directly passed rank=2 tensor (that is, a matrix).</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/sparse4to2quant_matmul/README.md">sparse4to2quant_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs matrix multiplication with sparse 4:2 quantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/transpose_batch_mat_mul/README.md">transpose_batch_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs matrix multiplication of tensor x1 and tensor x2. Only 3D tensors are supported. Tensors can be transposed, with the transposition changed according to the passed sequence: permX1 is the transposition sequence of tensor x1, and permX2 is that of tensor x2; the dimension with sequence value 0 is the batch dimension, and the other two dimensions are used for matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/transpose_quant_batch_mat_mul/README.md">transpose_quant_batch_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantized matrix multiplication of tensor x1 and tensor x2. Only 3D tensors are supported. Tensors can be transposed, with the transposition changed according to the passed sequence: permX1 is the transposition sequence of tensor x1, and permX2 is that of tensor x2; the dimension with sequence value 0 is the batch dimension, and the other two dimensions are used for matrix multiplication.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/weight_quant_batch_matmul/README.md">weight_quant_batch_matmul</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs matrix multiplication where one input is in a fake-quantization scenario, and can also quantize the output.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/weight_quant_batch_matmul_v2/README.md">weight_quant_batch_matmul_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs matrix multiplication where one input is in a fake-quantization scenario, and can also quantize the output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm/README.md">ada_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The AdaLayerNorm operator fuses LayerNorm with the downstream Add and Mul, adjusting the normalization process with the adaptive parameters scale and shift.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm_grad/README.md">ada_layer_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of AdaLayerNormV2. It computes the gradients of the input tensors so that model parameters can be updated during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm_quant/README.md">ada_layer_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The AdaLayerNormQuant operator fuses AdaLayerNorm with downstream quantization (currently only DynamicQuant is supported). It mainly performs the quantization of adaptive layer normalization: the input data is normalized and quantized into low-precision integers to improve computation efficiency and reduce memory usage.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm_v2/README.md">ada_layer_norm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The AdaLayerNormV2 operator fuses LayerNorm with the downstream Add and Mul, adjusting the normalization process with the adaptive parameters scale and shift. Compared with AdaLayerNorm, it adds two output parameters (the mean of the input and the reciprocal of the standard deviation of the input), and adds corresponding constraints on the data types supported by weight and bias.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm/README.md">add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the AddLayerNorm function.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm_grad/README.md">add_layer_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LayerNorm is a normalization method that normalizes the input data of a network layer to a distribution with mean 0 and variance 1. LayerNormGrad is a key operator in the backward propagation stage of deep learning, mainly used to compute the gradient of the LayerNorm operation. AddLayerNormGrad fuses Add and LayerNormGrad to reduce data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm_quant/README.md">add_layer_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LayerNorm is a normalization operation commonly used in large models. The AddLayerNormQuant operator fuses the Add operator before LayerNorm with one or two downstream quantization operators fed by the LayerNorm output, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm_quant_v2/README.md">add_layer_norm_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>LayerNorm is a normalization operation commonly used in large models. The AddLayerNormQuantV2 operator fuses the Add operator before LayerNorm with one or two downstream quantization operators fed by the LayerNorm output, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm/README.md">add_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The AddRmsNorm operator fuses the Add operator before RmsNorm, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_cast/README.md">add_rms_norm_cast</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models. The AddRmsNormCast operator fuses the Cast operator after AddRmsNorm, reducing data movement in and out.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_dynamic_mx_quant/README.md">add_rms_norm_dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. DynamicMxQuant is an operator that performs dynamic MX quantization grouped by blocksize along the trailing axis. The AddRmsNormDynamicMxQuant operator fuses the Add operator before RmsNorm with the DynamicMxQuant operator fed by the RmsNorm output, reducing data movement in and out. It supports the optional inputs beta (bias term) and x3 (three-way residual addition), and the optional output rstd (reciprocal of the standard deviation).</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_dynamic_quant/README.md">add_rms_norm_dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. DynamicQuant is an operator that performs symmetric dynamic quantization on input tensors. The AddRmsNormDynamicQuant operator fuses the Add operator before RmsNorm with one or two DynamicQuant operators fed by the RmsNorm output, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_dynamic_quant_v2/README.md">add_rms_norm_dynamic_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. DynamicQuant is an operator that performs symmetric dynamic quantization on input tensors. The AddRmsNormDynamicQuantV2 operator fuses the Add operator before RmsNorm with one or two DynamicQuant operators fed by the RmsNorm output, reducing data movement in and out. Compared with AddRmsNormDynamicQuant, it adds two outputs of the RmsNorm result: y3 is the RmsNorm result converted to FLOAT32, that is, yFP32 in the formula, and y4 is the RmsNorm result kept in the original input data type, that is, y in the formula.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_quant/README.md">add_rms_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The AddRmsNormQuant operator fuses the Add operator before RmsNorm and the RmsNorm output with one or two Quantize operators, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_quant_v2/README.md">add_rms_norm_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The AddRmsNormQuant operator fuses the Add operator before RmsNorm and the RmsNorm output with one or two Quantize operators, reducing data movement in and out. Compared with AddRmsNormQuant, AddRmsNormQuantV2 adds the bias term bias in the RmsNorm computation, that is, `bias` in the formula.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm/README.md">batch_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies batch normalization to a batch of data, producing normalized data whose statistics are 0 mean and standard deviation 1.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_ext2/README.md">batch_norm_ext2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batch normalization compatible with the TensorFlow operator fused_batch_norm_v2, taking 4D NCHW/NHWC inputs and outputting y and statistics.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_elemt/README.md">batch_norm_elemt</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_grad_v3/README.md">batch_norm_grad_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batch normalization backward propagation operator, with both an Ascend C implementation and an ACLNN API available.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_v3/README.md">batch_norm_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies batch normalization to a batch of data, producing normalized data whose statistics are 0 mean and standard deviation 1.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm3_d/README.md">batch_norm3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs BatchNorm3D training/inference computation on a 5D input tensor, outputting the batch mean, batch variance, and auxiliary statistics.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm3_d_grad/README.md">batch_norm3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of BatchNorm3D, outputting the input gradient, scale gradient, offset gradient, and auxiliary outputs.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_grad_ext2/README.md">batch_norm_grad_ext2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of BatchNorm, outputting the input gradient, scale gradient, offset gradient, and auxiliary outputs.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_infer/README.md">bn_infer</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs batch normalization on the input tensor with the given mean and variance in inference scenarios, with the output shape identical to the input shape.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_infer_grad/README.md">bn_infer_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the input in Batch Normalization inference mode.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_inference/README.md">bn_inference</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs Batch Normalization inference: computes the folding coefficients from the mean, variance, and momentum, and normalizes the input with an optional affine transformation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_reduce/README.md">bn_training_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reduces over the N, H, and W axes of a 4D NCHW input, outputting the element sum and sum of squares per channel.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update/README.md">bn_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Update stage of the batch normalization training forward pass (including the moving average update). Given the per-channel sum/square_sum produced by BNTrainingReduce, together with the scale factor scale and the offset offset, it applies the batch-normalization affine transformation to the input x and outputs the normalized result y; meanwhile, it updates the running mean/variance weighted by factor and outputs the batch statistics batch_mean/batch_variance (biased variance). Used together with BNTrainingReduce.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update_v2/README.md">bn_training_update_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Update stage of the batch normalization training forward pass. Given the per-channel sum/square_sum produced by BNTrainingReduce, together with the scale factor scale and the offset offset, it applies the batch-normalization affine transformation to the input x, outputs the normalized result y, and outputs the batch statistics batch_mean/batch_variance. Applicable to scenarios without the moving average update; used together with BNTrainingReduce.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update_v3/README.md">bn_training_update_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Update stage of the batch normalization training forward pass. Given the per-channel sum/square_sum produced by BNTrainingReduce, together with the scale factor scale and the offset offset, it applies the batch-normalization affine transformation to the input x and outputs the normalized result y; meanwhile, it outputs the batch statistics batch_mean/batch_variance (unbiased estimates) and the intermediates for backward propagation, reserve_1 (save_mean) and reserve_2 (save_variance, biased variance). Applicable to scenarios without the moving average update; used together with BNTrainingReduce.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3d_training_reduce/README.md">bn3d_training_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reduction stage of the 3D batch normalization training forward pass, summing and squaring over the N dimension and all spatial dimensions, keeping only the C dimension.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3_d_training_update/README.md">bn3_d_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The BN3DTrainingUpdate operator is the update stage of the 3D BatchNorm training process. It applies batch normalization to the input with the per-channel sum and square_sum produced by the preceding operator, outputs the normalized result y, and updates the running mean and running variance with factor as the EMA weight.</td>
  </tr>
  <tr>
    <td><a href="../../norm/bn_training_reduce_grad/README.md">bn_training_reduce_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reduce-grad stage of the batch normalization training backward pass. Given the upstream gradient grads, the forward input x, the per-channel statistics diff_scale/diff_offset produced by BNTrainingUpdateGrad, and scale/batch_mean/batch_variance, it computes the gradient y propagated back to x. This operator is generated in the GE graph by the fused expansion of FusedBatchNormGrad and is used together with BNTrainingUpdateGrad.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update_grad/README.md">bn_training_update_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Update stage of the batch normalization training backward pass. Given the backward gradient grads, the forward input x, and the per-channel statistics batch_mean/batch_variance, it computes the gradients of the scale factor and the offset, diff_scale/diff_offset (fp32). Used together with BNTrainingUpdate.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3_d_training_reduce_grad/README.md">bn3_d_training_reduce_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the final gradient of the 3D Batch Normalization training backward pass: combines the gradient of the loss with respect to the BN output with the per-channel statistics into the gradient of the loss with respect to the input x, supporting NCDHW/NDHWC layouts.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3d_training_update_grad/README.md">bn3d_training_update_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Per-channel parameter gradient reduction of the 3D Batch Normalization training backward pass: given the backward gradient grads, the forward input x, and the per-channel statistics batch_mean/batch_variance, it reduces over the batch and spatial dimensions to obtain the gradients of the scale factor and the offset, diff_scale/diff_offset (fp32), supporting NCDHW/NCHW/NHWC layouts. Used together with BN3DTrainingUpdate.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_reduce_v2/README.md">in_training_reduce_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First step of data normalization: keeps the N and C dimensions and computes the sum and sum of squares over the spatial dimensions.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_update_v2/README.md">in_training_update_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Instance normalization training update operator. Computes the instance statistics from the sum and square_sum output by the preceding stage, normalizes x, and optionally applies the gamma/beta affine transformation and updates the running statistics.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_update_grad_gamma_beta/README.md">in_training_update_grad_gamma_beta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Second stage of the InstanceNorm training backward pass. Sums res_gamma and res_beta along axis 0 respectively, keeping the reduction axes, to obtain pd_gamma and pd_beta.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_reduce_grad/README.md">in_training_reduce_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Gradient computation of the reduce stage in the InstanceNorm training backward pass. Computes the gradient pd_x of the input x from the upstream gradient dy, the forward input x, the reduction statistics (mean/variance), and res_gamma/res_beta.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/centralization/README.md">centralization</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the mean of the input tensor along the specified axis and subtracts it element-wise from the corresponding elements of the input, with the output keeping the same shape and data type as the input.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/deep_norm/README.md">deep_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies deep normalization to the elements of the input tensor x, standardizing each element into an output tensor with zero mean and unit variance by computing its mean and standard deviation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/deep_norm_grad/README.md">deep_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of DeepNorm, which computes the gradients of the tensors x, gx, and gamma, as well as the sum of the tensor dy.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/dua_quantize_add_layer_norm/README.md">dua_quantize_add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>DuaQuantizeAddLayerNorm is a complex computation that combines quantization, addition, and Layer Normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/euclidean_norm/README.md">euclidean_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The EuclideanNorm operator implements the Euclidean norm.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/gemma_rms_norm/README.md">gemma_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GemmaRmsNorm is a normalization operation commonly used in large models; compared with RmsNorm, it performs a +1 operation on gamma during computation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/gn_training_reduce/README.md">gn_training_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GNTrainingReduce is the statistics reduction operator of the GroupNorm training forward pass. It groups the channel dimension of the input x by num_groups, computes the two raw moments Σx and Σx² within each group, and outputs them as fp32. Used together with GNTrainingUpdate.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/gn_training_update/README.md">gn_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GNTrainingUpdate is the fused update operator of the GroupNorm training forward pass. It computes the mean and variance on the fly from the per-group sum/square_sum of GNTrainingReduce, normalizes x with an optional affine transformation, and outputs batch_mean/batch_variance on a bypass path.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm/README.md">group_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GroupNorm divides the channel axis of the input into multiple groups and independently computes the population mean and population variance for each sample and each group.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_grad/README.md">group_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GroupNorm computes the group normalization result of the input tensor, the mean, and the reciprocal of the standard deviation. This operator is the backward computation of GroupNorm, used to compute the gradients of the input tensors so that model parameters can be updated during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_silu_quant/README.md">group_norm_silu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the group normalization of the input self, the mean meanOut, the reciprocal of the standard deviation rstdOut, and the quantization result out of the silu output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_silu/README.md">group_norm_silu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the group normalization result out of the input self, the mean meanOut, the reciprocal of the standard deviation rstdOut, and the silu output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_swish/README.md">group_norm_swish</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the group normalization result out of the input x, the mean meanOut, the reciprocal of the standard deviation rstdOut, and the swish output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_swish_grad/README.md">group_norm_swish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operation of aclnnGroupNormSwish.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_v2/README.md">group_norm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the group normalization result out of the input x, the mean meanOut, and the reciprocal of the standard deviation rstdOut.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/inplace_add_layer_norm/README.md">inplace_add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An algorithm that combines in-place addition and layer normalization. The output parameters `x1` (`y` in the formula) and `x2` (`x` in the formula) reuse the input addresses of the input parameters `x1` and `x2`, implementing the InplaceAddLayerNorm function.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/inplace_add_rms_norm/README.md">inplace_add_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The AddRmsNorm operator fuses the Add operator before RmsNorm, reducing data movement in and out. InplaceAddRmsNorm is an operation that combines in-place addition and RMS normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_infer_v2/README.md">in_infer_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Instance normalization inference operator. Given the statistics mean/variance for each (N, C), it normalizes the input x with an optional gamma/beta affine transformation, and passes mean/variance through to the batch_mean/batch_variance outputs. Unlike InstanceNorm, this operator does not compute statistics inside the operator but directly uses externally given values, and is commonly used in graph fusion scenarios.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/instance_norm/README.md">instance_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs Instance Normalization. Compared with BatchNorm, InstanceNorm normalizes over the instances of each sample instead of over the entire batch, which makes it better suited for data such as images.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/instance_norm_v3/README.md">instance_norm_v3</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm/README.md">layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs normalization with mean 0 and standard deviation 1 on the specified layer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_grad/README.md">layer_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of LayerNorm. Used to compute the gradients of the input tensors so that model parameters can be updated during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_grad_v3/README.md">layer_norm_grad_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of LayerNormV4. Used to compute the gradients of the input tensors so that model parameters can be updated during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_quant/README.md">layer_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator fuses the LayerNorm output with downstream quantization operators, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_v3/README.md">layer_norm_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs normalization with mean 0 and standard deviation 1 on the specified layer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_v4/README.md">layer_norm_v4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs normalization with mean 0 and standard deviation 1 on the specified layer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_v2/README.md">lp_norm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
     <td>Returns the matrix norm or vector norm of the given tensor.</td>
   </tr>
   <tr>
     <td>norm</td>
     <td><a href="../../norm/lp_norm_update_v2/README.md">lp_norm_update_v2</a></td>
     <td>✓</td>
     <td>✓</td>
     <td>✓</td>
     <td>✓</td>
     <td>AI Core</td>
     <td>Update-stage operator of the two-step Lp norm computation, which computes y=max(x^(1/p),epsilon).</td>
   </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_reduce/README.md">lp_norm_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reduction stage of the Lp norm computation, which performs count, sum, power-sum, max, or min reductions on |x| along axes, without taking the 1/p-th root.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_update/README.md">lp_norm_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Operator function: computes the p-th root step of the Lp norm, outputting y = max(x^(1/p), eps_eff). Only GEIR graph-mode invocation is supported.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/masked_softmax_with_rel_pos_bias/README.md">masked_softmax_with_rel_pos_bias</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces the part of Swin Transformer where window attention is used to compute softmax.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/multi_add_rms_norm_dynamic_quant/README.md">multi_add_rms_norm_dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models. DynamicQuant is an operator that performs symmetric dynamic quantization on input tensors. The MultiAddRmsNormDynamicQuant operator fuses the n Add operators before RmsNorm and the DynamicQuant operator fed by the RmsNorm output, reducing data movement in and out (n supports 0 to 4).
    </td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/mvn_v2/README.md">mvn_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Mean-variance normalization operator, which computes the mean and standard deviation of the input tensor along the specified axes and performs the normalization y=(x-mean)/(std+eps).</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/quantize_add_layer_norm/README.md">quantize_add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An operation that combines quantization, addition, and layer normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/quantized_batch_norm/README.md">quantized_batch_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Dequantizes the input tensor, then performs normalization with the inputs weight, bias, and epsilon, and finally quantizes with the inputs outputScale and outputZeroPoint.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/renorm/README.md">renorm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Returns a tensor in which each subtensor of the input tensor self along dimension dim is normalized so that its p-norm is below the maxnorm value.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm/README.md">rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_grad/README.md">rms_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of RmsNorm. Used to compute the gradient of RmsNorm, that is, to compute the gradients of the input tensors during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_update_grad/README.md">in_training_update_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First stage of the InstanceNorm training backward pass. Reduces over the spatial dimensions, computing res_gamma=Σ(dy·x_norm) and res_beta=Σdy, and keeps the per-(N,C) partial sums.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/instance_norm_grad/README.md">instance_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of InstanceNorm. Computes the gradients pd_x, pd_gamma, and pd_beta of the input x, the scale gamma, and the shift beta.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/l2_normalize/README.md">l2_normalize</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the L2 normalization of the input tensor along the specified axes, with the output shape and data type identical to the input.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/l2_normalize_grad/README.md">l2_normalize_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of L2Normalize. Computes the gradient dx of the input x.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_grad_quant/README.md">rms_norm_grad_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNormGrad is the operator used to compute the gradient of RmsNorm, that is, to compute the gradients of the input tensors during backward propagation. The RmsNormGradQuant operator fuses RmsNormGrad and Quantize: after RmsNormGrad computes dx, the quant computation is performed, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_quant/README.md">rms_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The RmsNormQuant operator fuses RmsNorm with the Quantize operator after RmsNorm, reducing data movement in and out.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_quant_v2/README.md">rms_norm_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The RmsNormQuantV2 operator fuses RmsNorm and the RmsNorm output with one or two Quantize operators, reducing data movement in and out.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_quant_v3/README.md">rms_norm_quant_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. The RmsNormQuantV3 operator fuses RmsNorm and the RmsNorm output with one or two Quantize operators, reducing data movement in and out. In addition, it adds an Rstd output on top of RmsNormQuantV2.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_dynamic_mx_quant/README.md">rms_norm_dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. DynamicMxQuant is an operator that performs dynamic MX quantization grouped by blocksize along the trailing axis. The RmsNormDynamicMxQuant operator fuses the DynamicMxQuant operator fed by the RmsNorm output, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_dynamic_quant/README.md">rms_norm_dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models; compared with LayerNorm, it removes the mean-subtraction part. DynamicQuant is an operator that performs symmetric dynamic quantization on input tensors. The RmsNormDynamicQuant operator fuses RmsNorm normalization with DynamicQuant dynamic quantization, reducing data movement in and out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_backward_elemt/README.md">sync_batch_norm_backward_elemt</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SyncBatchNormBackwardElemt operator computes the element-wise gradients of the input tensors so that model parameters can be updated during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_backward_reduce/README.md">sync_batch_norm_backward_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SyncBatchNormBackwardReduce computes the weight gradient gradWeight and the intermediate sumDyXmu required by the BatchNorm operation during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_gather_stats/README.md">sync_batch_norm_gather_stats</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SyncBatchNormGatherStats operator gathers the mean and variance from all devices and updates the global mean and variance.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_gather_stats_fused/README.md">sync_batch_norm_gather_stats_fused</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The SyncBatchNormGatherStatsFused operator computes the global mean and the reciprocal of the global standard deviation during BatchNormTraining, and updates the global variance.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_gather_stats_with_counts/README.md">sync_batch_norm_gather_stats_with_counts</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_bn_training_update/README.md">sync_bn_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SyncBNTrainingUpdate operator updates the global mean during BatchNormTraining.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/advance_step/README.md">advance_step</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>vLLM is a high-performance LLM inference and serving framework focused on optimizing the inference efficiency of large language models. Its core features include PageAttention and efficient memory management. The advance_step operator mainly advances the inference step, that is, updates the model state in each generation step and produces the new inputTokens, inputPositions, seqLens, and slotMapping, improving inference efficiency for vLLM.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adadelta/README.md">apply_adadelta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the Adadelta optimizer: with the current gradient, the squared-gradient accumulator accum, and the squared-update accumulator accum_update, it updates the weight parameter var as well as accum and accum_update in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part1/README.md">apply_came_part1</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the row, column, and global statistics of the first stage of the CAME optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part3/README.md">apply_came_part3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the first-moment update of the third stage of the CAME optimizer, as well as the row, column, and global statistics.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adadelta/README.md">inplace_apply_adadelta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Three-output in-place parameter update of the Adadelta optimizer: with the current gradient, the squared-gradient accumulator accum, and the squared-update accumulator accum_update, it updates the weight parameter var as well as accum and accum_update in place through three explicit in-place output ports.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adagrad_da/README.md">inplace_apply_adagrad_da</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the core update operation of the Adagrad Dual Averaging optimizer, used for parameter updates in deep learning model training.</td>
  </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adagrad_v2/README.md">inplace_apply_adagrad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the single-step parameter update of the Adagrad V2 optimizer, updating the weight parameter var and the gradient accumulator accum in place.</td>
   </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adam_with_amsgrad/README.md">inplace_apply_adam_with_amsgrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the in-place parameter update of the Adam optimizer with the AMSGrad correction, updating the weight parameter var, the first moment m, the second moment v, and the second-moment historical maximum vhat — four state tensors — in place.</td>
   </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_ftrl_v2/README.md">inplace_apply_ftrl_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Single-step parameter update operator of the FTRL-Proximal online learning optimization algorithm, updating the three state tensors var/accum/linear in place.</td>
   </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_ftrl/README.md">inplace_apply_ftrl</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the single-step parameter update of the FTRL-Proximal optimizer, updating the three state variables var, accum, and linear in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_proximal_adagrad/README.md">inplace_apply_proximal_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>In-place dual-output version of ApplyProximalAdagrad, exposing both var and accum as explicit output ports (in-place aliases), fully reflecting the in-place update semantics of the Proximal Adagrad algorithm and benchmarked against the TensorFlow ApplyProximalAdagrad API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_add_sign/README.md">inplace_apply_add_sign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the in-place parameter update of the AddSign optimizer: with the momentum accumulator m, the gradient grad, and the scalar parameters lr/alpha/sign_decay/beta, it updates the weight parameter var and the momentum accumulator m in place, benchmarked against the TensorFlow ResourceApplyAddSign API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_apply_optimizer_assign/README.md">lamb_apply_optimizer_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LAMB optimizer: performs the Adam moment update of the parameters and the update computation after bias correction.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_apply_weight_assign/README.md">lamb_apply_weight_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LAMB optimizer: performs the trust-ratio weight update.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_next_m_v/README.md">lamb_next_m_v</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator: performs the Adam moment update and the update computation after bias correction.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_next_m_v_with_decay/README.md">lamb_next_m_v_with_decay</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator (with weight decay): performs the Adam moment update and the update computation after bias correction.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_next_right/README.md">lamb_next_right</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator: computes the second moment next_v and the denominator of update.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_update_with_lr/README.md">lamb_update_with_lr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator: computes the trust ratio, clips it, and updates the parameters.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_update_with_lr_v2/README.md">lamb_update_with_lr_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator (trust-ratio weight update, with clipping): computes the trust ratio, clips it, and updates the parameters.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lars_v2_update/README.md">lars_v2_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LARS-V2 optimizer gradient update: adaptively adjusts the trust coefficient of the gradient according to the L2 norm of the weight, and computes the updated gradient.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adamax/README.md">apply_adamax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the AdaMax optimizer, an Adam variant based on the infinity norm: with the current gradient, it updates the first moment m and the infinity norm v, and updates the weight parameter var as well as m and v in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part4/README.md">apply_came_part4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Stage 4 of the CAME optimizer (parameter update stage): updates the parameter param according to the CAME update rules using the confidence factors r and c, and writes the updated param, r, and c back; sum_r and global_shape are optional inputs — when absent, the reduction is performed inside the kernel and the local shape is used.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_ada_max/README.md">inplace_apply_ada_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the AdaMax optimizer, an Adam variant based on the infinity norm: with the current gradient, it updates the first moment m and the infinity norm v, and updates the weight parameter var as well as m and v in place. The output ports var/m/v share their names with the inputs (GE in-place aliases); the output memory is aliased to the input memory to implement the in-place update.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_rms_prop/README.md">apply_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the RMSProp optimizer (non-centered version): with the current gradient, it updates the moving average of squared gradients ms and the momentum accumulator mom, and updates the weight parameter var as well as ms and mom in place. Benchmarked against the TensorFlow tf.raw_ops.ApplyRMSProp API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_rms_prop/README.md">inplace_apply_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the RMSProp optimizer, updating the weight var, the moving average of squared gradients ms, and the momentum accumulator mom through three explicit in-place outputs; this repository provides the Ascend950/GEIR implementation.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_centered_rms_prop/README.md">apply_centered_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the Centered RMSProp optimizer: on top of standard RMSProp, it additionally maintains the moving average of first-order gradients mg and uses ms - mg² as the variance estimate. With the current gradient, it updates mg, ms, and the momentum accumulator mom, and updates the weight parameter var as well as mg, ms, and mom in place. Benchmarked against the TensorFlow tf.raw_ops.ApplyCenteredRMSProp API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_centered_rms_prop/README.md">inplace_apply_centered_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>In-place implementation of the Centered RMSProp optimizer step: each training step performs in-place updates on a group of persistent states (var/mg/ms/mom), with output tensors sharing GM addresses with the corresponding input tensors to reduce memory usage. epsilon is added inside the sqrt (sqrt(ms - mg² + ε)), benchmarked against the TensorFlow ResourceApplyCenteredRMSProp API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adagrad_d/README.md">apply_adagrad_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ApplyAdagrad is the core update operation of the adaptive gradient algorithm, mainly used to update model parameters in optimizers such as stochastic gradient descent.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adagrad/README.md">apply_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ApplyAdagrad is the core update operation of the adaptive gradient algorithm, mainly used to update model parameters in optimizers such as stochastic gradient descent.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_w_v2/README.md">apply_adam_w_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the adamW optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part2/README.md">apply_came_part2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs stage 2 of the 4-part split of the CAME optimizer (Confidence-guided Adaptive Memory Efficient optimizer): performs the EMA update of the row/column/total gradient statistics produced by Part1 with the row/column second moments r/c of the previous step, computes the normalized update direction u and the sum of squares sum_square_u with confidence normalization, and updates r and c in place for Part3/Part4 to consume.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/adam_apply_one/README.md">adam_apply_one</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For one parameter of a model (such as a weight), performs the single-step computation and update of the Adam optimization algorithm.</td>
  </tr>
  <tr>
    <td>math</td>
    <td><a href="../../optim/adam_apply_one_assign/README.md">adam_apply_one_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs one parameter update of the Adam optimizer, with 10 inputs and 3 outputs, supporting broadcast.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/adam_apply_one_with_decay/README.md">adam_apply_one_with_decay</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For one parameter of a model (such as a weight), performs the single-step computation and update of the Adam optimization algorithm, adding weight decay on top of adam_apply_one.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/adam_apply_one_with_decay_assign/README.md">adam_apply_one_with_decay_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For one parameter of a model (such as a weight), performs the single-step computation and update of the Adam optimization algorithm, adding the assignment operation on top of adam_apply_one_with_decay to ensure the updated values are saved correctly.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_gradient_descent/README.md">apply_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Used to update model parameters during gradient descent training.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_gradient_descent/README.md">apply_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Used to update model parameters during gradient descent training.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_fused_ema_adam/README.md">apply_fused_ema_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the FusedEmaAdam fused optimizer, which combines the Adam optimizer with the exponential moving average (EMA) technique.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_proximal_adagrad/README.md">apply_proximal_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Optimizer that combines the Adagrad adaptive learning rate with the FOBOS (Forward-Backward Splitting) Proximal algorithm: it adaptively adjusts the learning rate based on the squared-gradient accumulator and updates the model parameters in place through soft thresholding (L1 regularization) and scaling (L2 regularization).</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_mul_apply_keras_momentum/README.md">fused_mul_apply_keras_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused operator of the Keras-style Momentum SGD optimizer: fuses a gradient multiplication and then updates the weight var and the momentum accumulator accum in place according to the Momentum SGD formula, supporting both standard Momentum and Nesterov Momentum modes.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_sgd/README.md">fused_sgd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the FusedSgd fused optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sgd/README.md">sgd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Update operator of the stochastic gradient descent optimizer with momentum, updating the weight parameters in place according to the SGD formula combining weight_decay, dampening, and Nesterov momentum, while writing the momentum accumulator accum and the first-step flag stat back in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_adamw/README.md">fused_adamw</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the adamw fused optimizer with tensorlist inputs.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_adam/README.md">fused_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the adam fused optimizer with tensorlist inputs.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_avg_pool3d/README.md">adaptive_avg_pool3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 3D adaptive average pooling on the input tensor with the specified 3D output shape information.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_avg_pool2d/README.md">adaptive_avg_pool2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 2D adaptive average pooling on the input tensor with the specified 2D output shape information.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_avg_pool3d_grad/README.md">adaptive_avg_pool3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of AdaptiveAvgPool3d.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool2d/README.md">adaptive_max_pool2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the kernel size for each window from the input output_size and performs 2D max pooling on the input x, outputting the pooled values y and the indices.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool3d/README.md">adaptive_max_pool3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the kernel size for each window from the input outputSize and performs 3D max pooling on the input self, outputting the pooled values outputOut and the indices indicesOut. The difference between aclnnAdaptiveMaxPool3d and aclnnMaxPool3d is that only the outputSize needs to be specified, and the pooling regions are divided according to outputSize.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool2d/README.md">adaptive_max_pool2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Computes the kernel size for each window from the input outputSize and performs 2D max pooling on the input self, outputting the pooled values outputOut and the indices indicesOut. The difference between aclnnAdaptiveMaxPool2d and aclnnMaxPool2d is that only the outputSize needs to be specified, and the pooling regions are divided according to outputSize.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool3d_grad/README.md">adaptive_max_pool3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of the forward adaptive max pooling, which backfills the gradient at the coordinates of each adaptive window maximum and accumulates at identical coordinates.</td>
  </tr>
    <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool/README.md">avg_pool</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 2D average pooling on the input tensor with a window of kH * kW and strides of sH * sW, where k is the kernelSize indicating the pooling window size and s is the stride indicating the pooling stride.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool1_d/README.md">avg_pool1d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 1D average pooling on the last dimension of the input tensor, supporting asymmetric padding, ceil_mode output length correction, and count_include_pad denominator selection.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool1d_avg_matrix/README.md">avg_pool1d_avg_matrix</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Generates the average matrix weights for the 1DAvgPool backward propagation scenario.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_v2/README.md">avg_pool_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 2D average pooling on the input tensor with a window of kH * kW and strides of sH * sW, where k is the kernelSize indicating the pooling window size and s is the stride indicating the pooling stride.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_v2_grad/README.md">avg_pool_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of 2D average pooling, computing the input gradient of the 2D average pooling forward pass.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool3_d/README.md">avg_pool3_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 3D average pooling on the input tensor with a window of kD * kH * kW and strides of sD * sH * sW, where k is the kernelSize indicating the pooling window size and s is the stride indicating the pooling stride.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool3_d_grad/README.md">avg_pool3_d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of 3D average pooling, computing the input gradient of the 3D average pooling forward pass.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/dilation2_d/README.md">dilation2_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a sliding-window operation independently on each channel of the input image: at each window position, the maximum of the sum of the input value and the filter value is taken as the output.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/global_lp_pool/README.md">global_lp_pool</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Lp norm over the spatial dimensions of the input tensor: y = (sum(|x|^p))^(1/p).</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3_d/README.md">max_pool3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 3D max pooling on the input channels of the input signal.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_v2/README.md">max_pool_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on 4D input tensors.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_ext2/README.md">max_pool_ext2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on 4D input tensors. Supports both NHWC and NCHW data formats and both SAME and VALID padding modes.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_v3/README.md">max_pool_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on 3D or 4D input tensors.</td>
  </tr>
    <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_v3_grad/README.md">max_pool_v3_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the backward propagation (grad) of max pooling on 4D input tensors.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_with_argmax/README.md">max_pool_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 2D max pooling on the input data, outputting both the pooled maxima and the indices of their positions.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_with_argmax_v3/README.md">max_pool_with_argmax_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 2D max pooling on the input data.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad_with_argmax/README.md">max_pool_grad_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient computation of the forward max pooling MaxPoolWithArgmax.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad_grad_with_argmax/README.md">max_pool_grad_grad_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Second-order gradient backward propagation of max pooling, which gathers values from the grad tensor into output according to the argmax indices.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad_with_argmax_v3/README.md">max_pool_grad_with_argmax_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of the forward max pooling MaxPoolGradWithArgmaxV3.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad/README.md">max_pool_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the forward max pooling, which backfills the gradient at the coordinates of each window maximum and accumulates at identical coordinates.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3d_grad_with_argmax/README.md">max_pool3d_grad_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the forward max pooling, which backfills the gradient at the coordinates of each window maximum and accumulates at identical coordinates.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3d_grad/README.md">max_pool3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation after the forward max pooling, which backfills the gradient at the coordinates of each window maximum and accumulates at identical coordinates.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_3d_grad_grad/README.md">max_pool_3d_grad_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Second-order gradient of 3D max pooling, which takes values from grads according to the first matching position of orig_x and orig_y; when there is no match, the grads within the valid windows are accumulated in a fixed order.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3d_with_argmax_v2/README.md">max_pool3d_with_argmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 3D max pooling on the input channels of the input signal, outputting the pooled values out and the indices indices.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_update/README.md">avg_pool_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the updated values of average pooling, dividing the summed pooling result by the actual number of valid elements covered by the pooling window to obtain the average.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/psroi_pooling_v2/README.md">psroi_pooling_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs position-sensitive RoI average pooling on the input feature map, applicable to object detection networks such as R-FCN.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/psroi_pooling_grad_v2_d/README.md">psroi_pooling_grad_v2_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Scatters the upstream gradient of PS ROI Pooling back into the input feature map space according to the position-sensitive channel mapping and the bin areas.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/roi_pooling/README.md">roi_pooling</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on the input feature map by ROI region, outputting fixed-size pooled results, used for tasks such as object detection.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/act_ulq_clamp_max_grad/README.md">act_ulq_clamp_max_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator of the ULQ quantization-aware training clamp upper-bound truncation, outputting a 0-dimensional scalar.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/act_ulq_clamp_min_grad/README.md">act_ulq_clamp_min_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator of the ULQ quantization-aware training clamp lower-bound truncation, outputting a 0-dimensional scalar.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/acts_ulq/README.md">acts_ulq</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs uniform linear quantization (ULQ) on the input data, supporting broadcast and a fixed lower bound, and outputs the quantization result, the upper/lower bound masks, and the quantization loss.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/acts_ulq_input_grad/README.md">acts_ulq_input_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward input gradient operator of ActsULQ uniform linear quantization, which gates the upstream gradient element-wise with the upper/lower bound masks: x_grad = y_grad * clamp_min_mask * clamp_max_mask.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/anti_mx_quant/README.md">anti_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the FLOAT4/FLOAT8 tensor obtained by DynamicMxQuant quantization back to FLOAT16/BFLOAT16/FLOAT32 format.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_anti_quant/README.md">ascend_anti_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the input x with the input scale and offset.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_anti_quant_v2/README.md">ascend_anti_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the input x with the input scale and offset.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_dequant/README.md">ascend_dequant</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_quant/README.md">ascend_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the input x with the input scale and offset, where the size of scale and offset must be the last dimension of x or 1.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_quant_v2/README.md">ascend_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the input x, supporting setting axis to specify the axis corresponding to scale and offset; the shape of scale and offset must be equal to 1 or the specified axis of x. Currently, axis supports the last two dimensions.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_requant/README.md">ascend_requant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantize-requantize operator in the INT8 static-quantization inference chain: it requantizes the INT32 accumulation results produced by upstream Conv/MatMul with INT8 weights back to INT8 according to the dequantization scale factor, serving as the input to the next INT8 computation.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequant_bias/README.md">dequant_bias</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the input x, converting the input int32 data to FLOAT16/BFLOAT16 output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequant_situ_quant/README.md">dequant_situ_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds dequant and quant operations before and after the Situ activation function, computing DequantSituQuant on x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequant_swiglu_quant/README.md">dequant_swiglu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds dequant and quant operations before and after the Swish-gated linear unit activation function, computing DequantSwigluQuant on x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequantize/README.md">dequantize</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the quantized integer tensor, converting it back to floating point.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_block_quant/README.md">dynamic_block_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Divides the input tensor into multiple data blocks with the given row_block_size and col_block_size and quantizes at the granularity of data blocks. In each block, the quantization parameter scale of the current block is computed first, and the input is quantized according to scale. It outputs the final quantization result and the quantization parameter scale of each block.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant/README.md">dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-token symmetric dynamic quantization on the input tensor.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_dual_level_mx_quant/README.md">dynamic_dual_level_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Divides the input twice with the given level0BlockSize and level1BlockSize and, at the granularity of data blocks, performs two-level MX quantization with a target data type of the FLOAT4 types.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_block_quant/README.md">grouped_dynamic_block_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes each group at the granularity of basic blocks according to the starting value of the passed group index, and outputs the quantization parameter scale.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_mx_quant/README.md">grouped_dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs dynamic MX quantization with float4/float8 target data types for each group at the granularity of basic blocks according to the starting value of the passed group index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_mx_quant_with_dual_axis/README.md">grouped_dynamic_mx_quant_with_dual_axis</a></td>
    <td>√</td>
    <td>√</td>
    <td>√</td>
    <td>√</td>
    <td>AI Core</td>
    <td>Performs float8 dynamic MX quantization on the input data along both the last dimension and the second-to-last dimension according to the passed group index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_block_mx_quant/README.md">dynamic_block_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs MX quantization on the input variable with data blocks (32*32) as basic blocks, converting to the target data type.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/mx_to_block_mx_quant/README.md">mx_to_block_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts FP4 MX format data with the FP8_E8M0 scale factor to the FP8 block-quantized format, outputting the quantization scales in both the -1 and -2 axis directions.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_mx_quant/README.md">dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouped float8 dynamic quantization on the input data.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant_update_scatter/README.md">dynamic_quant_update_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Automatically fuses the DynamicQuantV2 and ScatterUpdate single operators into the DynamicQuantUpdateScatterV2 fused operator to implement INT4 asymmetric quantization.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant_update_scatter_v2/README.md">dynamic_quant_update_scatter_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Automatically fuses the DynamicQuantV2 and ScatterUpdate single operators into the DynamicQuantUpdateScatterV2 fused operator to implement INT4 asymmetric quantization.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant_v2/README.md">dynamic_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-token symmetric/asymmetric dynamic quantization on the input tensor. In MOE scenarios, the smooth_scales of each expert are different and are distinguished according to the input group_index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_affine_cachemask/README.md">fake_quant_affine_cachemask</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For the input data self, performs fake quantization on the input self along the specified axis axis with scale and zeroPoint, updates the value range of the fake-quantized output according to quantMin and quantMax, and finally returns the result out and the position mask mask.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_args/README.md">fake_quant_with_min_max_args</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-tensor fake quantization on the input x: after adjusting min/max to integer multiples of the quantization step size with the Nudge algorithm, it performs the quantize-dequantize operation.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_args_gradient/README.md">fake_quant_with_min_max_args_gradient</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator of FakeQuantWithMinMaxArgs, which builds a 0/1 mask from the nudged nudgedMin/nudgedMax to gate the gradient by multiplication.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars/README.md">fake_quant_with_min_max_vars</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-tensor fake quantization on the input x: after adjusting min/max to integer multiples of the quantization step size with the Nudge algorithm, it performs the quantize-dequantize operation. The difference from FakeQuantWithMinMaxArgs is that min/max are trainable variables (tensor inputs) that participate in gradient updates, applicable to quantization-aware training.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars_gradient/README.md">fake_quant_with_min_max_vars_gradient</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator of FakeQuantWithMinMaxVars, used for the backward propagation of quantization-aware training. It builds a 0/1 mask from the nudged nudgedMin/nudgedMax to gate the gradient by multiplication, and computes the sum of the out-of-range gradients of min/max.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars_per_channel/README.md">fake_quant_with_min_max_vars_per_channel</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-channel fake quantization on the input x: each channel along the last axis independently performs the Nudge quantize-dequantize operation with its own min/max. Each channel has independent quantization parameters, which better adapts to the numerical range differences across channels, suitable for quantization-aware training.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars_per_channel_gradient/README.md">fake_quant_with_min_max_vars_per_channel_gradient</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator of FakeQuantWithMinMaxVarsPerChannel, used for the backward propagation of per-channel quantization-aware training. It builds a 0/1 mask from the per-channel nudged nudgedMin/nudgedMax to gate the gradient by multiplication, and computes the per-channel sum of the out-of-range gradients of min/max.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../matmul/flat_quant/README.md">flat_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This fused operator performs two small matrix multiplications on the input matrix x at once, that is, right-multiplying by the input matrix kroneckerP2 and left-multiplying by the input matrix kroneckerP1, and then performs per-token quantization on the matrix multiplication result.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/group_quant/README.md">group_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouped quantization on the input x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/quant_max/README.md">quant_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the input x with the input scale and computes the maximum of the absolute values amax of the input x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_quant_max/README.md">grouped_quant_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouped quantization on the input x with the input scale, and computes the maximum of the absolute values amax of the input x group by group.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/quantize/README.md">quantize</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the input tensor x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swi_glu_quant/README.md">swi_glu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds a quant operation after the SwiGlu activation function, computing SwiGluQuant on the input x, supporting int8 or int4 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_mx_quant/README.md">swiglu_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds an mx_quant operation after the SwiGlu activation function, computing SwigluMxQuant on the input x, supporting FP8 or FP4 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/situ_mx_quant/README.md">situ_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses the Situ activation function with dynamic MX quantization, computing SituMxQuant on the input x, supporting FP8 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_mx_quant_with_dual_axis/README.md">swiglu_mx_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Adds a group_mx_quant operation after the SwiGlu activation function, computing simultaneous quantization along the -1 and -2 axes after the Swiglu operation on the input x, supporting FP8 or FP4 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_backward_mx_quant_with_dual_axis/README.md">swiglu_backward_mx_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Adds a group_mx_quant operation after the backward gradient computation function of the SwiGlu activation, computing simultaneous quantization along the -1 and -2 axes after the Swiglu backward-gradient operation on the input x, supporting FP8 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/trans_quant_param/README.md">trans_quant_param</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI CPU</td>
    <td>This operator does not have an Ascend C implementation yet. Contributions are welcome. For how to contribute, see the <a href="../../CONTRIBUTING.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/trans_quant_param_v2/README.md">trans_quant_param_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts the data type of the quantization parameter scale, converting FLOAT32 data to the UINT64 type required by the hardware.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ifmr/README.md">ifmr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A quantization method for input feature map reconstruction.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/wts_arq/README.md">wts_arq</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>AMCT quantization-aware training (QAT) scenario.</td>
  </tr>
   <tr>
    <td>rnn</td>
    <td><a href="../../rnn/bidirection_lstm/README.md">bidirection_lstm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs LSTM network computation, receiving the input sequence and the initial state, and returning the output sequence and the final state.</td>
  </tr>
    <tr>
    <td>rnn</td>
    <td><a href="../../rnn/bidirection_lstmv2/README.md">bidirection_lstmv2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs LSTM network computation, receiving the input sequence and the initial state, and returning the output sequence and the final state.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_augru/README.md">dynamic_augru</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements a gated recurrent unit whose update gate is modulated by attention scores, returning the full hidden-state sequence and the gating intermediates, with support for valid sequence lengths and element-wise mask control.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_augru_grad/README.md">dynamic_augru_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operator of the GRU with attention-based update gate (AUGRU), which computes the gradients of the input, the initial hidden state, the weights, and the biases via BPTT, and outputs the attention gradient dw_att.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_gru/README.md">dynamic_gru</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Whole-loop forward operator for the single-layer unidirectional GRU (gated recurrent unit), completing the dual-gate GEMM, candidate-gate GEMM, and gated element-wise updates for all time steps in a single call; it absorbs variable-length sequence masking (passing seq_length activates frozen masking). Only GEIR/GE graph-mode invocation is supported; no aclnn API is provided.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/block_lstm_grad/README.md">block_lstm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the unified backward computation of TF BlockLSTMGrad (V1+V2). Based on the forward inputs and forward caches, it computes the gradients of the input, weights, biases, and gates of BlockLSTM.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/block_lstm/README.md">block_lstm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs LSTM network computation, corresponding to TensorFlow's BlockLSTM/BlockLSTMV2. It receives the input sequence and the initial state in time-major order, pulls the loop over all time steps into a single kernel launch, and returns the output sequences of each gate and state.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_rnn/README.md">dynamic_rnn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Basic recurrent neural network operator used to process sequence data. It passes temporal information through the hidden state, suitable for data with time/order dependencies.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_rnnv2/README.md">dynamic_rnnv2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Basic recurrent neural network operator used to process sequence data. It passes temporal information through the hidden state, suitable for data with time/order dependencies; only single-layer RNN is supported.</td>
  </tr>
    <tr>
    <td>rnn</td>
    <td><a href="../../rnn/gru/README.md">gru</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements Gated Recurrent Unit (GRU) computation, supporting multi-layer stacking, bidirectionality, and both fixed-length and variable-length sequence (PackedSequence) input modes. In training mode it can output the intermediate results of each gate (r, z, n, hn, h) for backward propagation.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/gru_block_cell/README.md">gru_block_cell</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fully fused single-step forward operator for GRU (reset_before semantics), benchmarked against TensorFlow's GRUBlockCell: a single call fuses the gate GEMM, candidate GEMM, sigmoid/tanh gate activations, and the hidden-state update, outputting the four [B, H] tensors r/u/c/h. Only float32 and ND format are supported, GEIR-only delivery.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/gru_block_cell_grad/README.md">gru_block_cell_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of a single GRU time step, outputting the gradients of the input, the previous hidden state, and the gate pre-activations.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/gru_grad/README.md">gru_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of GRU, computing the gradients of the forward input, weights params, and initial state hx.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/lstm_block_cell_grad/README.md">lstm_block_cell_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the LSTMBlockCell unit (with peephole connections): cs_prev_grad, the concatenated four-gate gradient dicfo, and the three peephole weight gradients, benchmarked against TensorFlow tf.raw_ops.LSTMBlockCellGrad.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/lstm_block_cell/README.md">lstm_block_cell</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LSTM single-step cell forward computation, fusing the projection GEMM and the ICFO four-gate activation, outputting the seven [B, H] tensors i/cs/f/o/ci/co/h. Only float32/float16 and ND format are supported, GEIR-only delivery.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_max/README.md">unsorted_segment_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>unsorted_segment_max mainly computes the maximum of a tensor by segments.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_min/README.md">unsorted_segment_min</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>unsorted_segment_min mainly computes the minimum of a tensor by segments.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_sum/README.md">unsorted_segment_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>unsorted_segment_sum mainly sums a tensor by segments.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_prod/README.md">unsorted_segment_prod</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>unsorted_segment_prod mainly computes the product of a tensor by segments.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/tensor_scatter_sub/README.md">tensor_scatter_sub</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Copies x to the output y, then subtracts the corresponding slices of updates from y one by one at the positions specified by indices; repeated indices are serially accumulated in input order, so the result is deterministic.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/single_layer_lstm/README.md">single_layer_lstm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Forward computation of the single-layer unidirectional LSTM, outputting the hidden-state sequence plus the gate values and states used for backward propagation.</td>
  </tr>
  <tr>
    <td>rnn</td>
      <td><a href="../../rnn/single_layer_lstm_grad/README.md">single_layer_lstm_grad</a></td>
      <td>✓</td>
      <td>✓</td>
      <td>✓</td>
      <td>✗</td>
      <td>AI Core</td>
      <td>Backward propagation of the single-layer unidirectional LSTM, computing the gradients of the forward input x, weight w, bias b, initial hidden state initH, and initial cell state initC.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_gru_cell/README.md">thnn_fused_gru_cell</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the fused gated computation for a single time step of the GRU (Gated Recurrent Unit): given two gate pre-activations (input side and hidden side), the previous hidden state, and two optional biases, a single computation produces the new hidden state hy and the intermediate storage reused by the backward computation.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_lstm_cell/README.md">thnn_fused_lstm_cell</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the computation following the matrix multiplication in the single-step forward computation of the LSTM Cell (Long Short-Term Memory network unit).</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_lstm_cell_grad/README.md">thnn_fused_lstm_cell_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of the remaining computation after matmul of the four gates in LSTMCell, computing the gradients of the pre-activation values gates, the input cx, and the bias b.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_gru_cell_grad/README.md">thnn_fused_gru_cell_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the remaining computation after matmul of the three gates in GRUCell, computing the gradients of the forward pre-activation values gates, the forward workspace (the five planes [r,z,n,hx,hn]), and the input hx and bias b.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/modulate_grad/README.md">modulate_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of the Modulate operator, computing the gradients of the inputs x, scale, and shift from the output gradient.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/multi_scale_deformable_attention_grad/README.md">multi_scale_deformable_attention_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The MultiScaleDeformableAttention forward operator iterates over the sampling points of feature maps of different sizes through parameters such as the sampling locations (sample location), attention weights, the mapped value features, the starting indexes of the multi-scale features, and the spatial sizes of the multi-scale feature maps (used to convert the sampling locations from normalized values to absolute positions). The backward operator computes the gradients of the inputs from the contribution of the forward inputs to the output and the initial gradient.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/multi_scale_deformable_attn_function/README.md">multi_scale_deformable_attn_function</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Iterates over the sampling points of feature maps of different sizes through parameters such as the sampling locations (sample location), attention weights, the mapped value features, the starting indexes of the multi-scale features, and the spatial sizes of the multi-scale feature maps (used to convert the sampling locations from normalized values to absolute positions).</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/normalize_bbox/README.md">normalize_bbox</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts the absolute pixel coordinates of the candidate boxes filtered in the target-detection Prediction stage into relative coordinates batch by batch according to the height and width of the corresponding image; the result is not clipped, and the output may exceed [0, 1] when the input box is out of range.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/scaled_masked_softmax_grad_v2/README.md">scaled_masked_softmax_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of softmax, with scaling and masking applied to the result.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/scaled_masked_softmax_v2/README.md">scaled_masked_softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Scales and masks the input data x first, then performs the softmax output.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_w/README.md">apply_adam_w</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the adamW optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam/README.md">apply_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the adam optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_v2/README.md">apply_adam_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements version V2 of the adam optimizer, supporting FP32 and FP16 data types.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_d/README.md">apply_adam_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the adam optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_ftrl/README.md">apply_ftrl</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the ftrl optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_rms_prop/README.md">sparse_apply_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the RMSProp optimizer update on the sparse rows specified by indices: gathers the corresponding rows, applies the update formula, and scatters them back, updating var/ms/mom in place while unhit rows remain unchanged. Benchmarked against TensorFlow's SparseApplyRMSProp API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_proximal_adagrad/README.md">sparse_apply_proximal_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs ProximalAdagrad optimization on the sparse rows specified by indices (Adagrad adaptive learning rate combined with FOBOS proximal L1 soft-thresholding and L2 scaling), updating var/accum in place. Benchmarked against TensorFlow's SparseApplyProximalAdagrad API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_ftrl/README.md">sparse_apply_ftrl</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the FTRL-proximal optimizer update on the sparse rows specified by indices, updating var/accum/linear in place. Benchmarked against TensorFlow's SparseApplyFtrl and ResourceSparseApplyFtrl APIs.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_ftrl_v2/README.md">sparse_apply_ftrl_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the FTRL-proximal V2 optimizer update on the sparse rows specified by indices, updating var/accum/linear in place. Benchmarked against TensorFlow's ResourceSparseApplyFtrlV2 API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_ftrl_v2/README.md">apply_ftrl_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the ftrl v2 optimizer (with l2_shrinkage regularization).</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_keras_momentum/README.md">apply_keras_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the Keras Momentum optimizer: with the momentum coefficient momentum, the learning rate lr, and the gradient grad, it updates the accumulator accum and updates the weight parameter var in place in standard or Nesterov mode. Benchmarked against TensorFlow's ResourceApplyKerasMomentum API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_momentum/README.md">apply_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the momentum optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_momentum/README.md">inplace_apply_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the variables var and accum according to the momentum scheme, supporting both standard momentum and Nesterov momentum, and explicitly outputs var and accum.</td>
  </tr>
    <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_proximal_gradient_descent/README.md">apply_proximal_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a one-step update of proximal gradient descent with L1/L2 regularization, commonly used in optimization scenarios with sparse regularization.</td>
	    <td>Performs a one-step update of proximal gradient descent with L1/L2 regularization, commonly used in optimization scenarios with sparse regularization.</td>
	  </tr>
	  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_proximal_gradient_descent/README.md">inplace_apply_proximal_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step update of proximal gradient descent with L1/L2 regularization, explicitly outputting the updated var_out; this repository provides the Ascend950 GE graph-mode implementation, aligned with TensorFlow's proximal gradient descent update semantics.</td>
  </tr>
	  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_adagrad_v2/README.md">sparse_apply_adagrad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sparse version of the AdagradV2 optimizer operator, updating the parameter variable and the accumulator in place according to the sparse gradient and index vector.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_power_sign/README.md">inplace_apply_power_sign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the PowerSign optimizer, updating the weight `var` and the first moment `m` in place (in-place semantics).</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_keras_momentum/README.md">inplace_apply_keras_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the Keras Momentum optimizer: with the momentum coefficient momentum, the learning rate lr, and the gradient grad, it updates the accumulator accum and updates the weight parameter var in place in standard or Nesterov mode. Benchmarked against TensorFlow's ResourceApplyKerasMomentum API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_mul_apply_momentum/README.md">fused_mul_apply_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>CANN graph-mode fused training operator that fuses gradient scaling (Mul) and momentum-based parameter update (ApplyMomentum) into a single element-wise update, supporting standard momentum and Nesterov momentum.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_mul_apply_momentum_extern/README.md">fused_mul_apply_momentum_extern</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>CANN graph-mode fused training operator that fuses gradient scaling (Mul) and momentum-based parameter update (ApplyMomentum) into a single element-wise update: it computes the parameter update from the gradient x1, the scaling scalar x2, the momentum momentum, and the learning rate lr, updating the main weight var, the momentum buffer accum, and the low-precision weight copy var_copy in place, supporting standard momentum and Nesterov momentum.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_apply_adam_w/README.md">embedding_hash_table_apply_adam_w</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Looks up whether the key exists in the hash table: if it exists, updates its value; if not, inserts the key.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_export/README.md">embedding_hash_table_export</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Exports the entire table.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_import/README.md">embedding_hash_table_import</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inserts the input key and value into the hash table.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_lookup_or_insert/README.md">embedding_hash_table_lookup_or_insert</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Looks up whether the key exists in the table according to the key value: if it exists, no value is inserted and the value at the key's current position is exported; if it does not exist, the key is hashed and the value is inserted at the position found.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/init_embedding_hash_table/README.md">init_embedding_hash_table</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Initializes the hash table.</td>
  </tr>
</tbody>
</table>
