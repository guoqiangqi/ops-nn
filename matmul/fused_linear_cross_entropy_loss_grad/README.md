# FusedLinearCrossEntropyLossGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                   |    √     |
| <term>Atlas A3系列产品</term>       |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                   |    ×     |
| <term>Atlas推理系列产品</term> |    ×     |
| <term>Atlas训练系列产品</term> |    ×     |

## 功能说明

- 算子功能：本算子是词汇表并行场景下交叉熵损失计算模块中的一部分，解决超大规模词汇表下的显存和计算效率问题，当前部分为梯度计算实现，用于计算叶子节点`input`和`weight`的梯度。
  需要获得`aclnnFusedLinearOnlineMaxSum`、`aclnnFusedCrossEntropyLossWithMaxSum`的相关输出，以及`logits`相关的全局通信结果作为本接口输入。
- 计算公式：

&emsp;&emsp;高性能模式，softmaxOptional非nullptr：

$$
\text{softmax} \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = \mathbf{1} - \text{target\_mask}.view(-1) \in \mathbb{R}^{BT}
$$

$$
\text{softmax}[\text{arange\_1d}, \text{masked\_target}] \leftarrow \text{softmax}[\text{arange\_1d}, \text{masked\_target}] - \text{softmax\_update}
$$

$$
\text{softmax} \leftarrow \text{softmax} \odot \text{grad}.unsqueeze(-1) \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{softmax} \cdot \text{weight} \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{softmax}^T \cdot \text{input} \in \mathbb{R}^{V \times H}
$$

&emsp;&emsp;省显存模式，softmaxOptional为nullptr：

$$
\text{vocab\_parallel\_logits} = \text{input} \cdot \text{weight}^T \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{logits\_sub} = \text{vocab\_parallel\_logits} - \text{logits\_max}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} = \exp(\text{logits\_sub}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} \gets \frac{\text{exp\_logits}}{\text{sum\_exp\_logits}.unsqueeze(-1)} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_logits} = \text{exp\_logits} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_2d} = \text{grad\_logits}.view(-1, \text{partition\_vocab\_size}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \quad \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = 1 - \text{target\_mask}.view(-1) \quad \in \mathbb{R}^{BT}
$$

$$
\text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] \gets \text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] - \text{softmax\_update}
$$

$$
\text{grad\_logits} \gets \text{grad\_logits} \odot \text{grad}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{grad\_logits} \cdot \text{weight} \quad \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{grad\_logits}^T \cdot \text{input} \quad \in \mathbb{R}^{V \times H}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1300px"><colgroup>
    <col style="width: 150px">
    <col style="width: 90px">
    <col style="width: 280px">
    <col style="width: 420px">
    <col style="width: 220px">
    <col style="width: 140px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>grad</td>
        <td>输入</td>
        <td>公式中的输入grad，上游损失对logits的梯度。</td>
        <td><ul><li>shape为[BT]，BT为batch内token总数。</li><li>支持空tensor（BT=0，此时非空输出置零）。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>input</td>
        <td>输入</td>
        <td>公式中的输入input，即语言模型隐藏层输出。</td>
        <td><ul><li>shape为[BT, H]，H为隐藏层维度，非空计算时要求H &lt;= 65535。</li><li>与weight的数据类型须一致（FLOAT16或BFLOAT16）。</li><li>支持空tensor。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>weight</td>
        <td>输入</td>
        <td>公式中的输入weight，即语言模型输出层（LM head）权重。</td>
        <td><ul><li>shape为[V, H]，V为当前词汇表分片大小。</li><li>高性能模式（softmax非空指针）要求128 &lt;= V &lt;= 65280，且V实际上限还受UB容量约束（参见约束说明）；省显存模式无此限制。</li><li>与input的数据类型须一致。</li><li>支持空tensor。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>target_mask</td>
        <td>输入</td>
        <td>公式中的输入target_mask，逐行掩码，标记该行目标是否属于当前词汇表分片。</td>
        <td><ul><li>BOOL：按元素表示，长度须等于BT。</li><li>UINT8：按bit打包，长度乘以8须不小于BT，第i行对应targetMask[i / 8]的第(i % 8)位，最低有效位（LSB）优先。</li><li>1表示该行目标不属于当前分片（跳过one-hot减1）；0表示按maskedTarget中的局部索引参与计算。</li></ul></td>
        <td>BOOL、UINT8</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>masked_target</td>
        <td>输入</td>
        <td>公式中的输入masked_target，逐行目标在当前词汇表分片内的局部索引。</td>
        <td><ul><li>长度须等于BT。</li><li>未掩码行必须满足0 &lt;= maskedTarget[i] &lt; V；掩码行不使用目标索引，内核对越界索引仅做防御性skip，不执行clamp。</li></ul></td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>logits_max</td>
        <td>输入</td>
        <td>公式中的输入logits_max，全局通信得到的logits最大值，用于省显存模式的数值稳定。</td>
        <td><ul><li>shape为[BT]。</li><li>仅省显存模式（softmax为空指针）使用，此时必填；高性能模式不使用，传入nullptr。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sum_exp_logits</td>
        <td>输入</td>
        <td>公式中的输入sum_exp_logits，全局通信得到的指数和，用于省显存模式的归一化。</td>
        <td><ul><li>shape为[BT]。</li><li>仅省显存模式（softmax为空指针）使用，此时必填；高性能模式不使用，传入nullptr。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>softmax</td>
        <td>输入</td>
        <td>公式中的输入softmax，前序<a href="docs/aclnnFusedCrossEntropyLossWithMaxSum.md">aclnnFusedCrossEntropyLossWithMaxSum</a>算子输出的概率矩阵（可选）。</td>
        <td><ul><li>shape为[BT, V]。</li><li>非空指针时走高性能模式（免重算前向）；空指针时走省显存模式（由input、weight、logits_max、sum_exp_logits重算softmax）。</li><li>注意：高性能模式下本算子将按公式就地更新该输入缓冲区，调用方不应复用其内容。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>input_grad_out</td>
        <td>输出</td>
        <td>公式中的输出grad_input，叶子节点input的梯度。</td>
        <td><ul><li>shape为[BT, H]，与input一致。</li><li>数据类型与input一致。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>weight_grad_out</td>
        <td>输出</td>
        <td>公式中的输出grad_weight，叶子节点weight的梯度。</td>
        <td><ul><li>shape为[V, H]，与weight一致。</li><li>数据类型与weight一致。</li><li>BT=0时输出置零（不是未初始化内存）。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>label_smoothing</td>
        <td>属性</td>
        <td>标签平滑系数，当前版本仅支持0.0（保留参数位以对齐前向接口签名）。</td>
        <td><ul><li>可选，默认0.0；非0值未定义。</li></ul></td>
        <td>FLOAT</td>
        <td>-</td>
      </tr>
  </tbody></table>

## 约束说明

- 记BT为grad长度、H为input第2维长度、V为weight第1维长度。input和inputGradOut的shape为[BT, H]，weight和weightGradOut的shape为[V, H]。
- targetMask支持BOOL和UINT8。BOOL按元素表示逐行掩码，长度须等于BT；UINT8按bit打包，长度乘以8须不小于BT，第i行对应targetMask[i / 8]的第(i % 8)位，最低有效位（LSB）优先。
- targetMask=1表示该行目标不属于当前词汇表分片，跳过one-hot减1；targetMask=0时按maskedTarget中的局部索引减1。掩码不跳过后续梯度缩放和矩阵乘，公式中的target_mask指解包后的逐行掩码。
- maskedTarget长度须等于BT，未掩码行必须满足`0 <= maskedTarget[i] < V`。掩码行不使用目标索引；内核对越界索引仅做防御性skip，不执行clamp，不将越界值视为正常目标。
- 非空计算时，两种模式均要求H <= 65535。仅高性能模式（softmaxOptional非nullptr）额外要求BT <= 65536、128 <= V <= 65280，且`2 * align_up(4 * V, 64) <= UBBytes - 32`。UBBytes为每核UB容量（字节），align_up为向上对齐至64字节，故V实际可用上限还受UB容量约束。省显存模式无上述高性能BT/V上下限及此UB公式约束。
- 上述维度及UB条件不是tiling成功的充分保证，仍受Matmul tiling和平台资源限制。
- 参数校验通过后，input或weight为空时仅将非空输出置零；两个输出均为空时不下发计算。workspaceSize须使用第一段接口实际返回值。

## 调用说明

| 调用方式   | 调用样例                              | 说明                                |
|-----------|-------------------------------------|-------------------------------------|
| aclnn调用 | [test_aclnn_fused_linear_cross_entropy_loss_grad](./examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp) | 通过[aclnnFusedLinearCrossEntropyLossGrad](./docs/aclnnFusedLinearCrossEntropyLossGrad.md)接口方式调用FusedLinearCrossEntropyLossGrad算子。 |
| PyTorch接口 | - | 通过torch_npu的[npu_fused_linear_cross_entropy_loss_with_max_sum_backward](https://gitee.com/ascend/pytorch/raw/master/plugins/third_party/op_plugin/ops/opapi/FusedLinearCrossEntropyLossKernelNpuOpApi.cpp)接口调用FusedLinearCrossEntropyLossGrad算子。**需torch_npu 2.12.0及以上版本**。接口调用方式参见[调用样例](./examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp)中API部分的torch_npu用法说明与torch_npu官方文档。 |
