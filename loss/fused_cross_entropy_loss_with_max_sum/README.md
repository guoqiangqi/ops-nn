# FusedCrossEntropyLossWithMaxSum

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：本算子是词汇表并行场景下交叉熵计算模块的一部分，解决超大规模词汇表下的显存和计算效率问题，当前部分为计算loss与softMax的结果。
- 计算公式：

    $$
    lossOut = log(sum\_exp\_logits) - predicted\_logits
    $$

    $$
    softMaxOutOptional = exp(vocab\_parallel\_logits - logits\_max.unsqueeze(dim = -1)) / sum\_exp\_logits.unsqueeze(dim = -1)
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 502px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>logits_max</td>
      <td>输入</td>
      <td>matmul计算后各行的最大值，公式中的logits_max。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sum_exp_logits</td>
      <td>输入</td>
      <td>matmul计算结果与其各行的最大值作差后exp的结果。公式中的sum_exp_logits。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>predicted_logits</td>
      <td>输入</td>
      <td>表示matmul计算结果与其各行的最大值作差后maskedTargetOut筛选后的结果。公式中的predicted_logits。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input</td>
      <td>可选输入</td>
      <td>matmul输入左矩阵。当前仅支持传入空指针（非空传入不被校验，kernel不读取，行为不做承诺）。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td>matmul输入右矩阵。当前仅支持传入空指针（非空传入不被校验，kernel不读取，行为不做承诺）。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>vocab_parallel_logits</td>
      <td>可选输入</td>
      <td>matmul计算结果。公式中的vocab_parallel_logits。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>loss</td>
      <td>输出</td>
      <td>交叉熵损失值。公式中的lossOut。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>softmax_logits</td>
      <td>可选输出</td>
      <td>softmax结果。公式中的softMaxOutOptional。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>label_smoothing</td>
      <td>可选属性</td>
      <td>标签平滑系数，用于缓解过拟合。默认值0.0，当前仅支持0。</td>
      <td>float</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- label_smoothing属性当前仅支持0（非0值会被aclnn接口拒绝）。
- Ascend950的aclnn接口仅支持ND格式，其他存储格式返回ACLNN_ERR_PARAM_INVALID；非连续ND视图仍通过Contiguous/ViewCopy处理。
- vocab_parallel_logits与softmax_logits必须同时为空或同时非空（一空一非空时aclnn接口以ACLNN_ERR_PARAM_NULLPTR拒绝）。
- vocab_parallel_logits第1维必须与logits_max第1维一致。
- Ascend950 kernel直调时，sum_exp_logits、predicted_logits、loss的shape必须与logits_max一致，完整路径的softmax_logits shape必须与vocab_parallel_logits一致；不满足时tiling拒绝。logits_max必须为1维，vocab_parallel_logits必须为2维，避免高秩输入被错误放行或发生无效维度访问。
- 不支持空Tensor（logitsMax或vocabParallelLogits的第1维为0，或vocabParallelLogits的第2维为0时，tiling阶段拒绝并返回错误码）。
- vocab_parallel_logits第2维（v）存在上限：三种输入类型均不超过274877906943（按FP32输出行大小保守约束在950搬运接口40位GM跨度范围内）；同时要求bt×v×4不超过INT64_MAX。超限时tiling阶段拒绝。实际可执行形状仍受设备可用显存限制。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_fused_cross_entropy_loss_with_max_sum](examples/test_aclnn_fused_cross_entropy_loss_with_max_sum.cpp) | 通过[aclnnFusedCrossEntropyLossWithMaxSum](docs/aclnnFusedCrossEntropyLossWithMaxSum.md)接口方式调用FusedCrossEntropyLossWithMaxSum算子。 |
