# EmbeddingDenseGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    √     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：实现 Embedding 的反向计算，将相同索引 `sort_indices` 对应 `grad` 的一行累加到 `out` 上；`padding_idx` 指定的行置 0，`scale_grad_by_freq=true` 时每行按其索引出现频次取均值。

## 参数说明

  <table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
    <col style="width: 50px">
    <col style="width: 60px">
    <col style="width: 250px">
    <col style="width: 150px">
    <col style="width: 60px">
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
        <td>grad</td>
        <td>输入</td>
        <td>表示数据的原始梯度，行顺序与 sort_indices 同序。</td>
        <td>FLOAT</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sort_indices</td>
        <td>输入</td>
        <td>表示 grad 输入对应的索引值，需按升序排序且同索引段连续。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>表示梯度求和的结果输出。</td>
        <td>FLOAT</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>num_weights</td>
        <td>属性</td>
        <td>表示输出 tensor 的首轴大小。</td>
        <td>Int</td>
        <td>-</td>
      </tr>
      <tr>
        <td>padding_idx</td>
        <td>可选属性</td>
        <td><ul><li>将输出 tensor 中第 padding_idx 行填充成 0，若 padding_idx 为负数则不处理。</li><li>默认值为 -1。</li></ul></td>
        <td>Int</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scale_grad_by_freq</td>
        <td>可选属性</td>
        <td><ul><li>是否根据索引出现的频率对梯度进行缩放（取均值）。</li><li>默认值为 false。</li></ul></td>
        <td>Bool</td>
        <td>-</td>
      </tr>
    </tbody></table>

## 约束说明

- 仅支持 <term>Atlas 推理系列产品</term>（ascend310p）。
- `sort_indices` 必须为升序排序的 INT32，且同一索引对应的 `grad` 行在输入中连续。
- `sort_indices` 的每个元素值必须满足 `0 <= idx < num_weights`；越界或负的索引值为未定义行为（不做边界校验），由调用方保证索引合法（与 PyTorch embedding_dense_backward 的契约一致）。
- `embedding_dim` 非 32B 对齐、`scale_grad_by_freq=true` 场景以功能正确性优先，不保证高性能。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_embedding_dense_grad](./examples/arch20/test_aclnn_embedding_dense_grad.cpp) | 通过 [aclnnEmbeddingDenseGrad](./docs/aclnnEmbeddingDenseGrad.md) 接口方式调用 EmbeddingDenseGrad 算子。 |
