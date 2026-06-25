# aclnnEmbeddingDenseGrad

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

- 算子功能：实现 Embedding 的反向计算，将相同索引 `sortIndices` 对应 `grad` 的一行累加到 `out` 上。`paddingIdx` 指定的行填充为 0；`scaleGradByFreq` 为 true 时，每行按其索引出现频次取均值。

## 函数原型

每个算子分为两段式接口，必须先调用 “aclnnEmbeddingDenseGradGetWorkspaceSize” 接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用 “aclnnEmbeddingDenseGrad” 接口执行计算。

```Cpp
aclnnStatus aclnnEmbeddingDenseGradGetWorkspaceSize(
    const aclTensor *grad,
    const aclTensor *sortIndices,
    int64_t          numWeights,
    int64_t          paddingIdx,
    bool             scaleGradByFreq,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnEmbeddingDenseGrad(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    const aclrtStream stream)
```

## aclnnEmbeddingDenseGradGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
    <col style="width: 130px">
    <col style="width: 110px">
    <col style="width: 320px">
    <col style="width: 150px">
    <col style="width: 90px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>数据类型</th>
        <th>数据格式</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>grad</td>
        <td>输入</td>
        <td>数据的原始梯度，行顺序与 sortIndices 同序。</td>
        <td>FLOAT</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sortIndices</td>
        <td>输入</td>
        <td>grad 对应的索引值，需按升序排序且同索引段连续。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>numWeights</td>
        <td>输入</td>
        <td>输出 tensor 的首轴大小。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>paddingIdx</td>
        <td>输入</td>
        <td>将 out 中第 paddingIdx 行填充为 0；为负数时不处理。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleGradByFreq</td>
        <td>输入</td>
        <td>是否按索引出现频率对梯度取均值。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>梯度求和的结果输出，shape 为 [numWeights, embedding_dim]。</td>
        <td>FLOAT</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在 Device 侧申请的 workspace 大小。</td>
        <td>uint64_t*</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回算子执行器，包含算子计算流程。</td>
        <td>aclOpExecutor**</td>
        <td>-</td>
      </tr>
    </tbody></table>

- **返回值**

  返回 aclnnStatus 状态码，具体参见 aclnn 返回码。第一段接口完成入参校验，出现以下场景报错：
    - 返回 161001：grad、sortIndices、out 等必选输入为空指针。
    - 返回 161002：grad、sortIndices、out 的数据类型不在支持范围内。

## aclnnEmbeddingDenseGrad

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
    <col style="width: 150px">
    <col style="width: 110px">
    <col style="width: 400px">
    <col style="width: 160px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>数据类型</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>workspace</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 内存地址。</td>
        <td>void*</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 大小，由第一段接口返回。</td>
        <td>uint64_t</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输入</td>
        <td>算子执行器，包含了算子计算流程。</td>
        <td>aclOpExecutor*</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>输入</td>
        <td>指定执行任务的 stream。</td>
        <td>aclrtStream</td>
      </tr>
    </tbody></table>

- **返回值**

  返回 aclnnStatus 状态码，具体参见 aclnn 返回码。

## 约束说明

- 仅支持 <term>Atlas 推理系列产品</term>（ascend310p）。
- `sortIndices` 必须为升序排序的 INT32，且同一索引对应的 `grad` 行在输入中连续。
- `sortIndices` 的每个元素值必须满足 `0 <= idx < numWeights`；越界或负的索引值为未定义行为（不做边界校验），由调用方保证索引合法（与 PyTorch embedding_dense_backward 的契约一致）。
- `embedding_dim` 非 32B 对齐、`scaleGradByFreq=true` 场景以功能正确性优先，不保证高性能。

## 调用示例

详见 [test_aclnn_embedding_dense_grad](../examples/arch20/test_aclnn_embedding_dense_grad.cpp)。
