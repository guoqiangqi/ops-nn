# aclnnLstmBackwardV2

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×     |
| <term>Atlas 推理系列产品</term>                          |    ×     |
| <term>Atlas 训练系列产品</term>                          |    ×     |

## 功能说明

- 接口功能：LSTM 反向传播，计算输入 `input`、权重 `params`、初始状态 `hx` 的梯度。

- 与 `aclnnLstmBackward` 的关系：参数列表完全相同。差别在底层：整层的 BPTT 扫描在每层**一次 kernel 下发**内完成。

- 输入即 `aclnnLstmV2` 的输出：`i`、`j`、`f`、`o`、`h`、`c`、`tanhc` 是前向的存档，不需要重排。

- `dy` 与 `dh` / `dc` 是三个不同的梯度：`dy` 是对输出序列的梯度，每步都有；`dh` / `dc` 是对返回的最终状态 $h_n$ / $c_n$ 的梯度。由于 $h_n$ 就是 $y_{T-1}$，最后一步的入射隐状态梯度是 $dy_{T-1} + dh$。

- 计算公式见 [../README.md](../README.md)。

## 函数原型

```cpp
aclnnStatus aclnnLstmBackwardV2GetWorkspaceSize(
    const aclTensor     *input,
    const aclTensorList *hx,
    const aclTensorList *params,
    const aclTensor     *dy,
    const aclTensor     *dh,
    const aclTensor     *dc,
    const aclTensorList *i,
    const aclTensorList *j,
    const aclTensorList *f,
    const aclTensorList *o,
    const aclTensorList *h,
    const aclTensorList *c,
    const aclTensorList *tanhc,
    const aclTensor     *batchSizesOptional,
    bool                 hasBias,
    int64_t              numLayers,
    double               dropout,
    bool                 train,
    bool                 bidirectional,
    bool                 batchFirst,
    const aclBoolArray  *outputMask,
    aclTensor           *dxOut,
    aclTensor           *dhPrevOut,
    aclTensor           *dcPrevOut,
    aclTensorList       *dparamsOut,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor);

aclnnStatus aclnnLstmBackwardV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## 参数说明

### aclnnLstmBackwardV2GetWorkspaceSize

| 参数名 | 输入/输出 | 描述 | 数据类型 | 格式 | 维度 (shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| input | 输入 | 前向的输入序列。 | FLOAT32 | ND | `[time_step, batch, input_size]`；`batchFirst` 为 true 时 `[batch, time_step, input_size]` |
| hx | 输入 | 前向的初始隐状态与初始细胞状态，列表长度 2。 | FLOAT32 | ND | 每个 `[numLayers, batch, hidden_size]` |
| params | 输入 | 前向的权重与偏置，PyTorch flat-weight 顺序。 | FLOAT32 | ND | 见 [aclnnLstmV2](../../lstm/docs/aclnnLstmV2.md) |
| dy | 输入 | 最后一层输出序列的梯度。 | FLOAT32 | ND | 与 `input` 同布局，特征维为 `hidden_size` |
| dh | 输入 | 最终隐状态的梯度。 | FLOAT32 | ND | `[numLayers, batch, hidden_size]` |
| dc | 输入 | 最终细胞状态的梯度。 | FLOAT32 | ND | `[numLayers, batch, hidden_size]` |
| i / j / f / o | 输入 | 前向各层每时刻的门控激活值。`j` 为细胞输入门。 | FLOAT32 | ND | 列表长度 `numLayers`，每个 `[time_step, batch, hidden_size]` |
| h / c | 输入 | 前向各层每时刻的隐状态与细胞状态。 | FLOAT32 | ND | 同上 |
| tanhc | 输入 | 前向各层每时刻的 $\tanh(c_t)$。 | FLOAT32 | ND | 同上 |
| batchSizesOptional | 输入 | 必须传入 `nullptr`。 | INT64 | ND | — |
| hasBias | 输入 | `params` 中是否含每层的两个偏置。 | bool | — | — |
| numLayers | 输入 | 堆叠层数，最小为 1。 | int64_t | — | — |
| dropout | 输入 | 必须为 0。 | double | — | — |
| train | 输入 | 预留。 | bool | — | — |
| bidirectional | 输入 | 必须为 false。 | bool | — | — |
| batchFirst | 输入 | `input`、`dy`、`dxOut` 是否以 batch 为第一维。 | bool | — | — |
| outputMask | 输入 | 传入时长度必须为 4。四个梯度**无论掩码取值都会被计算**，因此每个输出都必须是真实缓冲。 | aclBoolArray\* | — | — |
| dxOut | 输出 | `input` 的梯度。 | FLOAT32 | ND | 与 `input` 一致 |
| dhPrevOut | 输出 | $h_0$ 的梯度。 | FLOAT32 | ND | `[numLayers, batch, hidden_size]` |
| dcPrevOut | 输出 | $c_0$ 的梯度。 | FLOAT32 | ND | `[numLayers, batch, hidden_size]` |
| dparamsOut | 输出 | `params` 的梯度，逐项与 `params` 同形状。 | FLOAT32 | ND | 与 `params` 逐项一致 |
| workspaceSize | 输出 | 需要在 device 上分配的 workspace 字节数。 | uint64_t\* | — | — |
| executor | 输出 | op executor。 | aclOpExecutor\*\* | — | — |

### aclnnLstmBackwardV2

| 参数名 | 输入/输出 | 描述 |
| :--- | :--- | :--- |
| workspace | 输入 | device 上已分配的 workspace 起始地址。 |
| workspaceSize | 输入 | 第一段接口返回的 workspace 大小。 |
| executor | 输入 | 第一段接口返回的 op executor。 |
| stream | 输入 | acl stream。 |

## 返回值

| 返回码 | 触发条件 |
| :--- | :--- |
| ACLNN_ERR_PARAM_NULLPTR | 任一必需输入或输出为空指针。 |
| ACLNN_ERR_PARAM_INVALID | `batchSizesOptional` 非空；`bidirectional` 为 true；`dropout` 非 0；`numLayers` 小于 1；`outputMask` 长度不为 4；数据类型不是 FLOAT32；`params` 或 `dparamsOut` 长度与 `hasBias`、`numLayers` 不匹配；`dparamsOut` 某项与对应 `params` 项形状不一致；存档列表长度不等于 `numLayers`。 |

## 约束说明

- **不支持且拒绝而非回退**：`bidirectional`、`batchSizesOptional`、非 0 的 `dropout`、非 FLOAT32 的数据类型。与 `aclnnLstmV2` 拒绝的集合相同——接受它们等于为一个无法计算的前向求梯度。

- **`dparamsOut` 不是逐位可复现的。** batch 轴是 cluster 的切分轴，每个 cluster 只持有权重与偏置梯度的一份 partial，归约是 GM 原子加，不固定求和顺序。这两类输出的末位会在多次运行之间变动，量级与 fp32 归约本身相同。`dxOut` 没有跨 cluster 归约，逐位一致。

- `dbias_ih` 与 `dbias_hh` 是**同一个张量**。前向在递推之前就把两个偏置折成一行（`b = b_ih + b_hh`），因此对二者的导数相同。这不是近似。

- 本接口在下发前把每层的融合权重梯度缓冲清零，因为 kernel 是累加进去的。直接驱动 `LstmGrad` IR 节点的调用方必须自行完成这件事。

## 调用示例

见 [../examples/arch35/test_aclnn_lstm_backward_v2.cpp](../examples/arch35/test_aclnn_lstm_backward_v2.cpp)。
