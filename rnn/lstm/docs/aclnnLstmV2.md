# aclnnLstmV2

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

- 接口功能：LSTM 前向传播，支持多层堆叠、定长输入与 `batchFirst` 布局，并输出反向传播所需的各门控中间结果。

- 与 `aclnnLSTM` 的关系：参数列表与 `aclnnLSTM` 完全相同，调用方在两者之间迁移不需要改变任何张量形状。差别在底层：`aclnnLSTM` 驱动 `DynamicRNN`，其递推每个时间步都要重新进入 cube；本接口驱动 `Lstm`，隐层权重整条序列常驻 L1、两个状态常驻 UB，每层只下发一次 kernel。

- 计算公式（门序 i、f、j、o；$\sigma$ 为 sigmoid，$\odot$ 为逐元素乘）：

  $$
  i_t = \sigma(W_{ii} x_t + b_{ii} + W_{hi} h_{t-1} + b_{hi})
  $$

  $$
  f_t = \sigma(W_{if} x_t + b_{if} + W_{hf} h_{t-1} + b_{hf})
  $$

  $$
  j_t = \tanh(W_{ij} x_t + b_{ij} + W_{hj} h_{t-1} + b_{hj})
  $$

  $$
  o_t = \sigma(W_{io} x_t + b_{io} + W_{ho} h_{t-1} + b_{ho})
  $$

  $$
  c_t = f_t \odot c_{t-1} + i_t \odot j_t,\quad h_t = o_t \odot \tanh(c_t)
  $$

## 函数原型

两段式接口，需先调用 `aclnnLstmV2GetWorkspaceSize` 获取所需 workspace 大小，再调用 `aclnnLstmV2` 执行计算。

```cpp
aclnnStatus aclnnLstmV2GetWorkspaceSize(
    const aclTensor     *input,
    const aclTensorList *params,
    const aclTensorList *hx,
    const aclTensor     *batchSizesOptional,
    bool                 hasBias,
    int64_t              numLayers,
    double               dropout,
    bool                 train,
    bool                 bidirectional,
    bool                 batchFirst,
    aclTensor           *output,
    aclTensor           *hy,
    aclTensor           *cy,
    aclTensorList       *iOut,
    aclTensorList       *jOut,
    aclTensorList       *fOut,
    aclTensorList       *oOut,
    aclTensorList       *hOut,
    aclTensorList       *cOut,
    aclTensorList       *tanhCOut,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor);

aclnnStatus aclnnLstmV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## 参数说明

### aclnnLstmV2GetWorkspaceSize

| 参数名 | 输入/输出 | 描述 | 数据类型 | 格式 | 维度 (shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| input | 输入 | 输入序列，对应公式中的 $x$。 | FLOAT32 | ND | `[time_step, batch, input_size]`；`batchFirst` 为 true 时 `[batch, time_step, input_size]` |
| params | 输入 | 各层权重与偏置，按 PyTorch flat-weight 顺序排布。 | FLOAT32 | ND | 每层 `weight_ih [4*hidden_size, cur_input_size]`、`weight_hh [4*hidden_size, hidden_size]`；`hasBias` 为 true 时再加 `bias_ih [4*hidden_size]`、`bias_hh [4*hidden_size]`。列表长度为 `(hasBias ? 4 : 2) * numLayers` |
| hx | 输入 | 初始隐状态与初始细胞状态，列表长度固定为 2。 | FLOAT32 | ND | 每个张量 `[numLayers, batch, hidden_size]` |
| batchSizesOptional | 输入 | 必须传入 `nullptr`。 | INT64 | ND | — |
| hasBias | 输入 | `params` 中是否含每层的两个偏置。 | bool | — | — |
| numLayers | 输入 | 堆叠层数，最小为 1。 | int64_t | — | — |
| dropout | 输入 | 必须为 0。 | double | — | — |
| train | 输入 | 预留。存档输出与该值无关，总是被写入。 | bool | — | — |
| bidirectional | 输入 | 必须为 false。 | bool | — | — |
| batchFirst | 输入 | `input` 与 `output` 是否以 batch 为第一维。 | bool | — | — |
| output | 输出 | 最后一层的输出序列。 | FLOAT32 | ND | 与 `input` 同布局，特征维为 `hidden_size` |
| hy | 输出 | 各层最终隐状态。 | FLOAT32 | ND | `[numLayers, batch, hidden_size]` |
| cy | 输出 | 各层最终细胞状态。 | FLOAT32 | ND | `[numLayers, batch, hidden_size]` |
| iOut / jOut / fOut / oOut | 输出 | 各层每时刻的门控激活值。`jOut` 为细胞输入门。 | FLOAT32 | ND | 列表长度 `numLayers`，每个 `[time_step, batch, hidden_size]` |
| hOut / cOut | 输出 | 各层每时刻的隐状态与细胞状态。 | FLOAT32 | ND | 同上 |
| tanhCOut | 输出 | 各层每时刻的 $\tanh(c_t)$。 | FLOAT32 | ND | 同上 |
| workspaceSize | 输出 | 需要在 device 上分配的 workspace 字节数。 | uint64_t\* | — | — |
| executor | 输出 | op executor。 | aclOpExecutor\*\* | — | — |

### aclnnLstmV2

| 参数名 | 输入/输出 | 描述 |
| :--- | :--- | :--- |
| workspace | 输入 | device 上已分配的 workspace 起始地址。 |
| workspaceSize | 输入 | 第一段接口返回的 workspace 大小。 |
| executor | 输入 | 第一段接口返回的 op executor。 |
| stream | 输入 | acl stream。 |

## 返回值

| 返回码 | 触发条件 |
| :--- | :--- |
| ACLNN_ERR_PARAM_NULLPTR | `input`、`params`、`hx`、`output`、`hy`、`cy` 或任一存档输出为空指针。 |
| ACLNN_ERR_PARAM_INVALID | `batchSizesOptional` 非空；`bidirectional` 为 true；`dropout` 非 0；`numLayers` 小于 1；数据类型不是 FLOAT32；`params` 长度与 `hasBias`、`numLayers` 不匹配；张量维度或形状不符合上表要求。 |

## 约束说明

- **不支持且拒绝而非回退**的四项：`bidirectional`、`batchSizesOptional`（不定长/PackedSequence）、非 0 的 `dropout`、非 FLOAT32 的数据类型。每一项都会返回 `ACLNN_ERR_PARAM_INVALID` 并在日志中指明是哪个参数。静默回退会计算出与调用方所求不同的函数，而 dropout 与 bidirectional 这两项的错误结果尤其平滑、看似合理。

- `input_size` 与 `hidden_size` 必须是 8 的整数倍；`hidden_size` 的上界来自单个门 `[H, H]` fp32 分块必须装进 64 KB 的 L0B，约为 128。超出范围的形状在 tiling 阶段被拒绝。

- 七个存档输出是 `aclnnLstmBackwardV2` 的输入，**与 `train` 无关地总是被写入**：调用方分配输出缓冲，框架不清零，因此跳过某个输出等于返回该段内存中的原有内容。

## 调用示例

见 [../examples/arch35/test_aclnn_lstm_v2.cpp](../examples/arch35/test_aclnn_lstm_v2.cpp)。
