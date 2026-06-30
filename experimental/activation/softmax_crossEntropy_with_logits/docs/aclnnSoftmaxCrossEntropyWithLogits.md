# aclnnSoftmaxCrossEntropyWithLogits

## 支持的产品型号

- Atlas A2 训练系列产品（Ascend910B）

## 接口原型

每个算子分为两段式接口，必须先调用 `aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize` 接口获取计算所需 workspace 大小以及包含算子计算流程的执行器，再调用 `aclnnSoftmaxCrossEntropyWithLogits` 接口执行计算。

- `aclnnStatus aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(const aclTensor *features, const aclTensor *labels, const aclTensor *loss, const aclTensor *backprop, uint64_t *workspaceSize, aclOpExecutor **executor)`
- `aclnnStatus aclnnSoftmaxCrossEntropyWithLogits(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## 功能描述

- **算子功能**：计算 softmax 交叉熵代价，规约轴为最后一维（类别轴）。
- **计算公式**：

$$
loss_i = -\sum_j labels_{ij} \cdot \left( (x_{ij} - m_i) - \log \sum_k e^{x_{ik} - m_i} \right), \quad m_i = \max_j x_{ij}
$$

$$
backprop_{ij} = \frac{e^{x_{ij} - m_i}}{\sum_k e^{x_{ik} - m_i}} - labels_{ij}
$$

其中 $x$ 为 features。

## aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize

- **参数说明：**

  - features(aclTensor*, 入参): 输入 logits，Device 侧。数据类型支持 FLOAT、FLOAT16、BFLOAT16，数据格式支持 ND，shape 为 `[N, C]`（支持更高维，前导维展平为 N）。
  - labels(aclTensor*, 入参): 标签/概率，Device 侧。数据类型与 features 一致，shape 与 features 一致，不支持广播。
  - loss(aclTensor*, 出参): 每样本损失，Device 侧。数据类型与 features 一致，shape 为 features 去掉末轴（`[N, C]` → `[N]`）。
  - backprop(aclTensor*, 出参): 反向梯度，Device 侧。数据类型与 features 一致，shape 与 features 一致。
  - workspaceSize(uint64_t*, 出参): 返回需要在 Device 侧申请的 workspace 大小。
  - executor(aclOpExecutor**, 出参): 返回算子执行器。

- **返回值：**

  返回 aclnnStatus 状态码。第一段接口完成入参校验，出现以下场景报错：
  - 返回 161001 (ACLNN_ERR_PARAM_NULLPTR)：features/labels/loss/backprop 为空指针。
  - 返回 161002 (ACLNN_ERR_PARAM_INVALID)：features/labels 数据类型不在支持范围内，或两者 dtype/shape 不一致，或 loss/backprop 形状与推导不符。

## aclnnSoftmaxCrossEntropyWithLogits

- **参数说明：**

  - workspace(void*, 入参): 在 Device 侧申请的 workspace 内存地址。
  - workspaceSize(uint64_t, 入参): workspace 大小，由第一段接口获取。
  - executor(aclOpExecutor*, 入参): 算子执行器。
  - stream(aclrtStream, 入参): 指定执行任务的 stream。

- **返回值：**

  - aclnnStatus: 返回状态码。

## 约束与限制

- features 与 labels 形状必须相同，不支持广播。
- 暂不支持 int64、double 数据类型。
- 末轴 C 任意大小；当单行工作集超过 UB 时内部自动切换为列切分两遍计算。
- 精度阈值遵循 AscendOpTest 默认标准（fp32: atol/rtol ≈ 9.77e-4；fp16 ≈ 1.95e-3；bf16 ≈ 1.56e-2）。
