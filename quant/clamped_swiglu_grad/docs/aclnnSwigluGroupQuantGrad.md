## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 910_96</term> | × |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

---

## 功能说明

### 接口功能

SwigluGroupQuantGrad算子实现SwiGLU激活函数分组量化的反向传播计算。用于计算输入梯度`grad_x`和权重梯度`grad_weight`。

### 计算公式

#### 基础计算流程

```
步骤〇：GroupIndex处理（可选）→ 计算trunc
步骤一：输入切分（将x切分为x0和x1）
步骤二：Clamp处理（可选）
步骤三：SwiGLU反向传播计算
步骤四：Weight梯度计算（可选）
步骤五：梯度拼接输出
```

#### 步骤〇：GroupIndex处理（可选）

当提供 `groupIndex` 时，用于动态计算实际处理的token数量：

$$
\text{trunc} = \sum_{g=0}^{G-1} \text{groupIndex}[g]
$$

其中：
- $G$ 为MoE专家分组数
- 后续所有步骤仅处理前 $\text{trunc}$ 行数据

**MoE场景说明**：在MoE推理反向传播中，不同专家可能处理不同数量的token，groupIndex允许动态调整处理范围。

#### 步骤一：输入切分

输入张量 $\mathbf{x} \in \mathbb{R}^{T \times 2H}$ 或 $\mathbb{R}^{B \times S \times 2H}$ 沿最后一维切分为两部分：

$$
\mathbf{x}_0[t, h] = \mathbf{x}[t, h], \quad h \in [0, H)
$$

$$
\mathbf{x}_1[t, h] = \mathbf{x}[t, h + H], \quad h \in [0, H)
$$

#### 步骤二：Clamp处理（可选）

当 `clamp_limit > 0` 时，对输入进行限制：

$$
\mathbf{x}_0'[t, h] = \min(\mathbf{x}_0[t, h], c)
$$

$$
\mathbf{x}_1'[t, h] = \min(\max(\mathbf{x}_1[t, h], -c), c)
$$

其中 $c$ 为 `clamp_limit`。

#### 步骤三：SwiGLU反向传播计算

**前向传播回顾**：
$$
\text{Swish}(\mathbf{x}_0) = \mathbf{x}_0 \cdot \sigma(\mathbf{x}_0)
$$

$$
\mathbf{y}_{\text{swiglu}} = \text{Swish}(\mathbf{x}_0) \cdot \mathbf{x}_1
$$

**反向传播梯度计算**：

首先计算Sigmoid：

$$
\sigma(\mathbf{x}_0') = \frac{1}{1 + e^{-\mathbf{x}_0'}}
$$

然后计算SiLU：

$$
\text{SiLU}(\mathbf{x}_0') = \mathbf{x}_0' \cdot \sigma(\mathbf{x}_0')
$$

**SiLU梯度公式**：

$$
\frac{d\text{SiLU}}{d\mathbf{x}_0'} = \sigma(\mathbf{x}_0') \cdot \left(1 + \mathbf{x}_0' \cdot (1 - \sigma(\mathbf{x}_0'))\right)
$$

**输入梯度计算**：

$$
\mathbf{grad}_{x_0}[t, h] = \mathbf{grad}_{y_0}[t, h] \cdot \mathbf{x}_1'[t, h] \cdot \frac{d\text{SiLU}}{d\mathbf{x}_0'}[t, h]
$$

$$
\mathbf{grad}_{x_1}[t, h] = \mathbf{grad}_{y_0}[t, h] \cdot \text{SiLU}(\mathbf{x}_0'[t, h])
$$

其中：
- $\mathbf{grad}_{y_0}$ 为处理后的梯度输入（见步骤四）
- 如果提供了weight，则 $\mathbf{grad}_{y_0} = \mathbf{grad}_{\text{output}} \cdot \mathbf{weight}$
- 如果未提供weight，则 $\mathbf{grad}_{y_0} = \mathbf{grad}_{\text{output}}$

#### 步骤四：Weight梯度计算（可选）

当提供 `weight` 时，计算权重梯度：

$$
\mathbf{grad}_{\text{weight}}[t] = \sum_{h=0}^{H-1} \mathbf{grad}_{\text{output}}[t, h] \cdot \mathbf{y}_{\text{origin}}[t, h]
$$

其中：
- $\mathbf{y}_{\text{origin}}$ 为SwiGLU前向传播的原始激活值输出
- 沿最后一维（H维度）求和

**GroupIndex处理**：

当提供 `groupIndex` 时，仅前 $\text{trunc}$ 行的权重梯度有效：

$$
\mathbf{grad}_{\text{weight}}[t] = \mathbf{grad}_{\text{weight}}[t] \cdot \mathbb{I}(t < \text{trunc})
$$

其中 $\mathbb{I}$ 为指示函数。

#### 步骤五：Clamp反向传播（可选）

当 `clamp_limit > 0` 时，应用Clamp的梯度掩码：

**x0的Clamp掩码**：

$$
\mathbf{m}_{x_0}[t, h] = \mathbb{I}(\mathbf{x}_0[t, h] < c)
$$

**x1的Clamp掩码**：

$$
\mathbf{m}_{x_1}[t, h] = \mathbb{I}(-c < \mathbf{x}_1[t, h] < c)
$$

**梯度掩码应用**：

$$
\mathbf{grad}_{x_0}[t, h] = \mathbf{grad}_{x_0}[t, h] \cdot \mathbf{m}_{x_0}[t, h]
$$

$$
\mathbf{grad}_{x_1}[t, h] = \mathbf{grad}_{x_1}[t, h] \cdot \mathbf{m}_{x_1}[t, h]
$$

#### 步骤六：梯度拼接与GroupIndex处理

**梯度拼接**：

$$
\mathbf{grad}_x[t, h] = \begin{cases}
\mathbf{grad}_{x_0}[t, h] & h \in [0, H) \\
\mathbf{grad}_{x_1}[t, h-H] & h \in [H, 2H)
\end{cases}
$$

**GroupIndex处理**：

当提供 `groupIndex` 时，仅前 $\text{trunc}$ 行的梯度有效：

$$
\mathbf{grad}_x[t, :] = \mathbf{grad}_x[t, :] \cdot \mathbb{I}(t < \text{trunc})
$$

---

## 函数原型

```cpp
aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor *gradOutput,
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *yOrigin,
    const aclTensor *groupIndex,
    float            clampLimit,
    const aclTensor *gradX,
    const aclTensor *gradWeight,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor);

aclnnStatus aclnnSwigluGroupQuantGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

---

## aclnnSwigluGroupQuantGradGetWorkspaceSize

- **参数说明**

<table style="undefined;table-layout: fixed; width: 1547px"><colgroup>
<col style="width: 200px">
<col style="width: 120px">
<col style="width: 250px">
<col style="width: 330px">
<col style="width: 212px">
<col style="width: 100px">
<col style="width: 190px">
<col style="width: 145px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>使用说明</th>
    <th>数据类型</th>
    <th>数据格式</th>
    <th>维度(shape)</th>
    <th>非连续Tensor</th>
  </tr></thead>
<tbody>
    <tr>
      <td>gradOutput（aclTensor*）</td>
      <td>输入</td>
      <td>梯度输出张量，来自下游层的梯度。</td>
      <td>shape=[T, H]或[B, S, H]。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>前向传播的输入张量。</td>
      <td>shape=[T, 2H]或[B, S, 2H]，最后一维必须为偶数。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>MoE权重张量。</td>
      <td>shape=[T, 1]或[B, S, 1]，需与gradOutput的第一维一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>yOrigin（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>SwiGLU前向传播的原始激活值输出。</td>
      <td>shape=[T, H]或[B, S, H]，需与gradOutput的shape一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndex（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>GroupIndex张量，动态核分配。</td>
      <td>shape=[G]，dtype=INT64。</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampLimit（float）</td>
      <td>输入</td>
      <td>Clamp阈值。</td>
      <td>取值范围≥0.0。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradX（aclTensor*）</td>
      <td>输出</td>
      <td>输入梯度张量。</td>
      <td>shape=[T, 2H]或[B, S, 2H]，与x一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradWeight（aclTensor*）</td>
      <td>输出（可选）</td>
      <td>权重梯度张量。</td>
      <td>当提供weight时输出，shape=[T, 1]或[B, S, 1]。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
</tbody>
</table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>必选参数gradOutput/x/gradX为nullptr。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>参数值不合法：<br>- clampLimit < 0<br>- x最后一维不为偶数<br>- gradOutput与x的shape不匹配</td>
    </tr>
    <tr>
      <td>参数shape不合法。</td>
    </tr>
    <tr>
      <td>参数数据类型不匹配。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER</td>
      <td>161003</td>
      <td>内部错误，算子执行失败。</td>
    </tr>
  </tbody></table>

---

## aclnnSwigluGroupQuantGrad

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 173px">
  <col style="width: 124px">
  <col style="width: 852px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSwigluGroupQuantGradGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

---

## 约束说明

### 确定性说明

当提供 `groupIndex` 参数时，确定性说明如下：
- **前 trunc 行**：保证计算结果确定性（相同输入 → 相同输出）
- **后 T-trunc 行**：**不保证确定性**，输出值可能因硬件、运行次数而异
- **应用场景**：MoE中只有前 trunc 个 token 属于当前专家，后续行数据无实际意义

当未提供 `groupIndex` 参数时：
- **所有行数据**：保证计算结果确定性（相同输入 → 相同输出）

### 其他约束

1. **输入shape约束**：
   - x最后一维必须为偶数（$2H$）
   - gradOutput最后一维为 $H$，与x最后一维的一半对应
   - gradOutput与x的前n-1维shape必须一致

2. **可选参数约束**：
   - weight提供时，必须同时提供yOrigin才能计算gradWeight
   - weight的shape需与gradOutput的第一维一致
   - yOrigin的shape需与gradOutput一致

3. **数据类型约束**：
   - gradOutput、x、yOrigin、gradX数据类型必须一致（FLOAT、FLOAT16或BFLOAT16）
   - weight、gradWeight必须为FLOAT类型
   - groupIndex必须为INT64类型

4. **Clamp约束**：
   - clampLimit必须 ≥ 0.0
   - clampLimit=0表示不启用Clamp反向传播掩码

---

## 调用示例

```cpp
#include <aclnn_ops.h>
#include <acl_runtime.h>

int main() {
    // 1. 初始化ACL环境
    aclrtContext context;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtCreateContext(&context, 0);
    aclrtCreateStream(&stream);

    // 2. 创建输入张量
    int64_t gradOutShape[] = {2, 256};  // [T, H]
    int64_t xShape[] = {2, 512};        // [T, 2H]
    int64_t weightShape[] = {2, 1};     // [T, 1]
    
    aclTensorDesc *gradOutDesc = aclCreateTensorDesc(ACL_BFLOAT16, 2, gradOutShape, ACL_FORMAT_ND);
    aclTensorDesc *xDesc = aclCreateTensorDesc(ACL_BFLOAT16, 2, xShape, ACL_FORMAT_ND);
    aclTensorDesc *weightDesc = aclCreateTensorDesc(ACL_FLOAT, 2, weightShape, ACL_FORMAT_ND);
    aclTensorDesc *yOriginDesc = aclCreateTensorDesc(ACL_BFLOAT16, 2, gradOutShape, ACL_FORMAT_ND);
    
    aclDataBuffer *gradOutData = aclCreateDataBuffer(gradOutHostData, 2 * 256 * sizeof(bfloat16));
    aclDataBuffer *xData = aclCreateDataBuffer(xHostData, 2 * 512 * sizeof(bfloat16));
    aclDataBuffer *weightData = aclCreateDataBuffer(weightHostData, 2 * 1 * sizeof(float));
    aclDataBuffer *yOriginData = aclCreateDataBuffer(yOriginHostData, 2 * 256 * sizeof(bfloat16));
    
    aclTensor *gradOut = aclCreateTensor(gradOutDesc, gradOutData);
    aclTensor *x = aclCreateTensor(xDesc, xData);
    aclTensor *weight = aclCreateTensor(weightDesc, weightData);
    aclTensor *yOrigin = aclCreateTensor(yOriginDesc, yOriginData);

    // 3. 创建输出张量
    int64_t gradXShape[] = {2, 512};
    int64_t gradWeightShape[] = {2, 1};
    
    aclTensorDesc *gradXDesc = aclCreateTensorDesc(ACL_BFLOAT16, 2, gradXShape, ACL_FORMAT_ND);
    aclTensorDesc *gradWeightDesc = aclCreateTensorDesc(ACL_FLOAT, 2, gradWeightShape, ACL_FORMAT_ND);
    
    aclDataBuffer *gradXData = aclCreateDataBuffer(nullptr, 2 * 512 * sizeof(bfloat16));
    aclDataBuffer *gradWeightData = aclCreateDataBuffer(nullptr, 2 * 1 * sizeof(float));
    
    aclTensor *gradX = aclCreateTensor(gradXDesc, gradXData);
    aclTensor *gradWeight = aclCreateTensor(gradWeightDesc, gradWeightData);

    // 4. 调用GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    
    aclnnStatus ret = aclnnSwigluGroupQuantGradGetWorkspaceSize(
        gradOut,         // gradOutput
        x,               // x
        weight,          // weight（可选）
        yOrigin,         // yOrigin（可选）
        nullptr,         // groupIndex（可选）
        0.0,             // clampLimit
        gradX,           // gradX
        gradWeight,      // gradWeight（可选）
        &workspaceSize,
        &executor);
    
    if (ret != ACLNN_SUCCESS) {
        printf("GetWorkspaceSize failed: %d\n", ret);
        return -1;
    }

    // 5. 分配workspace
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 6. 执行算子
    ret = aclnnSwigluGroupQuantGrad(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        printf("Execute failed: %d\n", ret);
        return -1;
    }

    // 7. 同步等待
    aclrtSynchronizeStream(stream);

    // 8. 获取结果
    aclrtMemcpy(gradXHostData, 2 * 512 * sizeof(bfloat16), gradXData->data, 2 * 512 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(gradWeightHostData, 2 * 1 * sizeof(float), gradWeightData->data, 2 * 1 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // 9. 资源释放
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(gradOut);
    aclDestroyTensor(x);
    aclDestroyTensor(weight);
    aclDestroyTensor(yOrigin);
    aclDestroyTensor(gradX);
    aclDestroyTensor(gradWeight);
    aclDestroyDataBuffer(gradOutData);
    aclDestroyDataBuffer(xData);
    aclDestroyDataBuffer(weightData);
    aclDestroyDataBuffer(yOriginData);
    aclDestroyDataBuffer(gradXData);
    aclDestroyDataBuffer(gradWeightData);
    aclDestroyTensorDesc(gradOutDesc);
    aclDestroyTensorDesc(xDesc);
    aclDestroyTensorDesc(weightDesc);
    aclDestroyTensorDesc(yOriginDesc);
    aclDestroyTensorDesc(gradXDesc);
    aclDestroyTensorDesc(gradWeightDesc);
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclFinalize();

    return 0;
}
```

---

## 实现说明(不对外，代码上库评审需要，md上gitee前删除)

### 计算图：SwigluGroupQuantGrad完整流程

**场景**：完整流程包括输入切分、Clamp反向传播、SwiGLU反向传播、Weight梯度计算、梯度拼接输出

**注**：所有步骤仅处理前 trunc 行数据（当提供groupIndex时）；否则处理所有行数据。

```mermaid
graph TB
    gradOut[(gradOut)] --> l0op_MulWeight([l0op::Mul optional])
    weight((weight)) --> l0op_MulWeight
    l0op_MulWeight --> grad_y0[(grad_y0)]
    
    gradOut --> l0op_MulYOrigin([l0op::Mul + ReduceSum])
    yOrigin((yOrigin)) --> l0op_MulYOrigin
    l0op_MulYOrigin --> grad_weight[(grad_weight)]
    
    x[(x)] --> l0op_Split([l0op::Split])
    
    l0op_Split --> x0[(x0)]
    l0op_Split --> x1[(x1)]
    
    clampLimit((clampLimit)) --> l0op_Clamp0([l0op::Clamp optional])
    x0 --> l0op_Clamp0
    l0op_Clamp0 --> x0_clamped[(x0_clamped)]
    
    clampLimit --> l0op_Clamp1([l0op::Clamp optional])
    x1 --> l0op_Clamp1
    l0op_Clamp1 --> x1_clamped[(x1_clamped)]
    
    x0_clamped --> l0op_Sigmoid([l0op::Sigmoid])
    l0op_Sigmoid --> sigmoid_x0[(sigmoid_x0)]
    
    x0_clamped --> l0op_MulSilu([l0op::Mul])
    sigmoid_x0 --> l0op_MulSilu
    l0op_MulSilu --> silu_x0[(silu_x0)]
    
    x0_clamped --> l0op_SiluGrad([SiLU Gradient])
    sigmoid_x0 --> l0op_SiluGrad
    l0op_SiluGrad --> silu_grad_x0[(silu_grad_x0)]
    
    grad_y0 --> l0op_MulGradX0([l0op::Mul])
    x1_clamped --> l0op_MulGradX0
    silu_grad_x0 --> l0op_MulGradX0
    l0op_MulGradX0 --> grad_x0_raw[(grad_x0_raw)]
    
    grad_y0 --> l0op_MulGradX1([l0op::Mul])
    silu_x0 --> l0op_MulGradX1
    l0op_MulGradX1 --> grad_x1_raw[(grad_x1_raw)]
    
    x0 --> l0op_MaskX0([l0op::Mask optional])
    clampLimit --> l0op_MaskX0
    l0op_MaskX0 --> mask_x0[(mask_x0)]
    
    grad_x0_raw --> l0op_ApplyMask0([l0op::Mul optional])
    mask_x0 --> l0op_ApplyMask0
    l0op_ApplyMask0 --> grad_x0[(grad_x0)]
    
    x1 --> l0op_MaskX1([l0op::Mask optional])
    clampLimit --> l0op_MaskX1
    l0op_MaskX1 --> mask_x1[(mask_x1)]
    
    grad_x1_raw --> l0op_ApplyMask1([l0op::Mul optional])
    mask_x1 --> l0op_ApplyMask1
    l0op_ApplyMask1 --> grad_x1[(grad_x1)]
    
    grad_x0 --> l0op_Concat([l0op::Concat])
    grad_x1 --> l0op_Concat
    l0op_Concat --> grad_x[(grad_x)]
```

**实现路径说明**：

**阶段1：Weight梯度计算**（可选）
- **grad_weight = ReduceSum(gradOut × yOrigin)**：l0op::Mul + l0op::ReduceSum - 沿最后一维求和计算权重梯度
- 仅当提供weight时才计算

**阶段2：梯度预处理**
- **grad_y0 = gradOut × weight**：l0op::Mul - MoE权重加权（可选）
  - 无weight时：grad_y0 = gradOut
  - 有weight时：grad_y0 = gradOut × weight

**阶段3：输入切分**
- **输入切分**：l0op::Split - 将x切分为x0和x1（各H维度）

**阶段4：Clamp处理**（可选）
- **x0_clamped = clamp(x0, max=clampLimit)**：l0op::Clamp - x0上限截断
- **x1_clamped = clamp(x1, -clampLimit, clampLimit)**：l0op::Clamp - x1双向截断

**阶段5：SwiGLU反向传播**
- **sigmoid_x0 = sigmoid(x0_clamped)**：l0op::Sigmoid - Sigmoid计算
- **silu_x0 = x0_clamped × sigmoid_x0**：l0op::Mul - SiLU前向值
- **silu_grad_x0 = sigmoid_x0 × (1 + x0_clamped × (1 - sigmoid_x0))**：特殊函数 - SiLU梯度
- **grad_x0_raw = grad_y0 × x1_clamped × silu_grad_x0**：l0op::Mul - x0梯度
- **grad_x1_raw = grad_y0 × silu_x0**：l0op::Mul - x1梯度

**阶段6：Clamp反向传播掩码**（可选）
- **mask_x0 = (x0 < clampLimit)**：l0op::Compare - x0梯度掩码
- **mask_x1 = (-clampLimit < x1 < clampLimit)**：l0op::Compare - x1梯度掩码
- **grad_x0 = grad_x0_raw × mask_x0**：l0op::Mul - 应用x0掩码
- **grad_x1 = grad_x1_raw × mask_x1**：l0op::Mul - 应用x1掩码

**阶段7：梯度拼接**
- **grad_x = Concat(grad_x0, grad_x1)**：l0op::Concat - 拼接为完整梯度

---

## 附录(不对外，代码上库评审需要，md上gitee前删除)

### 1. 归属领域

**算子仓**：nn

**算子分类**：量化

### 2. Pytorch AtenIR

```yaml
- func: npu_swiglu_group_quant_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
```

**参数映射说明**：
- `clamp_limit`: 默认0.0，Clamp阈值
- `weight`: 可选，MoE权重张量
- `y_origin`: 可选，SwiGLU原始激活值
- `group_index`: 可选，GroupIndex张量

### 3. AtenIR参数描述

| 类型 | 名称 | 描述 | GPU支持的数据类型 | CPU支持的数据类型 |
| :--- | :--- | :--- | :--- | :--- |
| 输入 | grad_output | 梯度输出张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | x | 前向传播输入张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | weight | MoE权重张量 | FLOAT | FLOAT |
| 输入 | y_origin | SwiGLU原始激活值 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | group_index | GroupIndex张量 | INT64 | INT64 |
| 属性 | clamp_limit | Clamp阈值 | float | float |
| 输出 | grad_x | 输入梯度张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输出 | grad_weight | 权重梯度张量 | FLOAT | FLOAT |

### 4. HostAPI接口约束

无

### 5. HostAPI异常约束

无

### 6. 兼容性说明

1. 功能兼容性：兼容 Pytorch 框架定义；
2. 平台兼容性：新增接口
3. 接口兼容性：新增接口
4. 行为兼容性：新增接口
5. 资源兼容性：新增接口，workspace大小可能增加
6. 错误处理兼容性：新增接口