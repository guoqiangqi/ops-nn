# SwiGLU Group Quant Backward (swiglu_group_quant_grad)

## 算子概述

SwiGLU Group Quant Backward算子用于计算SwiGLU Group Dynamic Quant前向算子的梯度。该算子计算输入张量x的梯度，支持clamp约束、topk权重缩放等特性。

## 算子功能

### 前向算子逻辑（参考）

```
x0 = x[:, :H], x1 = x[:, H:]
if clamp_value != 0:
    x0_clamped = min(x0, clamp_value)
    x1_clamped = clip(x1, -clamp_value, clamp_value)
y = silu(x0_clamped) * x1_clamped
if topk_weight:
    y = y * topk_weight
```

### 反向算子逻辑

```
SiLU梯度公式:
  silu_grad(x0) = sigmoid(x0) * (1 + x0 * (1 - sigmoid(x0)))

梯度计算:
  grad_x0 = grad_y * x1_clamped * silu_grad(x0_clamped)
  grad_x1 = grad_y * silu(x0_clamped)
  
如果启用clamp:
  grad_x0 *= (x0 < clamp_value)  # 只在未clamp区域有梯度
  grad_x1 *= ((x1 > -clamp_value) & (x1 < clamp_value))

如果存在topk_weight:
  grad_y_scaled = grad_y * topk_weight
```

## 算子输入输出

### 输入

| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| gradY | float16/float32/bfloat16 | [tokens, H] | 前向输出的梯度 |
| x | float16/float32/bfloat16 | [tokens, 2H] | 前向输入，split为x0和x1 |
| topkWeight (可选) | float32 | [tokens] | 权重缩放因子 |
| yOrigin (可选) | float16/float32/bfloat16 | [tokens, H] | 前向输出（用于验证） |
| groupIndex (可选) | int64 | [num_groups] | 分组索引（用于group模式） |

### 属性

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| clampValue | float | 0.0 | clamp阈值，0表示不clamp |

### 输出

| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| gradX | float16/float32/bfloat16 | [tokens, 2H] | 输入x的梯度 |
| gradWeight (可选) | float32 | [tokens] | topkWeight的梯度 |

## ACLNN API

### 函数原型

```cpp
aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor *gradY,
    const aclTensor *x,
    const aclTensor *topkWeight,
    const aclTensor *yOrigin,
    const aclTensor *groupIndex,
    float clampValue,
    aclTensor *gradX,
    aclTensor *gradWeight,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupQuantGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 参数说明

- **gradY**：必选输入，前向输出的梯度张量
- **x**：必选输入，前向算子的输入张量
- **topkWeight**：可选输入，权重缩放因子（可为nullptr）
- **yOrigin**：可选输入，前向输出（可为nullptr）
- **groupIndex**：可选输入，分组索引（可为nullptr）
- **clampValue**：clamp阈值，默认0.0
- **gradX**：必选输出，输入x的梯度
- **gradWeight**：可选输出，权重梯度（可为nullptr）
- **workspaceSize**：返回所需workspace大小
- **executor**：返回算子执行器

### 调用示例

```cpp
// 1. 获取workspace大小
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnSwigluGroupQuantGradGetWorkspaceSize(
    gradYTensor, xTensor, nullptr, nullptr, nullptr,
    0.0f, gradXTensor, nullptr,
    &workspaceSize, &executor);

// 2. 申请workspace
void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 3. 执行算子
ret = aclnnSwigluGroupQuantGrad(workspace, workspaceSize, executor, stream);

// 4. 同步流
aclrtSynchronizeStream(stream);
```

## 支持的数据类型

| 数据类型 | 支持状态 |
|----------|----------|
| float16 | 支持 |
| float32 | 支持 |
| bfloat16 | 支持 |

## 算子约束

1. **输入形状约束**：
   - x的最后一维必须是偶数（2H）
   - gradY的最后一维必须是H（x最后一维的一半）
   - 如果有topkWeight，其长度必须等于tokens

2. **数据类型约束**：
   - gradY、x、gradX的数据类型必须一致
   - topkWeight和gradWeight必须是float32

3. **clamp约束**：
   - clampValue=0表示不启用clamp
   - clampValue>0时对x0做max clamp，对x1做双向clamp

4. **H维度分块**：
   - 当H > 2048时，算子会自动进行H维度分块处理

## 平台支持

- **Ascend 910B1**：支持
- **Ascend 950 (A5)**：支持（纯向量算子）

## 性能优化

1. **双缓冲**：启用Double Buffer优化数据搬运
2. **H维度分块**：大H维度自动分块，减少UB占用
3. **PipeBarrier**：A5架构每条VEC指令后添加PipeBarrier保证执行顺序

## 版本信息

- **算子版本**：1.0
- **创建日期**：2025-01-01
- **更新日期**：2025-01-01