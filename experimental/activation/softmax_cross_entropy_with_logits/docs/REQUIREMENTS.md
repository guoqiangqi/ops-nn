# SoftmaxCrossEntropyWithLogits 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-06-15 | [gitId] |

## 1. 需求背景

- **需求来源**: 在昇腾 NPU 上基于 Ascend C 重写昇腾内置 `SoftmaxCrossEntropyWithLogits`（TBE 实现），与原算子功能完全对齐，作为社区开源贡献算子提交至 `cann/ops-nn`（experimental/activation）。
- **基线对齐**:
  - [x] 框架 API：TensorFlow `softmax_cross_entropy_with_logits`；昇腾内置 TBE 算子 `softmax_cross_entropy_with_logits`
  - [x] 用户给定公式（见 §4.1）

## 2. 运行环境

- **服务器型号**: Atlas A2 训练系列产品
- **芯片号**: Ascend910B（ai_core-Ascend910B4）
- **编译宏架构**: DAV_2201

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | [x] |
| torch_npu 单算子 | [x]（经 aclnn 封装） |
| torch.compile 入图 | [ ] |
| GE 图模式-静态 shape | [x]（已注册 InferShape/InferDataType） |
| GE 图模式-动态 shape | [x]（UnknownShape=ND，支持 -1/-2） |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: SoftmaxCrossEntropyWithLogits
- **数学公式**（规约轴为末轴 C，减最大值数值稳定）:

  ```
  m        = max(features, axis=-1, keepdim)
  sub      = features - m
  exp      = e^sub
  s        = sum(exp, axis=-1, keepdim)
  softmax  = exp / s
  loss     = -sum(labels * (sub - log s), axis=-1)   # 每样本损失，形状去掉末轴
  backprop = softmax - labels                         # 形状同 features
  ```

- **仓规划**: `cann/ops-nn` → `experimental/activation`（社区贡献，对应仓内 `src/contrib/activation/`）。

### 4.2 输入输出规格

#### 输入
- features: `[..., C]`（支持 >2 维，前导维展平为 N），dtype ∈ {float32, float16, bfloat16}，ND
- labels: 与 features 同 shape、同 dtype，ND（不广播）

#### 输出
- loss: features 去掉末轴（如 `[N,C]`→`[N]`，`[a,b,C]`→`[a,b]`），dtype 同输入，ND
- backprop: 同 features 的 shape 与 dtype，ND

### 4.3 数据类型支持
- [x] fp16
- [x] fp32
- [x] bfloat16
- [ ] int8 / int64 / double（任务书明确豁免）

### 4.4 精度要求
- 采用浮点计算类·社区 MERE/MARE 标准：fp32=2⁻¹³、fp16=2⁻¹⁰、bf16=2⁻⁷（正常值域 MERE<thr 且 MARE<10×thr；小值域近 0 元素按绝对误差并行判定）。

## 5. ACLNN API 接口定义

### 5.1 接口声明
```cpp
aclnnStatus aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(
    const aclTensor* features, const aclTensor* labels,
    const aclTensor* loss, const aclTensor* backprop,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnSoftmaxCrossEntropyWithLogits(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

### 5.2 参数说明
| 参数名 | 类型 | 说明 |
|-------|------|------|
| features | const aclTensor* | 输入 logits，`[...,C]`，fp32/fp16/bf16，ND |
| labels | const aclTensor* | 标签/概率分布，与 features 同 shape/dtype |
| loss | aclTensor*（出参） | 每样本损失，去掉末轴 |
| backprop | aclTensor*（出参） | 反向梯度，同 features |

### 5.3 约束与限制
- 类型推导：loss/backprop dtype = features dtype。
- shape：features 与 labels 必须完全相同；loss = features 去末轴；backprop = features。
- 广播：不支持。
- 边界：N=1、C 极小（如 10）、C 非 32B 对齐（如 1001）、C 超 UB（列切分两遍）均支持。

## 6. 图模式 IR 定义

- **IR 算子名称**: SoftmaxCrossEntropyWithLogits
- **输入输出规格**: features/labels → loss/backprop（见 §4.2）
- **属性定义**: 无
- **动态 shape 支持**: 是（InferShape 按 rank−1 推导 loss，未知秩 -2 透传）

## 7. 性能要求

- 所有核参与计算场景下，性能 ≥ 原 TBE 算子的 95%；整体性能与 TBE 持平。
- 性能基线：昇腾内置 TBE `softmax_cross_entropy_with_logits`。

## 8. 约束与要求

### 8.1 计算约束
- 必须减最大值后再 exp，保证数值稳定（避免 overflow）。
- fp16/bf16 输入须片上转 fp32 计算，再 cast 回，保证精度。

### 8.3 确定性计算
- 含 Reduce（max/sum）操作。
- **默认支持**: 是（行内规约在单核内完成，无跨核累加，累加顺序固定）。
- **数值精度**: fp32 累加，确定性；不引入随机性。
- **性能影响**: 无额外开销。

### 8.4 特殊约束
- C*sizeof(dtype) 非 32B 对齐时用 DataCopyPad + 32B 对齐 UB 分配处理。
