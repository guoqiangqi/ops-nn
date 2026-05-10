# ApplyAdamW

基于 Ascend C 框架实现的 AdamW 优化器参数更新算子。

## 算子功能

ApplyAdamW 执行逐元素的 AdamW 参数更新。AdamW 将权重衰减从梯度更新中解耦，直接对参数乘以 `(1 - lr * weight_decay)`，实现更稳定的正则化。

计算公式：

$$
m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t
$$

$$
v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2
$$

$$
\hat{m} = m_t / (1 - \beta_1^t), \quad \hat{v} = v_t / (1 - \beta_2^t)
$$

$$
\theta_t = \theta_{t-1} \cdot (1 - lr \cdot \lambda) - lr \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)
$$

其中 `amsgrad=True` 时，`\hat{v}` 取历史最大值。`maximize=True` 时梯度方向取反。

### ACLNN 接口

```cpp
// 第一段接口：计算 workspace 大小
aclnnStatus aclnnApplyAdamWGetWorkspaceSize(
    const aclTensor* var, const aclTensor* m, const aclTensor* v,
    const aclTensor* beta1Power, const aclTensor* beta2Power,
    const aclTensor* lr, const aclTensor* weightDecay,
    const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* epsilon, const aclTensor* grad,
    const aclTensor* maxGradNorm,
    bool amsgrad, bool maximize,
    uint64_t* workspaceSize, aclOpExecutor** executor);

// 第二段接口：执行计算
aclnnStatus aclnnApplyAdamW(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, const aclrtStream stream);
```

### 输入输出

| 参数 | 类型 | 格式 | 说明 |
|------|------|------|------|
| var | Tensor (输入/输出) | ND | 待更新的参数张量，in-place 更新 |
| m | Tensor (输入/输出) | ND | 一阶矩估计，in-place 更新 |
| v | Tensor (输入/输出) | ND | 二阶矩估计，in-place 更新 |
| beta1_power | Tensor (输入) | ND | $\beta_1^t$ 标量，shape 为 {1} |
| beta2_power | Tensor (输入) | ND | $\beta_2^t$ 标量，shape 为 {1} |
| lr | Tensor (输入) | ND | 学习率标量，shape 为 {1} |
| weight_decay | Tensor (输入) | ND | 权重衰减系数标量，shape 为 {1} |
| beta1 | Tensor (输入) | ND | 一阶矩衰减率标量，shape 为 {1} |
| beta2 | Tensor (输入) | ND | 二阶矩衰减率标量，shape 为 {1} |
| epsilon | Tensor (输入) | ND | 数值稳定项标量，shape 为 {1} |
| grad | Tensor (输入) | ND | 梯度张量，shape 与 var 相同 |
| max_grad_norm | Tensor (输入) | ND | AMSGrad 历史最大值，`amsgrad=false` 时可传 nullptr |
| amsgrad | 属性 | - | 是否启用 AMSGrad 变体，默认 false |
| maximize | 属性 | - | 是否最大化目标（梯度取反），默认 false |

## 支持的数据类型

| 数据类型 | 支持 | 计算路径 |
|---------|------|---------|
| float32 | 是 | float32 原地计算 |
| float16 | 是 | 提升至 float32 计算后转回 |
| bfloat16 | 是 | 提升至 float32 计算后转回 |

## 支持的芯片

| 芯片型号 | 架构 | 编译宏 |
|---------|------|--------|
| Ascend 910B | A2 (arch32) | DAV_2201 |

## 精度标准

| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) | 说明 |
|---------|----------------|----------------|------|
| float32 | 1e-3 | 1e-3 | 逐元素比对一致 |
| float16 | 1e-2 | 1e-2 | 逐元素比对一致 |
| bfloat16 | 1e-2 | 1e-2 | 逐元素比对一致 |

## 工程结构

```
experimental/optim/apply_adam_w/
├── CMakeLists.txt                          # 顶层 CMake 构建文件
├── op_host/
│   ├── CMakeLists.txt                      # Host 侧构建
│   ├── apply_adam_w_def.cpp                # 算子定义
│   ├── apply_adam_w_infershape.cpp         # Shape 推导
│   └── apply_adam_w_tiling.cpp             # Tiling 计算
├── op_kernel/
│   ├── apply_adam_w.cpp                    # Kernel 入口
│   ├── apply_adam_w.h                      # Kernel 实现
│   ├── apply_adam_w_tiling_data.h          # TilingData 结构定义
│   └── apply_adam_w_tiling_key.h           # TilingKey 模板参数定义
├── op_graph/
│   ├── apply_adam_w_graph_infer.cpp        # Graph 推理
│   └── apply_adam_w_proto.h                # Graph 原型
├── examples/
│   ├── test_aclnn_apply_adam_w.cpp         # ACLNN eager 调用示例
│   └── test_geir_apply_adam_w.cpp          # GEIR 图模式调用示例
├── apply_adam_w_test/                      # 精度/性能测试
└── tests/
    └── ut/                                 # 单元测试
        ├── op_host/
        ├── op_kernel/
        └── op_api/
```

## 约束与限制

- `var`、`m`、`v`、`grad` 的 shape 和 dtype 必须一致
- scalar 输入（beta1_power 等 7 个）shape 必须为 {1}
- 仅支持 ND 数据格式
- `amsgrad=true` 时 `max_grad_norm` 必须提供；`amsgrad=false` 时可传 nullptr
- 空 tensor（shape 含 0 维度）：正常接受，执行 no-op 操作
- 特殊值遵循 IEEE 754 浮点运算规则
