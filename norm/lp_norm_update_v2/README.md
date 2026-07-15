# LpNormUpdateV2

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

## 功能说明

- **算子功能**：LpNormUpdateV2 是 Lp 范数两步计算的"更新"（Update）阶段算子。接收 LpNormReduceV2 的归约结果 `x = Σ|x|^p`（非负实数），按范数阶数 `p` 选择对应的取根分支计算 `f_p(x)`，并与数值稳定常数 `epsilon` 取最大值，得到更新结果 `y = max(f_p(x), ε_eff)`。

- **计算公式**：

  $$
  y = \max\left(f_p(x),\ \varepsilon_{\text{eff}}\right)
  $$

  其中 $f_p(x)$ 按 $p$ 值分 3 个分支：

  | 分支 | 触发条件 | 计算公式 |
  |------|---------|---------|
  | 恒等分支 | p ∈ {0, 1, ±inf} | f_p(x) = x |
  | sqrt 分支 | p ≈ 2.0 | f_p(x) = √x |
  | 幂运算分支 | 其他 p 值 | f_p(x) = exp(ln(x)/p) |

  有效 epsilon $\varepsilon_{\text{eff}}$ 受输入 dtype 影响：fp16 下 $\varepsilon \leq 10^{-7}$ 时提升到 $10^{-7}$（防下溢），fp32/bf16 直接使用 $\varepsilon$。

- **使用场景**：作为 `torch.linalg.vector_norm` 在 Ascend NPU 上的关键子步骤，与 LpNormReduceV2 配合使用。典型场景包括训练阶段梯度裁剪（`clip_grad_norm_`）、权重归一化（WeightNorm）等。

  端到端等价关系：
  ```
  LpNormReduceV2(x, p) → LpNormUpdateV2(S, p, epsilon=0) ≡ linalg_vector_norm(x, ord=p)
  ```

## 参数说明

### GE IR 定义

```cpp
REG_OP(LpNormUpdateV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Float, 2.0)
    .ATTR(epsilon, Float, 1e-12)
    .OP_END_FACTORY_REG(LpNormUpdateV2)
```

## 约束说明

- 输入 `x` 必须为非负实数（来自 LpNormReduceV2 的归约结果 Σ|input|^p ≥ 0），否则 log 分支会产生 NaN。
- 输出 `y` 与输入 `x` 完全同 shape 同 dtype，无广播（逐元素操作）。
- **dtype 升精度策略**：
  - FP16：中间计算提升到 FP32（FP16→FP32→FP16），对齐 PyTorch `opmath_type<Half>=float`。
  - BF16：中间计算提升到 FP32（BF16→FP32→BF16），输出用四舍五入还原。
  - FP32：直接在 FP32 精度计算。
- **epsilon 保护**：fp16 下 ε ≤ 1e-7 时自动提升到 1e-7（fp16 最小正规数约 6e-8，1e-12 会下溢为 0）；fp32/bf16 直接使用传入值。
- **p 分支规则**：
  - p ∈ {0, 1, ±inf}：走恒等分支（归约结果已是终值，无需取根）。
  - p ≈ 2.0：走 sqrt 分支（使用高精度 sqrt 指令）。
  - 其他 p 值：走 log-exp 分支（exp(ln(x)/p)），大正值经 exp 可能溢出。
- 确定性说明：默认确定性实现（逐元素操作，无归约/矩阵运算，天然确定性）。
- 支持空 Tensor 和非连续 Tensor。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| GE IR 构图 | [examples/test_geir_lp_norm_update_v2.cpp](./examples/test_geir_lp_norm_update_v2.cpp) | 通过 REG_OP(LpNormUpdateV2) 入图，由 GE 调度执行 |

### 快速验证

```bash
# 1. 设置环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译并运行调用示例（GE IR）
cd examples
bash run.sh
```

### 精度标准

| dtype | atol | rtol | 说明 |
|-------|------|------|------|
| FP16 | 1e-3 | 1e-3 | 双千分之一 |
| FP32 | 1e-4 | 1e-4 | 双万分之一 |
| BF16 | 1e-3 | 1e-3 | 与 FP16 一致 |
