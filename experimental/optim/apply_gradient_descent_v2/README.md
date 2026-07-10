# ApplyGradientDescentV2

## 支持的产品型号

- Atlas A2 训练系列产品/Atlas 800I A2 推理产品（`ascend910b`）

> 说明：本算子为 `optim/apply_gradient_descent`（当前仅支持 Ascend 950/arch35）的 **experimental** 分支，
> 提供 **ascend910b** 上的经典（classic）实现路径，OpType 为 `ApplyGradientDescentV2`（区别于顶层
> `ApplyGradientDescent`，避免共享 `ascendc_config.json` 条目冲突，参考 `celu_v2` 与顶层 `celu` 的先例）。

## 功能描述

- 算子功能：梯度下降单步参数更新，对 `var` 做原地（inplace）更新。
- 计算公式：

$$
var = var - alpha \times delta
$$

- 逐元素计算，中间计算在 fp32 精度下完成（fp16/bf16 会先 Cast 到 fp32 计算再 Cast 回原类型）。

## 实现原理

多核按 32 元素对齐的 block 均分数据；单核内按 UB tile（block 对齐）分批搬入 `var`/`delta`，
读取标量 `alpha` 后按 `var - alpha * delta` 计算并搬出结果。dtype 通过 TilingKey 分派：

| dtype | TilingKey |
|-------|-----------|
| float16  | 1 |
| float32  | 2 |
| bfloat16 | 3 |

## 算子接口

- 输入：
  - `var`：待更新参数，`bfloat16`/`float16`/`float32`，格式 ND；既是输入也是输出（inplace）。
  - `alpha`：标量 Tensor（1 个元素），与 `var` 同 dtype。
  - `delta`：梯度，shape 与 dtype 均与 `var` 一致，格式 ND。
- 输出：
  - `var`：更新后的参数（与输入 `var` 共享内存）。

## 约束说明

- `var.shape == delta.shape`，`alpha` 必须为 1 元素标量 Tensor。
- `alpha.dtype == var.dtype == delta.dtype`，且仅支持 `bfloat16`/`float16`/`float32`。
- `var` 维度范围 1~8。

## 调用示例

- aclnn 单算子调用示例见 [`examples/test_aclnn_apply_gradient_descent_v2.cpp`](examples/test_aclnn_apply_gradient_descent_v2.cpp)。
- 图模式（GE IR）调用示例见 [`examples/test_geir_apply_gradient_descent_v2.cpp`](examples/test_geir_apply_gradient_descent_v2.cpp)。
- aclnn 接口说明见 [`docs/aclnnApplyGradientDescentV2.md`](docs/aclnnApplyGradientDescentV2.md)。
