# ApplyGradientDescent

## 支持的产品型号

- Atlas A2 训练系列产品/Atlas 800I A2 推理产品（`ascend910b`）

> 说明：本算子是 `apply_gradient_descent` 的 **experimental ascend910b 实现**——顶层
> `optim/apply_gradient_descent` 当前仅支持 Ascend 950（arch35），本目录在 **ascend910b** 上提供其
> 经典（classic）实现路径。二者**共用同一 OpType `ApplyGradientDescent`**，目录名也与顶层保持一致：
> experimental 副本按 `AddConfig("ascend910b")` 注册，顶层副本按 `AddConfig("ascend950")` 注册，
> 两者不会同时参与构建（`--experimental` 会将算子类目录整体切换到 `experimental/` 下）。
> 该模式与 `experimental/activation/gelu`（OpType `Gelu`）、`experimental/activation/mish`
> （OpType `Mish`）完全一致——它们同样是顶层仅支持 ascend950 的算子在 ascend910b 上的 experimental 实现。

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

## 性能说明

本算子为逐元素（elementwise）算子，每个元素需读 `var`、读 `delta`、写 `var`（读带宽约为写的 2 倍），
因此为 **MTE2（GM 读）带宽受限**型算子。在 `ascend910b`（910B3）上实测：大 shape 的 float32
（如 16M 元素）MTE2 占比约 0.98、聚合读带宽约 1.4 TB/s，已接近该访存模式下的 HBM 读带宽上限，
读流量（`var`+`delta`）不可约减，故大 shape 热点路径基本无额外优化空间。

为在受限范围内取得收益，实现上：
- 单核数据分块按 **≥512B 对齐**（每核 256 元素粒度）以提升 MTE2 读突发效率，并让极小 shape
  自动使用更少核以降低启动/同步开销；
- fp16/bf16 计算链用一次 `Axpy`（`var - alpha*delta` 融合 MAC）替代 `Muls`+`Sub`，减少与 MTE2
  竞争的向量指令，使读流水更连续。

上述优化在保持精度不变（kernel UT `max_abs_err=0`；ATK 上板精度 30/30 通过）的前提下，对
fp16/bf16 及中小 shape 有约 1%–8% 的收益，对已达带宽上限的大 shape float32 基本持平。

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

- aclnn 单算子调用示例见 [`examples/test_aclnn_apply_gradient_descent.cpp`](examples/test_aclnn_apply_gradient_descent.cpp)。
- 图模式（GE IR）调用示例见 [`examples/test_geir_apply_gradient_descent.cpp`](examples/test_geir_apply_gradient_descent.cpp)。
- aclnn 接口说明见 [`docs/aclnnApplyGradientDescent.md`](docs/aclnnApplyGradientDescent.md)。
