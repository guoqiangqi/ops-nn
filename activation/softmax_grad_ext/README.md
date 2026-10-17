# SoftmaxGradExt

## 产品支持情况

| 产品                                             | 是否支持 |
|--------------------------------------------------|----------|
| <term>Ascend 950PR&950DT系列产品</term>（soc_version: ascend950） | √ |
| soc_version: ascend350（arch35 架构）            | √ |

## 功能说明

- 接口功能：SoftmaxGradExt 是 softmax 反向梯度与缩放因子的融合计算算子（Mul + ReduceSum + Sub + Mul 融合形态），沿 `axes` 指定的单一归约轴完成 softmax 反传梯度计算，并逐元素乘以缩放因子 x2。归约轴支持输入 shape 内的任意单一合法轴（[-ndim, ndim-1]，负轴归一化，缺省按 -1 即最后一维处理），覆盖尾轴归约（ar）与中间轴归约（ara）两类场景。

- 计算公式：记 grad 为上游梯度、x1 为 softmax 前向输出、x2 为缩放因子：

  $$
  s = \sum_{r \in R} (grad \odot x1)
  $$

  $$
  y = (grad \odot x1 - x1 \odot s) \odot x2
  $$

- **参数说明：**

  | 参数名 | 输入/输出/属性 | 描述 | 数据类型 |
  |--------|----------------|------|----------|
  | grad | 输入 | 上游梯度，即上一层传回的 dy。shape 任意 1D~6D，格式 ND。 | FLOAT16、FLOAT32、BFLOAT16 |
  | x1 | 输入 | softmax 前向输出（乘子）。与 grad 同 shape、同 dtype。 | FLOAT16、FLOAT32、BFLOAT16 |
  | x2 | 输入 | 逐元素缩放因子。与 grad 同 shape，或 shape 为 (1,) 的单元素张量（标量形态，自动广播）。 | FLOAT16、FLOAT32、BFLOAT16 |
  | y | 输出 | 输出梯度，与 grad 同 shape、同 dtype。 | FLOAT16、FLOAT32、BFLOAT16 |
  | axes | 属性 | 归约轴，Int，缺省 -1。取值域 [-ndim, ndim-1]，负轴自动归一化，仅支持单一轴。 | INT |
  | keep_dims | 属性 | 是否保留归约维，Bool，缺省 true。当前仅支持 true，输出恒与输入同 shape。 | BOOL |

## 约束说明

- 输入维度为 1D~6D；不支持空 Tensor，每一维长度必须大于 0。
- grad、x1、y 三者 shape 一致；x2 为同 shape 张量或 (1,) 单元素张量。
- grad、x1、x2、y 四者 dtype 一致，仅支持 FLOAT16、FLOAT32、BFLOAT16；输入输出格式均为 ND。
- `axes` 仅支持单一轴，越界（超出 [-ndim, ndim-1]）时 tiling 校验报错。
- `keep_dims` 仅支持 true。
- **融合入口差异**：[SoftmaxGradExtFusionPass](./docs/SoftmaxGradExtFusionPass.md) / [SoftmaxGradExtV2FusionPass](./docs/SoftmaxGradExtV2FusionPass.md) 融合入口仍要求 ReduceSum 的 axis 为 -1 或最后一维（仅覆盖 ar 场景）；中间轴归约（ara 场景）需通过 GE 原生算子接口直接构图调用并显式传入 `axes`。

## 调用说明

| 调用方式 | 调用说明 | 说明 |
|----------|----------|------|
| GE 原生构图 | [SoftmaxGradExt 算子说明](./docs/SoftmaxGradExt.md) | 通过 GE 图直接构造 SoftmaxGradExt 算子节点调用；`axes` 可取任意单一合法轴（含中间轴 ara 场景）。 |
| 图融合 | [SoftmaxGradExtFusionPass](./docs/SoftmaxGradExtFusionPass.md) / [SoftmaxGradExtV2FusionPass](./docs/SoftmaxGradExtV2FusionPass.md) | 网络中的 Mul + ReduceSum + Sub + Mul 子图自动融合为本算子；融合入口的 axes 约束为 -1 或最后一维。 |
