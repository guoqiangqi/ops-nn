# SwigluGroupDualQuantBackward

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明
本算子融合带 Clamp/Weight 的变体 SwiGLU 反向计算与双轴 MX 量化。`quant_mode` 默认为 `1`，当前仅支持 `1`。
- 非group场景：`group_index=None`，并要求 `weight=None`、`y_origin=None`，输出 `(y1, mxscale1, y2, mxscale2)`。
- group场景：`group_index` 使用严格递增、末值为 `T` 的 cumsum 端点；支持成对传入 `weight` 和 `y_origin`，输出再增加 `grad_weight`。
- SwiGLU 反向处理全部 `T` 行，`group_index` 只参与第 -2 轴分组 MX 量化。
- x 和 grad_y 仅支持二维 [T, 2H]，支持 FP16/BF16 输入、FP8 E4M3FN/E5M2 输出和 block size 32；不支持 dim、interleaved 参数。
Torch 接口名为 `swiglu_group_dual_quant_backward`；ACLNN 接口为 `aclnnSwigluGroupDualQuantBackward`。
