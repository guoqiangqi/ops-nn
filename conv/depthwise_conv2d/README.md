# DepthwiseConv2D

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Ascend 960DT&960PR系列产品</term> | √ |
| <term>Atlas A3系列产品</term>| √ |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：2D深度卷积（Depthwise Convolution）。每个输入通道仅与对应的单个卷积核做卷积，通道之间不混合，等价于 `groups = 通道数` 的 Conv2D。

- 计算公式：

  - 假定输入（`x`）的shape是 $(N, C_{\text{in}}, H, W)$，`filter` 的shape是 $(C_{\text{in}} \times M, 1, K_h, K_w)$（NCHW格式，$M$ 为 channel multiplier；HWCN格式为 $(K_h, K_w, C_{\text{in}}, M)$），输出（`y`）的shape是 $(N, C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$

  - 输出表示为：

  $$
    C_{\text{out}} = C_{\text{in}} \times M
  $$

  $$
    H_{\text{out}} = \frac{H + pad\_top + pad\_bottom - (dilation_h \times (K_h - 1) + 1)}{stride_h} + 1
  $$

  $$
    W_{\text{out}} = \frac{W + pad\_left + pad\_right - (dilation_w \times (K_w - 1) + 1)}{stride_w} + 1
  $$

- padding 支持：除显式 `pads` 外，支持 `padding` 属性（`SAME`/`VALID`，由 Conv2DV2 tiling 按公式动态解析）与遗留私有属性 `_padding`（存在即覆盖 `pads`，else-if 优先级：`_padding` > `padding` > `pads`）。`_padding` 与 `padding` 同时设置时执行链按组合冲突报错（与 RT1.0 行为一致）。

## 实现说明

- 本算子在 ops-nn 中没有独立的 `op_kernel` 实现：图编译阶段由 `op_graph/fusion_pass/` 下的融合 pass 处理——`DepthwiseToConv2dFusionPass` 将其替换为 `groups = fmapChannel` 的 Conv2D，由 Conv2D 的 kernel 执行；`PadDepthwiseConv2dFusionPass` 处理 padding 场景的图改写；`ADepthwiseFusionPass` 处理量化场景下 filter 的 Reshape 插入。
- 本目录交付算子原型（`op_graph/depthwise_conv2d_proto.h`）、算子信息库（`op_host/depthwise_conv2d_def.cpp`，替代 canndev ini 信息库）、RT2.0 InferShape/InferShapeRange（`op_host/depthwise_conv2d_infershape.cpp`）与 InferDataType（`op_graph/depthwise_conv2d_graph_infer.cpp`，IMPL_OP 注册，对齐 Conv2D/Conv3D 先例）。
- canndev 侧的 RT1.0 注册（`nn_calculation_ops.cc`）已用 `TILING_REG_FLAG` 宏隔离，RT2.0 行为与 RT1.0 对齐：unknown_rank 输出 `[-1, outC, -1, -1]`；动态 shape 时 fmap 通道由静态 filter 通道补全，并推导输出 shape range；weight 仅支持静态 shape。

## 约束说明

- `x` 仅支持 4D，format 仅支持 NCHW/NHWC；`filter` 仅支持 4D 静态 shape，format 仅支持 NCHW/NHWC/HWCN。
- `x` 与 `filter` 的 dtype 需一致（INT16 fmap + INT8 weight 混合精度场景除外）。
- INT8/INT4/INT16 输入时输出 dtype 为 INT32，其余场景输出 dtype 与输入一致。
