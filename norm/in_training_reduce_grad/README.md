# INTrainingReduceGrad

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：实现 Instance Normalization 训练反向梯度计算。在深度学习训练中，前向阶段计算 normalization 的方差和均值，反向阶段根据损失对输入的梯度（dy）计算对原始输入的梯度（pd_x）。本算子接收前向缓存的方差、均值、残差缩放和偏置参数，计算规范化逆变换的完整梯度。
- 计算公式：

  $$
  \text{data\_sqrt} = \sqrt{\text{variance} + \epsilon}
  $$

  $$
  \text{multiplier} = -\frac{\text{res\_gamma}}{N \cdot \text{data\_sqrt}}
  $$

  $$
  \text{addend} = \frac{\text{mean}}{\text{data\_sqrt}} \cdot \frac{\text{res\_gamma}}{N} - \frac{\text{res\_beta}}{N}
  $$

  $$
  \text{coef} = \text{dy} + \text{multiplier} \cdot x + \text{addend}
  $$

  $$
  \text{mul\_scale} = \frac{\text{gamma}}{\text{data\_sqrt}}
  $$

  $$
  \text{pd\_x} = \text{coef} \cdot \text{mul\_scale}
  $$

  其中 $N$ 为空间维度元素数（$H \times W$），$\epsilon$ 为防除零小常数（1e-6），$\text{variance}$ 和 $\text{mean}$ 为前向阶段缓存的统计量，$\text{res\_gamma}$ 和 $\text{res\_beta}$ 为残差缩放和偏置，$\text{gamma}$ 为可学习缩放参数。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:-------|:--------------|:-----|:--------|:--------|
| dy | 输入 | 损失对规范化后输出的梯度。 | FLOAT16、FLOAT | NCHW、NHWC |
| x | 输入 | 前向阶段的原始输入。shape 与 dy 一致。 | FLOAT16、FLOAT | NCHW、NHWC |
| variance | 输入 | 前向阶段缓存的方差，通道维度张量。 | FLOAT | NCHW、NHWC |
| mean | 输入 | 前向阶段缓存的均值，通道维度张量。 | FLOAT | NCHW、NHWC |
| res_gamma | 输入 | 残差缩放参数，通道维度张量。 | FLOAT | NCHW、NHWC |
| res_beta | 输入 | 残差偏置参数，通道维度张量。 | FLOAT | NCHW、NHWC |
| gamma | 输入 | 可学习缩放参数，通道维度张量。 | FLOAT | NCHW、NHWC |
| pd_x | 输出 | 对原始输入 x 的梯度。shape 和 dtype 与 dy 一致。 | FLOAT16、FLOAT | NCHW、NHWC |

## 约束说明

- dy 和 x 的 shape 和数据类型必须完全一致。
- variance、mean、res_gamma、res_beta、gamma 的 shape 必须一致，且为通道维度张量：NCHW 格式下 shape 为 [N, C, 1, 1]，NHWC 格式下 shape 为 [N, 1, 1, C]。
- 输入 rank 必须为 4（仅支持 4D NCHW/NHWC）。
- 全部输入与输出必须使用同一数据格式（同为 NCHW 或同为 NHWC），混合格式会被拒绝。
- FP16 输入时，内部计算提升到 FP32 进行，输出再转回 FP16（CAST_RINT），以保证梯度计算精度。
- 极值组合下的数值语义：内部 FP32 计算遵循设备 FTZ 语义（次正规中间量冲零）。当 res_gamma·|x−mean| 经 num 与 data_sqrt 缩放后落入次正规区（约 < 1.18e-38，如 res_gamma 接近 FLT_MIN 且 num·variance 较大）时，该中间量被冲零，对应元素输出 0 而非数学真值（真值可达 1e-4~1e7 量级，随 variance/gamma 组合而定）。需要该域精度的上层应避免 res_gamma·|x−mean| < FLT_MIN·num·√variance 的输入组合，或在框架层以更高精度计算。
- 不支持空 Tensor（任一维度为 0），Host 推理与 Tiling 阶段均报错并返回 GRAPH_FAILED。
- 输入违反上述约束（dtype 域外、rank 非 4、shape 不一致、通道张量不符合 [N, C, 1, 1]/[N, 1, 1, C] 等）时算子受控拒绝：Host 推理（InferShape/InferDataType）与 Tiling 阶段独立校验并返回 GRAPH_FAILED，Tiling 侧错误码链为 EZ9999 → E19999 → E90003。
- format 域外或混合 format 输入由 Tiling 阶段（ValidateFormat）校验拒绝；Host 推理回调不访问 format，format 类约束为 Tiling 单关口。
- 必选输入缺失在编译参数绑定期以 E80001 拒绝（实测消息为 "the mandatory parameter[...] is missed."，系编译参数绑定层对该码的复用；error_code.json 注册表中 E80001 的通用语义描述为 OPP 包配置文件信息缺失，与本场景复用语义不同，以实测行为为准）。
- 动态 shape 标记（-1 未知维 / [-2] 未知秩）：图构建与 Host 推理阶段接受各输入单独或组合携带 -1/[-2] 描述符（含跨输入混合）。InferShape 对 -1 维跳过逐维相等比较并将 pd_x 按输入 shape 原样传播；对 [-2] 传播未知秩（pd_x 推导为 {-2}）。运行时以具体 shape 执行，具体 shape 仍须满足本节全部约束；Tiling 阶段收到未知秩描述符（rank-1 的 [-2]）以 rank≠4 受控拒绝（该通路仅在直调 Tiling 时可构造，Kernel/GEIR 执行通路运行时均以具体 shape 绑定，UT 用例 Reject_UnknownRankNeg2 见证该拒绝）；收到含 -1 的 shape 不做专门校验（切分参数按实际值退化处理，不承诺执行结果）。
- 容量上限：单维长度与单张量元素总数不超过 2^31（2147483648，int32 索引可寻址上限）；超出上限的输入不在支持范围内，不承诺特定的越界拒绝行为。
- 布局与存储：仅支持连续存储 Tensor（物理存储与逻辑 shape 一致的 NCHW/NHWC 标准排布）；不支持非连续/转置视图输入，上层需先连续化后再调用。
- GE 图通路动态描述符：7 个输入均支持携带动态描述符，-1（未知维）可与具体维跨输入、跨维度任意组合，[-2]（未知秩）同样受支持；图编译按上述组合接受，运行时以具体 shape 执行。
- 前置算子与类型转换：本算子的预期前置算子为 INTrainingUpdateGrad（InstanceNorm 训练前向，见 proto 声明）。GE 图通路不支持 Cast 等前置类型转换链路，所需类型转换应由上层在调用前完成；约束说明中的 CAST_RINT 指算子内部 FP32→FP16 输出舍入，与图链路 Cast 无关。
- 算子默认确定性实现，相同输入产生相同输出。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:--------|:--------|:-----|
| GE图模式 | [test_geir_in_training_reduce_grad](examples/test_geir_in_training_reduce_grad.cpp) | 通过[算子IR](op_graph/in_training_reduce_grad_proto.h)构图方式调用INTrainingReduceGrad算子。 |

## 测试说明

- 运行本算子 ophost UT 时须显式指定目标 SoC，否则 arch 子目录（arch35）下的 tiling 用例不被收集（默认 SoC 映射的 arch 目录与本算子不符，且无告警提示）：

```bash
bash build.sh -u --ophost --soc=ascend950
```

- 不带 `--soc` 时仅运行 infershape/inferdatatype 用例（全部通过），无 tiling 覆盖，结果不构成完整的 UT 验证。
