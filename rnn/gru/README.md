# Gru

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT系列产品</term>                            |     √     |
| <term>Atlas A3系列产品</term>     |     √     |
| <term>Atlas A2系列产品</term> |     √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |     ×    |
| <term>Atlas推理系列产品</term>                             |     ×     |
| <term>Atlas训练系列产品</term>                              |     ×   |

## 功能说明

- 算子功能：实现门控循环单元（Gated Recurrent Unit, GRU）计算。本算子为 **L0 单层单向** 算子：一次调用执行一层、一个方向（direction 属性）的 GRU 递推，训练模式（is_training=true）下额外写回各门控中间结果（r、z、n、n_h）。多层堆叠、双向、batchFirst 与 PackedSequence 编排由上层 aclnnGRU 接口完成（见 [aclnnGRU](docs/aclnnGRU.md)），aclnnGRU 按层×方向循环调用本算子。
- 输入输出shape：
  - 定长模式：输入x的shape为(T, B, I)，输出y/r/z/n/n_h的shape均为(T, B, H)，output_h的shape为(T, B, H)（逐时间步隐状态序列，反向方向按时间倒序落址，最终隐状态位于 output_h[0]）。
  - 不定长模式：输入x的shape为(sum(batch_size), I)，输出y/r/z/n/n_h的shape均为(sum(batch_size), H)（槽主序紧凑行），output_h的shape为(B, H)（各行最后有效步的终态）。

- 计算公式：

  $$
  r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{(t-1)} + b_{hr})
  $$

  $$
  z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{(t-1)} + b_{hz})
  $$

  $$
  n_t = \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{(t-1)} + b_{hn}))
  $$

  $$
  h_t = (1 - z_t) \odot n_t + z_t \odot h_{(t-1)}
  $$

  其中：
  - $\sigma$ 为 sigmoid 激活函数。
  - $\odot$ 表示逐元素乘法。
  - $r_t$、$z_t$、$n_t$ 分别为重置门、更新门和新门。
  - $h_t$ 为当前时刻的隐状态。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 表示输入的序列数据，对应公式中的 $x_t$。定长模式shape为(T, B, I)，不定长模式shape为(sum(batch_size), I)。 | FLOAT32、FLOAT16 | ND |
| wi | 输入 | 表示输入权重矩阵（**已转置**），对应公式中的 $W_{ir}^T$、$W_{iz}^T$、$W_{in}^T$。形状为 $[I, 3H]$；aclnnGRU 将 ACLNN 级 $[3H, I]$ 权重经 Transpose 后传入，kernel/GEIR 直接调用方须同样传入已转置权重。 | FLOAT32、FLOAT16 | ND |
| wh | 输入 | 表示隐状态权重矩阵（**已转置**），对应公式中的 $W_{hr}^T$、$W_{hz}^T$、$W_{hn}^T$。形状为 $[H, 3H]$；tiling 以 wh 第 2 维（=3H）推导 H，传入未转置的 $[3H, H]$ 会发生整除截断导致计算错误。 | FLOAT32、FLOAT16 | ND |
| bi | 可选输入 | 表示输入偏置，对应公式中的 $b_{ir}$、$b_{iz}$、$b_{in}$。形状为 $[3H]$。 | FLOAT32、FLOAT16 | ND |
| bh | 可选输入 | 表示隐状态偏置，对应公式中的 $b_{hr}$、$b_{hz}$、$b_{hn}$。形状为 $[3H]$。 | FLOAT32、FLOAT16 | ND |
| batch_sizes | 可选输入 | 表示不定长序列的batch大小数组，对应PackedSequence模式。形状为(T)。 | INT64 | ND |
| init_h | 可选输入 | 表示初始隐状态，对应公式中的 $h_0$。形状为(B, H)；空表示 $h_0$ 为零向量。 | FLOAT32、FLOAT16 | ND |
| y | 输出 | 表示所有时间步的输出，对应公式中的 $h_t$。定长模式shape为(T, B, H)，不定长模式shape为(sum(batch_size), H)。 | FLOAT32、FLOAT16 | ND |
| output_h | 输出 | 表示逐时间步隐状态序列。定长模式shape为(T, B, H)（反向方向按时间倒序落址），不定长模式shape为(B, H)（各行终态）。 | FLOAT32、FLOAT16 | ND |
| r | 输出 | 表示重置门输出，对应公式中的 $r_t$。shape同 y。 | FLOAT32、FLOAT16 | ND |
| z | 输出 | 表示更新门输出，对应公式中的 $z_t$。shape同 y。 | FLOAT32、FLOAT16 | ND |
| n | 输出 | 表示新门输出，对应公式中的 $n_t$。shape同 y。 | FLOAT32、FLOAT16 | ND |
| n_h | 输出 | 表示隐状态-新门输出 $W_{hn} h_{(t-1)} + b_{hn}$。shape同 y。 | FLOAT32、FLOAT16 | ND |
| direction | 属性 | 表示GRU方向，取值"UNIDIRECTIONAL"表示正向（t=0..T-1），"REDIRECTIONAL"表示反向（t=T-1..0，aclnnGRU 双向编排时按方向传入）。 | STRING | - |
| is_training | 属性 | 表示是否为训练模式，默认值为true；为 false 时不写回 r/z/n/n_h 的有效值。 | BOOL | - |

## 约束说明

- 输入x的维度只能为2维（不定长模式）或3维（定长模式）。
- 权重wi/wh 必须为**已转置**形状：wi 为 $[I, 3H]$，wh 为 $[H, 3H]$（aclnnGRU 编排时自动完成 Transpose；直接调用方须自行转置，传入 $[3H, I]$/$[3H, H]$ 会导致 H 推导整除截断与计算错误）。
- 偏置bi和bh的形状为 $[3H]$。
- init_h 的形状为 (B, H)；batch_sizes 的形状为 (T,) 且单调非增、首元素等于 B。
- x、wi、wh、bi、bh、init_h、y、output_h、r、z、n、n_h 各浮点张量的数据类型必须一致（同为FLOAT32或同为FLOAT16）。
- 运行期输入不支持 -1/-2 动态维标记：动态维输入会被以参数错误拒绝，需在构图时解析为具体维度。
- 多层堆叠、双向拼接（D*H）、batchFirst 转置由 aclnnGRU L2 接口编排完成，本算子单次调用仅处理一层一个方向。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_gru](examples/test_aclnn_gru.cpp) | 通过[aclnnGRU](docs/aclnnGRU.md)接口方式调用Gru算子。须以自定义算子包（cust）模式构建：先以同一 vendor 名完成算子包构建（`bash build.sh --pkg --soc=<soc> --ops=gru --vendor_name=<vendor>`），再执行示例构建（`bash build.sh --run_example gru eager cust --soc=<soc> --vendor_name=<vendor>`）；默认形式因 `aclnnop/aclnn_gru.h` 仅存在于自定义 vendor 包而编译失败。 |
