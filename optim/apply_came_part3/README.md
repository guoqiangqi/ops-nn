# ApplyCamePart3

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：实现CAME（Commutative Adam with Momentum Estimator，带动量估计器的可交换Adam）优化器的第三阶段计算。算子对更新量进行全局裁剪，计算一阶矩估计，并输出逐行、逐列和全局的二阶统计量。
- 计算公式：

  设`u`和`m_in`的shape为$[N,M]$。未传入`global_shape`时，$N_g=N$、$M_g=M$；否则$[N_g,M_g]$由`global_shape`指定。

  $$
  scale=\frac{sum\_square\_u}{N_g\times M_g\times clip\_threshold}
  $$

  $$
  divisor=\begin{cases}
  scale,&scale>1\\
  1,&\text{其他情况}
  \end{cases},\qquad \hat{u}=\frac{u}{divisor}
  $$

  $$
  m_{\mathrm{new}}=beta1\times m\_in+(1-beta1)\times \hat{u}
  $$

  $$
  stat=(\hat{u}-m_{\mathrm{new}})^2+eps
  $$

  当`use_first_moment`为`true`时，输出`m_out`为$m_{\mathrm{new}}$；否则输出`m_out`为输入`m_in`。其余输出为：

  $$
  \mathrm{sum\_u\_r}=\operatorname{reduce\_sum}(stat,axis=1)
  $$

  $$
  \mathrm{sum\_u\_c}=\operatorname{reduce\_sum}(stat,axis=0)
  $$

  $$
  \mathrm{sum\_u\_rc}=\operatorname{reduce\_sum}(stat)
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| u | 输入 | 表示待裁剪的更新量，为非空二维张量，shape为$[N,M]$。 | FLOAT | ND |
| m_in | 输入 | 表示一阶矩估计，为非空二维张量，shape与`u`相同。 | FLOAT16、BFLOAT16、FLOAT | ND |
| eps | 输入 | 表示加到二阶统计量中的平滑系数，shape为$[1]$。 | FLOAT | ND |
| beta1 | 输入 | 表示一阶矩估计的衰减系数，shape为$[1]$。 | FLOAT | ND |
| clip_threshold | 输入 | 表示全局裁剪阈值，shape为$[1]$。 | FLOAT | ND |
| sum_square_u | 输入 | 表示更新量平方和，shape为$[1]$。 | FLOAT | ND |
| global_shape | 可选输入 | 表示计算全局裁剪系数时使用的原始矩阵shape，内容为$[N_g,M_g]$，shape为$[2]$。 | INT64 | ND |
| m_out | 输出 | 表示一阶矩估计输出，shape和数据类型与输入`m_in`相同。 | FLOAT16、BFLOAT16、FLOAT | ND |
| sum_u_r | 输出 | 表示`stat`的逐行求和，shape为$[N]$。 | FLOAT | ND |
| sum_u_c | 输出 | 表示`stat`的逐列求和，shape为$[M]$。 | FLOAT | ND |
| sum_u_rc | 输出 | 表示`stat`的全局求和，shape为$[1]$。 | FLOAT | ND |
| use_first_moment | 可选属性 | 表示是否将更新后的一阶矩估计输出到`m_out`，默认值为`false`。 | BOOL | - |

## 约束说明

- `u`和`m_in`必须为shape相同的非空二维张量。
- `N`、`M`必须大于0，不支持空Tensor；四个标量输入shape必须为$[1]$。提供`global_shape`时，其shape必须为$[2]$，且$N_g$、$M_g$均大于0。
- 当`global_shape`未传入时，全局矩阵shape使用`u`的shape。
- 仅支持连续的ND Tensor，不支持非连续Tensor。
- 当`use_first_moment`为`false`时，算子仍使用$m_{\mathrm{new}}$计算二阶统计量，但`m_out`保持为输入`m_in`。
<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：默认为确定性实现。
<!-- end id1 -->
<!-- npu="A3" id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：默认为非确定性实现，支持通过`aclrtCtxSetSysParamOpt`开启确定性。
<!-- end id3 -->
<!-- end id2 -->

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_apply_came_part3](./examples/arch35/test_aclnn_apply_came_part3.cpp) | 通过[aclnnApplyCamePart3](./docs/aclnnApplyCamePart3.md)两段式接口调用ApplyCamePart3算子。 |
| GE图模式 | [test_geir_apply_came_part3](./examples/arch35/test_geir_apply_came_part3.cpp) | 通过[算子IR](./op_graph/apply_came_part3_proto.h)构图并调用ApplyCamePart3算子。示例传入包含可选`global_shape`在内的7个输入，设置`use_first_moment=true`，并校验4个输出的shape、数据类型和数值。 |
