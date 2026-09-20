# LpNormReduce

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------- | ------|
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×    |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：LpNormReduce 是 Lp 范数计算链的归约段算子。对输入张量 `x` 逐元素取绝对值后，按属性 `axes` 指定的维度计算 $\sum |x|^p$，不做 1/p 开方、不使用 `epsilon`，输出 `y` 与输入 `x` 同数据类型。它与更新段算子 LpNormUpdate（1/p 开方 + epsilon 分母保护 + 逐元素除）配对使用，二者拼合等价于完整 Lp 归一化；单独使用时可作为梯度范数统计、嵌入归一化前置归约等场景的归约原语。
- 计算公式：对输入张量 $x$，设归约轴集合 $I$ 由属性 `axes` 决定（`axes` 为空时 $I$ 为全部维度，负轴按 $+\,\mathrm{rank}(x)$ 归一），$j$ 索引非归约维：

  $$
  y_j =
  \begin{cases}
  \displaystyle\max_{i \in I} \left| x_{j,i} \right|, & p = 2147483647\ \text{（}+\infty\ \text{整型哨兵）} \\[2ex]
  \displaystyle\min_{i \in I} \left| x_{j,i} \right|, & p = -2147483648\ \text{（}-\infty\ \text{整型哨兵）} \\[2ex]
  \displaystyle\sum_{i \in I} \mathbb{1}\!\left[ x_{j,i} \neq 0 \right], & p = 0 \\[2ex]
  \displaystyle\sum_{i \in I} \left| x_{j,i} \right|, & p = 1 \\[2ex]
  \displaystyle\sum_{i \in I} \left| x_{j,i} \right|^{p}, & p \geq 2,\ p \in \mathbb{Z}
  \end{cases}
  $$

  所有分支均不执行 $1/p$ 开方；FLOAT16 输入的绝对值、幂与归约累加中间过程以 FLOAT32 完成，结束后转换回 FLOAT16 输出。

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|-----|-----------|----|---------|------|
|x|输入|输入张量，即公式中`x`；ND布局、rank∈[1,8]的任意维张量，归约轴由属性`axes`指定。|FLOAT16、FLOAT|ND|
|y|输出|归约结果张量，即公式中`y`；shape由`axes`与`keepdim`决定（`axes`为空时全部维度参与归约，`keepdim`为true时归约维以size=1保留、为false时删除），数据类型与`x`一致。|FLOAT16、FLOAT|ND|
|p|属性|范数阶数，即公式中`p`；+inf以整型哨兵2147483647、-inf以-2147483648表达；取值范围为[0, 2147483647]∪{-2147483648}；默认2。|INT64|-|
|axes|属性|归约轴列表；空列表表示全部维度参与归约，负轴按+rank(x)归一，各元素∈[-rank(x), rank(x))且不允许重复；默认{}。|LIST_INT64|-|
|keepdim|属性|输出是否保留被归约的维度；true时以size=1保留，false时删除；默认false。|BOOL|-|
|epsilon|属性|完整Lp归一化x/max(norm, epsilon)的分母保护值；本算子中不参与计算，仅为与配套算子LpNormUpdate接口对齐而保留；默认1e-12。|FLOAT32|-|

## 约束说明

- 数据类型：仅支持FLOAT16、FLOAT，输出与输入同数据类型；FLOAT16输入的中间累加以FLOAT32完成。
- 数据格式：仅支持ND。
- 维度：rank(x) ∈ [1, 8]，支持单轴长度为0的空张量。
- 空张量：非归约轴长度为0时输出为空张量；归约轴长度为0且p非±inf整型哨兵时归约结果为0；空张量且p为±inf整型哨兵时不允许对全张量或空维度归约，报错拒绝。
- axes指向输入shape维度值为1的轴时，计算结果可能有精度差异。
- 特殊值：NaN沿|x|^p与归约全程传播；±Inf按IEEE-754参与运算，不做饱和截断；FLOAT16累加值超出表示范围时输出为Inf。

## 调用说明

| 调用方式 | 调用样例                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn API | [aclnnLpNormReduce](docs/aclnnLpNormReduce.md) | 通过两段式 aclnn 接口调用 LpNormReduce 算子。 |
| GE图模式 | [算子IR](op_graph/lp_norm_reduce_proto.h) | 通过图构建方式调用 LpNormReduce 算子。 |
