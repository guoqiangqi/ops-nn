# LpNormUpdate

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

本次仅新增Ascend 950上的Ascend C实现；其他产品继续沿用各版本已有的内置实现，本次不改变其支持范围和行为。产品表中的非Ascend 950条目表示历史内置实现可用，不表示本次已在相应产品复测。

下文的拆分阶段职责和属性ABI用于说明旧链；参数取值边界、动态/空Tensor行为和数值兜底等具体支持范围，均以本次Ascend 950实现为准。其他产品应以其对应版本资料和内置实现为准。

## 功能说明

- 算子功能：计算Lp范数的"开p次根"步骤。输入`x`为前级归约算子的reduce-only中间量：`p=0`时为非零元素计数，`p=1`时为绝对值和，其他非负有限整数时为幂和，`p=±∞`时为绝对值最大值/最小值。输出`y`为经$\varepsilon_{\text{eff}}$下限钳位的范数或归一化因子；仅在下限未生效时等于未经稳定化修正的数学范数。
- 计算公式：

  $$
  y = \max\left(x^{\frac{1}{p}},\ \varepsilon_{\text{eff}}\right)
  $$

  根据 $p$ 值不同，采用不同计算路径：

  - $p \in \{0, 1, +\infty, -\infty\}$：$y = \max(x,\ \varepsilon_{\text{eff}})$（恒等根路径）
  - $p = 2$：$y = \max\left(\sqrt{x},\ \varepsilon_{\text{eff}}\right)$
  - 其他非负有限整数 $p$：$y = \max\left(x^{1/p},\ \varepsilon_{\text{eff}}\right)$

## 参数说明

本节所列数据类型、rank、完整INT64 `p`范围、epsilon规则和空Tensor语义是Ascend 950新增实现的验收规格。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:-------|:--------------|:-----|:--------|:--------|
| x | 输入 | 表示LpNormReduce的reduce-only中间结果，对应公式中x。输入值理论上非负。 | FLOAT16、FLOAT、BFLOAT16 | ND |
| p | 属性 | <ul><li>表示范数整数阶，对应公式中p，默认值为2。</li><li>2147483647/-2147483648分别表示正/负无穷；除此之外支持完整的非负INT64范围，有限负数非法。</li><li>p=2走Sqrt快速路径；p∈{0,1,±∞}走恒等根路径。</li></ul> | INT | - |
| epsilon | 属性 | <ul><li>表示数值稳定下限，对应公式中 $\varepsilon$，默认值为1e-12，取值必须大于等于0且不能为NaN。</li><li>FLOAT16下很小的非零值自适应提升至1e-7；FLOAT和BFLOAT16保持原值。</li></ul> | FLOAT | - |
| y | 输出 | 表示根运算并执行epsilon下限钳位后的结果，shape和dtype均与x一致。 | FLOAT16、FLOAT、BFLOAT16 | ND |

## 约束说明

- 本算子是面向旧GEIR固化图的兼容算子；完整旧链应先执行LpNormReduce，再把其中间结果传给本算子。
- 以下输入边界描述Ascend 950新增实现；其他产品继续遵循其内置实现及对应版本资料。
- 输入rank范围为0到8，支持动态shape、动态rank和空Tensor；输出shape与输入完全一致，不做广播。
- 图推导阶段允许unknown rank和动态维；执行期实际storage shape必须具体且各维非负。非标量ND输入的storage rank必须与逻辑rank一致；rank-0标量允许物理shape为`[]`或`[1]`。输入输出的逻辑shape和storage shape必须分别一致，元素总数乘积不得超过INT64_MAX。
- `p`按INT64原值在Host侧分支。除-2147483648哨兵外，有限负`p`会报错；2147483648及更大的非负值仍是有限整数阶。
- `epsilon`必须大于等于0且不能为NaN。FLOAT16下小于等于$10^{-7}$的非零值提升至$10^{-7}$；FLOAT和BFLOAT16不做该提升。
- 空Tensor支持：输入`x`为空Tensor时，输出`y`同样为空Tensor（kernel直接返回，不执行计算）。
- `x`的输入值理论上非负（LpNormReduce输出$\geq 0$）；对负值输入会在Sqrt/Power前夹紧至0兜底，避免产生NaN。
- 本算子为逐元素确定性实现，仅提供GEIR/Kernel兼容路径，不新增aclnn接口。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:--------|:--------|:-----|
| GE图模式 | [test_geir_lp_norm_update](examples/test_geir_lp_norm_update.cpp) | 通过[算子IR](op_graph/lp_norm_update_proto.h)构图方式调用LpNormUpdate算子。 |
| 完整旧链 | [test_geir_lp_norm_legacy_chain.cpp](../lp_norm_reduce/examples/test_geir_lp_norm_legacy_chain.cpp) | 将LpNormReduce的reduce-only输出直接连接到LpNormUpdate，并校验完整Lp范数。 |
