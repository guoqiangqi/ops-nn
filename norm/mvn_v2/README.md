# MVNV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：对ND输入张量沿指定axes计算均值与标准差并执行归一化。理想数学语义下输出在规约轴上均值为0；当标准差显著大于eps时，方差接近1。

- 注意事项：本算子在Ascend 950PR&950DT系列产品上仅提供GE图模式接入，不提供aclnn单算子接口；Atlas A3系列产品与Atlas A2系列产品的支持由CANN内置算子实现提供。

- 计算公式：

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | ND输入张量，对应公式中x。 | FLOAT16、FLOAT | ND |
| y | 输出 | 归一化输出张量，shape与dtype均与x相同，对应公式中y。 | FLOAT16、FLOAT | ND |
| eps | 可选属性 | 防除零小常数，加在std上（std + eps），取值为非负有限浮点值，默认1e-9。 | FLOAT | - |
| axes | 可选属性 | 规约轴列表，元素取值范围为[-rank(x), rank(x))，负值按axis + rank(x)归一化；未传入或传入空列表时取[0, 2, 3]中的有效轴。 | INT64 | - |

## 约束说明

- 图描述允许使用动态维标记-1或未知rank标记-2，InferShape会将其传播到输出；进入运行时tiling前，storage shape必须已具体化为1-D至8-D ND张量，tiling阶段拒绝任何负值维度。
- axes元素经负值归一化后须在[0, rank(x))内，越界会在tiling阶段被拒绝；仅在未传入axes或传入空列表时，默认值[0, 2, 3]会按rank(x)裁剪到有效轴，显式传入的非空axes不做裁剪。
- eps必须为非负有限浮点值；负值（含-inf）与非有限值（NaN、+inf）会在tiling阶段被拒绝。
- 归约轴上方差为0且eps为0时，输出为0。
- FLOAT16输入会提升为FLOAT进行均值和方差统计，FLOAT输入使用FLOAT中间计算；长规约路径使用补偿累加。分母为0或小于FLOAT最小正规数时按FLOAT最小正规数保护，避免0除。
- 有限常数规约组精确输出0；NaN与Inf不按常数组处理，按浮点运算传播。次正规输入和中间结果遵循当前昇腾平台的浮点执行模式，精度验收使用交付golden声明的mix_tolerance标准。
- 空Tensor输入直接返回同shape的空Tensor输出，不执行kernel计算。
- 数据类型仅支持FLOAT16与FLOAT，输出数据类型与输入一致；显式指定的输出数据类型与输入不一致时会在tiling阶段被拒绝。
- 输入仅支持ND格式；非连续输入由框架侧自动连续化后进入算子，算子不接受非ND存储格式。
- 张量元素数和字节数没有额外的算子私有限制；实际可执行规模受图框架张量描述能力、设备可用内存和运行时资源限制。实现内部使用INT64表示shape、stride和元素偏移。
- 上述tiling阶段的拒绝均返回建图失败，运行时报告错误码EZ9999，并输出以“MVNV2: ”开头、指明非法参数与实际取值的诊断日志（覆盖维度为负、数据类型不支持、输出数据类型与输入不一致、数据格式非ND、eps非法、axes越界六类拒绝场景）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | 通过算子IR定义[op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h)接入Graph Engine图模式。 |
