# MVNV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Ascend 950PR&950DT系列产品</term> | √（本次custom OPP交付） |
| <term>Atlas A3系列产品</term> | √（CANN内置实现，非本次交付） |
| <term>Atlas A2系列产品</term> | √（CANN内置实现，非本次交付） |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：对4-D NCHW输入张量沿指定axes计算均值与标准差并执行归一化。理想数学语义下输出在规约轴上均值为0；当标准差显著大于eps时，方差接近1。

- 注意事项：本算子在Ascend 950PR&950DT系列产品上仅提供GE图模式接入，不提供aclnn单算子接口；Atlas A3系列产品与Atlas A2系列产品的支持由CANN内置算子实现提供。

- 计算公式：

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 4-D NCHW输入张量，对应公式中x。 | FLOAT16、FLOAT | NCHW |
| y | 输出 | 归一化输出张量，shape与dtype均与x相同，对应公式中y。 | FLOAT16、FLOAT | NCHW |
| eps | 可选属性 | 防除零小常数，加在std上（std + eps），取值为非负有限浮点值，默认1e-9。 | FLOAT | - |
| axes | 可选属性 | 规约轴列表，元素取值范围为[-4, 4)，负值按axis + 4归一化；未传入或传入空列表时取默认值[0, 2, 3]。 | INT64 | - |

## 约束说明

- 输入必须为4-D张量；图描述允许使用动态维标记-1，InferShape会将其传播到输出，但进入运行时tiling前storage shape必须已具体化为4-D，tiling阶段拒绝任何非4-D输入与负值维度。
- axes元素经负值归一化后须在[0, 4)内，越界会在tiling阶段被拒绝；未传入axes或传入空列表时使用默认值[0, 2, 3]，显式传入的非空axes不做裁剪。
- eps必须为非负有限浮点值；负值（含-inf）与非有限值（NaN、+inf）会在tiling阶段被拒绝。
- 分母严格按公式计算为`sqrt(var) + eps`，不额外做最小正规数clamp；方差为0且eps为0时按浮点除零语义传播。
- FLOAT16输入会提升为FLOAT进行均值和方差统计，FLOAT输入使用FLOAT中间计算；OpDef关闭精度降级，禁止FLOAT图路径被自动转换为FLOAT16；长规约路径使用补偿累加。
- 有限常数规约组在eps大于0时输出0；NaN与Inf不按常数组处理，按浮点运算传播。次正规输入和中间结果遵循当前昇腾平台的浮点执行模式，精度验收使用精度2.1的cross_check L0标准。
- 空Tensor输入直接返回同shape的空Tensor输出，不执行kernel计算。
- 数据类型仅支持FLOAT16与FLOAT，输出shape和数据类型必须与输入一致；冲突描述若到达tiling会被拒绝。
- 输入输出仅支持NCHW格式；非连续输入由框架侧自动连续化后进入算子。
- 张量元素数和字节数没有额外的算子私有限制；4-D shape乘积必须可由INT64表示，否则tiling拒绝。实际可执行规模还受图框架张量描述能力、设备可用内存和运行时资源限制。实现内部使用INT64表示shape、stride和元素偏移。
- 上述tiling阶段的拒绝均返回建图失败，运行时报告错误码EZ9999，并输出以“MVNV2”开头、指明非法参数与实际取值的诊断日志（覆盖rank非4、维度为负、数据类型不支持、输出数据类型与输入不一致、数据格式非NCHW、eps非法、axes越界七类拒绝场景）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | 通过算子IR定义[op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h)接入Graph Engine图模式。 |
