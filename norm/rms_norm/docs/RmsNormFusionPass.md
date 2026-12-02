# RmsNormFusionPass

## 融合模式

该融合规则将平方、求均值、加epsilon、归一化及乘gamma的小算子组合识别并融合为一个RmsNorm算子。以下两种模式的均方根均为sqrt(mean(x²) + epsilon)。

- 场景一：将x乘以均方根的倒数，再乘以gamma。

  ![rms_norm_fusion_pass_1](../../../docs/zh/figures/rms_norm_fusion_pass_1.png)

- 场景二：将x除以均方根，再乘以gamma。图中x和gamma均为FLOAT16。Cast\_0将x转为FLOAT32，Cast\_1将归一化结果转回FLOAT16后再乘gamma。

  ![rms_norm_fusion_pass_3](../../../docs/zh/figures/rms_norm_fusion_pass_3.png)

融合后，gamma作为RmsNorm的第二个输入，epsilon常量转为RmsNorm的epsilon属性。输出0为y，原图同时输出均方根的倒数rstd时，使用同一RmsNorm的输出1。

## 使用约束

- 输入和shape约束：
  - x、gamma和y的数据格式仅支持ND。x的维数为1～8，不支持空张量。
  - gamma的shape必须为静态。gamma的维数不能超过x。将gamma与x右对齐并在左侧补1后，从最前一个归约轴到末轴，各维大小必须与x一致，此前各维大小必须为1。仅相差前导单维时，支持在RmsNorm输入侧通过Reshape调整gamma的shape。

- 归约算子约束：
  - 归约轴必须为INT32或INT64类型的标量或一维常量，keep\_dims必须为true。从最前一个归约轴到末轴，只允许跳过大小为1的维度。轴列表为空时，仅支持显式设置noop\_with\_empty\_axes为false，此时归约全部维度。
  - ReduceMean允许最前一个归约轴之前的维度为动态维度，归约结果直接连接加epsilon的Add。任一归约维度为动态维度时，整段不融合。
  - ReduceSum要求x为静态shape，N为归约元素数。乘法缩放的常量须等于用FLOAT32计算的1/N；除法缩放的分母须精确等于N，且N可用FLOAT32精确表示。

- 平方和归一化算子约束：
  - 平方支持Square、两个输入相同的Mul或指数为2的Pow。
  - 乘法归一化支持Rsqrt、Pow(-0.5)，也支持对Sqrt或Pow(0.5)的结果取倒数。除法归一化使用Sqrt或Pow(0.5)的结果作为分母。取倒数支持Reciprocal或Div(1, RMS)，除法均支持Div和RealDiv。
  - epsilon必须为Add的一个常量输入，数据格式为ND，shape为标量或各维大小均为1。数据类型支持FLOAT16、BFLOAT16和FLOAT32，取值必须为FLOAT32可精确表示的非负有限值，不支持FLOAT32正次正规值。
  - 归一化后必须与gamma相乘，不支持省略gamma或改变乘法结合顺序。

- 数据类型和Cast算子约束：
  - 平方、归约和归一化的计算类型必须为FLOAT32。平方和归一化可以共用输入Cast，也可以分别使用输入相同、目标类型相同的Cast。不支持将rstd降精度后再用于归一化。
  - 乘gamma前降精度时，若x、降精度Cast的目标类型和gamma同为FLOAT16或同为BFLOAT16，融合后的RmsNorm使用该类型的x和gamma。融合后的y在乘gamma后舍入，可能与融合前的结果存在舍入差异。
  - 上述场景中，其他分支使用的输入升精度结果须保留。对带外部控制边或独立流标签的输入升精度Cast，支持GE融合检查时先检查包含该Cast的子图。如果检查未通过，且没有其他被外部使用的输入升精度Cast，可以将原Cast留在子图外，再次检查。第二次检查仍未通过时不融合。
  - 原图乘gamma的结果为FLOAT32时，RmsNorm使用FLOAT32输入，低精度gamma在输入侧升为FLOAT32。原有的输出类型转换Cast位于本规则的融合范围外。
  - 除法归一化后降精度时，若gamma为最终Mul的第一个输入，且gamma和归一化结果一个为FLOAT16、另一个为BFLOAT16，不支持融合。

- 输出约束：
  - RmsNorm的输出y与其输入x的数据类型相同。原图可以仅使用y，也可以同时输出FLOAT32类型的rstd。除法归一化额外输出rstd时，rstd必须取自同一均方根的倒数。
  - 原图对归一化子图外提供的rstd只能连接图输出（NetOutput）。内部统计量被其他计算分支复用时不支持融合。
  - 乘gamma的结果直接或经过一个或多个Cast后连接Add、AddV2或Adds时，不支持融合。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
