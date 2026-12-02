# RmsNormFusionPass

## 融合模式

该规则将平方、求均值、加 epsilon、归一化和乘 gamma 融合为一个 RmsNorm。图中 u 表示 x 经输入侧类型转换后供平方和归一化使用的值；无转换时 u 等于 x。三种模式共用平方与均值的匹配规则：平方框和均值框各选一种写法，N 为归约元素数。图中所有 Div 也支持 RealDiv。

- 场景一：直接计算 rstd，再将 u 乘以 rstd 和 gamma。Rsqrt 和指数为 −0.5 的 Pow 均直接产生 rstd。

  ![直接计算 rstd 后相乘](../../../docs/zh/figures/rms_norm_fusion_pass_1.png)

- 场景二：先用 Sqrt 或指数为 0.5 的 Pow 得到 RMS，再用 Reciprocal 或 Div(1, RMS) 得到 rstd，最后将 u 乘以 rstd 和 gamma。即使原图只输出 y，归一化仍需要这一步取倒数。

  ![先计算 RMS 再取倒数相乘](../../../docs/zh/figures/rms_norm_fusion_pass_2.png)

- 场景三：直接将 u 除以 RMS，再乘 gamma。只有原图还需导出 rstd 时，才从同一个 RMS 接出取倒数的支路。

  ![除以 RMS，并按原图需要导出 rstd](../../../docs/zh/figures/rms_norm_fusion_pass_3.png)

**输出。** RmsNorm 固定有两个必选输出：输出 0 是 y，输出 1 是 FLOAT32 的 rstd。左图虚线表示原图向 NetOutput 导出 rstd 的数据路径。原图仅导出 y 时，融合后 rstd 端口仍存在，融合子图只接出 y。

**Cast 和 Reshape。** 左侧输入 Cast 可省略、由两支共用，或由平方和归一化两支分别使用同源、同目标类型的 Cast（T4）。乘 gamma 前的可选 Cast 表示归一化结果的类型转换（如 T2）；乘 gamma 后的输出 Cast（T3）在融合边界外。融合后的输入 Cast 按原图的类型要求选用；gamma 仅在需要调整前导单维时连同 shape 常量使用 Reshape。各组合须满足下列约束。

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
  - 加epsilon的Add、ReduceSum后乘1/N的Mul、乘rstd的Mul及最后乘gamma的Mul都允许交换两个输入，仍须满足下述数据类型约束。除法顺序固定：均值用sum/N，取倒数用1/RMS，归一化用u/RMS。
  - 归一化后必须与gamma相乘，不支持省略gamma或改变乘法结合顺序。

- 数据类型和Cast算子约束：
  - 平方、归约和归一化的计算类型必须为FLOAT32。平方和归一化可以共用输入Cast，也可以分别使用输入相同、目标类型相同的Cast。不支持将rstd降精度后再用于归一化。
  - 乘gamma前降精度时，若x、降精度Cast的目标类型和gamma同为FLOAT16或同为BFLOAT16，融合后的RmsNorm使用该类型的x和gamma。融合后的y在乘gamma后舍入，可能与融合前的结果存在舍入差异。
  - 上述场景中，其他分支使用的输入升精度结果须保留。对带外部控制边或独立流标签的输入升精度Cast，支持GE融合检查时先检查包含该Cast的子图。如果检查未通过，且没有其他被外部使用的输入升精度Cast，可以将原Cast留在子图外，再次检查。第二次检查仍未通过时不融合。
  - 图1、图2还支持一种隐式升精度的乘法路径：平方和归一化使用同一低精度输入，Pow的指数2为FLOAT32常量，平方和归一化结果均为FLOAT32。如果融合后的y需要FLOAT32，替换图在该低精度输入上先乘同类型的1，再Cast到FLOAT32。图3的除法路径不使用这项转换。
  - 原图乘gamma的结果为FLOAT32时，RmsNorm使用FLOAT32输入，低精度gamma在输入侧升为FLOAT32。原有的输出类型转换Cast位于本规则的融合范围外。
  - 除法归一化后降精度时，若gamma为最终Mul的第一个输入，且gamma和归一化结果一个为FLOAT16、另一个为BFLOAT16，不支持融合。

- 输出约束：
  - RmsNorm的两个输出均为必选：y与输入x的数据类型相同，rstd为FLOAT32。原图可以只接出y，也可以同时接出y和rstd。除法归一化额外输出rstd时，rstd必须取自同一均方根的倒数。
  - 原图对归一化子图外提供的rstd只能连接图输出（NetOutput）。内部统计量被其他计算分支复用时不支持融合。
  - 乘gamma的结果直接或经过一个或多个Cast后连接Add、AddV2或Adds时，不支持融合。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
