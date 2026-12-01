# RmsNormFusionPass

## 融合模式

- 将平方、均值归约、加epsilon、归一化及gamma乘法融合为RmsNorm。输入Cast、gamma的Reshape及rstd输出为可选。

  ![rms_norm_fusion_pass_1](../../../docs/zh/figures/rms_norm_fusion_pass_1.png)

  ![rms_norm_fusion_pass_2](../../../docs/zh/figures/rms_norm_fusion_pass_2.png)

## 使用约束

- Cast算子约束：
  - 平方、归约和归一化使用FLOAT32计算。输入升精度的Cast可由平方和归一化两条支路共用，也可分别使用同源、同目标类型的Cast。
  - 当输入、归一化后的Cast目标和gamma同为FLOAT16或同为BFLOAT16时，RmsNorm直接接收原始低精度输入和gamma，乘gamma后再将y舍入到输出类型。此路径允许与原图的中间舍入结果不同。其他分支仍使用输入升精度结果时，为这些分支保留等价的FLOAT32输入转换。
  - 原图乘gamma的结果为FLOAT32时，使用FLOAT32计算，低精度gamma可在输入侧精确升为FLOAT32。乘gamma后原有的输出Cast继续保留。
  - 通过除法归一化再降精度时，若gamma位于最终Mul的左输入，且gamma和归一化结果分别为FLOAT16、BFLOAT16（顺序可交换），保留原图。该组合在CANN 9.3实测中直接融合会增大y的整体误差。
  - 不支持倒数平方根先降精度再参与归一化。

- shape和归约约束：
  - 仅支持ND格式，输入x的rank为1～8，不支持空张量。归约轴须由INT32或INT64常量指定（常量为标量或一维Tensor），等价于连续尾轴，且keep\_dims为true。只要任一归约维度的大小为动态值，就保留原图。
  - ReduceMean后不接缩放节点；ReduceSum后必须乘以1/N或除以N，N为归约元素数，x须为静态shape。
  - gamma的rank须已知且满足原图的广播规则。直接输入RmsNorm时，其shape须静态并与归约尾维一致；含前导单维时可通过Reshape适配，对应的shape常量与Reshape同时存在。其他广播方式保留原图。

- 算子和输出约束：
  - 平方支持Square、相同张量相乘的Mul及指数为2的Pow。图1中，Rsqrt或Pow(-0.5)后不接倒数节点；Sqrt或Pow(0.5)后必须接Reciprocal或Div(1,RMS)。Div也支持RealDiv，分子1及Pow指数均须精确匹配。
  - epsilon仅支持Add的常量输入，shape为标量、单元素Tensor或各维均为1的Tensor，格式须为ND；常量类型支持FLOAT16、BFLOAT16、FLOAT32，数值须有限、非负且可用FLOAT32精确表示，不支持正次正规值和动态epsilon。
  - 必须先归一化再与gamma相乘。不支持省略gamma、调整乘法结合顺序，以及输出直接或经Cast后连接偏置加法或残差加法。
  - 输出支持y，或同时输出y和FLOAT32类型的rstd。图2的倒数支路仅用于原图输出rstd；y和可选的rstd分别取自同一个RmsNorm的输出0和输出1。除rstd输出外，不支持内部统计量被其他分支复用。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
