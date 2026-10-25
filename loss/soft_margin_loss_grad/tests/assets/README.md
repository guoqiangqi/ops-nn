# 回归参考入口

TTK使用本目录golden.py作为cpu-golden及gpu-三方绑定入口，Kernel/GEIR、ACLNN和Torch的映射见__spec__。
该文件由实际回归使用的operator-artifacts参考文件按原始字节导入，公式、数据类型处理、gpu-三方绑定和验收规则均未修改。
UT数据生成脚本仍服务于原UT场景，不作为TTK回归入口。

SM kernel rank用例：`kernel_rank_boundary_compatibility.csv`包含有效rank8和可压缩原始rank9正向场景；`kernel_l2.csv`保留不可压缩有效rank9拒绝场景。与资料仓测试用例-v2同步，接口rank口径见算子README。

### kernel/GEIR最终参考输出类型

`golden.py`与`soft_margin_loss_grad_output_dtypes.json`必须一起交付。TTK Promote会同时提升输入和传入golden的output_dtypes，因此最终输出类型取自配套JSON中原始用例CSV的output_dtypes声明；JSON只包含用例ID到输出dtype的映射，不包含期望数值或放行规则。内部ATen计算继续使用升精度输入。新增或修改kernel/GEIR用例时，须同步生成输出dtype声明；缺少声明会明确报错，不猜测FP16/BF16类型。ACLNN继续使用out.dtype做最终转换。

### 2026-10-25 当前交付实现
kernel/GEIR不再额外限制有效rank≤8；保留4/8维执行路径，超过8维使用覆盖当前CANN gert::Shape容量25的路径。ACLNN共享接口仍保留A2原始rank≤8约束，两个通路的支持范围分开判定。
kernel/GEIR以收到的predict元素数计算mean归一化，host双精度倒数舍入至FP32；按exp((-label)*predict)、(label*exp)*(-norm)、除以(1+exp)、乘dout的顺序执行。FP16/BF16保留FP32中间计算。ACLNN共享接口及其广播语义不变。
用例预期及执行状态见随用例同步的delivery-expectations.csv；历史FAIL保留，专项验收不改写为TTK原始PASS。最终包全量绑定仍待完成。

SM GEIR动态回归入口：geir_dynamic_compatibility.csv恢复31条历史验证通过的显式动态描述用例，reduction使用字符串mean/none/sum；ACLNN仍使用整数枚举。最终包重新绑定验证尚待完成。

2026-10-25交付范围与验收更新：以delivery-expectations.csv列出的当前执行范围为准；未覆盖场景不宣称测试通过。 ACLNN118/214/259按用户批准的FP32中间计算精度/溢出差异专项验收通过，TTK原始FAIL保留，未修改全局比较器。
