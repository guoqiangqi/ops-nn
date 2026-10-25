# 回归参考入口

TTK使用本目录golden.py作为cpu-golden及gpu-三方绑定入口，Kernel/GEIR、ACLNN和Torch的映射见__spec__。
该文件由实际回归使用的operator-artifacts参考文件按原始字节导入，公式、数据类型处理、gpu-三方绑定和验收规则均未修改。
UT数据生成脚本仍服务于原UT场景，不作为TTK回归入口。

SM kernel rank用例：`kernel_rank_boundary_compatibility.csv`包含有效rank8和可压缩原始rank9正向场景；`kernel_l2.csv`保留不可压缩有效rank9拒绝场景。与资料仓测试用例-v2同步，接口rank口径见算子README。

### kernel/GEIR最终参考输出类型

`golden.py`与`soft_margin_loss_grad_output_dtypes.json`必须一起交付。TTK Promote会同时提升输入和传入golden的output_dtypes，因此最终输出类型取自配套JSON中原始用例CSV的output_dtypes声明；JSON只包含用例ID到输出dtype的映射，不包含期望数值或放行规则。内部ATen计算继续使用升精度输入。新增或修改kernel/GEIR用例时，须同步生成输出dtype声明；缺少声明会明确报错，不猜测FP16/BF16类型。ACLNN继续使用out.dtype做最终转换。
