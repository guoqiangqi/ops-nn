# 回归参考入口

TTK使用本目录golden.py作为cpu-golden及gpu-三方绑定入口，Kernel/GEIR、ACLNN和Torch的映射见__spec__。
该文件由实际回归使用的operator-artifacts参考文件按原始字节导入，公式、数据类型处理、gpu-三方绑定和验收规则均未修改。
UT数据生成脚本仍服务于原UT场景，不作为TTK回归入口。


2026-10-25 动态形状更新：CANN9.3.0（20261021）已验证动态Shape(-1)和未知Rank(-2)：22条显式dyn_input_shapes用例中20条执行通过，2条广播冲突由InferShape4Broadcast明确拒绝。验证范围见geir_dynamic_compatibility.csv；旧CANN9.2.0的不支持结论仅适用于历史环境。 原始结果和日志：delivery-audit-20261023-v1/review/sp-new-cann-dynamic-20261025；结果JSON含包哈希，保留2条TTK原始ERROR。
