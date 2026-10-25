# 回归参考入口

TTK使用本目录golden.py作为cpu-golden及gpu-三方绑定入口，Kernel/GEIR、ACLNN和Torch的映射见__spec__。
该文件由实际回归使用的operator-artifacts参考文件按原始字节导入，公式、数据类型处理、gpu-三方绑定和验收规则均未修改。
UT数据生成脚本仍服务于原UT场景，不作为TTK回归入口。


2026-10-25 动态形状更新：CANN9.3.0（20261021）已验证动态Shape(-1)和未知Rank(-2)：22条显式dyn_input_shapes用例中20条执行通过，2条广播冲突由InferShape4Broadcast明确拒绝。验证范围见geir_dynamic_compatibility.csv；旧CANN9.2.0的不支持结论仅适用于历史环境。 原始结果和日志：delivery-audit-20261023-v1/review/sp-new-cann-dynamic-20261025；结果JSON含包哈希，保留2条TTK原始ERROR。

### 2026-10-25 当前交付实现
kernel/GEIR不再额外限制有效rank≤8；保留4/8维执行路径，超过8维使用覆盖当前CANN gert::Shape容量25的路径。ACLNN共享接口仍保留A2原始rank≤8约束，两个通路的支持范围分开判定。
beta/threshold支持可转换为FLOAT的值，包括±Inf和NaN；不额外进行有限值拦截。特殊值按ATen分支及IEEE计算行为执行，允许输出Inf/NaN；已验证kernel96条和ACLNN101条。
当前计算使用 z=exp(beta*self)，beta*self>threshold时返回grad，否则按(grad*z)/(1+z)顺序计算；阈值直接构造，不使用t-t生成零。保留FP32中间计算，不做指数钳制。旧稳定公式及017/018优化记录仅为历史版本证据。
用例预期及执行状态见随用例同步的delivery-expectations.csv；历史FAIL保留，专项验收不改写为TTK原始PASS。最终包全量绑定仍待完成。

2026-10-25交付范围与验收更新：以delivery-expectations.csv列出的当前执行范围为准；未覆盖场景不宣称测试通过。
