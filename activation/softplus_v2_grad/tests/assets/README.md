# 回归参考入口

TTK使用本目录golden.py作为cpu-golden及gpu-三方绑定入口，Kernel/GEIR、ACLNN和Torch的映射见__spec__。
该文件由实际回归使用的operator-artifacts参考文件按原始字节导入，公式、数据类型处理、gpu-三方绑定和验收规则均未修改。
UT数据生成脚本仍服务于原UT场景，不作为TTK回归入口。
