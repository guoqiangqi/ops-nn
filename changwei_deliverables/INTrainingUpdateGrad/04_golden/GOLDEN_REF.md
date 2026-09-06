# GOLDEN_REF — INTrainingUpdateGrad

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `norm/in_training_update_grad/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"in_training_update_grad": "InTrainingUpdateGradSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:torch 算子拼接(rsqrt/广播乘/sum 规约),fp64 真值档(内核 fp32+Kahan 已达地板,fp32 朴素 golden 会误flag)
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 3 组 shape × 2 输出逐位一致(含空归约)
