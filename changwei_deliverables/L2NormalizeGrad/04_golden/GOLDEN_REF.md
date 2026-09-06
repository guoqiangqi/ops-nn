# GOLDEN_REF — L2NormalizeGrad

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `norm/l2_normalize_grad/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"l2_normalize_grad": "L2NormalizeGradSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:torch 算子拼接(A2 闭式:max(sqrt(Σx²),eps)/Σ(y·dy)/(dy−y·s)/n),fp64 真值档;已由 numpy 纯公式改造为 torch 拼接(R3)
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 与旧 numpy 版 fp64 地板一致(最大相对差 2e-16)
