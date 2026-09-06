# GOLDEN_REF — L2NormalizeGrad

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `norm/l2_normalize_grad/tests/assets/golden.py`
- **形态**(多通路 `__spec__`,由单函数 `__golden__` 升级而来):
  - 注册:`__spec__ = {"l2_normalize_grad": "L2NormalizeGradSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:torch 算子拼接(A2 闭式:max(sqrt(Σx²),eps)/Σ(y·dy)/(dy−y·s)/n),fp64 真值档;已由 numpy 纯公式改造为 torch 拼接(R3)
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:本算子输出恒为浮点,`_TOL` 只声明 `{"standard": "cross_check", "level": "L1"}`(fp32/fp16)。
    **不可**改用 `binary_equal`:该判据对 dtype 不一致直接判"不可比"(GOLD 0%),golden 返回 fp64 时数值全对也会全红
    (golden.py:35 已注明)。无量化/整型输出,故不涉及 `quant`。
- **等价门禁**:升级前后同输入对比 与旧 numpy 版 fp64 地板一致(最大相对差 2e-16)
