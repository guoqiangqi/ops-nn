# GOLDEN_REF — PoissonNllLoss

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `loss/poisson_nll_loss/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"poisson_nll_loss": "PoissonNllLossSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:竞品接口 F.poisson_nll_loss 直出;fp32 中间量(A2 契约)
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 12 组输入逐位一致
