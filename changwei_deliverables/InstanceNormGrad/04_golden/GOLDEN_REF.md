# GOLDEN_REF — InstanceNormGrad

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `norm/instance_norm_grad/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"instance_norm_grad": "InstanceNormGradSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:torch 算子拼接(A2 闭式 rstd/pd_var/pd_mean/pd_x 装配,顺序与 arch35 内核一致),fp64 真值档;已由 numpy 纯公式改造为 torch 拼接(R3)
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **规约轴按 rank 通用推导**:`reduce_axes = range(1, rank-1)`(中间维),`pd_gamma/pd_beta` 再对 N 归约。
  `rank == 2` 时中间维为空、`M = 1`(空积),此时**空轴集求和取恒等**——torch 会把空 `dim` 元组
  当成「对所有维求和」,直接 `sum(dim=())` 会算出错误真值,故 golden 与 third_party compose
  两处统一走 `_sum_axes()` 特判。这与内核侧 `M = ∏(中间维)` 的定义一致。
- **等价门禁**:升级前后同输入对比 与旧 numpy 版逐位一致
