# GOLDEN_REF — NonZeroWithValue

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `index/non_zero_with_value/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"non_zero_with_value": "NonZeroWithValueSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:torch 拼接(nonzero 出坐标+布尔索引出值+count,补零预留区);已由 numpy 纯公式改造为 torch 拼接(R3);配自实现 compare(只比 [0:N] 有效前缀,预留区不参与)
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 7 组场景(全零/nan/inf/fp16/int32 等)× 3 输出逐位一致
