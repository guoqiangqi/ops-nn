# GOLDEN_REF — MultiAddRmsNormDynamicQuant

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `norm/multi_add_rms_norm_dynamic_quant/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"multi_add_rms_norm_dynamic_quant": "MultiAddRmsNormDynamicQuantSpec"(kernel/geir 共用)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:torch 拼接(multi-add A2 顺序+rsqrt+dynamic quant),全程 fp32 累加(A2 语义);int8 输出 quant 判据;smoothNum<2 时 y2/scale2 出 None 哨兵跳过比对
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 8 组(fp16/bf16 × k=1/2/3/5 × smoothNum 0/1/2)× 6 输出逐位一致
