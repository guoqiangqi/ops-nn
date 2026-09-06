# GOLDEN_REF — MultilabelMarginLoss

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `loss/multilabel_margin_loss/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"multilabel_margin_loss"(kernel/geir)+ "aclnnMultilabelMarginLoss"(aclnn)+ "torch.nn.functional.multilabel_margin_loss"(e2e)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - 计算核:竞品 aten multilabel_margin_loss_forward 直出;aclnn 壳 is_target 跟随 self dtype(A5 契约);e2e 只产 y
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 12 组 × 2 输出逐位一致
