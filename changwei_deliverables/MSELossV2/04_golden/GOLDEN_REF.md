# GOLDEN_REF — MSELossV2

golden 已随算子工程上库,本目录只放指针,不重复拷贝。

- **仓/路径**:ops-nn `loss/mse_loss_v2/tests/assets/golden.py`
- **形态**(2026-08-10 由单函数 `__golden__` 升级为多通路 `__spec__`):
  - 注册:`__spec__ = {"mse_loss_v2"(kernel)+ "aclnnMseLoss"(aclnn)+ "torch.nn.functional.mse_loss"(e2e)}`;兼容保留 `__golden__` 上库入口(与 Spec 共用同一计算核)
  - ⚠️ **不注册 geir**:本算子不对外暴露 GE 图通路(正式包无 `REG_OP(MSELossV2)`,`ge::op::MSELossV2` 编译不存在),geir 模式不应被验证;此前 spec 中的 geir 注册会误导测试照此构造用例,已移除
  - 计算核:竞品接口 F.mse_loss;aclnn 壳收 H2D torch.Tensor、reduction int64 映射;fp32 中间量
  - `third_party`:远端 GPU compose(参数名与 def.cpp/aclnn 头/torch API 各通路逐字一致)
  - `tolerance`:浮点 cross_check L1(量化 int8 输出为 quant,精确 int 输出 binary_equal)
- **等价门禁**:升级前后同输入对比 9 组(fp32/fp16/bf16 × 3 reduction)逐位一致
