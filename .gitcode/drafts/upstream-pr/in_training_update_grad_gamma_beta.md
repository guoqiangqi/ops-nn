## 描述

本PR新增实验目录下 INTrainingUpdateGradGammaBeta 算子的 AscendC 实现，用于 InstanceNorm 训练反向阶段将 res_gamma/res_beta 按 N 维归约生成 per-channel 的 pd_gamma/pd_beta。

主要改动：
- 新增 experimental/norm/in_training_update_grad_gamma_beta 算子工程结构。
- 新增算子注册、InferShape、Tiling 以及 AscendC Kernel 实现。
- 支持 float32 ND 输入，输入形状为 [N, C, 1, 1]，输出形状为 [1, C, 1, 1]。
- 按 C 维进行多核切分，按 N 维进行 UB 分块累加，并处理非 32B 对齐的 C 维尾部。
- 新增直接 ACLNN 示例，覆盖非对齐 C=67 场景，并同时校验 pd_gamma 和 pd_beta。

## 关联的Issue

关联Issue #2308

## 测试

已完成本地构建和精度验证：

- Ascend950 包构建通过。
- Ascend950 cannsim 直接 ACLNN 示例通过，输入形状 [7, 67, 1, 1]，输出形状 [1, 67, 1, 1]。
  - pd_gamma 最大误差 0.00000000，mismatches 0/67。
  - pd_beta 最大误差 0.00000000，mismatches 0/67。
- Ascend910B 包构建通过。
- Ascend910B 真机直接 ACLNN 示例通过，输入形状 [7, 67, 1, 1]，输出形状 [1, 67, 1, 1]。
  - pd_gamma 最大误差 0.00000000，mismatches 0/67。
  - pd_beta 最大误差 0.00000000，mismatches 0/67。

## 文档更新

无。

## 类型标签

- [ ] Bug修复
- [x] 新特性
- [ ] 性能优化
- [ ] 文档更新
- [ ] 其他，请描述：
