# 源码读取范围

> 严格遵守，禁止自行添加其他文件

## tiling

- P0: op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp
- P1: op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp

## kernel

- P0: op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp — dispatch 块（0 条 key, pattern=C_constexpr）
- 总计 0 条 key
- op.Init 可达模板: flceg::FlcegGemmStage, flceg::FlcegVectorStage

## 排除（禁止读取）

Kernel P2 表示 include 可达但当前 kernel 实际用不到的文件，禁止读取。

- P2: op_kernel/fused_linear_cross_entropy_loss_grad.cpp — Ascend910B 实现（非 arch35），目标 Ascend950 不可达
- P2: op_kernel/arch35/flceg_stage_gemm.h — included but no reachable kernel template match
- P2: op_kernel/arch35/flceg_stage_vector.h — included but no reachable kernel template match
- P2: op_kernel/arch35/flceg_tiling_data.h — included but no reachable kernel template match
- P2: op_kernel/arch35/flceg_tiling_key.h — included but no reachable kernel template match
