# 源码读取范围

> 严格遵守，禁止自行添加其他文件

## tiling

- P0: op_host/fused_sgd_tiling.cpp
- P1: op_host/fused_sgd_tiling.h

## kernel

- P0: op_kernel/arch35/fused_sgd.cpp — dispatch 块（0 条 key, pattern=C）
- 总计 0 条 key

## 排除（禁止读取）

- op_kernel/fused_sgd.cpp — Ascend910B 实现（非 arch35），目标 Ascend950 不可达
