# 源码读取范围

> 严格遵守，禁止自行添加其他文件

## tiling

- P0: op_host/dynamic_quant_update_scatter_tiling.cpp
- P1: op_host/dynamic_quant_update_scatter_tiling.h
- P1: op_host/dynamic_quant_update_scatter_tiling_arch35.cpp
- P1: op_host/dynamic_quant_update_scatter_tiling_arch35.h

## kernel

- P0: op_kernel/arch35/dynamic_quant_update_scatter.cpp — dispatch 块（0 条 key, pattern=C）
- 总计 0 条 key

## 排除（禁止读取）

- op_kernel/dynamic_quant_update_scatter.cpp — Ascend910B 实现（非 arch35），目标 Ascend950 不可达
