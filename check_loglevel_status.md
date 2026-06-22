# 涉及 `CheckLogLevel` 的文件整改状态清单

本文件列出 `/mnt/workspace/code/fork/ops-nn` 仓库中**原始 master 上包含 `CheckLogLevel` 调用**的源文件，并标明当前分支上是否已完成整改。

> 基准版本：`master` 分支切出点（`a36a96d83`）  
> 当前分支：`fix/remove-checkloglevel`

## 整改状态说明

| 状态 | 含义 |
| --- | --- |
| 已整改 | 当前分支中该文件已移除 `CheckLogLevel` 显式调用 |
| 尚未整改 | 当前分支中该文件仍包含 `CheckLogLevel` 显式调用 |
| 无需整改 | 该文件是 `CheckLogLevel` 的 stub/ mock 实现，不是业务调用 |

## 文件列表

| 序号 | 相对路径 | 文件名 | 所在目录 | 整改状态 | 备注 |
| ---: | --- | --- | --- | --- | --- |
| 1 | `common/inc/op_host/tiling_base.h` | `tiling_base.h` | `common/inc/op_host` | 尚未整改 | 已整改后回退 |
| 2 | `pooling/avg_pool3_d/op_host/tiling_base.h` | `tiling_base.h` | `pooling/avg_pool3_d/op_host` | 尚未整改 | 已整改后回退 |
| 3 | `matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_tiling.cpp` | `quant_batch_matmul_v4_tiling.cpp` | `matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35` | 已整改 | 使用 `OP_LOGD` + `DumpTilingDataToLog()` |
| 4 | `matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_reg_base_tiling.cpp` | `quant_batch_matmul_v4_reg_base_tiling.cpp` | `matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35` | 已整改 | 使用 `OP_LOGD` + `DumpCVTilingDataToLog()` |
| 5 | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | `weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35` | 已整改 | 使用 `OP_LOGD` + `DumpCVTilingDataToLog()` |
| 6 | `matmul/sparse4to2quant_matmul/op_host/op_tiling/sparse4to2quant_matmul_tiling.cpp` | `sparse4to2quant_matmul_tiling.cpp` | `matmul/sparse4to2quant_matmul/op_host/op_tiling` | 尚未整改 | 已整改后回退 |
| 7 | `matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.cpp` | `quant_batch_matmul_v3_basic_tiling.cpp` | `matmul/quant_batch_matmul_v3/op_host/op_tiling` | 尚未整改 | 尚未整改 |
| 8 | `matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling.cpp` | `quant_batch_matmul_v3_tiling.cpp` | `matmul/quant_batch_matmul_v3/op_host/op_tiling` | 尚未整改 | 尚未整改 |
| 9 | `matmul/quant_batch_matmul_v4/op_host/op_tiling/quant_batch_matmul_v4_msd_tiling.cpp` | `quant_batch_matmul_v4_msd_tiling.cpp` | `matmul/quant_batch_matmul_v4/op_host/op_tiling` | 尚未整改 | 尚未整改 |
| 10 | `matmul/quant_batch_matmul_v4/op_host/op_tiling/quant_batch_matmul_v4_perblock_tiling.cpp` | `quant_batch_matmul_v4_perblock_tiling.cpp` | `matmul/quant_batch_matmul_v4/op_host/op_tiling` | 尚未整改 | 尚未整改 |
| 11 | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h` | `weight_quant_batch_matmul_v2_tiling_key.h` | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling` | 尚未整改 | 尚未整改 |
| 12 | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_weight_nz_tiling.cpp` | `weight_quant_batch_matmul_v2_weight_nz_tiling.cpp` | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling` | 尚未整改 | 尚未整改 |
| 13 | `tests/ut/op_kernel_aicpu/stub/log_stub.cpp` | `log_stub.cpp` | `tests/ut/op_kernel_aicpu/stub` | 无需整改 | `CheckLogLevel` 的 stub 实现 |

## 统计

- 已整改：3 个
- 尚未整改：9 个
- 无需整改：1 个
- 合计：13 个

> 注：搜索范围为 `/mnt/workspace/code/fork/ops-nn` 根目录，默认排除了 `.gitignore` 中忽略的目录（如 `build/`、`third_party/` 等）。本清单文档本身不在统计范围内。
