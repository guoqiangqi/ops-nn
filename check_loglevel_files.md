# 涉及 `CheckLogLevel` 的文件清单

本文件列出 `/mnt/workspace/code/fork/ops-nn` 仓库中所有包含 `CheckLogLevel` 调用的源文件。

## 文件列表

| 序号 | 相对路径 | 文件名 | 所在目录 |
| ---: | --- | --- | --- |
| 1 | `matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.cpp` | `quant_batch_matmul_v3_basic_tiling.cpp` | `matmul/quant_batch_matmul_v3/op_host/op_tiling` |
| 2 | `matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling.cpp` | `quant_batch_matmul_v3_tiling.cpp` | `matmul/quant_batch_matmul_v3/op_host/op_tiling` |
| 3 | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h` | `weight_quant_batch_matmul_v2_tiling_key.h` | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling` |
| 4 | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_weight_nz_tiling.cpp` | `weight_quant_batch_matmul_v2_weight_nz_tiling.cpp` | `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling` |
| 5 | `matmul/quant_batch_matmul_v4/op_host/op_tiling/quant_batch_matmul_v4_msd_tiling.cpp` | `quant_batch_matmul_v4_msd_tiling.cpp` | `matmul/quant_batch_matmul_v4/op_host/op_tiling` |
| 6 | `matmul/quant_batch_matmul_v4/op_host/op_tiling/quant_batch_matmul_v4_perblock_tiling.cpp` | `quant_batch_matmul_v4_perblock_tiling.cpp` | `matmul/quant_batch_matmul_v4/op_host/op_tiling` |
| 7 | `tests/ut/op_kernel_aicpu/stub/log_stub.cpp` | `log_stub.cpp` | `tests/ut/op_kernel_aicpu/stub` |

> 注：搜索范围为 `/mnt/workspace/code/fork/ops-nn` 根目录，默认排除了 `.gitignore` 中忽略的目录（如 `build/`、`third_party/` 等）。清单文档本身（`check_loglevel_files.md`）不在统计范围内。
