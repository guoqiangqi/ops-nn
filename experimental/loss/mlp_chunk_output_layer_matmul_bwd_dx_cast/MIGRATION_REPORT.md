# MIGRATION_REPORT - MlpChunkOutputLayerMatmulBwdDXCast

## 1. 概述与提交信息

| 项 | 内容 |
| -- | ---- |
| 源路径 | `mt_ops_all/training/mlp_chunk_output_layer/op_host/mlp_chunk_output_matmul_dx_cast` |
| 目标路径 | `experimental/loss/mlp_chunk_output_layer_matmul_bwd_dx_cast` |
| 类别 | `loss` |
| OpType | `MlpChunkOutputLayerMatmulBwdDXCast` |
| 参考模板 | `experimental/index/npu_scatter_add_bwd`（op_host 组织）、`experimental/matmul/fused_patch_mlp`（Cube/infershape/UT 组织） |
| 支持芯片 | ascend910b、ascend910_93（已丢弃 ascend950 / a5 分支） |
| 分支 | `mlp_chunk_output_layer` |

## 2. 源算子画像

- 输入：A(3 维，[chunk,M,K]（fp32）); B(3 维，[chunk,K,N]（bf16）)
- 输出：C(2 维，[M,N]（fp32）)
- 属性：transA:bool, transB:bool
- 计算：C = sum_b ( A[b] @ cast_fp32(B[b]) )，A 为 fp32，B 为 bf16。
- 实现：MIX Matmul：AIV 侧把 bf16 B 转换为 fp32 写入 workspace，Cube 以 fp32 完成 Matmul 并按 chunk 累加；tilingKey 编码转置组合。（本次不提供 ICPU kernel UT）

## 3. 目标目录结构

```
experimental/loss/mlp_chunk_output_layer_matmul_bwd_dx_cast/
├── CMakeLists.txt
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_chunk_output_layer_matmul_bwd_dx_cast_def.cpp
│   ├── mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp
│   └── arch22/
│       ├── mlp_chunk_output_layer_matmul_bwd_dx_cast_tiling.h
│       └── mlp_chunk_output_layer_matmul_bwd_dx_cast_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── mlp_chunk_output_layer_matmul_bwd_dx_cast.cpp
│   └── <kernel/utility headers>
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/CMakeLists.txt
        │   └── test_mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp
        └── op_kernel/CMakeLists.txt
```

## 4. 源码保持情况

- `op_kernel/*.cpp`、`op_kernel/*.h`（含算子专属头）：**计算逻辑零改动**，仅新增
  LICENSE 头、保留/补齐 include guard、`kernel_tiling/kernel_tiling.h` 引入；共享 `mlp_chunk_output_layer_utils.h`
  已收敛至 `common/inc/op_kernel/`，由公共 inc 路径 `../inc/` 引用。
- `op_host/arch22/mlp_chunk_output_layer_matmul_bwd_dx_cast_tiling.h`（源 `*_tiling.h` + `*_tiling_st.h`/`*_tiling_strategy.h`）：tiling 计算逻辑保持不变，
  仅将 mt 内部依赖替换为 ops-nn 等价物（见第 5 节）。
- 源 OpDef 与 InferShape 拆分为 `mlp_chunk_output_layer_matmul_bwd_dx_cast_def.cpp` 与 `mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp`。

## 5. 必要适配清单

1. **拆分 OpDef 与 TilingFunc**：源将二者写在同一 `.cpp`。迁移后 `mlp_chunk_output_layer_matmul_bwd_dx_cast_def.cpp` 只保留 `OP_ADD(MlpChunkOutputLayerMatmulBwdDXCast)`，
   TilingFunc 迁入 `op_host/arch22/mlp_chunk_output_layer_matmul_bwd_dx_cast_tiling.cpp` 并以 `IMPL_OP_OPTILING(MlpChunkOutputLayerMatmulBwdDXCast).Tiling(...)` 注册。
2. **多芯片宏改显式 AddConfig**：源用 `#ifdef A2_COMPATIBLE/A3_COMPATIBLE/A5_COMPATIBLE` 守卫，本仓未定义。
   改为 `this->AICore().AddConfig("ascend910b", aicoreConfig); AddConfig("ascend910_93", aicoreConfig);`
   并删除 ascend950 分支与 `aclnn_only`。
3. **替换 mt 内部头**：删除 `mlp_chunk_output_layer_st_utils.h`（`OP_LOGE` 的 printf 版宏与 `mlp_utils` 命名空间），
   改为 `#include "log/log.h"` 使用 ops-nn `OP_LOGE`，并在 `namespace optiling` 内定义本地 `ceil_div`/`round_up` 模板。
4. **dtype 字节数**：`ge::GetSizeByDataType(X)` → `((X)==DT_BF16||(X)==DT_FLOAT16 ? 2 : 4)`。
5. **新增 infershape**：源 infershape 缺省或与实际契约不符，按各算子输入/输出契约重新实现（见第 6 节）。
6. **CMake**：算子根 `add_modules_sources(... OPTYPE mlp_chunk_output_layer_matmul_bwd_dx_cast ACLNNTYPE aclnn_exclude COMPUTE_UNIT ascend910b ascend910_93 TILING_DIR arch22 arch22 DISABLE_IN_OPP TRUE)`；
   `op_kernel/CMakeLists.txt` 使用 `add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93 AUTO_SYNC false)`。

## 6. 测试设计

- **op_host infershape/dtype UT**：`test_mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp` 构造 1 组形状与 1 组 dtype，校验输出形状/数据类型。
- **kernel UT（ICPU）**：未提供 ICPU kernel UT。该算子为 Cube/MIX Matmul，生产入口使用 `REGIST_MATMUL_OBJ` 与 `matmul::Matmul`，并依赖完整 `TCubeTiling`/workspace；参照 `fused_patch_mlp` 需额外提供 AIC-only 包装与手写 tiling，本次迁移以可运行的 op_host infershape/dtype UT 作为该算子的测试。

## 7. 验证结果

| 命令 | 结果 |
| ---- | ---- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast` | Build binary success（生成 `build/binary/ascend910b/bin/ascend910b/mlp_chunk_output_layer_matmul_bwd_dx_cast/` 下 kernel 二进制） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast` | Build package success |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast` | PASSED 2 tests |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast` | （无 ICPU kernel UT；`-u --ophost` 通过） |

环境备注：本机 CANN 8.5.0；`pigz`/`dos2unix` 使用 `/usr/local/bin` 下的等价 shim。全量 `-u` 可能因仓库公共
op_graph UT 与本地 CANN 版本不兼容而失败，与本次迁移算子无关。

## 8. 提交内容

- 分支：`mlp_chunk_output_layer`
- 目录：`experimental/loss/mlp_chunk_output_layer_matmul_bwd_dx_cast`
- 未提交项：`build/`、`build_out/`、`.cannbot/`（已排除）
