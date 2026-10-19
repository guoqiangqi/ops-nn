# MlpMatmulSplitk 迁移报告

## 1. 概述与提交信息

| 项 | 内容 |
| :-- | :-- |
| 源路径 | `/home/bailiang/mt_ops_all/training/mlp_matmul`（内部仓）|
| 复用来源 | 上一次迁移的集合目录 `experimental/matmul/mlp_matmul`（本次按 OpType 拆分复用）|
| 目标路径 | `experimental/matmul/mlp_matmul_splitk`（社区仓 `matmul` 类别）|
| OpType | `MlpMatmulSplitk` |
| 参考模板 | `experimental/matmul/fused_patch_mlp`、`experimental/index/npu_scatter_add_bwd` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_matmul` |
| commit | `refactor(matmul): mlp_matmul 集合拆分为每 OpType 一目录（base/add/add_fixpipe/splitk）` |

## 2. 源算子画像

| 项 | 内容 |
| :-- | :-- |
| 输入 | `input`(fp32)、`weight`(fp32) |
| 输出 | `output`(fp32) |
| 属性 | `isTransA`、`isTransB`、`aicore_num` |
| tilingKey | 0–3（transA × transB）|
| 算法 | 按 `blockM` 分核，K 按 1024 切分，逐块 `IterateAll<false>` 原子累加 |

## 3. 目标目录结构

```
experimental/matmul/mlp_matmul_splitk/
├── CMakeLists.txt                       # add_modules_sources(OPTYPE mlp_matmul_splitk ACLNNTYPE aclnn)
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_matmul_splitk_def.cpp
│   ├── mlp_matmul_splitk_infershape.cpp
│   └── arch22/                          # 由源 op_tiling/mlp_matmul_splitk_tiling 迁入 arch22
│       ├── mlp_matmul_splitk_tiling.h
│       └── mlp_matmul_splitk_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93)
│   └── mlp_matmul_splitk.cpp
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/{CMakeLists.txt,test_mlp_matmul_splitk_infershape.cpp}
        └── op_kernel/{CMakeLists.txt,mlp_matmul_splitk_tiling_def.h,arch22/test_mlp_matmul_splitk.cpp}
```

每个 OpType 独立目录：内核二进制按目录名解析 OpType 并登记，`build/binary/ascend910b/bin/ascend910b/mlp_matmul_splitk/` 下生成真实 kernel 二进制。

## 4. 源码保持情况

| 文件 | 改动范围 |
| :-- | :-- |
| `op_kernel/mlp_matmul_splitk.cpp` | 逻辑、模板、tilingKey 分支与源仓完全一致；新增 LICENSE 头 + `kernel_tiling/kernel_tiling.h` 引入 |
| `op_host/arch22/mlp_matmul_splitk_tiling.cpp` | 由源 `op_host/op_tiling/mlp_matmul_splitk_tiling/` 迁入 `arch22/`，逻辑不变 |
| `op_host/arch22/mlp_matmul_splitk_tiling.h` | 字段与源一致，仅新增 LICENSE 头 |
| `op_host/mlp_matmul_splitk_def.cpp` | 由源 OpDef 段拆分 |
| `op_host/mlp_matmul_splitk_infershape.cpp` | 新增 InferShape/InferDataType |

## 5. 必要适配清单

1. **目录拆分**：集合目录拆为每 OpType 一目录，使 kernel 二进制按目录名登记。
2. **拆 def / tiling**：`_def.cpp` 仅保留 `OpDef` + `OP_ADD`；`TilingFunc`（`MatmulSplitkTilingFunc`）移入 `op_host/arch22/`，结尾 `IMPL_OP_OPTILING(MlpMatmulSplitk).Tiling(MatmulSplitkTilingFunc);`。
3. **tiling 目录归位**：源 `op_host/op_tiling/mlp_matmul_splitk_tiling/` 迁至 `op_host/arch22/`，与其余算子一致。
4. **多芯片宏**：显式 `AddConfig("ascend910b"/"ascend910_93", ...)`。
5. **aclnn 配置**：`ACLNNTYPE aclnn`，由 opbuild 根据 OpDef 自动生成 aclnn 两段式接口。
6. **内部头替换**：`ops_log.h`→`log/log.h`，`OPS_LOGD/OPS_LOGE`→`OP_LOGD/OP_LOGE`。
7. **新增 infershape**：`output=[M,N]`，dtype 同 `input`。
8. **kernel 源码**：仅补 LICENSE 与 `kernel_tiling` 引入，逻辑零改动。

## 6. 测试设计

### 6.1 op_host UT（shape/dtype 推导）

`tests/ut/op_host/test_mlp_matmul_splitk_infershape.cpp`：

| 用例 | 覆盖 |
| :-- | :-- |
| `mlp_matmul_splitk_infer_shape` | `[M,N]` 推导 |
| `mlp_matmul_splitk_infer_dtype` | fp32 输出 dtype |

### 6.2 op_kernel UT（x86 CPU 仿真）

`tests/ut/op_kernel/arch22/test_mlp_matmul_splitk.cpp`，采用 `MULTI_KERNEL_TARGET`，UT 直接 include 生产入口 `mlp_matmul_splitk.cpp` 复用其实现；mirror tiling 结构定义在 `tests/ut/op_kernel/mlp_matmul_splitk_tiling_def.h`。

| 用例 | 覆盖 |
| :-- | :-- |
| Fp32NN / Fp32NT / Fp32TN / Fp32TT | 4 例转置组合，golden 为 host 端 float 逐元素 `output = input @ weight` |

## 7. 验证结果

环境：CANN 8.5.0，ascend910b，`/usr/local/bin` 下存在等价 `pigz`/`dos2unix` shim。

| 命令 | 结果 |
| :-- | :-- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8` | `[SUCCESS] Build binary success!`；生成 `build/binary/ascend910b/bin/ascend910b/mlp_matmul_splitk/` 真实 kernel 二进制 |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8` | `[SUCCESS] Build package success!`，生成 `mlp_matmul_splitk_proto.h` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8` | `[ PASSED ] 2 tests` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8` | `Summary: total=4, pass=4, fail=0` |

## 8. 提交内容

- 分支：`mlp_matmul`
- commit：`refactor(matmul): mlp_matmul 集合拆分为每 OpType 一目录（base/add/add_fixpipe/splitk）`
- 提交文件：本目录全部源码、CMake、tests、README、本报告。
- 未提交：`build/`、`build_out/`、`.cannbot/` 等构建/工具产物。
