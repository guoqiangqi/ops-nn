# MlpMatmulAdd 迁移报告

## 1. 概述与提交信息

| 项 | 内容 |
| :-- | :-- |
| 源路径 | `/home/bailiang/mt_ops_all/training/mlp_matmul`（内部仓）|
| 复用来源 | 上一次迁移的集合目录 `experimental/matmul/mlp_matmul`（本次按 OpType 拆分复用）|
| 目标路径 | `experimental/matmul/mlp_matmul_add`（社区仓 `matmul` 类别）|
| OpType | `MlpMatmulAdd` |
| 参考模板 | `experimental/matmul/fused_patch_mlp`、`experimental/index/npu_scatter_add_bwd` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_matmul` |
| commit | `refactor(matmul): mlp_matmul 集合拆分为每 OpType 一目录（base/add/add_fixpipe/splitk）` |

## 2. 源算子画像

| 项 | 内容 |
| :-- | :-- |
| 输入 | `a`、`b`(fp16/bf16，dtype 一致)、`c`(fp32/fp16/bf16) |
| 输出 | `y`(同 `c`) |
| 属性 | `trans_a`、`trans_b`、`aicore_num` |
| tilingKey | 0–7（dtype × transA × transB）|
| 算法 | MM 写 core 私有 workspace，再在 Vector 上 `Add(c)` 后写回；`usedCoreNum = validAicNum * 2` |

## 3. 目标目录结构

```
experimental/matmul/mlp_matmul_add/
├── CMakeLists.txt                       # add_modules_sources(OPTYPE mlp_matmul_add ACLNNTYPE aclnn)
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_matmul_add_def.cpp
│   ├── mlp_matmul_add_infershape.cpp
│   └── arch22/
│       ├── mlp_matmul_add_tiling.h
│       └── mlp_matmul_add_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93)
│   ├── mlp_matmul_add.cpp
│   └── mlp_matmul_add.h
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/{CMakeLists.txt,test_mlp_matmul_add_infershape.cpp}
        └── op_kernel/CMakeLists.txt
```

每个 OpType 独立目录：内核二进制按目录名解析 OpType 并登记，`build/binary/ascend910b/bin/ascend910b/mlp_matmul_add/` 下生成真实 kernel 二进制。

## 4. 源码保持情况

| 文件 | 改动范围 |
| :-- | :-- |
| `op_kernel/mlp_matmul_add.cpp` | 逻辑、宏、tilingKey 分支与源仓完全一致；仅保留 LICENSE 头 |
| `op_kernel/mlp_matmul_add.h` | 逻辑一致；LICENSE 头 + include guard |
| `common/inc/op_kernel/mlp_matmul_add_utils.h` | 逻辑一致；含 `kernel_tiling/kernel_tiling.h` 引入；已收敛至公共 inc，由 `../inc/` 引用 |
| `op_host/arch22/mlp_matmul_add_tiling.cpp` | 由源 Tiling 段迁移，逻辑不变 |
| `op_host/arch22/mlp_matmul_add_tiling.h` | 字段与源一致，仅新增 LICENSE/guard |
| `op_host/mlp_matmul_add_def.cpp` | 由源 OpDef 段拆分 |
| `op_host/mlp_matmul_add_infershape.cpp` | 新增 InferShape/InferDataType |

## 5. 必要适配清单

1. **目录拆分**：集合目录拆为每 OpType 一目录，使 kernel 二进制按目录名登记。
2. **拆 def / tiling**：`_def.cpp` 仅保留 `OpDef` + `OP_ADD`；`TilingFunc` 移入 `op_host/arch22/`，结尾 `IMPL_OP_OPTILING(MlpMatmulAdd).Tiling(TilingFunc);`。
3. **多芯片宏**：显式 `AddConfig("ascend910b"/"ascend910_93", ...)`。
4. **aclnn 配置**：`ACLNNTYPE aclnn`，由 opbuild 根据 OpDef 自动生成 aclnn 两段式接口，不写 `aclnn_only`。
5. **内部头替换**：`ops_log.h`→`log/log.h`，`OPS_LOGE`→`OP_LOGE`。
6. **新增 infershape**：`y=[M,N]`，dtype 同 `c`。
7. **kernel 源码**：仅补 LICENSE/guard/`kernel_tiling` 引入，逻辑零改动。

## 6. 测试设计

### 6.1 op_host UT（shape/dtype 推导）

`tests/ut/op_host/test_mlp_matmul_add_infershape.cpp`：

| 用例 | 覆盖 |
| :-- | :-- |
| `mlp_matmul_add_infer_shape` | `[M,N]` 推导 |
| `mlp_matmul_add_infer_dtype_from_c` | 输出 dtype 同 `c`（fp16 输入 → fp32 输出）|

### 6.2 op_kernel UT

本算子为 AIC+AIV MIX 流水（MM 先写 core 私有 workspace，再在 Vector 上 `Add c`），CPU 仿真的
TmSim 串行进程无法建模跨核依赖，故不提供 kernel UT；功能正确性不在此范围内验证，属可接受限制。

## 7. 验证结果

环境：CANN 8.5.0，ascend910b，`/usr/local/bin` 下存在等价 `pigz`/`dos2unix` shim。

| 命令 | 结果 |
| :-- | :-- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_add -j8` | `[SUCCESS] Build binary success!`；生成 `build/binary/ascend910b/bin/ascend910b/mlp_matmul_add/` 真实 kernel 二进制 |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_matmul_add -j8` | `[SUCCESS] Build package success!`，生成 `mlp_matmul_add_proto.h` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_matmul_add -j8` | `[ PASSED ] 2 tests` |

## 8. 提交内容

- 分支：`mlp_matmul`
- commit：`refactor(matmul): mlp_matmul 集合拆分为每 OpType 一目录（base/add/add_fixpipe/splitk）`
- 提交文件：本目录全部源码、CMake、tests、README、本报告。
- 未提交：`build/`、`build_out/`、`.cannbot/` 等构建/工具产物。
