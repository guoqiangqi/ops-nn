# MlpMatmulBase 迁移报告

## 1. 概述与提交信息

| 项 | 内容 |
| :-- | :-- |
| 源路径 | `/home/bailiang/mt_ops_all/training/mlp_matmul`（内部仓）|
| 复用来源 | 上一次迁移的集合目录 `experimental/matmul/mlp_matmul`（本次按 OpType 拆分复用）|
| 目标路径 | `experimental/matmul/mlp_matmul_base`（社区仓 `matmul` 类别）|
| OpType | `MlpMatmulBase` |
| 参考模板 | `experimental/matmul/fused_patch_mlp`、`experimental/index/npu_scatter_add_bwd` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_matmul` |
| commit | `refactor(matmul): mlp_matmul 集合拆分为每 OpType 一目录（base/add/add_fixpipe/splitk）` |

## 2. 源算子画像

| 项 | 内容 |
| :-- | :-- |
| 输入 | `a`(fp16/bf16/fp32)、`b`(同 a) |
| 输出 | `y`(fp16、bf16、fp32；fp16/bf16 输入可配 fp32 输出) |
| 属性 | `trans_a`、`trans_b`、`aicore_num` |
| tilingKey | 0–19（dtype × transA × transB × yDtype 编码）|
| 算法 | 手写 Cube tiling（L0A/L0B/L0C 约束 + 分核搜索），kernel 用 `MatmulImpl` + `IterateAll<true>` 直接写 GM |

## 3. 目标目录结构

```
experimental/matmul/mlp_matmul_base/
├── CMakeLists.txt                       # add_modules_sources(OPTYPE mlp_matmul_base ACLNNTYPE aclnn)
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_matmul_base_def.cpp
│   ├── mlp_matmul_base_infershape.cpp
│   └── arch22/
│       ├── mlp_matmul_base_tiling.h
│       └── mlp_matmul_base_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93)
│   ├── mlp_matmul_base.cpp
│   ├── matmul_base.h
│   └── matmul_base_utils.h
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/{CMakeLists.txt,test_mlp_matmul_base_infershape.cpp}
        └── op_kernel/{CMakeLists.txt,mlp_matmul_base_tiling_def.h,arch22/test_mlp_matmul_base.cpp}
```

每个 OpType 独立目录：内核二进制按目录名解析 OpType 并登记，`build/binary/ascend910b/bin/ascend910b/mlp_matmul_base/` 下生成真实 kernel 二进制。

## 4. 源码保持情况

| 文件 | 改动范围 |
| :-- | :-- |
| `op_kernel/mlp_matmul_base.cpp` | 逻辑、宏、tilingKey 分支与源仓完全一致；仅保留 LICENSE 头 |
| `op_kernel/matmul_base.h` | 逻辑一致；LICENSE 头 + include guard |
| `op_kernel/matmul_base_utils.h` | 逻辑一致；含 `kernel_tiling/kernel_tiling.h` 引入 |
| `op_host/arch22/mlp_matmul_base_tiling.cpp` | 由源 `OpDef+TilingFunc` 的 Tiling 段迁移，逻辑不变（见适配清单）|
| `op_host/arch22/mlp_matmul_base_tiling.h` | 字段与源一致，仅新增 LICENSE 头与 guard |
| `op_host/mlp_matmul_base_def.cpp` | 由源 OpDef 段拆分，注册与配置等价 |
| `op_host/mlp_matmul_base_infershape.cpp` | 新增 InferShape/InferDataType |

## 5. 必要适配清单

1. **目录拆分**：集合目录拆为每 OpType 一目录，使 `get_op_type_from_op_name` 能按目录名命中 `_def.cpp` 并登记 kernel 二进制。
2. **拆 def / tiling**：`_def.cpp` 仅保留 `OpDef` + `OP_ADD`；`TilingFunc` 移入 `op_host/arch22/`，结尾 `IMPL_OP_OPTILING(MlpMatmulBase).Tiling(TilingFunc);`，置于 `namespace optiling`。
3. **多芯片宏**：改为显式 `AddConfig("ascend910b", ...)` 与 `AddConfig("ascend910_93", ...)`，无 ascend950 分支。
4. **aclnn 配置**：`ACLNNTYPE aclnn`，由 opbuild 根据 OpDef 自动生成 aclnn 两段式接口，不写 `aclnn_only`；保留 `prebuildPattern/coreType/jitCompile`。
5. **内部头替换**：`ops_log.h`→`log/log.h`，`OPS_LOGE`→`OP_LOGE`；本地定义 `CeilDiv`。
6. **新增 infershape**：`y=[M,N]`，dtype 同 `a`；用 `IMPL_OP_INFERSHAPE(MlpMatmulBase)`。
7. **kernel 源码**：仅补 LICENSE/guard/`kernel_tiling` 引入，逻辑零改动。

## 6. 测试设计

### 6.1 op_host UT（shape/dtype 推导）

`tests/ut/op_host/test_mlp_matmul_base_infershape.cpp`，基于 `InferShapeContextFaker` / `InferDataTypeContextFaker`：

| 用例 | 覆盖 |
| :-- | :-- |
| `mlp_matmul_base_infer_shape_nn` | NN 情形 `[M,N]` 推导 |
| `mlp_matmul_base_infer_shape_trans` | transA=transB=true 的 `[M,N]` 推导 |
| `mlp_matmul_base_infer_dtype` | 输出 dtype 同 `a` |

### 6.2 op_kernel UT（x86 CPU 仿真）

`tests/ut/op_kernel/arch22/test_mlp_matmul_base.cpp`，采用 `MULTI_KERNEL_TARGET`（不编译被拷贝的生产入口，由 UT 从 kernel 头文件实例化单核 AIC 入口），mirror tiling 结构定义在 `tests/ut/op_kernel/mlp_matmul_base_tiling_def.h`。

| 用例 | 覆盖 |
| :-- | :-- |
| Fp32NN / Bf16NN / Bf16ToFp32 / Fp16NNToFp32 / Fp16NTToFp32 / Fp16TNToFp32 / Fp16TTToFp32 | 7 例 dtype × 转置组合，golden 为 host 端 float 逐元素 `y = a @ b` |

限制：fp16/bf16 同 dtype 输出（tilingKey 0–7）在 x86 CPU 仿真下命中模拟器 L1 一致性检查导致输出为 0，故 UT 对 fp16 输入统一采用 fp32 输出（tilingKey 16–19），另保留 bf16 输出用例。

## 7. 验证结果

环境：CANN 8.5.0，ascend910b，`/usr/local/bin` 下存在等价 `pigz`/`dos2unix` shim。

| 命令 | 结果 |
| :-- | :-- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_base -j8` | `[SUCCESS] Build binary success!`；生成 `build/binary/ascend910b/bin/ascend910b/mlp_matmul_base/` 真实 kernel 二进制 |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_matmul_base -j8` | `[SUCCESS] Build package success!`，生成 `mlp_matmul_base_proto.h` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_matmul_base -j8` | `[ PASSED ] 3 tests` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_base -j8` | `Summary: total=7, pass=7, fail=0` |

## 8. 提交内容

- 分支：`mlp_matmul`
- commit：`refactor(matmul): mlp_matmul 集合拆分为每 OpType 一目录（base/add/add_fixpipe/splitk）`
- 提交文件：本目录全部源码、CMake、tests、README、本报告。
- 未提交：`build/`、`build_out/`、`.cannbot/` 等构建/工具产物。
