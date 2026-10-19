# MlpSymmetricMatmul 算子开源迁移报告

## 1. 概述与提交信息

| 项目 | 内容 |
| :--- | :--- |
| 源算子 | `/home/bailiang/mt_ops_all/training/mlp_symmetric_matmul` |
| 目标路径 | `/home/bailiang/ops-nn/experimental/matmul/mlp_symmetric_matmul` |
| 归类 | `matmul/`（矩阵乘类） |
| 参考模板 | `experimental/matmul/fused_patch_mlp`（Cube/matmul 布局 + kernel UT）、`experimental/index/npu_scatter_add_bwd`（tests/CMake 布局） |
| OpDef 类型 | `MlpSymmetricMatmul` |
| Kernel 入口 | `mlp_symmetric_matmul` |
| 支持芯片 | `ascend910b`、`ascend910_93`（已删除 ascend950 / A5 分支） |
| 分支 | `mlp_symmetric_matmul` |
| commit | 本报告与算子同一次提交（见 `git log` 中 `feat(matmul): 新增 MlpSymmetricMatmul 算子`） |
| 远端 | `git push -u remote mlp_symmetric_matmul`（个人 fork `luanma_ange/ops-nn`） |

迁移遵循 `mt-ops-opensource-migration` skill：kernel 计算逻辑保持不变，仅补齐 LICENSE 头、include guard、
`kernel_tiling/kernel_tiling.h` 引入及 ops-nn 的工程结构/测试/文档。

## 2. 源算子画像

- 输入：`a`，形状 `[M, K]`（2D）或 `[B, M, K]`（3D）；dtype 支持 `FLOAT16 / BF16 / FLOAT`。
- 输出：`y`，形状 `[M, M]` 或 `[B, M, M]`，dtype 与输入一致。
- 属性：`trans_b`（Bool，`true` 时 `y = a @ a^T`，`false` 时 `y = a @ a`）、`aicore_num`（Int，限制使用的 Cube 核数）。
- tilingKey（12 个）：

  | key | dtype | trans_b | 维度 |
  | :-- | :---- | :------ | :--- |
  | 0 / 1 | fp16 | false / true | 2D |
  | 2 / 3 | bf16 | false / true | 2D |
  | 4 / 5 | fp32 | false / true | 2D |
  | 6 / 7 | fp16 | false / true | 3D(batch) |
  | 8 / 9 | bf16 | false / true | 3D(batch) |
  | 10 / 11 | fp32 | false / true | 3D(batch) |

- 算法：以 256×256（`singleM=singleN=256`）为分块，仅计算上三角分块；每个分块的 Matmul 结果（fp32）先写入
  workspace，再由向量核读取、`ConfusionTranspose` 转置（非对角块）后写回 `y` 的对称位置，从而利用结果对称性减少
  一半 Cube 计算。`transMSize=64 / transNSize=256` 为转置分块尺寸。

## 3. 目标目录结构

```
experimental/matmul/mlp_symmetric_matmul/
├── CMakeLists.txt                                  # add_modules_sources（模式 B）
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_symmetric_matmul_def.cpp                # OpDef（拆分自源 *.cpp）
│   ├── mlp_symmetric_matmul_infershape.cpp         # 新增：InferShape + InferDataType
│   └── arch22/
│       ├── mlp_symmetric_matmul_tiling.h           # 源 tiling.h
│       └── mlp_symmetric_matmul_tiling.cpp         # 源 TilingFunc + IMPL_OP_OPTILING
├── op_kernel/
│   ├── CMakeLists.txt                              # add_kernel_sources
│   ├── mlp_symmetric_matmul.cpp                    # 源 kernel 入口
│   ├── mlp_symmetric_matmul.h                      # 源 kernel 实现
│   └── mlp_batch_symmetric_matmul.h                # 源 batch kernel 实现（被 .cpp 引用，一并迁移）
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_symmetric_matmul_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt
            ├── mlp_symmetric_matmul_tiling_def.h   # tiling 结构镜像 + GET_TILING_DATA
            └── test_mlp_symmetric_matmul.cpp       # ICPU kernel 功能测试
```

## 4. 源码保持情况（逐文件）

| 目标文件 | 来源 | 改动范围 |
| :--- | :--- | :--- |
| `op_kernel/mlp_symmetric_matmul.cpp` | 源 `op_kernel/mlp_symmetric_matmul.cpp` | 仅新增 LICENSE 头 + clang-format；逻辑零改动 |
| `op_kernel/mlp_symmetric_matmul.h` | 源同名文件 | 仅新增 LICENSE 头（已含 include guard 与 `kernel_tiling/kernel_tiling.h`）+ clang-format |
| `op_kernel/mlp_batch_symmetric_matmul.h` | 源同名文件 | 同上 |
| `op_host/mlp_symmetric_matmul_def.cpp` | 源 `op_host/mlp_symmetric_matmul.cpp` 的 OpDef 段 | 拆出 OpDef；显式 `AddConfig`；删除 `aclnn_only` |
| `op_host/arch22/mlp_symmetric_matmul_tiling.{h,cpp}` | 源 `mlp_symmetric_matmul_tiling.h` + `mlp_symmetric_matmul.cpp` 的 Tiling 段 | 见第 5 节适配清单；计算逻辑等价 |
| `op_host/mlp_symmetric_matmul_infershape.cpp` | 源无（新增） | 新增 shape/dtype 推导 |

## 5. 必要适配清单

1. **拆分 OpDef 与 TilingFunc**：源将两者写在同一 `.cpp`。迁移后 `_def.cpp` 只保留
   `class MlpSymmetricMatmul : public OpDef { ... }; OP_ADD(MlpSymmetricMatmul);`；
   `arch22/*_tiling.cpp` 保留 `TilingFunc`，结尾改为 `IMPL_OP_OPTILING(MlpSymmetricMatmul).Tiling(TilingFunc);`。
2. **多芯片宏改显式 AddConfig**：源用 `#ifdef A2_COMPATIBLE/A3_COMPATIBLE/A5_COMPATIBLE` 守卫，ops-nn 未定义这些宏。
   改为显式 `AddConfig("ascend910b", ...)` 与 `AddConfig("ascend910_93", ...)`，并删除 ascend950 分支。
3. **aclnn 配置**：源在 `ExtendCfgInfo` 中设置 `aclnnSupport.value = aclnn_only`，删除该行，
   并在 `CMakeLists.txt` 中使用 `ACLNNTYPE aclnn`，由 opbuild 根据 OpDef 自动生成 aclnn 两段式接口；其余 `ExtendCfgInfo` 保留。
4. **内部头替换**：
   - `ops_log.h` 的 `OPS_LOGE` → `log/log.h` 的 `OP_LOGE`。
   - `utils.h` 的 `GetSizeByDataType` → 本地 `GetDataTypeSize`（`fp16/bf16` 返回 2，其余返回 4）。
   （源未使用 `CeilDiv`，故未引入。）
5. **属性读取类型**：`aicore_num` 底层为 `int64_t`，由 `GetAttrPointer<int>` 改为 `GetAttrPointer<int64_t>` 后转为 `int32_t`。
6. **属性读取点**：`trans_b` 与 `aicore_num` 按 OpDef 声明类型（Bool / Int）读取。
7. **新增 infershape**：`y` 形状与 `a` 一致，仅将最后一维（K）替换为倒第二维（M）；输出 dtype 与输入一致。
8. **CMake 组织**：采用模式 B —— 根 `CMakeLists.txt` 含 `add_modules_sources(... COMPUTE_UNIT ascend910b ascend910_93
   TILING_DIR arch22 arch22 DISABLE_IN_OPP TRUE)`，不建 `op_host/CMakeLists.txt`；`op_kernel/CMakeLists.txt` 用
   `add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93 AUTO_SYNC false)`。
9. **格式**：全部新 `.cpp/.h` 经 `clang-format -i --style=file`，`clang-format | diff` 为 0；无行尾空格，文件以换行结尾。

## 6. 测试设计

### 6.1 host UT（infershape / dtype）

`tests/ut/op_host/test_mlp_symmetric_matmul_infershape.cpp`，用 `gert::InferShapeContextFaker` /
`gert::InferDataTypeContextFaker` 构造上下文，共 3 例：

| 用例 | 输入 | 断言 |
| :--- | :--- | :--- |
| `..._infer_shape_2d` | `a=[16,32]` | `y=[16,16]` |
| `..._infer_shape_3d` | `a=[2,16,32]` | `y=[2,16,16]` |
| `..._infer_dtype_success` | `a=BF16` | `y=BF16` |

### 6.2 kernel UT（ICPU 功能正确性）

`tests/ut/op_kernel/test_mlp_symmetric_matmul.cpp`。生产入口为 Cube/MIX kernel，CPU 仿真的 TmSim 无法在单进程内
建模 AIC/AIV 跨核依赖，故 UT 从 kernel 头文件实例化一个测试入口 `mlp_symmetric_matmul_test_kernel`，单核串行执行
与生产完全相同的 `SymmetricMatmulProcess` / `SymmetricMatmulCompute` 逻辑；被复制的生产入口
`${ASCEND_KERNEL_SRC_DST}/mlp_symmetric_matmul/mlp_symmetric_matmul.cpp` 通过
`set_source_files_properties(... HEADER_FILE_ONLY TRUE)` 排除编译（与 `fused_patch_mlp` 一致）。

关键实现：
- `mlp_symmetric_matmul_tiling_def.h` 提供与 `op_host/arch22` 字段顺序一致的 tiling 结构镜像与 `GET_TILING_DATA`。
- `TCubeTiling` 按生产 `CalMMTiling` 规则手工构造（`baseK` 由 L0B/2、`baseM` 由 L0A/2 与 L0C 共同约束，随 dtype 元素位宽变化）。
- `ConfusionTransposeTiling` 取自 `GetConfusionTransposeTilingInfo(shape=[64,256], stackBufferSize=0, typeSize=4,
  transposeTypeIn=TRANSPOSE_ND2ND_ONLY)`（即 `param0=8, param1=64, param2=256, param3=4, param4=64, param5=32`）。
- `AscendC::SetKernelMode(KernelMode::MIX_MODE)`，`ICPU_RUN_KF(..., 1, ...)` 单核运行。
- golden 在 host 端用 float 逐元素累加计算；fp16/bf16/fp32 分别按 tol=1e-2 / 4e-2 / 1e-3 比对。

用例矩阵（5 例）：

| 用例 | tilingKey | dtype | trans_b | 形状 | 覆盖点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Fp16TransB` | 1 | fp16 | true | M=512,K=256 | 对角 + 非对角转置、Cast |
| `Bf16TransB` | 3 | bf16 | true | M=512,K=256 | 同上（bf16 输入） |
| `Fp32TransB` | 5 | fp32 | true | M=512,K=256 | 同上（fp32 走无 Cast 分支） |
| `Fp16NoTransBSingleTile` | 0 | fp16 | false | M=256,K=256 | trans_b=false、单对角块 |
| `Fp16BatchTransB` | 7 | fp16 | true | B=2,M=256,K=256 | 3D batch 分支 |

## 7. 验证结果

环境：CANN 8.5.0（`/usr/local/Ascend/cann-8.5.0`），设备 Atlas 910B2C；`pigz`/`dos2unix` 使用
`/usr/local/bin` 下等价 shim 满足自检。工作目录 `/home/bailiang/ops-nn`。

| 命令 | 结果 |
| :--- | :--- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_symmetric_matmul -j8` | **Build binary success!** |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_symmetric_matmul -j8` | **Build package success!**（生成 `mlp_symmetric_matmul_proto.h`） |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_symmetric_matmul -j8` | `PASSED 3 tests` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_symmetric_matmul -j8` | `Summary: total=5, pass=5, fail=0, timeout=0` |

说明：
- 本机 `-u` 全量可能因仓库公共 `tests/ut/op_graph` 与 CANN 版本不兼容而失败，与本算子无关；本次以
  `-u --ophost` 与 `-u --opkernel` 定向结果为准。
- kernel UT 单核（`ICPU_RUN_KF(..., 1, ...)`）串行执行全部分块；多核调度由 `usedCoreNum` 决定，多核正确性依赖上板验证。

## 8. 提交内容

- 分支：`mlp_symmetric_matmul`（自本地 `master` 切出）。
- 提交：`feat(matmul): 新增 MlpSymmetricMatmul 算子（...）`，仅包含 `experimental/matmul/mlp_symmetric_matmul` 目录。
- 文件数：18（含 `README.md`、`MIGRATION_REPORT.md`）。
- 未提交项：`build/`、`build_out/`、`.cannbot/` 等构建/工具产物不纳入提交。
