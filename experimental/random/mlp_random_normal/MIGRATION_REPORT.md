# MlpRandomNormal 开源迁移报告

## 1. 概述与提交信息

| 项目 | 内容 |
| :--- | :--- |
| 源算子 | `mt_ops_all/training/mlp_random_normal` |
| 目标路径 | `ops-nn/experimental/random/mlp_random_normal` |
| 归类 | **新增类别 `random`（实验特性）** |
| 参考模板 | 布局与测试：`experimental/index/npu_scatter_add_bwd`；def/tiling/infershape 拆分与 kernel UT：`experimental/activation/gelu_grad_v2` |
| OpDef 类型 | `MlpRandomNormal` |
| Kernel 入口 | `mlp_random_normal` |
| 支持芯片 | ascend910b、ascend910_93（已移除 ascend950 / A5 分支） |
| 分支 | `mlp_random_normal` |
| commit | 本迁移报告与算子同属一个提交，message：`feat(random): 新增 MlpRandomNormal 算子（原地正态分布随机填充）` |

### 新增类别基础设施（本次提交的一部分）

`random` 为 ops-nn 新类别，构建系统需要以下两处改动才能识别并编译该类别：

1. `cmake/variables.cmake`：在 `OP_CATEGORY_LIST` 末尾追加 `"random"`（其余内容不变）：
   ```cmake
   set(OP_CATEGORY_LIST "matmul" "conv" "activation" "foreach" "hash" "vfusion" "index" "loss" "norm" "optim" "pooling" "quant" "rnn" "control" "random")
   ```
2. `experimental/random/CMakeLists.txt`：新增类别级 `CMakeLists.txt`，与 `experimental/index/CMakeLists.txt` 保持一致（相同 license 头 + 遍历子目录 glob 逻辑）。

> 顶层 `CMakeLists.txt` 通过 `add_category_subdirectory()` 遍历 `OP_CATEGORY_LIST`，因此上述两处是 `--experimental` 下发现 `random/mlp_random_normal` 的必要条件。

## 2. 源算子画像

- 功能：对输入张量 `self` **原地**填充 $N(\text{mean}, \text{std\_val})$ 随机数，输出即输入自身；随机数基于全局位置推导计数器，保证分片不变性。
- IO：`Input("self")` / `Output("self")`（同名原地约定）；dtype 支持 BF16 / FP16 / FP32。
- 属性：`count`(Int)、`dims`(Int)、`seed`(Int)、`offset`(Int, 默认 0)、`mean`(Float, 默认 0.0)、`std_val`(Float, 默认 1.0)、`global_stride`(ListInt)、`local_shape`(ListInt)、`global_start_offset`(ListInt)。
- tilingKey 编码 dtype：FP16=1、BF16=2、FP32=3；kernel 入口按 `TILING_KEY_IS` 分发。
- 算法：Philox4x32-10 计数器随机流（10 轮 round）+ curand `curand_normal4` 风格 Box-Muller 变换（`s=sqrt(-2 ln u)`，`angle=2πv`，`out=mean+std_val·z`）。
- 切分：按 256 元素块（`BLOCKSIZE`）统计 `batchNumTotal`，按 AIV 核数均分得到 `batchNumPerCore`/`batchNumTailCore`；单核每次处理 `BATCHNUMPERHANDLE=6` 个块，`UNROLLFACTOR=4`；尾块非对齐时使用 `DataCopyPad` 防止越写。

## 3. 目标目录结构

```
experimental/random/
├── CMakeLists.txt                              # 新增类别目录（镜像 index）
└── mlp_random_normal/
    ├── CMakeLists.txt                          # add_modules_sources（模式 B，OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR）
    ├── README.md
    ├── MIGRATION_REPORT.md
    ├── op_host/
    │   ├── mlp_random_normal_common.h          # 源公共头（适配 ops-nn 日志头）
    │   ├── mlp_random_normal_def.cpp           # OpDef
    │   ├── mlp_random_normal_infershape.cpp    # InferShape + InferDataType
    │   └── arch22/
    │       ├── mlp_random_normal_tiling.h
    │       └── mlp_random_normal_tiling.cpp    # IMPL_OP_OPTILING
    ├── op_kernel/
    │   ├── CMakeLists.txt                      # add_kernel_sources(ascend910b ascend910_93)
    │   ├── mlp_random_normal.cpp               # kernel 入口（逻辑不变）
    │   └── mlp_random_normal.h                 # kernel 实现（逻辑不变）
    └── tests/
        ├── CMakeLists.txt
        └── ut/
            ├── CMakeLists.txt
            ├── op_host/
            │   ├── CMakeLists.txt
            │   └── test_mlp_random_normal_infershape.cpp
            └── op_kernel/
                ├── CMakeLists.txt              # AddOpTestCase(mlp_random_normal "ascend910B1" "")
                ├── mlp_random_normal_tiling_def.h
                └── test_mlp_random_normal.cpp
```

## 4. 源码保持情况

| 文件 | 改动范围 |
| :--- | :--- |
| `op_kernel/mlp_random_normal.cpp` | **逻辑零改动**；仅保留 LICENSE 头（格式经 clang-format 归一）。 |
| `op_kernel/mlp_random_normal.h` | **逻辑零改动**；新增 `#include "kernel_tiling/kernel_tiling.h"`，保留原 include guard `MLP_RANDOM_NORMAL_H` 与 LICENSE 头。 |
| `op_host/mlp_random_normal_def.cpp` | 与源 `<op>.cpp` 的 OpDef 段一致（源已拆分）；仅补充 `\file` 注释。 |
| `op_host/mlp_random_normal_infershape.cpp` | 源文件原样迁移，仅补充注释；逻辑不变。 |
| `op_host/arch22/mlp_random_normal_tiling.h` | 源 `_tiling.h` 迁移，字段顺序与内容不变，保留 include guard。 |
| `op_host/arch22/mlp_random_normal_tiling.cpp` | 源 `_tiling.cpp`（TilingFunc 段）迁移，逻辑不变；结尾 `IMPL_OP_OPTILING(MlpRandomNormal).Tiling(...)`。 |
| `op_host/mlp_random_normal_common.h` | 迁移源公共头；将 mt 内部头 `ops_error.h`/`ops_log.h` 替换为 ops-nn 的 `log/log.h`，去掉与之重复的宏定义。 |

## 5. 必要适配清单

1. **目录归类**：新增 `experimental/random/` 类别。原因：算子语义为随机数生成，现有类别（activation/index/...）均不适配。改动：`cmake/variables.cmake` 追加 `"random"`；新增 `experimental/random/CMakeLists.txt`。
2. **def / tiling / infershape 路径适配**：tiling 头与实现放入 `op_host/arch22/`；`IMPL_OP_OPTILING` 保留在 tiling cpp；def 与 infershape 位于 `op_host/`。原因：对齐 ops-nn 的 `TILING_DIR`/`COMPUTE_UNIT` 目录约定。
3. **多芯片配置**：源 def 已是显式 `AddConfig("ascend910b")` / `AddConfig("ascend910_93")`，本次**逐字保留**；未携带任何 A5/ascend950 分支。
4. **内部头替换**：`mlp_random_normal_common.h` 原引用 `utils/inc/error/ops_error.h`、`utils/inc/log/ops_log.h`（mt 内部头）。改为 `#include "log/log.h"`，`OP_LOGD/OP_LOGE/OP_LOGI/OP_LOGW/OP_CHECK_IF/OP_CHECK_NULL_WITH_CONTEXT` 均由 ops-nn 提供，删除重复宏定义。原因：源 `utils/` 为 mt 仓私有，不随算子迁移，且会导致 unresolved include。
5. **属性类型与校验**：`count/dims/seed/offset` 按 Int 以 `GetAttrPointer<int64_t>` 读取；`mean/std_val` 以 `GetAttrPointer<float>` 读取；`global_stride/local_shape/global_start_offset` 以 `GetAttrPointer<gert::ContinuousVector>` 读取。在源实现基础上补充 `count > 0` 校验，并对三个 ListInt 属性做判空、长度等于 `dims` 且不超过 64 的校验，避免空张量除零与定长数组越界。
6. **原地 IO 约定**：`Input("self")` + `Output("self")` 原样保留；kernel 入口首两个 GM 参数 `self`、`self_ref` 亦保留。
7. **格式化**：全部新增 `.cpp/.h` 经 `clang-format -i --style=file`，`clang-format | diff` 为 0；无行尾空格；文件以单个换行结尾。
8. **kernel UT 头**：新增 `mlp_random_normal_tiling_def.h` 镜像 tiling 结构（字段顺序与 `op_host/arch22/mlp_random_normal_tiling.h` 完全一致）并重定义 `GET_TILING_DATA`，由 `AddOpTestCase` 通过 `-include` 注入。

## 6. 测试设计

### kernel UT（ICPU 仿真，`tests/ut/op_kernel/test_mlp_random_normal.cpp`）

采用“std=0 ⇒ 输出恒等于 mean”的确定性设计：当 `std_val=0` 时 `out = mean + 0·z = mean`，无论 Philox / Box-Muller 中间值如何，输出在所有元素上都精确等于 `mean`，可逐元素**精确比对位模式**，同时完整走过 Philox 随机流、Box-Muller、dtype 转换、DataCopy/DataCopyPad 全链路。

| 用例 | dtype | tilingKey | count | 核数 | mean | 说明 |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| fp32_std0 | FP32 | 3 | 512 | 1 | 2.0 | 单核、2 块，精确校验 |
| fp16_std0_tail | FP16 | 1 | 1000 | 4 | -1.5 | 非 256 对齐 + 多核，尾核走 DataCopyPad |
| bf16_std0 | BF16 | 2 | 1536 | 1 | 3.0 | 6 块，`handleNumLoop>0` 路径 |
| fp32_standard_normal | FP32 | 3 | 4096 | 1 | 0.0 / std=1.0 | 统计校验：全有限、均值≈0（±0.1）、方差≈1（±0.15）、取值有差异 |

golden 构造：FP16/BF16/FP32 的 `mean` 均取可精确表示值；期望值取 `mean` 对应的位模式，逐元素 `EXPECT_EQ`。tiling 结构按 host tiling 公式手工构造，`blockDim == useCoreNum`。

### infershape UT（`tests/ut/op_host/test_mlp_random_normal_infershape.cpp`）

| 用例 | 校验点 |
| :--- | :--- |
| infer_shape_success | 输出 `self` 的 shape 与输入 `self` 完全一致（8×64） |
| infer_dtype_fp32 | 输出 dtype 与输入一致（FP32） |
| infer_dtype_bf16 | 输出 dtype 与输入一致（BF16） |

## 7. 验证结果

| 命令（cwd `/home/bailiang/ops-nn`） | 结果 |
| :--- | :--- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_random_normal -j8` | **Build binary success!**（FP16/BF16/FP32 三个 binary 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_random_normal -j8` | **Build package success!**，生成 `op_proto/inc/mlp_random_normal_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_random_normal -j8` | **Summary: total=4, pass=4, fail=0, timeout=0** |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_random_normal -j8` | **[PASSED] 3 tests** |

环境备注：本机 CANN 8.5.0；`pigz`/`dos2unix` 使用 `/usr/local/bin` 下的等价 shim 满足 build.sh 自检。`-u` 全量（不带 `--opkernel`/`--ophost`）因仓库公共 `op_graph` UT 与本机 CANN 版本不兼容而失败，与本次迁移算子无关，故以定向的 `-u --opkernel` 与 `-u --ophost` 结论为准。

## 8. 提交内容

- 分支：`mlp_random_normal`（本地与远端同名）。
- commit message：`feat(random): 新增 MlpRandomNormal 算子（原地正态分布随机填充）`。
- 提交文件：`cmake/variables.cmake`（1 行）+ `experimental/random/` 全目录（类别 CMakeLists + 算子完整目录 + 本报告）。
- 未提交项：`build/`、`build_out/`、`.cannbot/` 等构建/缓存产物均未纳入提交。
