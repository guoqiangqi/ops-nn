# MlpRandomUniform 开源迁移报告

## 1. 概述与提交信息

| 项目 | 内容 |
| :--- | :--- |
| 源算子 | `mt_ops_all/training/mlp_random_uniform` |
| 目标路径 | `ops-nn/experimental/random/mlp_random_uniform` |
| 归类 | `random`（实验特性，类别基础设施由兄弟分支 `mlp_random_normal` 引入，本分支继承） |
| 参考模板 | 同目录兄弟算子 `experimental/random/mlp_random_normal`；布局/测试亦参考 `experimental/index/npu_scatter_add_bwd` |
| OpDef 类型 | `MlpRandomUniform` |
| Kernel 入口 | `mlp_random_uniform` |
| 支持芯片 | ascend910b、ascend910_93（已移除 ascend950 / A5 分支） |
| 分支 | `mlp_random_uniform`（基于 `mlp_random_normal`） |
| commit | 本迁移报告与算子同属一个提交，message：`feat(random): 新增 MlpRandomUniform 算子（原地均匀分布随机填充）` |

> 说明：`random` 类别及 `cmake/variables.cmake` 中的 `"random"` 条目、`experimental/random/CMakeLists.txt`
> 已由兄弟分支 `mlp_random_normal` 创建并随其基线合入，本分支以 `mlp_random_normal` 为基线，**未重复添加**。

## 2. 源算子画像

- 功能：对输入张量 `self` **原地**填充 $U[\text{from\_val}, \text{to\_val})$ 随机数，输出即输入自身；随机数基于全局位置推导计数器，保证分片不变性。
- IO：`Input("self")` / `Output("self")`（同名原地约定）；dtype 支持 BF16 / FP16 / FP32。
- 属性（按声明顺序）：`count`(Int)、`dims`(Int)、`seed`(Int)、`offset`(Int, 默认 0)、`from_val`(Float, 默认 0.0)、`to_val`(Float, 默认 1.0)、`global_stride`(ListInt)、`local_shape`(ListInt)、`global_start_offset`(ListInt)。
- tilingKey 编码 dtype：FP16=1、BF16=2、FP32=3；kernel 入口按 `TILING_KEY_IS` 分发。
- 算法：Philox4x32-10 计数器随机流（10 轮 round）+ curand `curand_uniform4` 风格均匀数变换（`out = from_val + u·(to_val - from_val)`）。
- 切分：按 256 元素块（`BLOCKSIZE`）统计 `batchNumTotal`，按 AIV 核数均分得到 `batchNumPerCore`/`batchNumTailCore`；单核每次处理 `BATCHNUMPERHANDLE=6` 个块，`UNROLLFACTOR=4`；尾块非对齐时使用 `DataCopyPad` 防止越写。

## 3. 目标目录结构

```
experimental/random/mlp_random_uniform/
├── CMakeLists.txt                              # add_modules_sources（模式 B，OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR）
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_random_uniform_common.h             # 源公共头（适配 ops-nn 日志头）
│   ├── mlp_random_uniform_def.cpp              # OpDef
│   ├── mlp_random_uniform_infershape.cpp       # InferShape + InferDataType
│   └── arch22/
│       ├── mlp_random_uniform_tiling.h
│       └── mlp_random_uniform_tiling.cpp       # IMPL_OP_OPTILING
├── op_kernel/
│   ├── CMakeLists.txt                          # add_kernel_sources(ascend910b ascend910_93)
│   ├── mlp_random_uniform.cpp                  # kernel 入口（逻辑不变）
│   └── mlp_random_uniform.h                    # kernel 实现（逻辑不变）
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_random_uniform_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt                  # AddOpTestCase(mlp_random_uniform "ascend910B1" "")
            ├── mlp_random_uniform_tiling_def.h
            └── test_mlp_random_uniform.cpp
```

## 4. 源码保持情况

| 文件 | 改动范围 |
| :--- | :--- |
| `op_kernel/mlp_random_uniform.cpp` | **逻辑零改动**；仅保留 LICENSE 头并补齐文件末尾换行（格式经 clang-format 归一）。 |
| `op_kernel/mlp_random_uniform.h` | **逻辑零改动**；新增 `#include "kernel_tiling/kernel_tiling.h"`，保留原 include guard `MLP_RANDOM_UNIFORM_H` 与 LICENSE 头；补齐末尾换行并 clang-format。 |
| `op_host/mlp_random_uniform_def.cpp` | 与源 `_def.cpp` 的 OpDef 段一致；仅将 `A2_COMPATIBLE/A3_COMPATIBLE/A5_COMPATIBLE` 宏守卫替换为显式 `AddConfig`，并补充 `\file` 注释。 |
| `op_host/mlp_random_uniform_infershape.cpp` | 源文件原样迁移，仅补充注释；逻辑不变。 |
| `op_host/arch22/mlp_random_uniform_tiling.h` | 源 `_tiling.h` 迁移，字段顺序与内容不变，保留 include guard。 |
| `op_host/arch22/mlp_random_uniform_tiling.cpp` | 源 `_tiling.cpp`（TilingFunc 段）迁移，逻辑不变；删除源中被注释的 `#include "util/math_util.h"`，结尾 `IMPL_OP_OPTILING(MlpRandomUniform).Tiling(...)`。 |
| `op_host/mlp_random_uniform_common.h` | 迁移源公共头；将 mt 内部头 `../utils/inc/error/ops_error.h`、`../utils/inc/log/ops_log.h` 替换为 ops-nn 的 `log/log.h`，去掉与之重复的宏定义。 |

## 5. 必要适配清单

1. **目录归类**：目标为 `experimental/random/mlp_random_uniform`。`random` 类别已由兄弟分支创建，本分支直接继承，无需重复基础设施改动。
2. **def / tiling / infershape 路径适配**：源已拆分 def/infershape/tiling，本次仅将 tiling 头与实现移入 `op_host/arch22/`；`IMPL_OP_OPTILING` 保留在 tiling cpp；def 与 infershape 位于 `op_host/`。原因：对齐 ops-nn 的 `TILING_DIR`/`COMPUTE_UNIT` 目录约定。
3. **多芯片配置**：源 def 用 `#ifdef A2_COMPATIBLE/A3_COMPATIBLE/A5_COMPATIBLE` 守卫（这些宏在 ops-nn 未定义）。改为显式 `this->AICore().AddConfig("ascend910b"); this->AICore().AddConfig("ascend910_93");`，并按迁移目标删除 A5/ascend950 分支。
4. **内部头替换**：`mlp_random_uniform_common.h` 原引用 mt 内部头 `ops_error.h`/`ops_log.h` 并自建 `OP_LOGx`/`OP_CHECK_IF`/`OP_CHECK_NULL_WITH_CONTEXT` 宏。改为 `#include "log/log.h"`，上述宏由 ops-nn 提供，删除重复定义。原因：源 `utils/` 为 mt 仓私有，不随算子迁移，保留会导致 unresolved include 与宏重定义。
5. **属性类型与校验**：`count/dims/seed/offset` 按 Int 以 `GetAttrPointer<int64_t>` 读取；`from_val/to_val` 以 `GetAttrPointer<float>` 读取；`global_stride/local_shape/global_start_offset` 以 `GetAttrPointer<gert::ContinuousVector>` 读取。在源实现基础上补充 `count > 0` 校验，并对三个 ListInt 属性做判空、长度等于 `dims` 且不超过 64 的校验，避免空张量除零与定长数组越界。
6. **原地 IO 约定**：`Input("self")` + `Output("self")` 原样保留；kernel 入口首两个 GM 参数 `self`、`self_ref` 亦保留。
7. **格式化**：全部新增 `.cpp/.h` 经 `clang-format -i --style=file`，`clang-format | diff` 为 0；无行尾空格；文件以单个换行结尾（源 kernel 文件原缺末尾换行，已补齐）。
8. **kernel UT 头**：新增 `mlp_random_uniform_tiling_def.h` 镜像 tiling 结构（字段顺序与 `op_host/arch22/mlp_random_uniform_tiling.h` 完全一致）并重定义 `GET_TILING_DATA`，由 `AddOpTestCase` 通过 `-include` 注入。

## 6. 测试设计

### kernel UT（ICPU 仿真，`tests/ut/op_kernel/test_mlp_random_uniform.cpp`）

采用 “`from_val == to_val` ⇒ range=0 ⇒ 输出恒等于 from_val” 的确定性设计：当上下界相等时 `out = from_val + u·0 = from_val`，无论 Philox / 均匀变换中间值如何，输出在所有元素上都精确等于 `from_val`，可逐元素**精确比对位模式**，同时完整走过 Philox 随机流、均匀数变换、dtype 转换、DataCopy/DataCopyPad 全链路。

| 用例 | dtype | tilingKey | count | 核数 | from/to | 说明 |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| fp32_range0 | FP32 | 3 | 512 | 1 | 2.0 / 2.0 | 单核、2 块，精确校验 |
| fp16_range0_tail | FP16 | 1 | 1000 | 4 | -1.5 / -1.5 | 非 256 对齐 + 多核，尾核走 DataCopyPad |
| bf16_range0 | BF16 | 2 | 1536 | 1 | 3.0 / 3.0 | 6 块，`handleNumLoop>0` 路径 |
| fp32_uniform_range | FP32 | 3 | 4096 | 1 | 0.0 / 1.0 | 统计校验：全有限、均值≈0.5（±0.1）、方差≈1/12（±0.05）、取值有差异 |

golden 构造：FP16/BF16/FP32 的 `from_val` 均取可精确表示值；期望值取 `from_val` 对应的位模式，逐元素 `EXPECT_EQ`。tiling 结构按 host tiling 公式手工构造，`blockDim == useCoreNum`。

### infershape UT（`tests/ut/op_host/test_mlp_random_uniform_infershape.cpp`）

| 用例 | 校验点 |
| :--- | :--- |
| infer_shape_success | 输出 `self` 的 shape 与输入 `self` 完全一致（8×64） |
| infer_dtype_fp32 | 输出 dtype 与输入一致（FP32） |
| infer_dtype_bf16 | 输出 dtype 与输入一致（BF16） |

## 7. 验证结果

| 命令（cwd `/home/bailiang/ops-nn`） | 结果 |
| :--- | :--- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_random_uniform -j8` | **Build binary success!**（FP16/BF16/FP32 三个 binary 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_random_uniform -j8` | **Build package success!**，生成 `op_proto/inc/mlp_random_uniform_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_random_uniform -j8` | **Summary: total=4, pass=4, fail=0, timeout=0** |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_random_uniform -j8` | **[PASSED] 3 tests** |

环境备注：本机 CANN 8.5.0；`pigz`/`dos2unix` 使用 `/usr/local/bin` 下的等价 shim 满足 build.sh 自检。`-u` 全量（不带 `--opkernel`/`--ophost`）因仓库公共 `op_graph` UT 与本机 CANN 版本不兼容而失败，与本次迁移算子无关，故以定向的 `-u --opkernel` 与 `-u --ophost` 结论为准。

## 8. 提交内容

- 分支：`mlp_random_uniform`（基于 `mlp_random_normal`；本地与远端同名）。
- commit message：`feat(random): 新增 MlpRandomUniform 算子（原地均匀分布随机填充）`。
- 提交文件：`experimental/random/mlp_random_uniform/` 全目录（CMakeLists + op_host + op_kernel + tests + README + 本报告）。
- 未提交项：`build/`、`build_out/`、`.cannbot/` 等构建/缓存产物均未纳入提交。
