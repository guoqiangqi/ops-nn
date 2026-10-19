# MlpGatherElements 开源迁移报告

## 1. 概述

将美团内部算子仓 `mt_ops_all/training/mlp_gather_elements`（在最后一维上按索引做元素聚集、
负索引按维长取模归一的 gather 算子）迁移到昇腾社区 `ops-nn` 仓，落地于
`experimental/index/mlp_gather_elements`，在**保持 kernel 与 tiling 计算逻辑不变**的前提下，
使其满足社区算子目录规范、通过编译与单元测试。

| 项 | 内容 |
| --- | --- |
| 源算子 | `mt_ops_all/training/mlp_gather_elements` |
| 目标路径 | `ops-nn/experimental/index/mlp_gather_elements` |
| 归类 | `experimental/index`（与 `gather_elements_v3`、`npu_scatter_add_bwd` 语义同类） |
| 参考模板 | `experimental/index/gather_elements_v3`（主）、`experimental/index/npu_scatter_add_bwd` 与 `experimental/index/mlp_embedding_grad`（tests/CMake 布局） |
| 算子名 | 目录 `mlp_gather_elements` / OpDef `MlpGatherElements` / kernel 入口 `mlp_gather_elements` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_gather_elements` |
| 提交 | `feat(index): 新增 MlpGatherElements 算子（最后一维带负索引取模的 gather）`（与本报告同一提交） |

## 2. 源算子画像

- 输入：`x`(bf16/fp16/fp32/int32，形状任意)、`index`(int32，与 x 同维数)
- 输出：`y`(与 x 同 dtype，形状与 index 一致)
- 属性：`dim`(int，默认 0；运行时会校验必须为最后一维)
- tilingKey：
  - `0` = scalar（通用 gather，源 host 中经 `return` 后为不可达分支）
  - `1` = transpose（同上，不可达）
  - `2` = last-dim（源 host 实际唯一可达路径，`GetDSize` 中 `SetTilingKey(2)`）
- 算法：在最后一维做 gather；负索引 `idx` 通过位运算 `idx = idx - (idx >> 31) * N` 归一为
  `idx + N`（`N` 为 x 最后一维长度），等价于对 `N` 取模。
- kernel 入口使用 `DTYPE_X` 宏按 dtype 实例化模板；运行时 `TILING_KEY_IS(2)` 下按 dtype 选择
  `MlpGatherElementsLastDim<half, int32_t>`（2 字节）或 `MlpGatherElementsLastDim<float, int32_t>`（4 字节）。
- 源结构：OpDef 与 `TilingFunc` 分列 `op_host/*_def.cpp`、`op_host/*_tiling.{h,cpp}`；kernel 为
  `extern "C" __global__ __aicore__` 单入口 + `common/last_dim/scalar/transpose` 四个头；
  `utils/` 提供 mt 内部 `ops_log.h`/`ops_error.h`/`dfx_base.h`。

## 3. 目标目录结构

```
experimental/index/mlp_gather_elements/
├── CMakeLists.txt                                     # add_modules_sources(OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR)
├── README.md                                          # 算子说明
├── MIGRATION_REPORT.md                                # 本报告
├── op_host/
│   ├── mlp_gather_elements_def.cpp                    # OpDef（显式 AddConfig 910b/910_93）
│   ├── mlp_gather_elements_infershape.cpp             # 新增 InferShape + InferDataType
│   └── arch22/
│       ├── mlp_gather_elements_tiling.h               # 源 tiling 数据结构（加 LICENSE/guard）
│       ├── mlp_gather_elements_last_dim_tiling.h      # 源 last-dim tiling 类（内部头替换）
│       └── mlp_gather_elements_tiling.cpp             # 源 TilingFunc（IMPL_OP_OPTILING）
├── op_kernel/
│   ├── CMakeLists.txt                                 # add_kernel_sources(ascend910b ascend910_93)
│   ├── mlp_gather_elements.cpp                        # 源 kernel 入口（仅加 LICENSE）
│   ├── mlp_gather_elements_common.h                   # 源 kernel 公共头
│   ├── mlp_gather_elements_last_dim.h                 # 源 kernel last-dim 实现
│   ├── mlp_gather_elements_scalar.h                   # 源 kernel scalar 实现
│   └── mlp_gather_elements_transpose.h                # 源 kernel transpose 实现
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_gather_elements_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt                         # AddOpTestCase(mlp_gather_elements "ascend910B1" "-DDTYPE_X=bfloat16_t")
            ├── mlp_gather_elements_tiling_def.h       # 独立镜像 tiling 结构 + GET_TILING_DATA
            └── test_mlp_gather_elements.cpp           # ICPU 功能测试
```

## 4. 源码保持情况

| 文件 | 改动 |
| --- | --- |
| `op_kernel/mlp_gather_elements.cpp` | **逻辑零改动**，仅保留 LICENSE 头 |
| `op_kernel/mlp_gather_elements_common.h` | **逻辑零改动**，仅保留 LICENSE + include guard |
| `op_kernel/mlp_gather_elements_last_dim.h` | **逻辑零改动**，仅加 include guard 与 `kernel_tiling/kernel_tiling.h` |
| `op_kernel/mlp_gather_elements_scalar.h` | **逻辑零改动**，仅保留 LICENSE + include guard |
| `op_kernel/mlp_gather_elements_transpose.h` | **逻辑零改动**，仅保留 LICENSE + include guard |
| `op_host/arch22/mlp_gather_elements_tiling.h` | 字段与源完全一致，仅加 LICENSE 与 include guard |
| `op_host/arch22/mlp_gather_elements_last_dim_tiling.h` | 类与全部 tiling 逻辑保持，仅做内部头/宏替换（见 §5） |
| `op_host/arch22/mlp_gather_elements_tiling.cpp` | TilingFunc 主体保持，仅做"必要适配"（见 §5） |

> 源 kernel 入口对 `TILING_KEY_IS(0/1/2)` 三个分支、`common/last_dim/scalar/transpose` 四个头全部
> 原样迁移，未删除任何被引用的文件；未引入任何未解析的 include。

## 5. 必要适配（迁移所需、不影响计算语义）

1. **拆分 def / tiling**：源 OpDef 保持为 `op_host/mlp_gather_elements_def.cpp`；`TilingFunc` 连同
   `MlpGatherElementsTiling`、`MlpGatherElementsLastDimTiling` 放入 `op_host/arch22/` 的
   `_tiling.{h,cpp}`，结尾 `IMPL_OP_OPTILING(MlpGatherElements).Tiling(...).TilingParse<...>(...)`
   置于 `namespace optiling`。
2. **芯片配置**：源 `#ifdef A2/A3/A5_COMPATIBLE` 守卫在 ops-nn 未定义，改为显式
   `this->AICore().AddConfig("ascend910b"/"ascend910_93", aicoreConfig);`（丢弃 ascend950/a5）。
3. **aclnn 配置**：源 `ExtendCfgInfo("aclnnSupport.value","aclnn_only")` 删除，CMake 使用 `ACLNNTYPE aclnn`，
   aclnn 两段式接口由 opbuild 根据 OpDef 自动生成；其余 `ExtendCfgInfo` 保留。
4. **内部头替换**：删除 `../utils/inc/{error/ops_error.h,log/ops_log.h}` 及本地 `OP_LOGE/OP_LOGD/...`
   宏与 `OP_CHECK_IF/OP_CHECK_NULL_WITH_CONTEXT` 重定义，改为引入 `log/log.h`（社区等价宏）。
   `utils/` 目录不随迁；不存在未解析 include。
5. **helper 归位**：将 `CeilDiv/CeilAlign/FloorDiv` 模板移入 `namespace optiling`（社区约定），
   避免与框架全局同名符号冲突；`MAX_UB/RESERVED_UB` 等常量保持原值。
6. **dtype 尺寸**：`GetSizeByDataType(dtype)` 替换为
   `(dtype == DT_BF16 || dtype == DT_FLOAT16) ? 2 : 4`（tiling.cpp 与 last-dim tiling 各一处）。
7. **属性类型**：GE 的 `Int` 属性底层为 `int64_t`，`dim` 读取由源 `GetAttrPointer<uint64_t>` 改为
   `static_cast<uint64_t>(*(GetAttrPointer<int64_t>(0)))`。
8. **新增 infershape**：源缺失。按语义实现：`y` 形状 = `index` 形状；`y` dtype = `x` dtype，
   使用 `IMPL_OP_INFERSHAPE(MlpGatherElements).InferShape(...).InferDataType(...)`。
9. **格式**：全部新 C++ 文件经 `clang-format -i --style=file`，实测 diff 为 0。

## 6. 测试设计

### kernel UT（`tests/ut/op_kernel/`，ICPU 仿真，tilingKey=2）

kernel 入口使用 `DTYPE_X` 宏，UT 编译时通过 `-DDTYPE_X=bfloat16_t` 指定。对 `tilingKey=2`，
`bfloat16_t` 与 `half` 均实例化 `MlpGatherElementsLastDim<half, int32_t>`，且 gather 仅搬运 2 字节
数据，故用例以 16bit 位模式构造 `x`，按位精确比对。

用例在测试内按 op_host last-dim tiling 的公式（batchProcess 分支）计算 `xAlignSize/yAlignSize/
indexAlignSize/eachCalculationLines/xBufferSize/indexBufferSize/yBufferSize` 及分核参数，
并构造 `[M,N]` 的 `x`、`[M,K]` 的 `index`（`N=32/64`、`K=16`，满足合轴与 32B/64B 对齐约定），
golden 为 `y[i][j] = x[i][norm(index[i][j])]`，`norm` 对负索引 `+N`。

| 用例 | 参数 | 覆盖点 |
| --- | --- | --- |
| `last_dim_single_core` | M=1,N=32,K=16,cores=1 | 单核、单行、基础 gather |
| `last_dim_multi_core` | M=4,N=32,K=16,cores=2 | 多核、行数整除 |
| `last_dim_multi_core_tail` | M=5,N=32,K=16,cores=2 | 多核、former/tail 分核 |
| `last_dim_negative_index` | M=3,N=64,K=16,cores=1 | 负索引按模 N 归一（`DoNegativeIndices`） |

### infershape UT（`tests/ut/op_host/`）

2 例：`y` 形状与 `index` 一致（`[8,16]` x、`[8,5]` index → y `[8,5]`）；`y` dtype 与 `x` 一致。

## 7. 验证结果

环境：CANN 8.5.0，Atlas 910B2C（ascend910b），bisheng ICPU 仿真。

| 命令 | 结果 |
| --- | --- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_gather_elements -j8` | `Build binary success!`（4 个 dtype binary config 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_gather_elements -j8` | `Build package success!`，生成 `mlp_gather_elements_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_gather_elements -j8` | `Summary: total=4, pass=4, fail=0, timeout=0` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_gather_elements -j8` | `[  PASSED  ] 2 tests` |

### 环境备注

- `build.sh` 自检所需 `pigz`/`dos2unix` 已由 `/usr/local/bin` 下的等价 shim 提供。
- `-u`（全量 UT）在部分环境会因仓库公共测试 `tests/ut/op_graph/test_op_graph_main.cpp` 与本地 CANN
  版本的 `register_custom_pass.h` 不兼容而编译失败，该问题与本次迁移算子无关；本次以
  `-u --opkernel` 与 `-u --ophost` 的定向结果为准。
- 源 host tiling 中通用（transpose/scalar）路径位于 `return ge::GRAPH_FAILED` 之后的不可达代码内，
  实际仅发射 `tilingKey=2`。kernel 中 tilingKey 0/1 分支按"逻辑不变"要求原样保留，功能 UT 覆盖实际
  可达的 tilingKey=2 路径。

## 8. 提交内容

- 分支 `mlp_gather_elements`；本次提交 `feat(index): 新增 MlpGatherElements 算子（最后一维带负索引取模的 gather）`，
  仅包含 `experimental/index/mlp_gather_elements/` 目录（代码 + README + 本报告 + UT + CMake）。
- 未提交：`build/`、`build_out/`、`.cannbot/`。
- 远端：`git push -u remote mlp_gather_elements`（个人 fork `luanma_ange/ops-nn`），新建远端同名分支。
