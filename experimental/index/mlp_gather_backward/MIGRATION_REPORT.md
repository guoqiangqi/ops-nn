# MlpGatherBackward 开源迁移报告

## 1. 概述

将美团内部算子仓 `mt_ops_all/training/mlp_gather_backward`（`mlp_gather` 反向，按 `idx // topk` 对上游梯度做聚合累加）迁移到昇腾社区 `ops-nn` 仓，落地于
`experimental/index/mlp_gather_backward`，在**保持 kernel 与 tiling 计算逻辑不变**的前提下，使其满足社区算子目录规范、通过编译与单元测试。

| 项 | 内容 |
| --- | --- |
| 源算子 | `mt_ops_all/training/mlp_gather_backward` |
| 目标路径 | `ops-nn/experimental/index/mlp_gather_backward` |
| 归类 | `experimental/index`（与 `mlp_embedding_grad`、`npu_scatter_add_bwd` 语义同类） |
| 参考模板 | `experimental/index/npu_scatter_add_bwd`（并以同族 `mlp_embedding_grad` 为对照） |
| 算子名 | 目录 `mlp_gather_backward` / OpDef `MlpGatherBackward` / kernel 入口 `mlp_gather_backward` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_gather_backward` |
| 提交 | 本分支提交 `feat(index): 新增 MlpGatherBackward 算子（带 topk 聚合的 gather 反向）` |

## 2. 源算子画像

- 输入：`grady`(fp16/bf16/fp32, [M, D])、`idx`(int32, [M])
- 输出：`gradx`(fp16/bf16/fp32, [M / topk, D])
- 属性：`topk`(int)
- tilingKey：0=bf16、1=fp16、2=fp32（kernel 运行时 `TILING_KEY_IS` 分支）
- 算法：
  - `topk == 1`：直接回填，`gradx[idx[j]] = grady[j]`（`idx` 为 [0, M) 的排列），走 `ProcessNoReduce` 单缓冲路径；
  - `topk > 1`：先由各核把 `idx` 的行号写入 workspace 中的重映射表 `reMap[idx[j]] = j`（`SyncAll<true>()` 核间同步），
    再按目标行聚合 `topk` 个源行：`gradx[i] = sum_s grady[reMap[i*topk + s]]`，在 UB 内以 float 累加后统一转换回目标 dtype。
- 源结构：OpDef 与 TilingFunc 合写在 `op_host/mlp_gather_backward.cpp`；tiling 结构体在 `op_host/mlp_gather_backward_tiling.h`；
  kernel 为 `extern "C" __global__ __aicore__` 单入口（`op_kernel/mlp_gather_backward.cpp`）+ 实现头
  `op_kernel/gather_backward_stable.h`。

## 3. 目标目录结构

```
experimental/index/mlp_gather_backward/
├── CMakeLists.txt                                   # add_modules_sources(OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR)
├── README.md                                        # 算子说明
├── MIGRATION_REPORT.md                              # 本报告
├── op_host/
│   ├── mlp_gather_backward_def.cpp                  # OpDef（由源 .cpp 拆分，显式 AddConfig）
│   ├── mlp_gather_backward_infershape.cpp           # 新增 InferShape + InferDataType
│   └── arch22/
│       ├── mlp_gather_backward_tiling.h             # 源 tiling.h（加 include guard）
│       └── mlp_gather_backward_tiling.cpp           # 源 TilingFunc（改 IMPL_OP_OPTILING）
├── op_kernel/
│   ├── CMakeLists.txt                               # add_kernel_sources(ascend910b ascend910_93)
│   ├── mlp_gather_backward.cpp                      # 源 kernel 入口（仅加 LICENSE）
│   └── gather_backward_stable.h                     # 源 kernel 实现（加 guard + kernel_tiling 引入）
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_gather_backward_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt                       # AddOpTestCase(mlp_gather_backward "ascend910B1" "")
            ├── mlp_gather_backward_tiling_def.h     # 独立镜像 tiling 结构 + GET_TILING_DATA
            └── test_mlp_gather_backward.cpp         # ICPU 功能测试
```

## 4. 源码保持情况

| 文件 | 改动 |
| --- | --- |
| `op_kernel/mlp_gather_backward.cpp` | **逻辑零改动**，仅新增 LICENSE 头；`clang-format` 仅调整缩进。 |
| `op_kernel/gather_backward_stable.h` | **逻辑零改动**，仅加 LICENSE、include guard、`kernel_tiling/kernel_tiling.h`，并去掉源文件重复的 `#include "kernel_operator.h"`；`clang-format` 仅调整换行/缩进/注释空格。 |
| `op_host/arch22/mlp_gather_backward_tiling.h` | 字段与顺序与源完全一致，仅加 LICENSE 与 include guard。 |
| `op_host/arch22/mlp_gather_backward_tiling.cpp` | `Tiling4MlpGatherBackward` 主体与源 `TilingFunc` 一致，仅做下列"必要适配"。 |

> 源 `op_kernel/` 下另有 `gather_backward_normal.h`、`gather_backward_pipeline.h` 两个**未被入口引用**的旧文件
> （且引用了当前 tiling 结构中不存在的字段，无法独立编译），本次未纳入迁移，不影响算子功能。

## 5. 必要适配（迁移所需、不影响计算语义）

1. 拆分源单文件：OpDef 段 → `op_host/mlp_gather_backward_def.cpp`；`TilingFunc` → `op_host/arch22/mlp_gather_backward_tiling.cpp`，
   更名为 `Tiling4MlpGatherBackward` 并置于 `namespace optiling`，结尾改为
   `IMPL_OP_OPTILING(MlpGatherBackward).Tiling(Tiling4MlpGatherBackward);`。
2. 芯片配置：源 `#ifdef A2/A3/A5_COMPATIBLE` 守卫在 ops-nn 未定义，改为显式
   `this->AICore().AddConfig("ascend910b"/"ascend910_93", aicoreConfig);`；按需求**删除 ascend950/a5 分支**。
3. 删除 `ExtendCfgInfo("aclnnSupport.value", "support_aclnn")`，改用 `ACLNNTYPE aclnn`，aclnn 两段式接口由 opbuild 根据 OpDef 自动生成。
4. 内部头替换：`ops_log.h` 的 `OPS_LOGE`→`OP_LOGE`（`log/log.h`）；`utils.h` 的 `CeilDiv`→`namespace optiling` 内本地模板函数；
   `GetSizeByDataType(inputType)`→`(DT_BF16||DT_FLOAT16)?2:4`。
5. 属性读取：`GetAttrPointer<int>`→`GetAttrPointer<int64_t>`（GE Int 属性底层为 int64），并统一 `%d`→`%ld` 打印。
6. 新增 infershape：输出 shape `[grady.dim(0)/topk, grady.dim(1)]`，输出 dtype 与 `grady` 一致。
7. `op_kernel` 源逻辑头其余不变；仅 `clang-format -i --style=file` 统一格式（仓库 CI 强制）。

### 关于 `PROCESS_NO_REDUCE_OPT` 编译宏

源仓在 A2/A3（非 A5）分支对 kernel 追加编译选项 `-DPROCESS_NO_REDUCE_OPT`，用于启用 `topk==1` 的双缓冲优化分支。
本次迁移遵循社区 `add_kernel_sources` 模板（参考算子实测）未携带该编译宏，`topk==1` 走 `gather_backward_stable.h` 中
`#else` 的单缓冲分支；两分支计算语义完全等价（`gradx[idx[j]] = grady[j]`），差异仅在流水实现，功能 UT 已覆盖验证。

## 6. 测试设计

- kernel UT（`tests/ut/op_kernel/`，ICPU 仿真）5 例：
  1. bf16 + topk=1 + 多核（`ProcessNoReduce` 路径）
  2. fp16 + topk=1 + 单核 + 列非 32B 对齐（cols=30）
  3. bf16 + topk=2 + 多核（reduce 路径，偶数 topk 走尾巴合并分支）
  4. fp16 + topk=3 + 多核（reduce 路径，奇数 topk 走成对合并分支）
  5. fp32 + topk=1 + 多核
  - `idx` 取 `(h*5+1)%M`（M∈{12,16} 时与 M 互素，保证为排列）；`grady` 第 h 行元素全取 `h+1`（小整数在 fp16/bf16 精确可表示）。
  - golden：`gradx[idx[h]/topk] += grady[h]`，以 float 累加后按目标 dtype 编码，与 kernel 输出逐元素按位比较。
  - tiling 各字段按 host `TilingFunc` 公式手工填充，`workspace` 按 tiling 需求（系统区 + `M*sizeof(int32)`）分配。
- infershape UT（`tests/ut/op_host/`）2 例：输出 shape（`[8,16]`→topk=2→`[4,16]`）、输出 dtype（与 `grady` 一致）。

## 7. 验证结果

环境：CANN 8.5.0，Atlas 910B2C（ascend910b）。

| 命令 | 结果 |
| --- | --- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_gather_backward -j8` | Build binary success（tilingKey 0/1/2 三个 kernel 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_gather_backward -j8` | Build package success，生成 `mlp_gather_backward_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_gather_backward -j8` | `Summary: total=5, pass=5, fail=0, timeout=0` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_gather_backward -j8` | `[  PASSED  ] 2 tests` |

### 环境备注

- `build.sh` 自检需要 `pigz` 与 `dos2unix`，本机缺失且 yum 不可用，已用等价 shim 放置
  `/usr/local/bin/{pigz,dos2unix}` 满足自检（pigz 仅包装 gzip、dos2unix 用 sed 去 CR，不影响源码）。
- `-u`（全量 UT）会因仓库公共测试 `tests/ut/op_graph/test_op_graph_main.cpp` 与本地 CANN 8.5.0
  `register_custom_pass.h` 不兼容而编译失败（`no declaration matches CustomPassContext::GetPassName`），
  该问题与本次迁移算子无关，故以 `-u --opkernel` 与 `-u --ophost` 的结果为准。

## 8. 提交内容

分支 `mlp_gather_backward`：

- 迁移代码：commit `feat(index): 新增 MlpGatherBackward 算子（带 topk 聚合的 gather 反向）`，仅包含
  `experimental/index/mlp_gather_backward/` 目录（迁移代码 + `README.md` + 本报告）。
- 未提交：`build/`、`build_out/`、`.cannbot/`。
