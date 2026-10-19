# MlpEmbeddingGrad 开源迁移报告

## 1. 概述

将美团内部算子仓 `mt_ops_all/training/mlp_embedding_grad`（Embedding 反向，按已排序 id 对上游
梯度做 scatter-add）迁移到昇腾社区 `ops-nn` 仓，落地于 `experimental/index/mlp_embedding_grad`，
在**保持 kernel 与 tiling 计算逻辑不变**的前提下，使其满足社区算子目录规范、通过编译与单元测试。

| 项 | 内容 |
| --- | --- |
| 源算子 | `mt_ops_all/training/mlp_embedding_grad` |
| 目标路径 | `ops-nn/experimental/index/mlp_embedding_grad` |
| 归类 | `experimental/index`（与 `embedding_dense_grad`、`npu_scatter_add_bwd` 语义同类） |
| 参考模板 | `experimental/index/npu_scatter_add_bwd` |
| 算子名 | 目录 `mlp_embedding_grad` / OpDef `MlpEmbeddingGrad` / kernel 入口 `mlp_embedding_grad` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_embedding_grad` |
| 提交 | `2ac0ed347` feat(index): 新增 MlpEmbeddingGrad 算子（Embedding 反向稀疏词表梯度累加） |

## 2. 源算子画像

- 输入：`sortedIndex`(int32, [M])、`indice`(int32, [M])、`gradIn`(bf16/fp16, [M, D])
- 输出：`gradOut`(bf16/fp16, [numWeights, D])
- 属性：`numWeights`(int)、`optZero`(int)
- tilingKey：0=bf16、1=fp16（kernel 运行时 `TILING_KEY_IS` 分支）
- 算法：按 unique id 聚合 `gradIn`，累加写回 `gradOut`；对 token id=0 提供可选优化路径
  （`optZero`，需 id 0 存在且其数量 ≥ 参与计算的 vector 核数）
- 源结构：OpDef 与 TilingFunc 合写在 `op_host/mlp_embedding_grad.cpp`；kernel 为
  `extern "C" __global__ __aicore__` 单入口 + 运行时 tilingKey 分支。

## 3. 目标目录结构

```
experimental/index/mlp_embedding_grad/
├── CMakeLists.txt                                   # add_modules_sources(OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR)
├── README.md                                        # 算子说明
├── op_host/
│   ├── mlp_embedding_grad_def.cpp                   # OpDef（由源 .cpp 拆分，显式 AddConfig）
│   ├── mlp_embedding_grad_infershape.cpp            # 新增 InferShape + InferDataType
│   └── arch22/
│       ├── mlp_embedding_grad_tiling.h              # 源 tiling.h（加 include guard）
│       └── mlp_embedding_grad_tiling.cpp            # 源 TilingFunc（改 IMPL_OP_OPTILING）
├── op_kernel/
│   ├── CMakeLists.txt                               # add_kernel_sources(ascend910b ascend910_93)
│   ├── mlp_embedding_grad.cpp                       # 源 kernel 入口（仅加 LICENSE）
│   └── mlp_embedding_grad.h                         # 源 kernel 实现（加 guard + kernel_tiling 引入）
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_embedding_grad_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt                       # AddOpTestCase(mlp_embedding_grad "ascend910B1" "")
            ├── mlp_embedding_grad_tiling_def.h      # 独立镜像 tiling 结构 + GET_TILING_DATA
            └── test_mlp_embedding_grad.cpp          # ICPU 功能测试
```

## 4. 源码保持情况

| 文件 | 改动 |
| --- | --- |
| `op_kernel/mlp_embedding_grad.cpp` | **逻辑零改动**，仅新增 LICENSE 头 |
| `op_kernel/mlp_embedding_grad.h` | **逻辑零改动**，仅加 LICENSE、include guard、`kernel_tiling/kernel_tiling.h`，去掉重复 `#include` |
| `op_host/arch22/mlp_embedding_grad_tiling.h` | 字段与源完全一致，仅加 LICENSE 与 include guard |
| `op_host/arch22/mlp_embedding_grad_tiling.cpp` | TilingFunc 主体保持不变，仅做下列"必要适配" |

## 5. 必要适配（迁移所需、不影响计算语义）

1. 拆分源单文件：OpDef 段 → `_def.cpp`；TilingFunc → `arch22/_tiling.cpp`，结尾改为
   `IMPL_OP_OPTILING(MlpEmbeddingGrad).Tiling(TilingFunc);`，并置于 `namespace optiling`。
2. 芯片配置：源 `#ifdef A2/A3/A5_COMPATIBLE` 守卫在 ops-nn 未定义，改为显式
   `this->AICore().AddConfig("ascend910b"/"ascend910_93", aicoreConfig);`。
3. 删除 `ExtendCfgInfo("aclnnSupport.value","aclnn_only")`，改用 `ACLNNTYPE aclnn`，aclnn 两段式接口由 opbuild 根据 OpDef 自动生成（无需手写 op_api）。
4. 内部头替换：`OPS_LOGE`→`OP_LOGE`（`log/log.h`）；`utils.h` 的 `CeilDiv`→本地模板函数；
   `GetSizeByDataType`→`(DT_BF16||DT_FLOAT16)?2:4`。
5. 属性读取：`GetAttrPointer<int>`→`GetAttrPointer<int64_t>`（GE Int 属性底层为 int64）。
6. 新增 infershape：输出 shape `[numWeights, gradIn.dim(1)]`，输出 dtype 与 `gradIn` 一致。
7. clang-format 统一格式（仓库 CI 强制，参考算子实测 0 diff）。

## 6. 测试设计

- kernel UT（`tests/ut/op_kernel/`，ICPU 仿真）4 例：
  1. bf16 + optZero=1 + 多核（覆盖 token id=0 特殊路径）
  2. fp16 + optZero=0 + 多核（id=0 走通用路径）
  3. fp16 + optZero=1 + 单核 + 列非 32B 对齐（cols=5）
  4. bf16 + optZero=0 + 单核
  构造 `indice` 为恒等映射、`gradIn` 第 j 行取常量 j+1，golden 按相同 id 行累加精确比对。
- infershape UT（`tests/ut/op_host/`）2 例：输出 shape、输出 dtype。

## 7. 验证结果

环境：CANN 8.5.0，Atlas 910B2C（ascend910b）。

| 命令 | 结果 |
| --- | --- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_embedding_grad` | Build binary success（tilingKey 0/1 两个 kernel 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_embedding_grad` | Build package success，生成 `mlp_embedding_grad_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_embedding_grad` | `Summary: total=4, pass=4, fail=0` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_embedding_grad` | `[  PASSED  ] 2 tests` |

### 环境备注

- `build.sh` 自检需要 `pigz` 与 `dos2unix`，本机缺失且 yum 不可用，已用等价 shim 放置
  `/usr/local/bin/{pigz,dos2unix}` 满足自检（pigz 仅包装 gzip、dos2unix 用 sed 去 CR，不影响源码）。
- `-u`（全量 UT）会因仓库公共测试 `tests/ut/op_graph/test_op_graph_main.cpp` 与本地 CANN 8.5.0
  `register_custom_pass.h` 不兼容而编译失败（`no declaration matches CustomPassContext::GetPassName`），
  该问题与本次迁移算子无关。

## 8. 提交内容

分支 `mlp_embedding_grad`：

- 迁移代码：commit `2ac0ed347`（feat(index): 新增 MlpEmbeddingGrad 算子），16 个文件、+1456 行，
  仅包含 `experimental/index/mlp_embedding_grad/` 目录。
- 迁移报告：本文件 `MIGRATION_REPORT.md`，随 `docs(index): 新增 MlpEmbeddingGrad 迁移报告` 提交。
- 未提交：`build/`、`build_out/`、`.cannbot/`。
