# MIGRATION_REPORT - MlpCrossEntropy

## 1. 概述与提交信息

| 项 | 内容 |
| -- | ---- |
| 源路径 | `mt_ops_all/training/mlp_chunk_output_layer/op_host/mlp_cross_entropy` |
| 目标路径 | `experimental/loss/mlp_cross_entropy` |
| 类别 | `loss` |
| OpType | `MlpCrossEntropy` |
| 参考模板 | `experimental/index/npu_scatter_add_bwd`（op_host 组织）、`experimental/matmul/fused_patch_mlp`（Cube/infershape/UT 组织） |
| 支持芯片 | ascend910b、ascend910_93（已丢弃 ascend950 / a5 分支） |
| 分支 | `mlp_chunk_output_layer` |

## 2. 源算子画像

- 输入：logits(3 维，[chunk, bs, vocab_split]); target(1 维，[bs])
- 输出：loss(1 维，[bs]); grad(3 维，[chunk, bs, vocab_split])
- 属性：split_num:int, bs:int, vocab_split_size:int, use_online_softmax:bool
- 计算：loss = -log(softmax(logits)[target])；grad = softmax(logits) - onehot(target)。
- 实现：纯 AIV 向量算子：3-pass 或 online softmax，逐 bs 计算 loss 与 grad；tilingKey 编码 dtype 与 online 模式。（本次不提供 ICPU kernel UT）

## 3. 目标目录结构

```
experimental/loss/mlp_cross_entropy/
├── CMakeLists.txt
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_cross_entropy_def.cpp
│   ├── mlp_cross_entropy_infershape.cpp
│   └── arch22/
│       ├── mlp_cross_entropy_tiling.h
│       └── mlp_cross_entropy_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── mlp_cross_entropy.cpp
│   └── <kernel/utility headers>
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/CMakeLists.txt
        │   └── test_mlp_cross_entropy_infershape.cpp
        └── op_kernel/CMakeLists.txt
```

## 4. 源码保持情况

- `op_kernel/*.cpp`、`op_kernel/*.h`（含算子专属头）：**计算逻辑零改动**，仅新增
  LICENSE 头、保留/补齐 include guard、`kernel_tiling/kernel_tiling.h` 引入；共享 `mlp_chunk_output_layer_utils.h`
  已收敛至 `common/inc/op_kernel/`，由公共 inc 路径 `../inc/` 引用。
- `op_host/arch22/mlp_cross_entropy_tiling.h`（源 `*_tiling.h` + `*_tiling_st.h`/`*_tiling_strategy.h`）：tiling 计算逻辑保持不变，
  仅将 mt 内部依赖替换为 ops-nn 等价物（见第 5 节）。
- 源 OpDef 与 InferShape 拆分为 `mlp_cross_entropy_def.cpp` 与 `mlp_cross_entropy_infershape.cpp`。

## 5. 必要适配清单

1. **拆分 OpDef 与 TilingFunc**：源将二者写在同一 `.cpp`。迁移后 `mlp_cross_entropy_def.cpp` 只保留 `OP_ADD(MlpCrossEntropy)`，
   TilingFunc 迁入 `op_host/arch22/mlp_cross_entropy_tiling.cpp` 并以 `IMPL_OP_OPTILING(MlpCrossEntropy).Tiling(...)` 注册。
2. **多芯片宏改显式 AddConfig**：源用 `#ifdef A2_COMPATIBLE/A3_COMPATIBLE/A5_COMPATIBLE` 守卫，本仓未定义。
   改为 `this->AICore().AddConfig("ascend910b", aicoreConfig); AddConfig("ascend910_93", aicoreConfig);`
   并删除 ascend950 分支与 `aclnn_only`。
3. **替换 mt 内部头**：删除 `mlp_chunk_output_layer_st_utils.h`（`OP_LOGE` 的 printf 版宏与 `mlp_utils` 命名空间），
   改为 `#include "log/log.h"` 使用 ops-nn `OP_LOGE`，并在 `namespace optiling` 内定义本地 `ceil_div`/`round_up` 模板。
4. **dtype 字节数**：`ge::GetSizeByDataType(X)` → `((X)==DT_BF16||(X)==DT_FLOAT16 ? 2 : 4)`。
5. **新增 infershape**：源 infershape 缺省或与实际契约不符，按各算子输入/输出契约重新实现（见第 6 节）。
6. **CMake**：算子根 `add_modules_sources(... OPTYPE mlp_cross_entropy ACLNNTYPE aclnn_exclude COMPUTE_UNIT ascend910b ascend910_93 TILING_DIR arch22 arch22 DISABLE_IN_OPP TRUE)`；
   `op_kernel/CMakeLists.txt` 使用 `add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93 AUTO_SYNC false)`。

## 6. 测试设计

- **op_host infershape/dtype UT**：`test_mlp_cross_entropy_infershape.cpp` 构造 1 组形状与 1 组 dtype，校验输出形状/数据类型。
- **kernel UT（ICPU）**：未提供 ICPU kernel UT。该 kernel 依赖 `AscendC::SimpleSoftMax` 与 host 侧生成的 `SoftMaxTiling`，而 ICPU kernel UT 目标不链接 tiling_api，无法在测试内构造合法 softmax tiling；已在 `tests/ut/op_host` 提供可运行的 infershape/dtype UT 作为该算子的测试。

## 7. 验证结果

| 命令 | 结果 |
| ---- | ---- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_cross_entropy` | Build binary success（生成 `build/binary/ascend910b/bin/ascend910b/mlp_cross_entropy/` 下 kernel 二进制） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_cross_entropy` | Build package success |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_cross_entropy` | PASSED 2 tests |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_cross_entropy` | （无 ICPU kernel UT；`-u --ophost` 通过） |

环境备注：本机 CANN 8.5.0；`pigz`/`dos2unix` 使用 `/usr/local/bin` 下的等价 shim。全量 `-u` 可能因仓库公共
op_graph UT 与本地 CANN 版本不兼容而失败，与本次迁移算子无关。

## 8. 提交内容

- 分支：`mlp_chunk_output_layer`
- 目录：`experimental/loss/mlp_cross_entropy`
- 未提交项：`build/`、`build_out/`、`.cannbot/`（已排除）
