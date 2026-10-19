# MlpSplitDim0Concat 迁移报告

## 1. 概述与提交信息

| 项 | 内容 |
| :-- | :-- |
| 源路径 | `/home/bailiang/mt_ops_all/training/mlp_split_concat`（内部仓，集合目录含 dim0/dim1 两个算子）|
| 目标路径 | `experimental/control/mlp_split_dim0_concat`（社区仓 `control` 类别）|
| OpType | `MlpSplitDim0Concat` |
| 参考模板 | `experimental/control/sleep`、`experimental/index/npu_scatter_add_bwd` |
| 支持芯片 | ascend910b、ascend910_93（显式 `AddConfig`，不含 ascend950）|
| 分支 | `mlp_split_concat` |
| commit | `feat(control): 新增 MlpSplitDim0Concat / MlpSplitDim1Concat 算子（split 后 concat 融合）` |

> 社区约定一个目录只注册一个 OpType，因此源集合目录按 OpType 拆为两个独立目录：
> `mlp_split_dim0_concat`（本报告）与 `mlp_split_dim1_concat`。

## 2. 源算子画像

| 项 | 内容 |
| :-- | :-- |
| 输入 | `input` [R, C]，BF16/FLOAT16 |
| 输出 | `out` [R / splitNum, C * splitNum]，同输入 dtype |
| 属性 | `splitNum`（2/4/8）、`splitDim`（必须为 0），均为 Int（底层 int64_t）|
| tilingKey | 0 = BF16，1 = FP16 |
| 算法 | 按 `splitNum` 将核分成若干组（`coreNumOneGroup = coreNum / splitNum`），每组负责输入的一段行区，按行切分核内任务；UB↔GM 使用 `DataCopyPad`，输出按 `group_id * inputCols` 列偏移写入拼接位置 |

## 3. 目标目录结构

```
experimental/control/mlp_split_dim0_concat/
├── CMakeLists.txt                       # add_modules_sources(OPTYPE mlp_split_dim0_concat ACLNNTYPE aclnn)
├── README.md
├── MIGRATION_REPORT.md
├── op_host/
│   ├── mlp_split_dim0_concat_def.cpp
│   ├── mlp_split_dim0_concat_infershape.cpp
│   └── arch22/
│       ├── mlp_split_dim0_concat_tiling.h
│       └── mlp_split_dim0_concat_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93 AUTO_SYNC false)
│   ├── mlp_split_dim0_concat.cpp
│   └── mlp_split_dim0_concat.h
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/{CMakeLists.txt,test_mlp_split_dim0_concat_infershape.cpp}
        └── op_kernel/{CMakeLists.txt,mlp_split_dim0_concat_tiling_def.h,test_mlp_split_dim0_concat.cpp}
```

kernel 二进制按目录名解析 OpType 并登记，`build/binary/ascend910b/bin/ascend910b/mlp_split_dim0_concat/`
下生成真实 kernel 二进制。

## 4. 源码保持情况

| 文件 | 改动范围 |
| :-- | :-- |
| `op_kernel/mlp_split_dim0_concat.cpp` | 逻辑与源仓完全一致（tilingKey 0/1 分支、模板实例化、入口签名）；仅新增 LICENSE 头 |
| `op_kernel/mlp_split_dim0_concat.h` | 逻辑一致；新增 LICENSE 头、`kernel_tiling/kernel_tiling.h` 引入；沿用源 include guard |
| `op_host/arch22/mlp_split_dim0_concat_tiling.cpp` | 由源 TilingFunc 迁移，计算逻辑不变；内部头适配见第 5 节 |
| `op_host/arch22/mlp_split_dim0_concat_tiling.h` | 字段名/顺序与源完全一致；新增 LICENSE 与 include guard |
| `op_host/mlp_split_dim0_concat_def.cpp` | 由源 OpDef 段拆分，输入/输出/属性声明与源一致 |
| `op_host/mlp_split_dim0_concat_infershape.cpp` | 新增 InferShape/InferDataType（源无此文件）|

## 5. 必要适配清单

1. **目录拆分**：源集合目录拆为每 OpType 一个独立目录，满足社区“一目录一 OpType”约定。
2. **拆 def / tiling**：`_def.cpp` 仅保留 `OpDef` + `OP_ADD`；`TilingFunc` 移入 `op_host/arch22/`，
   def 中不再调用 `SetTiling`，改为在 tiling 文件结尾使用 `IMPL_OP_OPTILING(MlpSplitDim0Concat).Tiling(TilingFunc);`。
3. **多芯片宏**：源用 `A2_COMPATIBLE/A3_COMPATIBLE/A5_COMPATIBLE` 守卫，这些宏在 ops-nn 未定义。
   改为显式 `this->AICore().AddConfig("ascend910b"/"ascend910_93", aicoreConfig);`，去除 ascend950。
4. **aclnn 配置**：源 `ExtendCfgInfo("aclnnSupport.value", "aclnn_only")` 删除，
   CMake 采用 `ACLNNTYPE aclnn`，aclnn 两段式接口由 opbuild 根据 OpDef 自动生成；其余 `ExtendCfgInfo` 保留。
5. **内部头替换**：`ops_log.h`/`utils.h` → `log/log.h`；`OPS_LOGE(node, ...)` → `OP_LOGE(context, ...)`；
   因源未实际调用 `CeilDiv`/`GetSizeByDataType`，以本地 `CeilDiv` 模板替换原地 `(x+y-1)/y`，
   `GetSizeByDataType` 以常量 `sizeof(uint16_t)`（bf16/fp16 均 2 字节）等价值替代。
6. **属性类型**：源以 `GetAttrPointer<int>` 读属性，统一改为 `GetAttrPointer<int64_t>`（GE Int 底层为 int64_t），
   并补全 `OP_LOGE` 的格式化占位符。
7. **新增 infershape**：输出 `[input.dim(0) / splitNum, input.dim(1) * splitNum]`，输出 dtype 与输入一致。
8. **格式**：全部新增 C++ 文件 `clang-format --style=file` 处理后 0 diff。

## 6. 测试设计

### 6.1 op_host UT（shape/dtype 推导）

`tests/ut/op_host/test_mlp_split_dim0_concat_infershape.cpp`：

| 用例 | 覆盖 |
| :-- | :-- |
| `mlp_split_dim0_concat_infer_shape` | 输入 [8,16]、splitNum=2 → 输出 [4,32] |
| `mlp_split_dim0_concat_infer_dtype` | 输出 dtype 与输入一致（FP16 → FP16）|

### 6.2 op_kernel UT（ICPU 仿真）

`tests/ut/op_kernel/test_mlp_split_dim0_concat.cpp`，输入元素取 `(index % 97)`（fp16/bf16 均可精确表示），
golden 严格按 `out[i][j*C+k] = input[j*outRows+i][k]` 逐元素比对：

| 用例 | tilingKey | 参数 |
| :-- | :-- | :-- |
| bf16 多核 | 0 | R=8, C=16, N=2, core=4 |
| fp16 多核 | 1 | R=8, C=16, N=2, core=4 |
| bf16 列非 32B 对齐 | 0 | R=8, C=15, N=4, core=4（inColsAligned=16）|
| fp16 splitNum=8 | 1 | R=16, C=32, N=8, core=8 |

## 7. 验证结果

环境：CANN 8.5.0，ascend910b；`/usr/local/bin` 下存在等价 `pigz`/`dos2unix` shim。

| 命令 | 结果 |
| :-- | :-- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_split_dim0_concat -j8` | `[SUCCESS] Build binary success!`，生成 `build/binary/ascend910b/bin/ascend910b/mlp_split_dim0_concat/` 真实 kernel 二进制（2 个 tilingKey 各 1 个 `.o`）|
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_split_dim0_concat -j8` | `[SUCCESS] Build package success!`，生成 `mlp_split_dim0_concat_proto.h` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_split_dim0_concat -j8` | `[ PASSED ] 2 tests` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_split_dim0_concat -j8` | `Summary: total=4, pass=4, fail=0, timeout=0` |

> 全量 `-u` 可能因仓库公共 op_graph UT 与本地 CANN 版本不兼容而失败，与本次迁移算子无关。

## 8. 提交内容

- 分支：`mlp_split_concat`
- commit：`feat(control): 新增 MlpSplitDim0Concat / MlpSplitDim1Concat 算子（split 后 concat 融合）`
- 提交文件：本目录全部源码、CMake、tests、README、本报告（与 dim1 目录同一提交）。
- 未提交：`build/`、`build_out/`、`.cannbot/` 等构建/工具产物。
