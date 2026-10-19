# MlpMuonAcc 开源迁移报告

## 1. 概述

将美团内部算子仓 `mt_ops_all/training/mlp_muon_acc`（Muon 优化器加速度状态融合更新，Standard/Lite
两种模式 × fp32/bf16）迁移到昇腾社区 `ops-nn` 仓，落地于 `experimental/optim/mlp_muon_acc`，在
**保持 kernel 与 tiling 计算逻辑不变**的前提下，使其满足社区算子目录规范、通过编译与单元测试。

| 项 | 内容 |
| --- | --- |
| 源算子 | `mt_ops_all/training/mlp_muon_acc` |
| 目标路径 | `ops-nn/experimental/optim/mlp_muon_acc` |
| 归类 | `experimental/optim`（优化器类算子） |
| 参考模板 | `experimental/optim/adam_apply_one`（no-op_api、kernel UT）、`experimental/index/npu_scatter_add_bwd` 与 `experimental/index/mlp_embedding_grad`（目录/tests/CMake 布局） |
| 算子名 | 目录 `mlp_muon_acc` / OpDef `MlpMuonAcc` / kernel 入口 `mlp_muon_acc` |
| 支持芯片 | ascend910b、ascend910_93 |
| 分支 | `mlp_muon_acc` |
| 提交 | 分支 `mlp_muon_acc` HEAD：feat(optim): 新增 MlpMuonAcc 算子（Muon 优化器加速度状态融合更新） |

## 2. 源算子画像

- 输入：`param`(fp32/bf16)、`update`(fp32/bf16)、`exp_update_diff`(状态；fp32=Standard / bf16=Lite)
- 输出：`param_out`(dtype 同 `param`)；**注意源 kernel 实际原地更新 `param` 缓冲，`param_out` 入参未被使用**
- 属性：`beta_accel`、`alpha_accel`、`adjusted_lr`、`wd_factor`、`adaptive_scale`（float）与
  `use_lite_optimizer`（int）
- tilingKey = `use_lite_optimizer + (paramIsBf16 ? 2 : 0)`，kernel 运行时 `TILING_KEY_IS` 四分支：
  - 0 = Standard fp32　1 = Lite fp32-param　2 = Standard bf16　3 = Lite bf16-param
- 算法（流式，单状态 `s = exp_update_diff`）：
  `a = s + (1-β)u; modified = u + α·a; param = wd·param − lr·modified; s = β·a − (1-β)u`
- 源结构：OpDef 与 TilingFunc 合写在 `op_host/mlp_muon_acc.cpp`；kernel 为
  `extern "C" __global__ __aicore__` 单入口 + 运行时 tilingKey 分支；`op_kernel/mlp_muon_acc.h`
  以 `MlpMuonAccOp<T>`（Standard）与 `MlpMuonAccLiteOp<T>`（Lite）两个模板类实现，UB 双缓冲 ping-pong 流水。

## 3. 目标目录结构

```
experimental/optim/mlp_muon_acc/
├── CMakeLists.txt                                   # add_modules_sources(OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR)
├── README.md                                        # 算子说明
├── MIGRATION_REPORT.md                              # 本报告
├── op_host/
│   ├── mlp_muon_acc_def.cpp                         # OpDef（由源 .cpp 拆分，显式 AddConfig）
│   ├── mlp_muon_acc_infershape.cpp                  # 新增 InferShape + InferDataType
│   └── arch22/
│       ├── mlp_muon_acc_tiling.h                    # 源 tiling.h（加 LICENSE/include guard，仅保留 Muon）
│       └── mlp_muon_acc_tiling.cpp                  # 源 TilingFunc（改 IMPL_OP_OPTILING）
├── op_kernel/
│   ├── CMakeLists.txt                               # add_kernel_sources(ascend910b ascend910_93)
│   ├── mlp_muon_acc.cpp                             # 源 kernel 入口（仅加 LICENSE）
│   └── mlp_muon_acc.h                               # 源 kernel 实现（加 LICENSE/guard + kernel_tiling 引入）
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_muon_acc_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt                       # AddOpTestCase(mlp_muon_acc "ascend910B1" "")
            ├── mlp_muon_acc_tiling_def.h            # 独立镜像 tiling 结构 + GET_TILING_DATA
            └── test_mlp_muon_acc.cpp                # ICPU 功能测试
```

## 4. 源码保持情况

| 文件 | 改动 |
| --- | --- |
| `op_kernel/mlp_muon_acc.cpp` | **逻辑零改动**，仅新增 LICENSE 头（`extern "C"` 之后逐字节一致） |
| `op_kernel/mlp_muon_acc.h` | **逻辑零改动**：仅新增 LICENSE 头、`#include "kernel_tiling/kernel_tiling.h"`；保留源 include guard。函数体与源逐字节一致（仅 clang-format 空白/换行差异） |
| `op_host/arch22/mlp_muon_acc_tiling.h` | 仅保留 `MlpMuonAccTilingData`（删除同文件的 `MlpAdamwAccTilingData`），字段顺序/类型与源完全一致，加 LICENSE 与 include guard |
| `op_host/arch22/mlp_muon_acc_tiling.cpp` | TilingFunc 主体保持不变，仅做第 5 节所列必要适配 |

> 源目录中 `mlp_adamw_acc` 与 `mlp_muon_acc` 同目录共享；本次仅迁移 `mlp_muon_acc`，未引入 AdamW 相关文件。

## 5. 必要适配（迁移所需、不影响计算语义）

1. **拆分源单文件**：OpDef 段 → `op_host/mlp_muon_acc_def.cpp`；TilingFunc → `op_host/arch22/mlp_muon_acc_tiling.cpp`，
   结尾改为 `IMPL_OP_OPTILING(MlpMuonAcc).Tiling(MlpMuonAccTilingFunc);`，并置于 `namespace optiling`。
2. **芯片配置**：源 `#ifdef A3_COMPATIBLE`/`A5_COMPATIBLE` 守卫在 ops-nn 未定义，改为显式
   `this->AICore().AddConfig("ascend910b"/"ascend910_93", aicoreConfig);`；按要求删除 `ascend950`/A5 分支。
3. 删除 `ExtendCfgInfo("aclnnSupport.value","aclnn_only")`，改用 `ACLNNTYPE aclnn`，aclnn 两段式接口由 opbuild 根据 OpDef 自动生成。
4. **内部头替换**：删除 mt 内部头 `ops_log.h`；引入 ops-nn 的 `log/log.h`、`register/op_impl_registry.h`、
   `tiling/platform/platform_ascendc.h`。源 TilingFunc 未实际调用日志宏，故无 `OPS_LOGE`→`OP_LOGE` 替换点；
   源未使用 `utils.h`/`CeilDiv`/`GetSizeByDataType`，无需等价替换。
5. **属性类型**：`use_lite_optimizer` 声明为 GE `Int`（底层 int64），读取由源 `GetAttrPointer<int>` 改为
   `GetAttrPointer<int64_t>`；其余 5 个 float 属性声明为 Float，读取方式不变。
6. **新增 infershape**：`param_out` 形状与 `param` 一致；输出 dtype 与 `param` 一致
   （`IMPL_OP_INFERSHAPE(MlpMuonAcc).InferShape(...).InferDataType(...)`）。
7. **kernel 头**：`op_kernel/mlp_muon_acc.h` 增加 `#include "kernel_tiling/kernel_tiling.h"`，补 LICENSE。
8. **格式**：全部新 `.cpp/.h` 经 `clang-format -i --style=file`，实测 `clang-format | diff` 均为 0；
   op_kernel 文件仅发生可接受的空白/换行格式化，逻辑不变（用 `diff -w` 校验为纯格式差异）。

## 6. 测试设计

### kernel UT（`tests/ut/op_kernel/`，ICPU 仿真）

- 标量统一取 2 的幂（β=1−β=α=0.5 或 α/β=0.25 等），输入取小整数，保证所有中间结果为 dyadic 有理数、
  在 fp32/bf16 下均可精确表示，从而使 golden 与 kernel 逐位一致、与 `Cast` 舍入模式无关。
- golden 严格复刻 kernel 的运算顺序与 bf16 量化点（Lite 路径逐步复现 `Cast(CAST_RINT)`→`Cast(CAST_NONE)`）。
- 输出读取：由于源 kernel 原地更新 `param`，参数结果从 `param` 缓冲读取，状态从 `exp_update_diff` 缓冲读取。
- 用例（7 例）：
  1. tilingKey 0（Standard fp32）+ 多核
  2. tilingKey 2（Standard bf16，state fp32）+ 多核
  3. tilingKey 1（Lite fp32-param，state bf16）+ 多核
  4. tilingKey 3（Lite bf16-param，state bf16）+ 多核
  5. tilingKey 0 + 单核 + 多 tile（N=12000 > TILE=5632，覆盖 ping-pong 流水）
  6. tilingKey 0 + 单核 + 尾部非 32B 对齐（N=20，覆盖 `DataCopyPad` 补 0 路径）
  7. tilingKey 0 + 多核 + 元素数非整除（N=48、5 核，覆盖核间切分与空核早退）

### host UT（`tests/ut/op_host/`）

- 3 例：`InferShape` 输出形状 = `param` 形状；`InferDataType` 在 fp32 / bf16 下输出 dtype 与 `param` 一致。

## 7. 验证结果

环境：CANN（本机自带版本），Atlas 910B2C（ascend910b），clang-format 18.1.8。

| 命令 | 结果 |
| --- | --- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_muon_acc -j8` | `Build binary success!`（tilingKey 0/1/2/3 四个 kernel 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_muon_acc -j8` | `Build package success!`，生成 `mlp_muon_acc_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_muon_acc -j8` | `Summary: total=7, pass=7, fail=0, timeout=0` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_muon_acc -j8` | `[  PASSED  ] 3 tests` |

### 环境备注

- `build.sh` 自检需要 `pigz` 与 `dos2unix`，本机缺失，已用等价 shim 放置 `/usr/local/bin/{pigz,dos2unix}`
  满足自检（pigz 仅包装 gzip、dos2unix 用 sed 去 CR，不影响源码）。
- 按任务说明，全量 `-u` 可能因仓库公共 op_graph UT 与本地 CANN 版本不兼容而失败，与本次迁移无关；
  以 `-u --opkernel` 与 `-u --ophost` 的定向结果为准。

## 8. 提交内容

分支 `mlp_muon_acc`：

- 迁移代码与文档：`experimental/optim/mlp_muon_acc/` 下全部 17 个文件（含 README.md、MIGRATION_REPORT.md）。
- commit：分支 `mlp_muon_acc` HEAD，`feat(optim): 新增 MlpMuonAcc 算子（Muon 优化器加速度状态融合更新）`。
- 未提交：`build/`、`build_out/`、`.cannbot/`。
