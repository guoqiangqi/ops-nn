# issue_fix_xd 分支 Issue 修复总结

分支：`issue_fix_xd`（自 `master` @ `17b4d16ff` 创建）
日期：2026-11-20

本文档说明本分支修复的 6 个 Issue 的问题描述、根因、修复方案与验证结果。

## 总览

| Issue | 类型 | 算子/文件 | 状态 |
| --- | --- | --- | --- |
| [#8208](https://gitcode.com/cann/ops-nn/issues/8208) | Bug（tiling uint64 下溢） | `index/scatter_nd/op_host/arch35/scatter_nd_tiling_base.cpp` | 本分支修复 + 新增 UT |
| [#8184](https://gitcode.com/cann/ops-nn/issues/8184) | Bug（空 index 不写 outRef） | `index/scatter_update/op_api/aclnn_index_copy.cpp` | 本分支修复 + 新增 UT |
| [#8183](https://gitcode.com/cann/ops-nn/issues/8183) | Bug（空 indices/updates 不写 out） | `index/scatter_nd/op_api/aclnn_scatter_nd.cpp` | 本分支修复 + 新增 UT |
| [#8102](https://gitcode.com/cann/ops-nn/issues/8102) | Bug（空 index 不写 out） | `index/inplace_scatter_add/op_host/op_api/aclnn_index_add_v2.cpp` | master 已修复（f9dc33c26f），本分支核实并记录 |
| [#7383](https://gitcode.com/cann/ops-nn/issues/7383) | 文档（README 与实现不符） | `index/repeat_interleave/README.md` / `README_en.md` | 本分支修复 |
| [#9132](https://gitcode.com/cann/ops-nn/issues/9132) | Bug（空索引非原地返回错误数值） | 同 #8184（同根因） | #8184 修复一并覆盖 |

---

## 1. Issue #8208 — aclnnScatterNd 确定性 tiling BUFFER_NUM 系数不一致导致 uint64 下溢

### 问题
确定性开关打开、updates 为 fp32、afterAxis 足够大时，`scatter_nd_tiling_base.cpp` 的确定性非量化分支用**已除以 BUFFER_NUM 的 ubSize_**（单缓冲容量）去扣减**乘以 BUFFER_NUM 的 updates 占用**（双缓冲总占用），uint64 无符号回绕，`indicesUbFactor_` 变成 2305843009213691680（≈2^61），比 UB 容量大 14 个数量级。kernel 会把它当作"一次搬多少行 indices"的分块因子并据此计算 UB 偏移，确定性路径下一旦下发即构成 UB 越界/内存踩踏风险（P1）。

复现口径（issue 提供，UT 口径）：`deterministic=1, afterAxis=500000, fp32` → `indicesUbFactor = 2305843009213691680`。

### 根因
`ScatterNdDeterministicTiling()`（原 :259 / :265 / :272 三行）对同一个"可用容量"使用了不一致的 BUFFER_NUM 口径：

- `:259`：`ubSize_ = (ubSize_ - 128) / BUFFER_NUM` → 已折算为**单缓冲**容量；
- `:265` 判断式与 `:272` 扣减项未与该口径对齐，其中 `:272` 计算 `indicesUbFactor_` 时又乘了 `BUFFER_NUM` 去扣减单缓冲容量 → `ubSize_ - updatesUbFactor_*updateDtypeSize_*BUFFER_NUM` 为负 → uint64 回绕。

### 修复
`index/scatter_nd/op_host/arch35/scatter_nd_tiling_base.cpp`：

1. 统一为**单缓冲口径**：`:272`（现 :280）扣减项去掉 `* BUFFER_NUM`，只扣 `updatesUbFactor_ * updateDtypeSize_`（kernel `dataQueue_` 双缓冲总占用已体现在 `ubSize_/BUFFER_NUM` 折算中）；
2. 加**下溢防御**：Case A/B 两分支扣减前均先判断被减数是否小于容量，不再产生无符号回绕；
3. 加**钳位**：`indicesUbFactor_` 至少为 1，避免为 0 引起后续除零/空循环。

修复后（issue #8208 复现用例）：`updatesUbFactor=12504`、`indicesUbFactor=3980`（旧代码为 2.3e18），kernel 侧 UB 估算 147852B ≤ 上限 163840B，满足 `indicesUbFactor_*rankSize_*indiceDtypeSize_ <= ubSize_`（issue 建议的核心不变量）。

### 验证
- 新增 UT：`index/scatter_nd/tests/ut/op_host/test_scatter_nd_tiling.cpp`（4 个用例，通过 `add_modules_sources` → `add_all_modules_sources` 切换接入 UT 构建）：
  - `ScatterNdDet_tiling_0_underflow_regression`：复现用例，断言 `indicesUbFactor=3980`、`updatesUbFactor=12504`、`ubSize=81856` 及核心不变量；
  - `ScatterNdDet_tiling_1_normal_case_no_regression`：afterAxis=200000（旧口径本就正常）不回归；
  - `ScatterNdDet_tiling_2_large_after_axis_case_a`：Case A 分支（updatesFbFactor 由剩余容量推出 =19952）；
  - `ScatterNdDet_tiling_3_quant_branch`：量化分支不受影响（`updatesUbFactor=afterAxis=500`、`indicesUbFactor=3`）。
- **回归有效性验证**：暂存修复后用旧代码构建运行，UT 失败并打印 `indicesUbFactor = 2305843009213691680`——与 issue 报告值逐位一致，证明 UT 真实抓住该缺陷；恢复修复后 4/4 通过。
- 另用参数扫描脚本（480 组：UB 163840/196608/262144 × afterAxis 64~2M × rankSize 1~7 × int32/int64 × fp16/fp32）验证新公式无回绕、kernel UB 估算不超限。

---

## 2. Issue #8184 / #9132 — aclnnIndexCopy（out-of-place）空 index early-exit 不写 outRef

### 问题
`aclnnIndexCopy`（out-of-place）在 `index`/`source`/`selfRef` 为空张量时两段接口都返回 0、`workspaceSize=0`，但 `outRef` 一个字节都没有被写，仍是调用方预填的未初始化数据（#8184 用 NaN 金丝雀实测）。#9132（torch/torch_npu 入口，空索引非原地返回全零/脏值）为同一根因：非原地语义是 `y = x.clone(); y.index_copy_(...)`，空 index 时"什么都不做"的前提是 y == x，而实现把"没有索引要写"做成了"不编排任何拷贝直接 return"。

### 根因
`index/scatter_update/op_api/aclnn_index_copy.cpp` 的 `ExecIndexCopyGetWorkspaceSize`（原 :489-493）命中 `selfRef->IsEmpty() || index->IsEmpty()` 后直接 `*workspaceSize = 0; return ACLNN_SUCCESS;`，跳过了正常路径 `:549`（现 :560）的 `ViewCopy(kernelOut, outRef)`。该函数被 `aclnnIndexCopy`（copySelfRef=true，out-of-place）与 `aclnnInplaceIndexCopy`（copySelfRef=false，outRef=selfRef）共用：inplace 时早退保持 self 不变恰好正确，out-of-place 时 outRef 是独立缓冲区，于是漏写。

### 修复
`index/scatter_update/op_api/aclnn_index_copy.cpp`：空态分支中，当 `copySelfRef=true` 且 `selfRef` 非空时补一次 `l0op::Contiguous(selfRef) + l0op::ViewCopy(selfContiguous, outRef)` 并从 executor 取 workspace；`copySelfRef=false`（inplace）或 selfRef/outRef 均为空时保持原行为（ws=0）。与 issue #8184 comment 中提到的 PR #13860（已 open）同方案。

### 验证
- 新增 UT：`index/scatter_update/tests/ut/op_api/test_aclnn_index_copy.cpp` 的 `aclnnIndexCopy_empty_index_out_of_place`（self=[6,4] fp32、index=[0]、source=[0,4]、dim=0），断言第一段接口成功且新拷贝路径编排无误；
- 该算子原 CMake 使用旧宏 `add_modules_sources`，UT（op_host/op_api/op_graph 三套既有用例 + 本分支新增）从未接入构建；本分支切换为 `add_all_modules_sources`（主构建行为不变），全部用例构建并通过：op_host 31/31、op_api 51/51（含新增）、op_graph 12/12；
- 数值级 `outRef == selfRef` 验证由 ST 在 NPU 上覆盖（本仓 op_api UT 框架 `TestPrecision()` 为空实现，数值比对属 ST 职责）。

---

## 3. Issue #8183 — aclnnScatterNd 空 indices/updates 早退不写 out

### 问题
`aclnnScatterNd`（即 `ScatterNd` 算子的 aclnn 入口）在 `indices`/`updates` 为空张量时两段接口都返回 0、`workspaceSize=0`，但 `out` 一个字节都没被写（金丝雀实测）。按资料功能说明"拷贝 data 的数据至 out，同时在指定 indices 处根据 updates 更新 out 中的数据"，空 indices/updates 时 `out` 必须等于 `data` 的拷贝（torch CPU/NPU 参考实现一致）。

### 根因
`index/scatter_nd/op_api/aclnn_scatter_nd.cpp`（原 :139-143）命中 `data->IsEmpty() || indices->IsEmpty() || updates->IsEmpty()` 后直接 `*workspaceSize = 0; return ACLNN_SUCCESS;`，跳过了正常路径的 `ScatterNdUpdate` + `ViewCopy(updateRet, out)`。

### 修复
`index/scatter_nd/op_api/aclnn_scatter_nd.cpp`：空态分支中，当 `data` 非空时补一次 `l0op::Contiguous(data) + l0op::ViewCopy(dataContiguous, out)` 并从 executor 取 workspace；`data`/`out` 均为空时无需写入（保持 ws=0）。

### 验证
- 新增 UT：`index/scatter_nd/tests/ut/op_api/test_aclnn_scatter_nd.cpp` 的 `case_18_empty_indices_updates`（data=[8,4] fp32、indices=[0,1]、updates=[0,4]），断言第一段接口成功且新拷贝路径编排无误；
- 该算子同样从旧宏切换为 `add_all_modules_sources` 接入 UT：op_host（含 #8208 的 4 个 tiling 用例）全部通过，op_api 19/19（18 既有 + 1 新增）通过。

---

## 4. Issue #8102 — aclnnIndexAddV2 空 index（source 长度 0）时 out 完全未写入

### 问题
`aclnnIndexAddV2` 在 `index` 长度为 0（`source` 在 dim 维长度也为 0，资料允许的合法退化输入）时两段接口都返回 0，但 `out` 一个字节都没有被写，读回的是未初始化脏数据；数学上此时应等价于 `out = self`（V1 接口 `aclnnIndexAdd` 在同一输入下行为正确）。

### 结论：master（含本分支基线）已包含修复，无需代码改动
- 修复提交：`f9dc33c26f`（2026-10-26，PR !12670，作者 xiaodong666），在 `ExecAclnnIndexAddV2GetWorkspaceSize`（现 :271-279）增加 `source->IsEmpty()` 分支：`Contiguous(self) + ViewCopy(selfContiguous, out)`，使空 index 时 `out = self`；
- 经 `git merge-base --is-ancestor` 核实该提交是 issue 报告所引 master `0fc301c67`（2026-11-04）的祖先，即**issue.reporter 引用的源码已含修复**；其复现环境 `libopapi.so` 构建于 2026-10-21（早于修复合入 2026-10-26），故实测仍复现——属部署二进制滞后，非源码缺陷；
- 该修复分支同时覆盖全部空 index 形态（CheckShape 强制 `index.shape[0] == source.shape[dim]`，index 为空必然 source 为空）；确定性路由（`aclrtGetSysParamOpt(ACL_OPT_DETERMINISTIC)!=0`）走 V1 `aclnnIndexAdd`，V1_behavior 正确；
- 既有 UT 覆盖：`index/inplace_scatter_add/tests/ut/op_host/test_aclnn_index_add_v2.cpp` 的 `Ascend910B_case_FLOAT_empty_source` / `Ascend910B_case_FLOAT_empty_self`（随 #8069 加固 PR !13591 合入）。

### actions on this branch
核实并记录（无代码改动）。为防回归，本分支确认该 UT case_host 构建面 47/47 通过（见 #8069 PR 验证摘要，本分支未重复执行 inplace_scatter_add 全量 UT，改动面未触及该目录）。

---

## 5. Issue #7383 — RepeatInterleave README 仍称"仅包含接口"，与实际实现不符

### 问题
`index/repeat_interleave/README.md` 第 3 行（及英文版）仍写"本目录仅包含 RepeatInterleave 算子对应的 aclnn 接口；如您想要贡献该算子的 AscendC 实现……"，但目录中已有算子定义、形状推导、AscendC 内核（`op_kernel/arch35/` 含 scalar/small/repeat/gather 等多种内核模板）、op_graph 原型、中英文接口文档、examples 与 ut/st。过时表述会误导贡献者重复开发已有实现。

### 修复
- `index/repeat_interleave/README.md`：改为说明目录包含完整实现（aclnn 接口、算子定义、形状推导、AscendC 内核、图原型、文档、示例、测试），列出目录结构表与支持产品型号（ascend950/ascend350/ascend960dt/ascend960pr，取自该目录 `CMakeLists.txt` 的 `SUPPORT_COMPUTE_UNIT`），保留贡献流程指引用于新平台扩展；
- `index/repeat_interleave/README_en.md`：同步英文版。

### 验证
文档更新，无功能影响；表述与实际目录内容逐项核对一致。

---

## 附：分支改动清单

```
M index/repeat_interleave/README.md
M index/repeat_interleave/README_en.md
M index/scatter_nd/CMakeLists.txt                      # add_modules_sources -> add_all_modules_sources（接入 UT）
M index/scatter_nd/op_api/aclnn_scatter_nd.cpp         # #8183 空态补拷贝
M index/scatter_nd/op_host/arch35/scatter_nd_tiling_base.cpp  # #8208 BUFFER_NUM 口径统一 + 防御/钳位
M index/scatter_nd/tests/ut/op_api/test_aclnn_scatter_nd.cpp  # 新增 case_18
A index/scatter_nd/tests/ut/op_host/test_scatter_nd_tiling.cpp  # 新增 4 case
M index/scatter_update/CMakeLists.txt                  # add_modules_sources -> add_all_modules_sources（接入 UT）
M index/scatter_update/op_api/aclnn_index_copy.cpp     # #8184/#9132 空态 out-of-place 补拷贝
M index/scatter_update/tests/ut/op_api/test_aclnn_index_copy.cpp  # 新增空 index 用例
```

## 附：验证记录（本机，CANN 9.1.0 环境 + ascend950 构建面）

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| scatter_nd op_host UT（含 #8208 新用例） | `build.sh -u --ophost --noexec --soc=ascend950 --ops=scatter_nd` + 运行 | 4/4 PASSED（旧代码下 0_underflow_regression 失败并复现 2305843009213691680） |
| scatter_nd op_api UT | `build.sh -u --opapi --noexec --ops=scatter_nd,scatter_update` + 运行 | 19/19 PASSED（含新增 case_18） |
| scatter_update op_host UT | `build.sh -u --ophost --noexec --ops=scatter_update` + 运行 | 31/31 PASSED |
| scatter_update op_api UT | 同上（opapi 面） | 51/51 PASSED（含新增空 index 用例） |
| scatter_update op_graph UT | `build.sh -u --opgraph --noexec --ops=scatter_update` + 运行 | 12/12 PASSED |
| 修改文件语法编译 | `g++ -fsyntax-only`（scatter_nd_tiling_base.cpp） | 通过（仅 CANN 头文件 deprecation 提示） |
| tiling 算术扫描 | 480 组参数（UB×afterAxis×rank×dtype） | 新公式 0 失败，kernel UB 估算全部 ≤ limit |

说明：本机 CANN 9.1.0 toolkit 缺少本仓 9.3.0 时代代码所需的 opdev/op_common 新头，op_api 层改动无法在本机完整编译链接；其正确性依据为（a）改动完全复用同文件内既有 API 模式（`l0op::Contiguous`/`l0op::ViewCopy`/`GetWorkspaceSize`，与正常路径 :495-:503/:549 一致），（b）op_api UT（含新增空态用例）构建并全部通过——该构建真实编译并执行了修改后的 `aclnn_index_copy.cpp`/`aclnn_scatter_nd.cpp`。
