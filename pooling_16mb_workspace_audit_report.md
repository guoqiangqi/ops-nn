# pooling 目录 16 MB 系统 Workspace 整改记录与审计结论（v8 · Ascend950 / arch35）

> **v8 = 在 v7 源码结论之上完成的实际代码整改记录。**
> 本轮只改 Host Tiling 的系统 workspace 预留与相关 Host UT，不改 Kernel、不改 TilingKey、不改计算逻辑。
> **设备验证（Workspace Bytes / 功能 / 精度 / 内存检查）由提交人后续出包完成，本轮未运行任何 Ascend950 用例。**

## 0. 本次整改的分支与基线

| 项 | 值 |
|---|---|
| 分支 | `fix/pooling-arch35-drop-16mb-sys-workspace` |
| 上游基线 | `origin/master` = `f0949fade1`（本轮已 merge 上游，未 rebase、未强推） |
| 合并冲突 | 1 处：`pooling/avg_pool_update/op_host/arch35/avg_pool_update_tiling.cpp`。上游 `839250d640 Revert AvgPoolUpdate、NPUClearFloatStatus算子950支持` 已整体删除该算子目录，本分支对该文件仅有 workspace 归零改动，故**接受上游删除** |
| 改动规模 | 45 个文件（44 个 Host + 1 个 Host UT） |
| pre-commit | 全部通过（trailing-whitespace / end-of-file / clang-format / codespell / OAT） |
| 设备验证 | **未做**，由提交人出包后执行 |

---

## 1. 已实际删除 16 MB 的算子与 TilingKey（21 个算子级 + 4 个路径级）

### 1.1 算子级：全部 arch35 路径已置 0

| # | 算子 | 覆盖模板（优先级） | 实际修改位置 | SoC 限定 |
|---|---|---|---|---|
| 1 | AdaptiveAvgPool2d | UpsampleH(0)/SplitH(1)/SplitW(2)/SmallKernel(3)/SplitC(4)/BigKernel(5)/Simt(100) | `adaptive_avg_pool2d/op_host/arch35/adaptive_avg_pool2d_base_tiling.cpp` `GetWorkspaceSize`（并删除失效常量 `..._base_tiling.h` 的 `SYS_WORKSPACE_SIZE`） | 否（config 仅 ascend950） |
| 2 | AdaptiveAvgPool2dGrad | SmallKernel(20)（BigKernel(10)/Simt(50) 原本已是 0） | `adaptive_avg_pool2d_grad/op_host/arch35/adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.cpp`（并删除 `.h` 中失效的 `WORKSPACE_SIZE`） | 否 |
| 3 | AdaptiveAvgPool3d | ParaPool(0)/GatherTrans(1)/BigKernel(2)/Simt(3) | `adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp`（并删除 `.h` 中失效的 `SYS_WORKSPACE_SIZE`） | 否（消费者 config 均无 ascend350） |
| 4 | AdaptiveAvgPool3dGrad | KsizeOne(5)、**BigKernel(10)+SmallKernel(20)**、Simt(50) | `..._ksize_one_tiling.cpp`、**`..._ncdhw_tiling_common.h`（v7 §5.2 漏改项，本轮补齐）**、`..._tiling_base_arch35.cpp`（并删除其中失效的 `WS_SYS_SIZE`） | 否 |
| 5 | AdaptiveMaxPool2d | SIMT(0) | `adaptive_max_pool2d/op_host/max_pool2d_with_argmax_v2_simt_tiling.cpp` | 否 |
| 6 | AdaptiveMaxPool3d | ParaPool(0)/BigKernel(1)/Simt(2) | 同 #3 的共享基类 | 否 |
| 7 | AdaptiveMaxPool3DGrad | Simt(1) | `adaptive_max_pool3d_grad/op_host/adaptive_max_pool3d_grad_simt_tiling.cpp` | 否 |
| 8 | AvgPool | NCHWSmall(0)/NHWCSmall(1)/NHWCBig(4)/Simt(19)（BigKernel(2) 原本已是 0） | `avg_pool/op_host/arch35/` 四个 tiling 文件 + `avg_pool/op_host/avg_pool_common.h` 新增 `GetAvgPoolSysWorkspaceSize()` | **是** |
| 9 | AvgPool3D | OneKsize(0)/NcdhwSmall(10)/NcdhwBig(11)/SmallNDHWC(12)/BigNDHWC(13)/Simt(19) | `pool_3d_common/op_host/arch35/` 六个 tiling 文件 + `pool_3d_tiling_common.h` 新增 `GetPool3dSysWorkspaceSize()`（v7 §5.2 漏改项，本轮补齐） | **是** |
| 10 | AvgPool3DGrad | KsizeOne(0)/NCDHW(1)/NDHWC(3) → base；Simt(6) → PostTiling | `avg_pool3_d_grad/op_host/arch35/avg_pool3_d_grad_tiling_base.cpp`、`..._simt_tiling.cpp`（v7 §5.2 漏改项，本轮补齐） | **是** |
| 11 | AvgPoolGrad | NCHW(0)/NHWC(3)/SIMT(100)（继承 AvgPoolV2Grad） | 同 #12 | 否 |
| 12 | AvgPoolV2 | 与 AvgPool 共用模板 | 同 #8 | **是** |
| 13 | AvgPoolV2Grad | NCHW(0)/NHWC(3)/SIMT(100) | `avg_pool_v2_grad/op_host/arch35/` 三个 tiling 文件（并删除失效常量） | 否 |
| 14 | MaxPool3D | 6 个 `MaxPool3D*Tiling`（继承 `Pool3D*Tiling`） | 同 #9 | **是**（随共享模板生效） |
| 15 | MaxPool3DGradGrad | 单一 schMode | `max_pool_3d_grad_grad/op_host/arch35/max_pool_3d_grad_grad_tiling.cpp`（v7 §5.2 漏改项） | 否 |
| 16 | MaxPool3DGradWithArgmax | NCDHW(0)/Simt(5) | `max_pool3d_grad_with_argmax/op_host/max_pool3d_grad_with_argmax_tiling_base_arch35.cpp` | 否 |
| 17 | MaxPoolGradWithArgmax | NHWCBigc(7)/NHWCMergeWc(8)/MergeHWC(9)/SIMT(10) | `max_pool_grad_with_argmax/op_host/arch35/max_pool_grad_with_argmax_tiling.h` + `..._tiling_base.cpp` 新增**算子级 override**，**未改公共基类** | 否 |
| 18 | MaxPoolGradWithArgmaxV3 | KsizeOne(0)/Simt(1)/NCHW(2)/NHWC(3)/NCHWScalar(10) | `max_pool_grad_with_argmax_v3/op_host/arch35/..._v3_tiling_base.{h,cpp}` 新增**算子级 override** | 否 |
| 19 | MaxPoolV2 | SmallKernel(0)/NHWCSmall(1)/BigKernel(2)/NHWCBig(4) | 同 #20 | **是** |
| 20 | MaxPoolV3 | 同上 4 个模板 | `max_pool_v3/op_host/arch35/max_pool_v3_tiling_base.cpp` 新增 `GetMaxPoolV3SysWorkspaceSize()`（v7 §5.2 漏改项） | **是** |
| 21 | MaxPoolWithArgmax | Nhwc(20)/SIMT(100) | `max_pool_with_argmax/op_host/max_pool_with_argmax_tiling_base.cpp` 新增 `GetMaxPoolWithArgmaxSysWorkspaceSize()` | **是** |

### 1.2 路径级：只改业务 workspace 为 0 的模板，真实使用业务 workspace 的路径原样保留

| # | 算子 | **已置 0 的路径** | **保留 16 MB 的路径（未改动）** | 实际修改位置 |
|---|---|---|---|---|
| 22 | MaxPoolGrad | NCHW 大/小核（prio 0） | **SIMT(100)**：`max_pool_grad_tiling_simt.cpp` `argmaxSize + WS_SYS_SIZE` | `max_pool_grad/op_host/arch35/max_pool_grad_tiling.h` + `..._tiling_base.cpp` 在 `MaxPoolGradTilingBase` 上新增 override（SIMT 子类另行 override，不受影响） |
| 23 | MaxPool3DGrad | NCDHW 小核（prio 0） | **Simt(6)**：`max_pool3d_grad_simt_tiling.cpp` `argmaxSize + sys_workspace` | `max_pool3d_grad/op_host/arch35/max_pool3d_grad_tiling_base.cpp` |
| 24 | MaxPool3DWithArgmaxV2 | KsizeOne(0)/NcTranspose(1)/Gather(2) → base；SIMT(4)，共 14 个 arch35 TilingKey | **BigKernelRegbase(3)，TilingKey 611110 且 `multiCoreNum>1`**：`..._tiling_big_kernel_regbase.cpp` `sys_workspace + userWorkspace` | `..._tiling_base.cpp`、`..._simt_tiling.cpp` |
| 25 | MaxPoolWithArgmaxV3 | Gather(0)/BigKernel(6)/Nhwc(20)/SIMT(100)，共 10 个 arch35 TilingKey | **BigKernelMulCore(4)，TilingKey 400001–400006**：`..._big_kernel_mul_core_tiling.cpp` `WS_SYS_SIZE + 768B` | `max_pool_with_argmax_v3/op_host/arch35/max_pool_with_argmax_v3_tiling_base.cpp` |

### 1.3 SoC 限定的实现方式

对 config 含 `ascend350` 的算子（AvgPool、AvgPoolV2、AvgPool3D、MaxPool3D、AvgPool3DGrad、MaxPoolV3、MaxPoolV2、MaxPoolWithArgmax），arch35 Host tiling 代码与 Ascend350 共用（`cmake/func.cmake` 的 `get_target_dir` 把 `ascend350_355e` 也映射到 `arch35`；`IsRegbaseSocVersion` 覆盖 DAV_3510 的两颗芯片）。为确保**非 Ascend950 行为不变**，新增三个 helper，仅在 `GetSocVersion() == platform_ascendc::SocVersion::ASCEND950` 时返回 0，否则返回原有 16 MB：

| helper | 位置 | 服务对象 |
|---|---|---|
| `GetAvgPoolSysWorkspaceSize()` | `pooling/avg_pool/op_host/avg_pool_common.h` | AvgPool、AvgPoolV2 |
| `GetPool3dSysWorkspaceSize()` | `pooling/pool_3d_common/op_host/arch35/pool_3d_tiling_common.h` | AvgPool3D、MaxPool3D、AvgPool3DGrad（后者通过 `avg_pool3_d_grad_tiling_common.h` 间接包含） |
| `GetMaxPoolV3SysWorkspaceSize()` / `GetMaxPoolWithArgmaxSysWorkspaceSize()` | 各自 `*_tiling_base.cpp` 内 static | MaxPoolV3/MaxPoolV2、MaxPoolWithArgmax |

均对 `context == nullptr` 与 `GetPlatformInfo() == nullptr` 做了降级（返回 16 MB），保证取不到平台信息时行为与改动前一致。

### 1.4 AvgPool3DV2 的隔离证明（决定 #9/#14 可以改共享模板）

v7 曾把 AvgPool3DV2 列为「源码证据不足」。本轮核实后确认它**不在 Ascend950 范围**，且与被修改的共享模板无耦合，故 #9/#14 的改动可执行：

- `pooling/avg_pool3_d/op_api/avgpool3d.cpp` 中仅在 `curArch == NpuArch::DAV_2002`（Ascend310P）时下发 `AvgPool3DV2`，其余（含 Ascend950）下发 `AvgPool3D`；
- `scripts/kernel/binary_config/ascendc_config.json` 中 `{"name":"AvgPool3DV2", "compute_units": ["ascend310p"]}`；
- 其 tiling 复用 `Tiling4AvgPool3D`（`avg_pool3_d_tiling.cpp` `IMPL_OP_OPTILING(AvgPool3DV2)`），该函数先取 `compileInfo->is_regbase = IsRegbaseSocVersion(context)`，仅在 `is_regbase` 为真时才进入 `Tiling4AvgPool3DNNRegBase` → `pool_3d_common/arch35` 模板。310P 不是 DAV_3510，**永远不会进入被修改的模板**；
- 叠加 §1.3 的 `GetSocVersion()==ASCEND950` 判定后为**双重保证**；
- 本仓无 `AvgPool3DV2` 的 `REG_OP` / `OpDef` / `op_kernel`，其算子原型与 kernel 在仓外，本轮不作任何假设。

---

## 2. 本轮明确不动的算子与路径

### 2.1 按要求排除，16 MB 原样保留（6 个）

| 算子 | 原 16 MB 位置 | 本轮动作 |
|---|---|---|
| AvgPool1D | `avg_pool1_d/op_host/arch35/avg_pool1_d_tiling.cpp` | **已撤回**原补丁改动，恢复 `GetLibApiWorkSpaceSize()` |
| Dilation2D | `dilation2_d/op_host/arch35/dilation2_d_tiling.cpp` | **已撤回** |
| MaxPoolExt2 | `max_pool_ext2/op_host/arch35/max_pool_ext2_tiling.cpp` | **已撤回** |
| MaxPoolGradGradWithArgmax | `max_pool_grad_grad_with_argmax/op_host/arch35/max_pool_grad_grad_with_argmax_tiling.cpp` | **已撤回** |
| PSROIPoolingV2 | `psroi_pooling_v2/op_host/arch35/psroi_pooling_v2_tiling_arch35.cpp` | 原补丁未改，保持不变 |
| ROIPooling | `roi_pooling/op_host/arch35/roi_pooling_tiling_arch35.cpp` | **已撤回** |

### 2.2 原本无 16 MB 可删（2 个）

- **GlobalLpPool**：`global_lp_pool/op_host/arch35/global_lp_pool_tiling_arch35.cpp` 本就 `workSpaceSize[0] = 0`。
- **AvgPool1DAvgMatrix**：纯 AICPU，无 AscendC tiling、无 workspace 概念。

### 2.3 必须保留 16 MB 的业务路径（6 个算子，未改动）

| 算子 | 保留路径 / TilingKey | 业务 workspace | 实际消费者 |
|---|---|---|---|
| MaxPoolGrad | SIMT(100) | `N*C*Hout*Wout*(4或8)` B | `pool_grad_common/op_kernel/arch35/max_pool_grad_simt.h` 绑定 + 读写 |
| MaxPool3DGrad | Simt(6) | `N*C*Din*Hin*Win*8` B | `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_simt_kernel.h` |
| **MaxPoolV3Grad** | **全部 TilingKey** | `N*C*Hout*Wout*(4或8)` B | 复用 `max_pool_grad_simt.h` |
| MaxPool3DWithArgmaxV2 | 611110 且 `multiCoreNum>1` | `CeilAlign(numSlots*sizeof(T1),32)+CeilAlign(numSlots*sizeof(TINDEX),32)` | `..._big_kernel_regbase.h` |
| MaxPoolWithArgmaxV3 | 400001–400006 | 768 B | `..._big_kernel_mul_core.h` |
| **PSROIPoolingGradV2D** | PRECOMPUTE_*/MATERIALIZE_*（**共享 `ConfigureResources`，本轮不拆**） | shape 相关，上限 512 MB | `..._simt.h` 五段分区读写 |

### 2.4 撤回的误改（2 处）

| 文件 | 原因 |
|---|---|
| `adaptive_max_pool3d/op_host/adaptive_max_pool3d_tiling.cpp` | 该基类只被 legacy 的 `AdaptiveMaxPool3dSmallPoolTiling`(3)/`BigPoolTiling`(4) 继承，Ascend950 上不可达，实际服务 **ascend910b / ascend910_93 / kirin9030 / kirinx90**。改它等于改非 950 芯片行为，**已恢复原样** |
| `adaptive_max_pool2d/op_host/adaptive_max_pool2d_tiling.cpp` | `AdaMaxPool2dBaseTiling::GetWorkspaceSize` 被唯一注册模板 `AdaMaxPool2dTilingSIMT` 完全 override，**无调用点**，改动无实际效果，**已恢复原样** |

### 2.5 未触碰的共享公共基类

`pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.cpp` 的 `MaxPoolGradWithArgmaxTilingCommon::GetWorkspaceSize` **一行未改**（`git diff` 对 `pooling/pool_grad_common` 为 0 个文件）。MaxPoolGradWithArgmax / MaxPoolGradWithArgmaxV3 / MaxPoolGrad(NCHW) 三者均通过各自算子级 override 实现，互不影响。

---

## 3. 同步修改的 Host UT

| UT | 修改 | 原因 |
|---|---|---|
| `max_pool_3d_grad_grad/tests/ut/op_host/arch35/test_max_pool_3d_grad_grad_tiling.cpp` | `LIB_API_WORKSPACE_BYTES = 16MB` → `EXPECT_WORKSPACE_BYTES = 0U`（3 处断言随之生效） | MaxPool3DGradGrad 的 workspace 预期值从 16 MB 变为 0 |

其余被改算子的 Host UT **未对 workspace 大小做断言**（全仓 pooling 测试中仅 `max_pool_3d_grad_grad` 与 `psroi_pooling_v2` 有 workspace 断言，后者属排除算子，未改）。因此本轮只动这一个 UT。

---

## 4. 附带的代码清理

- 删除因本次改动而失去引用的常量共 9 处（避免 `-Wunused-const-variable`）：`adaptive_avg_pool2d_base_tiling.h`、`adaptive_pool3d_tiling.h`、`adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.h`、`adaptive_avg_pool3d_grad_ncdhw_tiling_common.h`、`adaptive_avg_pool3d_grad_tiling_base_arch35.cpp`、`avg_pool_v2_grad_simt_tiling.h`、`max_pool3d_with_argmax_v2_simt_tiling.h`、`max_pool3d_with_argmax_v2_tiling_base.cpp`、`max_pool_with_argmax_v3_tiling_base.cpp`。
- `adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp` 的 License Header 调整为仓内标准顺序，以通过 OAT 合规检查（该问题在 `origin/master` 上已存在）。
- `end-of-file-fixer` 为 3 个被改头文件补齐末行换行。

---

## 5. 需要提交人出包验证的内容

本报告只给出**静态源码依据**，以下必须由提交人在 Ascend950 上出包后逐条验证；任一条不通过应回退对应位置，而非整批回退。

| 检查项 | 口径 |
|---|---|
| **Workspace Bytes** | §1.1/§1.2 中每个被改模板对应的 TilingKey，实测 `workspaceSizes[0]` / `aclnnXxxGetWorkspaceSize` 应为 **0**；§2.3 的保留路径应仍为 `16 MB + 业务区` |
| **TilingKey 覆盖** | 用例需命中每个算子的**全部 arch35 模板**，尤其是同算子内多模板的：AdaptiveAvgPool3dGrad(4)、AvgPool/AvgPoolV2(5)、AvgPool3D/MaxPool3D(6)、MaxPoolGradWithArgmaxV3(5)、MaxPool3DWithArgmaxV2(15)、MaxPoolWithArgmaxV3(16) |
| **功能 / 精度** | 与改动前基线逐用例比对 |
| **内存检查** | 开越界检测；重点关注 `workspaceSize == 0` 时框架传入指针的语义（aclnn 路径已确认原样透传调用方指针，GE 图模式未取证） |
| **DFX 场景** | 至少一条用例在开启 print/assert/timestamp 的构建下跑通 |
| **Ascend350 回归** | §1.3 的 8 个算子需在 ascend350 上确认 workspace **仍为 16 MB**、功能不变 |
| **共享消费者回归** | AvgPool↔AvgPoolV2、AvgPool3D↔MaxPool3D、AvgPoolGrad↔AvgPoolV2Grad、AdaptiveAvgPool3d↔AdaptiveMaxPool3d、MaxPoolV2↔MaxPoolV3 需成对回归；MaxPoolGrad 必须回归（其 NCHW 路径改动与 SIMT 路径共存） |
| **Ascend310P 回归** | AvgPool3DV2（§1.4）确认行为不变 |

> **结论性声明：本报告与本次提交均为静态源码整改，不构成安全性证明。是否通过以提交人出包后的设备验证结果为准。**

---

## 附：v7 源码审计结论（保留，作为本次整改的依据）

> **本报告是静态源码整改建议，不是安全性证明。**
> 「建议删除」= 源码证据已闭合，**可以进入修改与出包验证**；**最终是否通过，由你出包后按对应 TilingKey 逐条验证 Workspace Bytes、功能、精度与内存检查决定。**
> 本轮不编译、不运行用例、不做设备验证；仓库只改本文件。

## 0. 基准与范围

| 项 | 值 | 取证 |
|---|---|---|
| **审计基准 commit** | **`1c3b061e23`（`origin/master`）** | `git rev-parse origin/master` |
| 与 v6 基准 `09f82bf820` 的差异 | 仅 `avg_pool1d_avg_matrix` 的 2 个 AICPU 文件（`reinterpret_cast`→`PtrToPtr`、`~Kernel() override`），**与 workspace 无关**；AscendC 相关文件行号全部不变 | `git diff --stat 09f82bf820..1c3b061e23 -- pooling` |
| 当前分支 HEAD | `f5ff182d57`，含 **27 文件**删除补丁（**不作为本报告的"原始 workspace 大小"**，单独在 §5 对照） | `git diff --name-only origin/master...HEAD` |
| 仓库版本 / 本机 CANN | ops-nn **9.2.0**（`version.cmake:11`）/ 本机仅 **CANN 9.1.0** | §7 版本适用性限制 |
| 目标 SoC | Ascend950 / arch35 / `__NPU_ARCH__=3510` / `__CCE_AICORE__=310` | — |
| 行号口径 | 全部对应 `1c3b061e23`。快照 `/tmp/opencode/ws16mb_v7/base/`（`git archive origin/master pooling`） | — |
| 算子总数 | **36** | §4 全表 |

### 分类数量（v7）

| 裁决 | 数量 | 说明 |
|---|---:|---|
| **建议删除**（算子级：全部 arch35 路径业务区均为 0） | **27** | 可进入修改 + 出包验证 |
| **必须保留**（算子级：至少一条 arch35 路径有真实业务 workspace） | **6** | 其中 4 个另有可删路径，同时出现在清单① |
| **源码证据不足，暂缓删除** | **1** | AvgPool3DV2（本仓无 kernel 实现） |
| **当前无 16 MB 可删** | **2** | GlobalLpPool（本就 0）、AvgPool1DAvgMatrix（AICPU，无 workspace 概念） |
| 合计 | **36** ✔ | 27 + 6 + 1 + 2 = 36 |

---

## 1. 清单①：建议删除 16 MB 并出包验证（算子 + 模板/TilingKey + 应修改位置）

修改动作统一为：把该处 `currentWorkspace[0] / workspaces[0] / ws[0]` 的系统区项（`WS_SYS_SIZE` / `SYS_WORKSPACE_SIZE` / `WORKSPACE_SIZE` / `ASCENDC_TOOLS_WORKSPACE` / `kMinWorkspaceBytes` / `GetLibApiWorkSpaceSize()` / `sysWorkspaceSize_` / `platform.systemWorkspaceSize`）改为 0，并删除随之不再被引用的常量。

### 1.A 算子级全路径可删（27 个算子，共 28 个修改点）

| # | 算子 | 覆盖的 Tiling 模板（优先级）/ TilingKey | **应修改位置** | 现值 | 共享影响范围 |
|---|---|---|---|---|---|
| 1 | AdaptiveAvgPool2d | UpsampleH(0)/SplitH(1)/SplitW(2)/SmallKernel(3)/SplitC(4)/BigKernel(5)/Simt(100) —— 7 个模板均未 override | `adaptive_avg_pool2d/op_host/arch35/adaptive_avg_pool2d_base_tiling.cpp:209-215` | `SYS_WORKSPACE_SIZE`(`..._base_tiling.h:52`)=16 MB | 仅本算子（arch35-only 算子，config 仅 ascend950） |
| 2 | AdaptiveAvgPool2dGrad | **仅** SmallKernel(20)（BigKernel(10)、Simt(50)→base 已是 0） | `adaptive_avg_pool2d_grad/op_host/arch35/adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.cpp:573-578` | `WORKSPACE_SIZE`(`..._nchw_small_kernel_tiling.h:36`)=16 MB | 仅本算子 |
| 3 | AdaptiveAvgPool3d | ParaPool(0)/GatherTrans(1)/BigKernel(2)/Simt(3) —— 均未 override | `adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp:218-225` | `SYS_WORKSPACE_SIZE`(`adaptive_pool3d_tiling.h:53`)=16 MB | **⚠ 同时影响 AdaptiveMaxPool3d**（见 #6），两者本轮裁决一致，可一并改 |
| 4 | AdaptiveAvgPool3dGrad | KsizeOne(5)；BigKernel(10)+SmallKernel(20)；Simt(50) | ①`adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_ksize_one_tiling.cpp:86-91`<br>②`adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_ncdhw_tiling_common.h:217-223`<br>③`adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_tiling_base_arch35.cpp:253-259` | 均 16 MB | 仅 950（legacy 走 `adaptive_avg_pool3d_grad_tiling.cpp:303` 的 `!IsRegbaseSocVersion` 分支，不受影响） |
| 5 | AdaptiveMaxPool2d | SIMT(0)（唯一注册模板） | `adaptive_max_pool2d/op_host/max_pool2d_with_argmax_v2_simt_tiling.cpp:190-196` | `sysWorkspaceSize_`←`GetLibApiWorkSpaceSize()`=16 MB | 仅本算子。**注意**：`adaptive_max_pool2d_tiling.cpp:109-114` 的基类实现被 SIMT 完全 override，是**死代码**，改不改都无行为影响 |
| 6 | AdaptiveMaxPool3d | ParaPool(0)/BigKernel(1)/Simt(2) | 同 #3：`adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp:218-225` | 16 MB | 同 #3。**不要改** `adaptive_max_pool3d/op_host/adaptive_max_pool3d_tiling.cpp:104-110`（legacy SmallPool(3)/BigPool(4)，服务 ascend910b/910_93/kirin） |
| 7 | AdaptiveMaxPool3DGrad | Simt(1)（arch35 唯一可达模板） | `adaptive_max_pool3d_grad/op_host/adaptive_max_pool3d_grad_simt_tiling.cpp:62-69` | 局部 `WS_SYS_SIZE`(`:64`)=16 MB | 仅 950。`..._tiling_base_arch35.cpp:175-182` 被 Simt override，为死代码 |
| 8 | AvgPool | NCHWSmall(0)/NHWCSmall(1)/NHWCBig(4)/Simt(19)（BigKernel(2) 已是 0） | ①`avg_pool/op_host/arch35/avg_pool_common_nchw_small_kernel_tiling.cpp:509-515`<br>②`avg_pool/op_host/arch35/avg_pool_common_nhwc_small_kernel_tiling.cpp:486-492`<br>③`avg_pool/op_host/arch35/avg_pool_big_kernel_nhwc_tiling.cpp:58-64`<br>④`avg_pool/op_host/arch35/avg_pool_simt_tiling.cpp:64-70` | `WS_SYS_SIZE`(`avg_pool/op_host/avg_pool_common.h:39`)=16 MB | **⚠ 同时影响 AvgPoolV2**（#13）；**⚠ 该算子 config 含 `ascend350`**，改动外溢到 ascend350，须一并验证 |
| 9 | AvgPool1D | 单一 Tiling 函数（无模板注册） | `avg_pool1_d/op_host/arch35/avg_pool1_d_tiling.cpp:286-291` | `GetLibApiWorkSpaceSize()`=16 MB | 仅本算子 |
| 10 | AvgPool3D | OneKsize(0)/NcdhwSmall(10)/NcdhwBig(11)/SmallNDHWC(12)/BigNDHWC(13)/Simt(19) | ①`pool_3d_common/op_host/arch35/pool_3d_one_kize_tiling.cpp:70-77`<br>②`.../pool_3d_ncdhw_small_kernel_tiling.cpp:223-230`<br>③`.../pool_3d_ncdhw_big_kernel_tiling.cpp:100-107`<br>④`.../pool_3d_small_kernel_ndhwc_tiling.cpp:578-585`<br>⑤`.../pool_3d_big_kernel_ndhwc_tiling.cpp:59-66`<br>⑥`.../pool_3d_simt_tiling.cpp:62-68` | `WS_SYS_SIZE`(`pool_3d_tiling_common.h:46`)=16 MB | **⚠ 同时影响 MaxPool3D**（#16），两者裁决一致；**⚠ AvgPool3D config 含 `ascend350`** |
| 11 | AvgPool3DGrad | KsizeOne(0)/NCDHW(1)/NDHWC(3) → base；Simt(6) → 自身 PostTiling | ①`avg_pool3_d_grad/op_host/arch35/avg_pool3_d_grad_tiling_base.cpp:517-523`（`kMinWorkspaceBytes` `:47`）<br>②`avg_pool3_d_grad/op_host/arch35/avg_pool3_d_grad_simt_tiling.cpp:99-103`（`WORKSPACE_SIZE` `:27`） | 均 16 MB | 仅 950/350（legacy 走 `avg_pool_3d_grad_tiling.cpp:885` 的 regbase 分支之外）。**v6 曾因误看 legacy 分支把本算子判为"删除立即越界"，本轮更正，见 §6-M2** |
| 12 | AvgPoolGrad | NCHW(0)/NHWC(3)/SIMT(100) —— 全部继承 AvgPoolV2Grad 模板 | 同 #14 的三处 | 16 MB | **⚠ 与 AvgPoolV2Grad 完全共用**，裁决一致 |
| 13 | AvgPoolV2 | 与 AvgPool 共用同一套模板 | 同 #8 的四处 | 16 MB | 同 #8 |
| 14 | AvgPoolV2Grad | NCHW(0)/NHWC(3)/SIMT(100) | ①`avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_nchw_tiling.cpp:339-345`（`ASCENDC_TOOLS_WORKSPACE` `:26`）<br>②`.../avg_pool_v2_grad_nhwc_tiling.cpp:344-350`（`:24`）<br>③`.../avg_pool_v2_grad_simt_tiling.cpp:87-95`（**在 `PostTiling` 里**，`WORKSPACE_SIZE` `..._simt_tiling.h:38`） | 16 MB | 同 #12 |
| 15 | Dilation2D | 单一 Tiling 函数，2 个 schMode | `dilation2_d/op_host/arch35/dilation2_d_tiling.cpp:106-115`（调用点 `:179`、`:428`） | `GetLibApiWorkSpaceSize()` + `userWorkspaceSize`(恒 0) | 仅本算子 |
| 16 | MaxPool3D | MaxPool3D* 6 个模板均继承 `Pool3D*Tiling`，未 override | 同 #10 的六处 | 16 MB | 同 #10 |
| 17 | MaxPool3DGradGrad | 单一 schMode | `max_pool_3d_grad_grad/op_host/arch35/max_pool_3d_grad_grad_tiling.cpp:382-385`（调用点 `:141`、`:176`） | `GetLibApiWorkSpaceSize()`=16 MB | 仅本算子。**需同步改 UT**：`tests/ut/op_host/arch35/test_max_pool_3d_grad_grad_tiling.cpp:27` 硬编码 16 MB，断言在 `:60-61,82-83,104-105` |
| 18 | MaxPool3DGradWithArgmax | NCDHW(0)/Simt(5)（arch35，均未 override） | `max_pool3d_grad_with_argmax/op_host/max_pool3d_grad_with_argmax_tiling_base_arch35.cpp:441-448`（`WS_SYS_SIZE` `:31`） | 16 MB | 仅 950（arch35 模板在 `..._tiling_base_arch35.cpp:369` 自带 `!IsRegbaseSocVersion → GRAPH_PARAM_INVALID` 门控；legacy CutK(10)/Normal(12)/Scatter(16) 走另一套 `..._tiling_base.cpp:321-331`，不受影响） |
| 19 | MaxPoolExt2 | 单一 Tiling 函数，2 个 schMode | `max_pool_ext2/op_host/arch35/max_pool_ext2_tiling.cpp:269-274` | `GetLibApiWorkSpaceSize()`=16 MB | 仅本算子 |
| 20 | MaxPoolGradGradWithArgmax | 单一 Tiling 函数 | `max_pool_grad_grad_with_argmax/op_host/arch35/max_pool_grad_grad_with_argmax_tiling.cpp:52-60`（调用点 `:141`、`:176`） | `GetLibApiWorkSpaceSize()`=16 MB | 仅本算子 |
| 21 | MaxPoolGradWithArgmax | NHWCBigc(7)/NHWCMergeWc(8)/MergeHWC(9)/SIMT(10) —— 4 个模板均无自有实现，落到**公共基类** | **不得直接改公共基类** `pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.cpp:107-114`。正确做法：在 `MaxPoolGradWithArgmaxBaseTiling`（`max_pool_grad_with_argmax/op_host/arch35/max_pool_grad_with_argmax_tiling.h:32`）上新增算子级 `GetWorkspaceSize()` override | `WS_SYS_SIZE`(`..._tiling_common.h:38`)=16 MB | **⚠ 公共基类同时被 MaxPoolGrad(NCHW 模板) 继承**，而 MaxPoolGrad 是「必须保留」算子 —— 整体改基类会误伤，见 §3 |
| 22 | MaxPoolGradWithArgmaxV3 | KsizeOne(0)/Simt(1)/NCHW(2)/NHWC(3)/NCHWScalar(10) —— 同上 | 同 #21 的方式，在 `MaxPoolGradWithArgmaxV3BaseTiling`（`max_pool_grad_with_argmax_v3/op_host/arch35/max_pool_grad_with_argmax_v3_tiling_base.h:35`）上 override | 16 MB | 同 #21 |
| 23 | MaxPoolV2 | SmallKernel(0)/NHWCSmall(1)/BigKernel(2)/NHWCBig(4) | `max_pool_v3/op_host/arch35/max_pool_v3_tiling_base.cpp:538-545`（`WS_SYS_SIZE` `:32`） | 16 MB | **⚠ 同时影响 MaxPoolV3**（#24），裁决一致 |
| 24 | MaxPoolV3 | 同上 4 个模板 | 同 #23 | 16 MB | 同 #23；**⚠ MaxPoolV3 config 含 `ascend350`** |
| 25 | MaxPoolWithArgmax | Nhwc(20)/SIMT(100) | `max_pool_with_argmax/op_host/max_pool_with_argmax_tiling_base.cpp:313-320`（`WS_SYS_SIZE` `:32`） | 16 MB | 仅本算子；**⚠ config 含 `ascend350`** |
| 26 | PSROIPoolingV2 | INDEX_MODE_32/64 | `psroi_pooling_v2/op_host/arch35/psroi_pooling_v2_tiling_arch35.cpp:398-401`（赋值点 `:102`） | `platform.systemWorkspaceSize`←`GetLibApiWorkSpaceSize()`=16 MB | 仅本算子。**需同步改 UT**：`tests/ut/op_host/arch35/test_psroi_pooling_v2_tiling.cpp:101-102` `EXPECT_GT(info.workspaceSizes[0], 0)` |
| 27 | ROIPooling | 单一 schMode | `roi_pooling/op_host/arch35/roi_pooling_tiling_arch35.cpp:229-238`（调用点 `:271-272`） | `GetLibApiWorkSpaceSize()`=16 MB | 仅本算子 |

### 1.B 路径级可删（属「必须保留」算子，但下列模板业务区为 0）

| # | 算子 | 可删模板 / TilingKey | **应修改位置** | 必须同时保留的模板 | 实施注意 |
|---|---|---|---|---|---|
| 28 | MaxPoolGrad | NCHW 大/小核（prio 0，TilingKey 由 `MaxPoolGradNCHWTiling` 产生，kernel 入口 `max_pool_grad.cpp:53,57,64,68`） | 需在 `MaxPoolGradTilingBase`（`max_pool_grad/op_host/arch35/max_pool_grad_tiling.h:46`）或 `MaxPoolGradNCHWTiling` 上新增 override；**不得改** `pool_grad_common/.../max_pool_grad_with_argmax_tiling_common.cpp:107-114` | **SIMT(100)** `max_pool_grad_tiling_simt.cpp:81-95` | 同一 OpType 不同 TilingKey 返回不同 workspace（现状已如此），出包验证需分别覆盖 |
| 29 | MaxPool3DGrad | NCDHW 小核（prio 0，kernel 入口 `max_pool3d_grad.cpp:36,42,48,54`） | `max_pool3d_grad/op_host/arch35/max_pool3d_grad_tiling_base.cpp:514-519` | **Simt(6)** `max_pool3d_grad_simt_tiling.cpp:249-257` | Simt 覆写了 `GetWorkspaceSize`，改 base 不影响 Simt |
| 30 | MaxPool3DWithArgmaxV2 | KsizeOne(0)/NcTranspose(1)/Gather(2) → base；SIMT(4) → 自有；共 14 个 arch35 TilingKey（700001/400001/400002/400011/400012/400021/400022/600001/600002/600011/600012/600101/600102/500001） | ①`max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_base.cpp:149-154`<br>②`.../max_pool3d_with_argmax_v2_simt_tiling.cpp:257-262` | **BigKernelRegbase(3) TilingKey 611110** `..._tiling_big_kernel_regbase.cpp:326-345` | legacy 模板（prio 10~16）在 regbase 上已被 `IsRegbaseSocVersion` 反向门控跳过，改 base 不影响它们 |
| 31 | MaxPoolWithArgmaxV3 | Gather(0)/BigKernel(6)/Nhwc(20)/SIMT(100) → base；共 10 个 arch35 TilingKey（700001/700002/800001/800002/500001/500002/500011/500012/311110/300001/300002） | `max_pool_with_argmax_v3/op_host/arch35/max_pool_with_argmax_v3_tiling_base.cpp:255-261` | **BigKernelMulCore(4) TilingKey 400001–400006** `..._big_kernel_mul_core_tiling.cpp:147-153` | MulCore 覆写了 `GetWorkspaceSize`，改 base 不影响它 |

> PSROIPoolingGradV2D 的 `INDEX_MODE_32/64` 业务区虽为 0，但它与 PRECOMPUTE/MATERIALIZE **共用同一个 `ConfigureResources`**（`psroi_pooling_grad_v2_d_tiling.cpp:594-627`，`userWorkspaceBytes` 已自动为 0），**无法在不影响其他 TilingKey 的前提下做路径级删除**，故不列入清单①。

---

## 2. 清单②：必须保留 16 MB（算子 + 模板/TilingKey + 实际消费者）

**地址模型**（下列 6 项共用，删除后越界的机理）：Ascend950 的 kernel wrapper 由工具链无条件生成
`GM_ADDR usrWorkspace = workspace + AscendC::RESERVED_WORKSPACE;`
（`cann-9.1.0/python/site-packages/asc_op_compile_base/asc_op_compiler/compile_op.py:418-427`；`is_support_workspace_offset()` 仅对 `Ascend950` 为真，`ascendc_common_utility.py:405-414`；`RESERVED_WORKSPACE`=16 MB，`asc/impl/basic_api/utils/kernel_utils_constants.h:262-263`）。
因此 **kernel 形参 `workspace` 本身已经是 `base + 16 MB`**，业务缓冲区落在 `[base+16MB, base+16MB+business)`。Host 若只申请 `business`（不含 16 MB），kernel 的首次写就落在分配区之外，越界量恒为 16 MB。这是 L3 级"实际读写"，不是"只形成指针"。

| # | 算子 | 必须保留的模板 / TilingKey | Host 分配公式（file:line） | Kernel 入口（file:line） | 最终读写点（file:line） | 业务空间大小 | 裁决理由 |
|---|---|---|---|---|---|---|---|
| 1 | **MaxPoolGrad** | `MaxPoolGradTiling`（SIMT，prio 100）；kernel `IS_SIMT==1` 两个实例 | `max_pool_grad/op_host/arch35/max_pool_grad_tiling_simt.cpp:81-95`：`argmaxSize = argmaxCount * indicesSize`(`:86-89`)；`currentWorkspace[0] = argmaxSize + WS_SYS_SIZE`(`:92`) | `max_pool_grad/op_kernel/max_pool_grad.cpp:42`、`:46` `op.Init(orig_x, orig_y, grads, y, workspace);` | 绑定 `pool_grad_common/op_kernel/arch35/max_pool_grad_simt.h:116`；**写** `:164`、`:198`；**读** `:266`、`:313`；取址 `:326`、`:409` | `N*C*Hout*Wout * (Hin*Win>INT32_MAX ? 8 : 4)` B | argmax 索引暂存区就在 16 MB 之后；删 16 MB ⇒ `:164` 首次写越界 |
| 2 | **MaxPool3DGrad** | `MaxPool3DGradSimtTiling`（prio 6）；6 个 SIMT TilingKey | `max_pool3d_grad/op_host/arch35/max_pool3d_grad_simt_tiling.cpp:249-257`：`argmaxSize = outShapeSize * 8`(`:252`，`outShapeSize` 来自 `:110` 输出 y 的 ShapeSize)；`currentWorkspace[0] = argmaxSize + sys_workspace`(`:255`) | `max_pool3d_grad/op_kernel/max_pool3d_grad.cpp:62,70,78,86,94,102` `op.Init(..., workspace);` | 绑定 `arch35/max_pool3d_grad_simt_kernel.h:87`；**写** `:148`、`:202`；**读** `:284`、`:346` | `N*C*Din*Hin*Win * 8` B | 同上 |
| 3 | **MaxPoolV3Grad** | **全部 TilingKey**（自由函数 tiling，`:284` 注册 `:526`；kernel 只有 2 个实例且都传 workspace） | `max_pool_v3_grad/op_host/arch35/max_pool_v3_grad_tiling.cpp:464-475`：`argmaxWorkspaceSize = argmaxCount*indicesSize`，再 `AddOverflow(..., WS_SYS_SIZE, ...)`；`workspaceSizes[0] = argmaxWorkspaceSize`(`:475`) | `max_pool_v3_grad/op_kernel/arch35/max_pool_v3_grad.cpp:47`、`:51` `op.Init(..., workspace);` | 复用 `pool_grad_common/op_kernel/arch35/max_pool_grad_simt.h:116`；写 `:164`/`:198`；读 `:266`/`:313` | `N*C*Hout*Wout * (needInt64Indices ? 8 : 4)` B | **无任何可删路径**，算子级整体保留 |
| 4 | **MaxPool3DWithArgmaxV2** | `MaxPool3DWithArgmaxV2BigKernelRegbaseTiling`（prio 3），**TilingKey 611110 且 `multiCoreNum>1`** | `max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_big_kernel_regbase.cpp:326-345`：`userWorkspace = CeilAlign(numSlots*sizeof(x_dtype),32) + CeilAlign(numSlots*sizeof(index_dtype),32)`(`:330-339`，`numSlots = coreNums_*multiCoreNum_`，`WS_ALIGN=32` `:23`)；`currentWorkspace[0] = sys_workspace + userWorkspace`(`:342`) | `max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2.cpp:183` `op.Init(x, y, indices, GetUserWorkspace(workspace));` | 绑定 `op_kernel/arch35/max_pool3d_with_argmax_v2_big_kernel_regbase.h:282-283`（同样以 `multiCoreNum>1` 为条件，`:277`）；**写** `:920`、`:926`；**读** `:944`、`:945` | `CeilAlign(numSlots*sizeof(T1),32) + CeilAlign(numSlots*sizeof(TINDEX),32)` B | 跨核 max 值/索引归约暂存区在 16 MB 之后 |
| 5 | **MaxPoolWithArgmaxV3** | `MaxPoolWithArgmaxV3BigKernelMulCoreTiling`（prio 4），**TilingKey 400001–400006** | `max_pool_with_argmax_v3/op_host/arch35/max_pool_with_argmax_v3_big_kernel_mul_core_tiling.cpp:147-153`：`sysWorkspace = WS_SYS_SIZE + VALUE_WORKSPACE_SIZE + INDEX_WORKSPACE_SIZE`(`:149`，常量 `:37/:28/:29`) = `16777216 + 256 + 512 = 16777984` | `max_pool_with_argmax_v3/op_kernel/max_pool_with_argmax_v3.cpp:128,135,142,149,156,163` `op.Init(x, y, argmax, workspace, &pipeBase, tilingData);` | 绑定 `op_kernel/arch35/max_pool_with_argmax_v3_big_kernel_mul_core.h:222`（`workspace+0`）、`:223`（`workspace+256`）；**写** `:552`、`:578`；**读** `:379`、`:394` | **768 B 固定**（`64*4 + 64*8`，与 shape 无关） | kernel 用裸 `workspace` 绑定，而该形参已含 16 MB 偏移，写入区间恰为 Host 追加的 768 B；删 16 MB ⇒ 写到分配区外 |
| 6 | **PSROIPoolingGradV2D** | **PRECOMPUTE_MODE_32/64、MATERIALIZE_MODE_32/64**（`op_kernel/arch35/psroi_pooling_grad_v2_d_tiling_key.h:18-23`） | `psroi_pooling_grad_v2_d/op_host/arch35/psroi_pooling_grad_v2_d_tiling.cpp`：系统区 `:311` `GetLibApiWorkSpaceSize()`；业务区 `BuildWorkspace`(`:474-496`，Precompute) / `BuildMaterializeWorkspace`(`:455-472`，Materialize)；求和 `:597-598`，落盘 `:626` | `op_kernel/arch35/psroi_pooling_grad_v2_d.cpp:23,26,29,32` `AscendC::GetUserWorkspace(workspace)` | 分段 `arch35/psroi_pooling_grad_v2_d_simt.h:281-285`（Precompute）、`:325-329`（Materialize）；读写 `:262-263`、`:287-311`、`:331-349` | Precompute：段序 `roiBatch(Q)→stableQ(Q)→batchOffsets(B+1)→coreCursor(B*coreNum)→bounds(4*Q*GA)`，每段先 `CeilAlign(cursor,128)` 再累加 `elements*E`（`AddWorkspaceSegment` `:115-123`，`WORKSPACE_ALIGN=128` `:52`，`E=4 或 8`）；Materialize：`roiBatch(Q,E)→bounds(4*Q*GA,E)→outputMeta(5*Y,E)→contribution(Y*Q,4B)→addMask(Y*Q,1B)`；上限 512 MB(`:54`)，超限回退 INDEX_MODE | 36 个算子中唯一业务区随 shape 线性增长者；5 个段全部落在 16 MB 之后 |

**共享代码影响**：#1 与 #3 共用同一 kernel 头 `pool_grad_common/op_kernel/arch35/max_pool_grad_simt.h`，两者裁决一致（均保留），kernel 侧无需拆分。

---

## 3. 共享 Host 代码约束（改动前必读）

| 共享实现 | Ascend950 消费者 | 本轮裁决 | 约束 |
|---|---|---|---|
| `pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.cpp:107-114`（`MaxPoolGradWithArgmaxTilingCommon::GetWorkspaceSize`，`WS_SYS_SIZE` `..._common.h:38`） | **MaxPoolGrad（NCHW 模板）**、MaxPoolGradWithArgmax（4 模板）、MaxPoolGradWithArgmaxV3（5 模板） | **不一致**：MaxPoolGrad 为「必须保留」算子 | **禁止把该基类整体改成 0**。必须在 `MaxPoolGradWithArgmaxBaseTiling`（`max_pool_grad_with_argmax_tiling.h:32`）与 `MaxPoolGradWithArgmaxV3BaseTiling`（`..._v3_tiling_base.h:35`）上分别新增算子级 override。当前 HEAD 补丁即采用此法，做法正确（§5） |
| `adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp:218-225` | AdaptiveAvgPool3d、AdaptiveMaxPool3d | 一致（均建议删除） | 可一并改；两者出包验证需分别覆盖 |
| `pool_3d_common/op_host/arch35/` 6 个 `Pool3D*Tiling` | AvgPool3D、MaxPool3D | 一致 | 可一并改；**注意 AvgPool3D config 含 ascend350** |
| `avg_pool/op_host/arch35/` 5 个模板 | AvgPool、AvgPoolV2 | 一致 | 可一并改；**config 含 ascend350** |
| `avg_pool_v2_grad/op_host/arch35/` 3 个模板 | AvgPoolV2Grad、AvgPoolGrad（`avg_pool_grad_*_tiling.h:24` 继承） | 一致 | 可一并改 |
| `max_pool_v3/op_host/arch35/max_pool_v3_tiling_base.cpp:538-545` | MaxPoolV3、MaxPoolV2 | 一致 | 可一并改；**MaxPoolV3 config 含 ascend350** |
| `adaptive_max_pool3d/op_host/adaptive_max_pool3d_tiling.cpp:104-110` | **非 950**：SmallPool(3)/BigPool(4)，服务 ascend910b / ascend910_93 / kirin9030 / kirinx90 | 不在本轮范围 | **不得修改**。Ascend950 上不可达（arch35 模板 prio 0/1/2 优先，且 `adaptive_pool3d_tiling.cpp:107-109` 对非 `DAV_3510` 返回 `GRAPH_PARAM_INVALID`） |

### 3.1 影响面外溢：ascend350

下列算子的 `op_host/config/` 同时含 `ascend350`，而 arch35 Host tiling 代码是**同一份**（CMake `get_target_dir`，`cmake/func.cmake:876-885`，`ascend350_355e → arch35`）：**AvgPool、AvgPoolV2、AvgPool3D、AvgPool3DGrad、MaxPoolV3、MaxPoolWithArgmax**。

- 这些算子改 workspace 会**同时改变 ascend350 的行为**。
- 机理上 ascend350 更安全：`is_support_workspace_offset()` 只对 `Ascend950` 返回 true（`ascendc_common_utility.py:412`），ascend350 的 wrapper 走 `GetUserWorkspace(workspace)` 分支；且其 `__NPU_ARCH__` 对应的 `RESERVED_WORKSPACE` 在 `kernel_utils_constants.h:264-267` 为 **0**。即 ascend350 上这 16 MB 本就是纯浪费。
- **但本报告未对 ascend350 做完整审计**，出包验证时必须把 ascend350 一并纳入。

### 3.2 Ascend950 上"哪些 Tiling 模板可达"的判定依据

模板选择由 `ops-nn/common/inc/op_host/tiling_templates_registry.h:93-124 DoTilingImpl` 按**优先级数值从小到大**遍历，`DoTiling()` 返回 `GRAPH_PARAM_INVALID` 则跳过下一个。arch35 模板通过在 `GetShapeAttrsInfo()` 里判 `!IsRegbaseSocVersion(context_) → GRAPH_PARAM_INVALID` 自我跳过；部分 legacy 模板反向门控（`IsRegbaseSocVersion → 跳过`）。本轮逐个核对的门控点：

```
adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_tiling.cpp:303        (入口分流)
adaptive_avg_pool3d/op_host/adaptive_avg_pool3d_tiling.cpp:260                  (入口分流)
avg_pool3_d_grad/op_host/avg_pool_3d_grad_tiling.cpp:885                        (入口分流)
avg_pool3_d/op_host/avg_pool3_d_tiling.cpp:687                                  (入口分流)
adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp:102-109        (NpuArch != DAV_3510 → PARAM_INVALID)
adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_tiling_base_arch35.cpp:204
adaptive_max_pool3d_grad/op_host/adaptive_max_pool3d_grad_tiling_base_arch35.cpp:123
max_pool3d_grad/op_host/arch35/max_pool3d_grad_tiling_base.cpp:447 / max_pool3d_grad_simt_tiling.cpp:85
max_pool3d_grad_with_argmax/op_host/max_pool3d_grad_with_argmax_tiling_base_arch35.cpp:369
max_pool_grad/op_host/arch35/max_pool_grad_tiling_base.cpp:404
max_pool_grad_with_argmax/op_host/arch35/max_pool_grad_with_argmax_tiling_simt.cpp:40
max_pool3d_with_argmax_v2/op_host/  arch35 侧: ksize_one:91 / nc_transpose:88 / gather:116 / simt:85 / big_kernel_regbase:39
                                    legacy 侧(反向): no_expand_indices:129 / bigkernel:33 / hugekernel:33 / nosplit:33 / splitd:33 / splith:33 / splitw:33
```

⇒ **结论：在 Ascend950 上，每个 OpType 只有其 arch35 模板可达**，清单①②的模板枚举据此成立。

---

## 4. 全算子裁决表（36 / 36）

「Kernel 入口 / 最终使用点」列：给出 Ascend950 实际编译的 kernel 入口（由 `op_host/*_def.cpp` 的 `ExtendCfgInfo("opFile.value", ...)` + `AddConfig("ascend950", ...)` 决定），以及 workspace 的最终使用点（"无"表示 arch35 路径上不存在 L3 级读写）。

| # | 算子 | 裁决 | arch35 可达模板（优先级） | Host 位置（基准 `1c3b061e23`） | Kernel 入口 / 最终使用点 | 共享影响 | 理由 |
|---|---|---|---|---|---|---|---|
| 1 | AdaptiveAvgPool2d | **建议删除** | 7 模板均继承 base | `adaptive_avg_pool2d_base_tiling.cpp:209-215` | `adaptive_avg_pool2d_apt.cpp:43`（`opFile.value=adaptive_avg_pool2d_apt`，`_def.cpp:41-42`）/ **无**（`:45` 仅判空守卫；`:32,36,58,63,68,71,73,75,77,82` 全 `op.Init(x,y)`） | 无 | 业务区 0；无 KFC/软同步/DFX 读写 |
| 2 | AdaptiveAvgPool2dGrad | **建议删除** | BigKernel(10)=0、SmallKernel(20)=16MB、Simt(50)→base=0 | `..._nchw_small_kernel_tiling.cpp:573-578` | `arch35/adaptive_avg_pool2d_grad.cpp:23` / **无**（形参零引用） | 无 | 同上；另两模板本就是 0，属同算子内不一致 |
| 3 | AdaptiveAvgPool3d | **建议删除** | ParaPool(0)/GatherTrans(1)/BigKernel(2)/Simt(3) | `adaptive_pool3d_common/.../adaptive_pool3d_tiling.cpp:218-225` | `adaptive_avg_pool3d_apt.cpp:25`（`_def.cpp:55-56`）/ **无**（`:34,40,46,52,57,62` 全 `op.Init(x,y)`） | **与 AdaptiveMaxPool3d 共用基类** | 业务区 0 |
| 4 | AdaptiveAvgPool3dGrad | **建议删除** | KsizeOne(5)/BigKernel(10)/SmallKernel(20)/Simt(50) | `..._ksize_one_tiling.cpp:86-91`、`..._ncdhw_tiling_common.h:217-223`、`..._tiling_base_arch35.cpp:253-259` | `adaptive_avg_pool3d_grad.cpp:48`（arch35 段 `:15/:28`）/ **无**；`_cast.h:84`、`_nc_large_cast.h:69` 的绑定在 `:93 #else` legacy 段 | 无 | 业务区 0；legacy 走 `:303` 分流 |
| 5 | AdaptiveMaxPool2d | **建议删除** | SIMT(0) | `max_pool2d_with_argmax_v2_simt_tiling.cpp:190-196` | `adaptive_max_pool2d.cpp:22` / **无**（`:31` `op.Init(x,y,indices)`） | `adaptive_max_pool2d_tiling.cpp:109-114` 为死代码 | 业务区 0 |
| 6 | AdaptiveMaxPool3d | **建议删除** | ParaPool(0)/BigKernel(1)/Simt(2) | 同 #3 | `adaptive_max_pool3d_apt.cpp:26`（`_def.cpp:80-81` `opFile.value=adaptive_max_pool3d_apt`）/ **无**（`:35,42,49,56,66,71` 全 `op.Init(x,y,indices)`） | 同 #3；**legacy `adaptive_max_pool3d.cpp:25,55,61,68` 属 910b/kirin，勿动** | v6 曾误引 legacy 文件，见 §6-M3 |
| 7 | AdaptiveMaxPool3DGrad | **建议删除** | Simt(1) | `..._simt_tiling.cpp:62-69` | `adaptive_max_pool3d_grad.cpp:28`（arch35 段 `:16/:25`）/ **无**：`:40,:46` 传 workspace，但 `arch35/..._simt.h:131-138` 未使用（`:134-136` 只绑 y/grad/argmax） | `..._tiling_base_arch35.cpp:175-182` 死代码 | "传参"≠"读写" |
| 8 | AvgPool | **建议删除** | NCHWSmall(0)/NHWCSmall(1)/BigKernel(2,已0)/NHWCBig(4)/Simt(19) | 4 处，见清单① #8 | `avg_pool_apt.cpp:51`（`_def.cpp:47-48`）/ **无**（12 个 TilingKey 全 `op.Init(x,y)`） | **与 AvgPoolV2 共用**；**外溢 ascend350** | 业务区 0 |
| 9 | AvgPool1D | **建议删除** | 单一 tiling 函数 | `arch35/avg_pool1_d_tiling.cpp:286-291` | `arch35/avg_pool1_d.cpp:20` / **无**（`:27` `Process(x,y,&tilingData)`，`_simt.h:134-135` 裸指针只取 x/y） | 无 | 业务区 0 |
| 10 | AvgPool3D | **建议删除** | OneKsize(0)/NcdhwSmall(10)/NcdhwBig(11)/SmallNDHWC(12)/BigNDHWC(13)/Simt(19) | 6 处，见清单① #10 | `avg_pool3_d_apt.cpp:53`（`_def.cpp:71-72`）/ **无**；`avg_pool3d_common.h:393` 的 `syncTensorsGM` 绑定被 `:388 #if __CCE_AICORE__ < 220` 限定为 310P | **与 MaxPool3D 共用**；**外溢 ascend350** | 业务区 0；arch35 上无三参软同步 |
| 11 | AvgPool3DGrad | **建议删除** | KsizeOne(0)/NCDHW(1)/NDHWC(3)/Simt(6) | `arch35/avg_pool3_d_grad_tiling_base.cpp:517-523`、`arch35/avg_pool3_d_grad_simt_tiling.cpp:99-103` | `avg_pool3_d_grad.cpp:32`（arch35 守卫 `:16` `__CCE_AICORE__==310 && __NPU_ARCH__==3510`）/ **无**（`:41,48,52,59,63,70,74` 全 `op.Init(grads,output)`）；`GetUserWorkspace` 在 `:92`，属 `:79 #else` | **外溢 ascend350** | **v6 误判更正**，见 §6-M2 |
| 12 | AvgPool3DV2 | **源码证据不足，暂缓删除** | 与 AvgPool3D 共用 `Tiling4AvgPool3D`（`avg_pool3_d_tiling.cpp:725`） | 同 #10（若改会连带生效） | **本仓无 `op_kernel/`、无 `op_host/config/`**，kernel 实现在仓外；下发点 `avg_pool3_d/op_api/avgpool3d.cpp:72` | 受 #10 改动连带影响 | **缺少什么**：该 OpType 在 Ascend950 上的 kernel 源码/二进制，无法确认其是否绑定 workspace。**不得以 AvgPool3D 的结论推断** |
| 13 | AvgPoolGrad | **建议删除** | NCHW(0)/NHWC(3)/SIMT(100)，全部继承 AvgPoolV2Grad | 同 #14 | `avg_pool_grad_apt.cpp:26`（`_def.cpp:57-58`）/ **无**（`:38,43,52,58,68,75` 全 `op.Init(input_grad,out_grad)`） | **与 AvgPoolV2Grad 共用** | 业务区 0 |
| 14 | AvgPoolV2 | **建议删除** | 同 #8 | 同 #8 | `avg_pool_v2_apt.cpp:50`（`_def.cpp:53-54`）/ **无** | 同 #8 | 业务区 0 |
| 15 | AvgPoolV2Grad | **建议删除** | NCHW(0)/NHWC(3)/SIMT(100) | `..._nchw_tiling.cpp:339-345`、`..._nhwc_tiling.cpp:344-350`、`..._simt_tiling.cpp:87-95`(PostTiling) | `avg_pool_v2_grad_apt.cpp:27`（`_def.cpp:62-63`）/ **无** | 与 AvgPoolGrad 共用 | 业务区 0 |
| 16 | Dilation2D | **建议删除** | 单一 tiling 函数，2 schMode | `arch35/dilation2_d_tiling.cpp:106-115` | `arch35/dilation2_d.cpp:23`（`_def.cpp:64-65`）/ **无**（`:31,:33` 不传） | 无 | `userWorkspaceSize` 恒 0 |
| 17 | GlobalLpPool | **当前无 16 MB 可删** | 4 个模板组合 | `arch35/global_lp_pool_tiling_arch35.cpp:590-593` **已为 0**（系统区也没有） | `arch35/global_lp_pool.cpp:23` / **无**：`:29` 传 workspace，但 `arch35/global_lp_pool_kernel.h:59-65` 形参在全文件 709 行内仅出现于签名 | 无 | 本就 0，无可删 |
| 18 | MaxPool3D | **建议删除** | MaxPool3D* 6 模板（继承 `Pool3D*Tiling`） | 同 #10 的六处 | `max_pool3_d_apt.cpp:48`（`_def.cpp:46-47`）/ **无**（13 个 TilingKey 全 `op.Init(x,y)`，形参零引用） | **与 AvgPool3D 共用** | 业务区 0 |
| 19 | MaxPool3DGrad | **必须保留**（+ 路径级可删） | 保留 Simt(6)；**可删** NCDHW 小核(0) | 保留 `..._simt_tiling.cpp:249-257`；可删 `..._tiling_base.cpp:514-519` | `max_pool3d_grad.cpp:25` / Simt 分支有读写（`arch35/max_pool3d_grad_simt_kernel.h:87,148,202,284,346`）；小核分支 `:36,42,48,54` 不传 | 无 | 见清单② #2 / 清单① #29 |
| 20 | MaxPool3DGradGrad | **建议删除** | 单一 schMode | `arch35/max_pool_3d_grad_grad_tiling.cpp:382-385` | `max_pool_3d_grad_grad.cpp:16`（`_def.cpp:56-58`）/ **无**（`:21` `(void)workspace;`） | 无 | 业务区 0；**需同步改 UT**（`test_..._tiling.cpp:27,60-61,82-83,104-105`） |
| 21 | MaxPool3DGradWithArgmax | **建议删除** | NCDHW(0)/Simt(5) | `..._tiling_base_arch35.cpp:441-448` | `max_pool3d_grad_with_argmax.cpp:50`（arch35 段 `:15/:46`）/ **无**（`:53` 守卫；`:61,66,71,76,82` 不传）；`_normal.h:120`、`_cutk_base.h:123` 在 `:86 #else`，`arch22/max_pool3d_grad_scatter_overlap_unified.h:62` 属 arch22 | legacy 走 `..._tiling_base.cpp:321-331`，独立 | **v6 误判更正**，见 §6-M4 |
| 22 | MaxPool3DWithArgmaxV2 | **必须保留**（+ 路径级可删） | 保留 BigKernelRegbase(3)/611110/`multiCoreNum>1`；**可删** KsizeOne(0)/NcTranspose(1)/Gather(2)/SIMT(4) | 保留 `..._tiling_big_kernel_regbase.cpp:326-345`；可删 `..._tiling_base.cpp:149-154`、`..._simt_tiling.cpp:257-262` | `max_pool3d_with_argmax_v2.cpp:64`（arch35 段 `:18/:82/:89`）/ 611110 有读写（`arch35/..._big_kernel_regbase.h:282-283,920,926,944,945`） | legacy 模板反向门控，不受影响 | 见清单② #4 / 清单① #30 |
| 23 | MaxPoolExt2 | **建议删除** | 单一 tiling 函数，2 schMode | `arch35/max_pool_ext2_tiling.cpp:269-274` | `max_pool_ext2_apt.cpp:28`（`_def.cpp:54-55`）/ **无**（`:36,:38` 不传） | 无 | 业务区 0 |
| 24 | MaxPoolGrad | **必须保留**（+ 路径级可删） | 保留 SIMT(100)；**可删** NCHW(0) | 保留 `..._tiling_simt.cpp:81-95`；可删需在 `MaxPoolGradTilingBase` 上新增 override（**禁改公共基类**） | `max_pool_grad.cpp:27` / SIMT 有读写（`pool_grad_common/op_kernel/arch35/max_pool_grad_simt.h:116,164,198,266,313`） | **NCHW 走公共基类**，见 §3 | 见清单② #1 / 清单① #28 |
| 25 | MaxPoolGradGradWithArgmax | **建议删除** | 单一 tiling 函数 | `arch35/max_pool_grad_grad_with_argmax_tiling.cpp:52-60` | `arch35/max_pool_grad_grad_with_argmax.cpp:25`（`_def.cpp:75-76`）/ **无**（`:33` 不传，`:31` 仅 `(void)x;`） | 无 | 业务区 0 |
| 26 | MaxPoolGradWithArgmax | **建议删除**（需算子级 override） | NHWCBigc(7)/NHWCMergeWc(8)/MergeHWC(9)/SIMT(10) | 在 `max_pool_grad_with_argmax_tiling.h:32` 的 `MaxPoolGradWithArgmaxBaseTiling` 上新增 override；基类现值 `pool_grad_common/.../max_pool_grad_with_argmax_tiling_common.cpp:107-114` | `max_pool_grad_with_argmax.cpp:45`（`_def.cpp:66-67`）/ **无**（16 个 TilingKey 全不传，形参零引用） | **公共基类被 MaxPoolGrad 共用**，见 §3 | 业务区 0，但不得整体改基类 |
| 27 | MaxPoolGradWithArgmaxV3 | **建议删除**（需算子级 override） | KsizeOne(0)/Simt(1)/NCHW(2)/NHWC(3)/NCHWScalar(10) | 在 `max_pool_grad_with_argmax_v3_tiling_base.h:35` 的 `MaxPoolGradWithArgmaxV3BaseTiling` 上新增 override | `max_pool_grad_with_argmax_v3.cpp:56`（`_def.cpp:68-69`）/ **无**（19 个 TilingKey 全不传） | 同 #26 | 同 #26 |
| 28 | MaxPoolV2 | **建议删除** | SmallKernel(0)/NHWCSmall(1)/BigKernel(2)/NHWCBig(4) | `max_pool_v3/op_host/arch35/max_pool_v3_tiling_base.cpp:538-545` | `max_pool_v2_apt.cpp:32`（`_def.cpp:60-61`）/ **无**（6 个 TilingKey 全 `op.Init(x,y)`） | **与 MaxPoolV3 共用** | 业务区 0 |
| 29 | MaxPoolV3 | **建议删除** | 同 #28 | 同 #28 | `max_pool_v3_apt.cpp:31`（`_def.cpp:54-55`，`:34 KERNEL_TYPE_AIV_ONLY`）/ **无** | 同 #28；**外溢 ascend350** | 业务区 0 |
| 30 | MaxPoolV3Grad | **必须保留**（无可删路径） | 全部 TilingKey | `arch35/max_pool_v3_grad_tiling.cpp:464-475` | `arch35/max_pool_v3_grad.cpp:33`（`_def.cpp:75-76`）/ 有读写（复用 `max_pool_grad_simt.h:116,164,198,266,313`） | 与 MaxPoolGrad 共用 kernel 头 | 见清单② #3 |
| 31 | MaxPoolWithArgmax | **建议删除** | Nhwc(20)/SIMT(100) | `max_pool_with_argmax_tiling_base.cpp:313-320` | `max_pool_with_argmax.cpp:51`（`_def.cpp:60-61`）/ **无**（16 个 TilingKey 全 `op.Init(x,y,argmax)`，形参零引用） | **外溢 ascend350** | 业务区 0。UT 里的 `16*1024*1024`（`tests/ut/op_kernel/test_max_pool_with_argmax.cpp:56`）是 CPU 仿真 GmAlloc，非断言 |
| 32 | MaxPoolWithArgmaxV3 | **必须保留**（+ 路径级可删） | 保留 MulCore(4)/400001–400006；**可删** Gather(0)/BigKernel(6)/Nhwc(20)/SIMT(100) | 保留 `..._big_kernel_mul_core_tiling.cpp:147-153`；可删 `..._tiling_base.cpp:255-261` | `max_pool_with_argmax_v3.cpp:49`（`_def.cpp:60-61`）/ MulCore 有读写（`arch35/..._big_kernel_mul_core.h:222,223,552,578,379,394`） | 无 | 见清单② #5 / 清单① #31 |
| 33 | PSROIPoolingGradV2D | **必须保留**（无可拆分路径） | PRECOMPUTE_*/MATERIALIZE_* 消费；INDEX_MODE_* 业务区 0 但共用同一 `ConfigureResources` | `arch35/psroi_pooling_grad_v2_d_tiling.cpp:311,455-472,474-496,594-598,624-626` | `arch35/psroi_pooling_grad_v2_d.cpp:16`（`_def.cpp:56-57`）/ 有读写（`arch35/..._simt.h:281-285,325-329,262-263`） | 无 | 见清单② #6 |
| 34 | PSROIPoolingV2 | **建议删除** | INDEX_MODE_32/64 | `arch35/psroi_pooling_v2_tiling_arch35.cpp:398-401` | `arch35/psroi_pooling_v2.cpp:21`（`_def.cpp:55-56`）/ **无**（`:27,:29` 不传） | 无 | 业务区 0；**需同步改 UT**（`test_..._tiling.cpp:101-102`） |
| 35 | ROIPooling | **建议删除** | 单一 schMode | `arch35/roi_pooling_tiling_arch35.cpp:229-238` | `roi_pooling_apt.cpp:18`（`_def.cpp:59-60`）/ **无**：`:26` 传入，`arch35/roi_pooling_simt.h:188` `(void)workspace;` | 无 | Host 注释本就写"仅系统 workspace，无用户 workspace" |
| 36 | AvgPool1DAvgMatrix | **当前无 16 MB 可删** | 无（纯 AICPU） | 无 tiling、无 `GetWorkspaceSizes` 调用 | `op_kernel_aicpu/`（`CMakeLists.txt:25-29 add_aicpu_cust_kernel_modules`），无 `op_host/config/` | 无 | 不适用 AscendC workspace |

**数量校验**：建议删除 27（#1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,18,20,21,23,25,26,27,28,29,31,34,35）+ 必须保留 6（#19,22,24,30,32,33）+ 证据不足 1（#12）+ 无可删 2（#17,36）= **36** ✔
其中同时出现在清单①路径级的「必须保留」算子 4 个：#19、#22、#24、#32（#30 全路径保留、#33 不可拆分，不在清单①）。

---

## 5. 当前分支 HEAD 补丁（`f5ff182d57`，27 文件）逐项对照

**审计基准是 `origin/master`（补丁前）**，下表判断该补丁相对本轮清单①的覆盖情况。

### 5.1 已覆盖（21 处，方向与本轮结论一致）

| 补丁修改的文件 | 对应清单① | 判定 |
|---|---|---|
| `adaptive_avg_pool2d/op_host/arch35/adaptive_avg_pool2d_base_tiling.cpp` | #1 | **已覆盖**（一处即覆盖 7 个模板） |
| `adaptive_avg_pool2d_grad/op_host/arch35/adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.cpp` | #2 | **已覆盖**（该算子唯一非 0 点） |
| `adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_ksize_one_tiling.cpp` | #4① | **已覆盖** |
| `adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_tiling_base_arch35.cpp` | #4③ | **已覆盖**（Simt(50)） |
| `adaptive_max_pool2d/op_host/max_pool2d_with_argmax_v2_simt_tiling.cpp` | #5 | **已覆盖** |
| `adaptive_max_pool3d_grad/op_host/adaptive_max_pool3d_grad_simt_tiling.cpp` | #7 | **已覆盖** |
| `adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.cpp` | #3 + #6 | **已覆盖**（一处覆盖两个算子） |
| `avg_pool/op_host/arch35/avg_pool_common_nchw_small_kernel_tiling.cpp` | #8① | **已覆盖** |
| `avg_pool/op_host/arch35/avg_pool_common_nhwc_small_kernel_tiling.cpp` | #8② | **已覆盖** |
| `avg_pool/op_host/arch35/avg_pool_big_kernel_nhwc_tiling.cpp` | #8③ | **已覆盖** |
| `avg_pool/op_host/arch35/avg_pool_simt_tiling.cpp` | #8④ | **已覆盖**（#8 四处齐全 ⇒ AvgPool、AvgPoolV2 完整） |
| `avg_pool1_d/op_host/arch35/avg_pool1_d_tiling.cpp` | #9 | **已覆盖** |
| `avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_nchw_tiling.cpp` | #14① | **已覆盖** |
| `avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_nhwc_tiling.cpp` | #14② | **已覆盖** |
| `avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_simt_tiling.cpp` | #14③ | **已覆盖**（#14 三处齐全 ⇒ AvgPoolV2Grad、AvgPoolGrad 完整） |
| `dilation2_d/op_host/arch35/dilation2_d_tiling.cpp` | #15 | **已覆盖** |
| `max_pool3d_grad_with_argmax/op_host/max_pool3d_grad_with_argmax_tiling_base_arch35.cpp` | #18 | **已覆盖** |
| `max_pool_ext2/op_host/arch35/max_pool_ext2_tiling.cpp` | #19 | **已覆盖** |
| `max_pool_grad_grad_with_argmax/op_host/arch35/max_pool_grad_grad_with_argmax_tiling.cpp` | #20 | **已覆盖** |
| `max_pool_grad_with_argmax/op_host/arch35/max_pool_grad_with_argmax_tiling.h` + `..._tiling_base.cpp` | #21 | **已覆盖，且做法正确** —— 在算子级 `MaxPoolGradWithArgmaxBaseTiling` 上新增 override，未动公共基类 |
| `max_pool_grad_with_argmax_v3/op_host/arch35/max_pool_grad_with_argmax_v3_tiling_base.h` + `.cpp` | #22 | **已覆盖，做法正确**（同上） |
| `max_pool_with_argmax/op_host/max_pool_with_argmax_tiling_base.cpp` | #25 | **已覆盖** |
| `roi_pooling/op_host/arch35/roi_pooling_tiling_arch35.cpp` | #27 | **已覆盖** |

### 5.2 漏改（清单①中补丁未触及的位置，共 15 处）

| 清单① | 漏改位置 | 影响算子 | 说明 |
|---|---|---|---|
| #4② | `adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_ncdhw_tiling_common.h:217-223` | AdaptiveAvgPool3dGrad | **同算子内漏改**：补丁改了 KsizeOne(5) 与 Simt(50)，但 BigKernel(10)、SmallKernel(20) 走 `AdaptiveAvgPool3dGradNCDHWTilingCommon`（`:92` 继承 BaseV35）的 override，仍为 16 MB。**会造成同一算子不同 TilingKey 行为不一致** |
| #10①~⑥ | `pool_3d_common/op_host/arch35/` 六个文件（`pool_3d_one_kize_tiling.cpp:70-77`、`pool_3d_ncdhw_small_kernel_tiling.cpp:223-230`、`pool_3d_ncdhw_big_kernel_tiling.cpp:100-107`、`pool_3d_small_kernel_ndhwc_tiling.cpp:578-585`、`pool_3d_big_kernel_ndhwc_tiling.cpp:59-66`、`pool_3d_simt_tiling.cpp:62-68`） | AvgPool3D、MaxPool3D | 补丁提交说明将二者列为"构建证据不足"而排除；本轮源码链已闭合，属漏改 |
| #11①② | `avg_pool3_d_grad/op_host/arch35/avg_pool3_d_grad_tiling_base.cpp:517-523`、`..._simt_tiling.cpp:99-103` | AvgPool3DGrad | 补丁以"kernel 经 `workspaceGm.SetGlobalBuffer` 真实绑定"为由排除，**该理由不成立**（绑定在 legacy `#else`，见 §6-M2） |
| #17 | `max_pool_3d_grad_grad/op_host/arch35/max_pool_3d_grad_grad_tiling.cpp:382-385` | MaxPool3DGradGrad | 补丁以"UT 断言写死 16 MB"为由排除，**理由成立**（`test_..._tiling.cpp:27`）；但属"需同步改 UT"，不是"不能删" |
| #23/#24 | `max_pool_v3/op_host/arch35/max_pool_v3_tiling_base.cpp:538-545` | MaxPoolV2、MaxPoolV3 | 同 #10，补丁按"构建证据不足"排除 |
| #26 | `psroi_pooling_v2/op_host/arch35/psroi_pooling_v2_tiling_arch35.cpp:398-401` | PSROIPoolingV2 | 补丁以"UT 断言 `>0`"为由排除，**理由成立**；属"需同步改 UT" |
| #28 | MaxPoolGrad NCHW 路径（需新增算子级 override） | MaxPoolGrad | 路径级可删，补丁未做 |
| #29 | `max_pool3d_grad/op_host/arch35/max_pool3d_grad_tiling_base.cpp:514-519` | MaxPool3DGrad | 路径级可删（小核），补丁未做 |
| #30 | `max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_base.cpp:149-154`、`..._simt_tiling.cpp:257-262` | MaxPool3DWithArgmaxV2 | 路径级可删（14 个 TilingKey），补丁未做 |
| #31 | `max_pool_with_argmax_v3/op_host/arch35/max_pool_with_argmax_v3_tiling_base.cpp:255-261` | MaxPoolWithArgmaxV3 | 路径级可删（10 个 TilingKey），补丁未做 |

### 5.3 可能误改 / 无效改动（2 处）

| 补丁修改的文件 | 判定 | 说明 |
|---|---|---|
| `adaptive_max_pool3d/op_host/adaptive_max_pool3d_tiling.cpp`（`AdaptiveMaxPool3dTilingBase::GetWorkspaceSize`，`:104-110`，`ASCENDC_WORKSPACE` `:29`） | **⚠ 可能误改** | 该基类只被 **legacy** 模板 `AdaptiveMaxPool3dSmallPoolTiling`(prio 3)、`AdaptiveMaxPool3dBigPoolTiling`(prio 4) 继承（`adaptive_max_pool3d_tiling.h:152,169`）。**Ascend950 上不可达**（arch35 模板 prio 0/1/2 优先，且 `adaptive_pool3d_tiling.cpp:107-109` 对非 `DAV_3510` 返回 `GRAPH_PARAM_INVALID`）；实际服务对象是 **ascend910b / ascend910_93 / kirin9030 / kirinx90**（`op_host/config/` 五个芯片目录）。把它改成 0 是在**改非 950 芯片的行为**，超出本轮整改范围，建议回退该文件 |
| `adaptive_max_pool2d/op_host/adaptive_max_pool2d_tiling.cpp`（`AdaMaxPool2dBaseTiling::GetWorkspaceSize`，`:109-114`） | **无效改动（死代码）** | 该 OpType 只注册了 `AdaMaxPool2dTilingSIMT`（`max_pool2d_with_argmax_v2_simt_tiling.cpp:223`），而 SIMT **override 了** `GetWorkspaceSize`（`adaptive_max_pool2d_simt_tiling.h:58`）。基类实现无调用点，改不改都无行为影响。可保留（清理死代码）也可回退 |

### 5.4 补丁未触及、且本轮也不建议触及

| 文件 | 说明 |
|---|---|
| `pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.cpp:107-114` | 公共基类，被「必须保留」的 MaxPoolGrad(NCHW) 共用。补丁**正确地**没有改它 |
| 清单② 的 6 个必须保留位置 | 补丁全部未触及，**方向安全** |

---

## 6. 对 v6 报告的修正（分类数量、分组去重、自相矛盾处）

| 编号 | v6 的问题 | v7 更正 |
|---|---|---|
| **M1 分类口径** | v6 把 28 个算子全部归为「待验证」，理由是"无 Ascend950 实机验证"。这把**源码结论**与**设备验证**混为一谈，导致"可删除 = 0"，报告无法用于下一步整改 | v7 拆成两层：源码层给出「建议删除 27 / 必须保留 6 / 证据不足 1 / 无可删 2」；设备验证单列为出包后的准入条件（§8）。"未实机验证"**不再**作为归入「证据不足」的理由 |
| **M2 AvgPool3DGrad** | v6 §6 表 #11 已标注"v5 误判"，但仍归「待验证」，且补丁仍以旧理由排除 | 本轮再次逐行核实：arch35 守卫 `avg_pool3_d_grad.cpp:16`（`__CCE_AICORE__==310 && __NPU_ARCH__==3510`），7 个分支全部 `op.Init(grads, output)`；`GetUserWorkspace` 在 `:92`，位于 `:79 #else` 之后 ⇒ 改判**建议删除**，并在 §5.2 标为漏改 |
| **M3 AdaptiveMaxPool3d** | 同上 | 950 编译单元由 `adaptive_max_pool3d_def.cpp:80` `opFile.value = adaptive_max_pool3d_apt` 决定，入口 `adaptive_max_pool3d_apt.cpp:26`，6 个分支全 `op.Init(x, y, indices)` ⇒ **建议删除**；并新增 §5.3 指出补丁改错了 legacy 文件 |
| **M4 MaxPool3DGradWithArgmax 等 4 个"守卫"算子** | v6 已更正"守卫≠消费"，但仍归「待验证」 | ⇒ 全部改判**建议删除** |
| **M5 分组重复** | v6 §7.2 的 A/B/C/D/E 五组存在跨组重复，脚注自认"合计 27，去重后 28"，属自相矛盾 | v7 取消分组，改为清单①（28 个修改点，27 个算子级 + 4 个路径级条目）+ 清单②（6 项），**每个修改点只出现一次**；算子级归属见 §4 全表，数量在 §0 与 §4 末尾两次校验 |
| **M6 「必须保留」算子的其余 TilingKey** | v6 只在备注里提了一句"路径级可删"，没有给出可操作的修改位置 | v7 清单① 1.B 给出 4 个算子的具体模板、TilingKey 与修改位置（#28~#31），并注明哪些模板必须同时保留 |
| **M7 模板可达性未论证** | v6 未说明"为什么 Ascend950 上只有 arch35 模板可达" | v7 §3.2 给出 `DoTilingImpl` 优先级遍历机制（`tiling_templates_registry.h:93-124`）+ 逐个门控点行号 |
| **M8 影响面外溢未提示** | v6 未提及 ascend350 | v7 §3.1 列出 6 个 config 含 `ascend350` 的算子，指出 arch35 Host tiling 是同一份代码（`cmake/func.cmake:876-885`），改动会外溢 |
| **M9 AdaptiveAvgPool3dGrad 修改点不全** | v6 §6 表 #4 列了 3 处，但未指出补丁只改了其中 2 处 | v7 §5.2 明确 `adaptive_avg_pool3d_grad_ncdhw_tiling_common.h:217-223` 漏改 |
| **M10 基准 commit** | v6 基准为 `09f82bf820` | v7 基准更新为 `1c3b061e23`；差异仅 2 个 AICPU 文件，AscendC 行号不变（§0） |

v6 中继续成立、本轮复核无误的结论（不重复展开）：
- `GetLibApiWorkSpaceSize()` 在 arch 3510 / 2201 返回 16 MiB，其余返回 2 MiB（`libtiling_api.a::platform_ascendc.cpp.o` 反汇编，v6 §4.1）；与 `RESERVED_WORKSPACE`（`kernel_utils_constants.h:262-263`）逐字节相等。
- Ascend950 wrapper 恒为 `workspace + RESERVED_WORKSPACE`；kernel 形参已含偏移，故 kernel 里写裸 `workspace` 与写 `GetUserWorkspace(workspace)` 同址。
- arch35 上 36 个算子的 `SyncAll` 全部为**无参硬件同步**（`dav_3510/kernel_operator_sync_impl.h:160-215`），无三参软同步；无 `REGIST_MATMUL_OBJ` / `REGIST_CUBE_OBJ` / `KfcServer` / `Matmul<`；无 `GetSysWorkSpacePtr()` / `printf` / `DumpTensor`。
- DataCopy 的 GM 溢出检查虽取 `GetSysWorkSpacePtr()`，但 `CheckGmMemOverflowNormal` 首行即 `(void)(workSpace);`，检查表 `g_oomAddrArange` 为 `__BLOCK_LOCAL__`（UB），不落 GM。
- DFX（print/assert/timestamp）的 `debugBufSize` 由 nnopbase 框架追加在 workspace 头部（`opbase/src/nnopbase/individual_op/executor/indv_executor.cpp:824-829`、`indv_dump.cpp:233`），不由算子 tiling 提供。

---

## 7. 版本适用性限制（CANN 9.1.0 vs 目标 9.2.0）

本仓为 ops-nn **9.2.0**（`version.cmake:11`），本机只有 **CANN 9.1.0**。**下列工具链/平台层结论只在能拿到的 9.1.0 源码与二进制上成立**，未在 9.2.0 上验证，不得当作 9.2.0 的既定事实：

| # | 实现点 | 9.1.0 实测基线 | 若 9.2.0 不同的后果 |
|---|---|---|---|
| D-1 | `asc_op_compile_base/asc_op_compiler/compile_op.py:418-427` | Ascend950 恒生成 `workspace + AscendC::RESERVED_WORKSPACE` | 清单② 6 项的越界机理需重算 |
| D-2 | `ascendc_common_utility.py:405-414` `is_support_workspace_offset()` | 仅 `Ascend950` 为 true | ascend350 等的影响面判断需重做（§3.1） |
| D-3 | `asc/impl/basic_api/utils/kernel_utils_constants.h:262-267` `RESERVED_WORKSPACE` | 3510→16 MB；3003/3113→0 | Host 预留值需同步 |
| D-4 | `libtiling_api.a::GetLibApiWorkSpaceSize()` | 3510/2201→16 MiB；其余→2 MiB；未知 arch→`0xFFFFFFFF` | 与 D-3 必须相等，否则契约破裂 |
| D-5 | `dav_3510/kernel_operator_sync_impl.h:160-215` `SyncAllImpl()` | AIV-only 走硬件同步，不占 GM | 若回退软同步，所有用无参 `SyncAll()` 的算子会新增 `usedCores×32 B` GM 需求 |
| D-6 | `opbase` `indv_executor.cpp:824-829,1293-1307`、`indv_dump.cpp:233` | DFX `debugBufSize` 由框架追加在 workspace 头部 | 若改为要求算子自带，所有 tiling 都要加量 |
| D-7 | `ops-nn/common/inc/op_host/tiling_templates_registry.h:93-124` | 按优先级数值升序遍历，`GRAPH_PARAM_INVALID` 跳过 | 模板可达性判断（§3.2）需重做 |

**9.2.0 源码本机不可得**：以上 D-1~D-6 属 CANN 包内实现，本仓不含对应源码，**无法在本轮核实**。最小比对方法：拿到 9.2.0 后对 D-1/D-2 diff 两个 `.py`，对 D-3/D-5 diff 两个头文件，对 D-4 重跑 `ar x libtiling_api.a && objdump -d -C platform_ascendc.cpp.o`，对 D-6 比 opbase 对应 commit，D-7 在本仓内 diff。任一条不同，相应结论需重开。

**本报告不把版本差异或设备验证缺失当作已证明的安全性。** 清单① 的「建议删除」仅表示**源码层面证据已闭合，可以进入修改与出包验证**。

---

## 8. 出包验证准入条件（由你执行，本报告不代替）

对清单① 的每个条目，建议按下列口径验证；未通过的条目应回退该处修改，而非整批回退。

| 检查项 | 口径 |
|---|---|
| **Workspace Bytes** | 对该算子每一个受影响的 TilingKey，实测 `aclnnXxxGetWorkspaceSize` 返回值 / tiling 输出的 `workspaceSizes[0]`，应等于"业务区大小"（清单① 全部为 **0**；清单② 保留项为 `16 MB + 业务区`） |
| **TilingKey 覆盖** | 用例集必须命中该算子 §4 表中列出的**全部 arch35 模板**；特别是 §5.2 指出的"同算子内不一致"场景（AdaptiveAvgPool3dGrad 的 4 个模板、AvgPool/AvgPoolV2 的 5 个模板） |
| **功能 / 精度** | 与修改前基线逐用例比对 |
| **内存检查** | 开内存越界检测跑一遍；重点关注 `workspaceSize == 0` 时框架传入的指针语义（aclnn 路径已确认 `opbase/.../indv_executor.cpp:1296` 原样透传调用方指针，GE 图模式未取证） |
| **DFX 场景** | 至少一条用例在开启 print/assert/timestamp 的构建下跑通，确认框架追加的 `debugBufSize` 不受影响 |
| **芯片覆盖** | §3.1 列出的 6 个算子须同时在 **ascend350** 上验证 |
| **UT 同步** | MaxPool3DGradGrad（`test_max_pool_3d_grad_grad_tiling.cpp:27,60-61,82-83,104-105`）与 PSROIPoolingV2（`test_psroi_pooling_v2_tiling.cpp:101-102`）必须同批改 UT，否则 UT 必红 |
| **回归范围** | 共享基类改动（§3）需回归全部共用算子；`pool_grad_common` 公共基类**不得**改动，MaxPoolGrad 必须回归 |

---

## 9. 终检

| 检查项 | 结果 |
|---|---|
| 裁决表行数 = 算子总数 | **36 = 36** ✔ |
| 四类数量自洽 | 建议删除 27 + 必须保留 6 + 证据不足 1 + 无可删 2 = **36** ✔（§0 与 §4 末尾两处独立校验） |
| 清单① 与清单② 是否按路径写清 | 是。清单① 1.A 为算子级（27 条，28 个修改点），1.B 为路径级（4 条，注明必须同时保留的模板）；清单② 6 条，逐条给 TilingKey |
| 同时出现在两份清单的算子 | 4 个：MaxPool3DGrad、MaxPool3DWithArgmaxV2、MaxPoolGrad、MaxPoolWithArgmaxV3。MaxPoolV3Grad（全路径保留）与 PSROIPoolingGradV2D（不可拆分）只在清单② |
| 是否以"无实机验证"为由归入「证据不足」 | **否**。「证据不足」只有 AvgPool3DV2 一项，理由是本仓无 kernel 实现与 config，调用链无法闭合 |
| 是否凭相似算子推断 AvgPool3DV2 | **否**。明确写出"不得以 AvgPool3D 的结论推断"，并指出它会被 #10 的改动连带影响，需先取得仓外 kernel 证据 |
| 公共 Tiling 函数是否按不可整体改处理 | 是。§3 首行即 `max_pool_grad_with_argmax_tiling_common.cpp:107-114` 禁改，清单① #21/#22/#28 给出 override 方案 |
| arch35 预处理分支 / opFile.value 是否逐项核对 | 是。§4 每行给出 kernel 入口与 `_def.cpp` 行号；带 `#if` 守卫的 5 个算子（AdaptiveAvgPool3dGrad、AdaptiveMaxPool3DGrad、AvgPool3DGrad、MaxPool3DGradWithArgmax、MaxPool3DWithArgmaxV2）单列守卫行号 |
| AvgPool3DGrad / AdaptiveMaxPool3d 是否重新核实 | 是。§6-M2、M3，并在 §5.2 / §5.3 标出补丁的对应问题 |
| 是否把补丁现状当作原始 workspace 大小 | **否**。基准为 `origin/master@1c3b061e23`（补丁前），补丁在 §5 单独对照 |
| 9.2.0 缺源码是否单列 | 是。§7，D-1~D-6 明确标注"本仓不含，本轮无法核实" |
| 本轮是否编译/运行/设备验证 | **否**。纯源码研判 |
| 本轮仓库改动 | **仅 `pooling_16mb_workspace_audit_report.md`**。未改算子代码，未提交，未推送 |

> **再次声明**：本报告是**静态整改建议**。清单① 的「建议删除」表示可以进入修改和出包验证，**不表示已经验证安全**；最终是否通过，由你出包后按对应 TilingKey 验证 Workspace Bytes、功能、精度和内存检查决定。
