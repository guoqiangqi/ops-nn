# quant_batch_matmul_v4 scaleAB scale-NZ GM 直传 — 独立验收复审报告

## Round 0 审查报告（独立验收复审）

- **审查日期**：2026-09-16
- **审查者**：Reviewer（独立验收复审，不复用开发者任何自报结果）
- **被审对象**：分支 `feat/qbmm_v4_scaleab_scale_nz`，commit `cd2fa9ee5f`（基线 `feat/qbmm_v4_scaleab_weight_nz_91` @ 39e54ece7e）
- **判定**：**PASS WITH NOTES**
- **总分**：**89 / 100**

---

## 1. 各审查项结论与证据

### A. 独立构建与精度验证（35/40）

#### A1 三 case 独立复跑（全部通过，与开发者自报一致）

| case | 结果 | DYN_PERF(ms) | DYN_GOLD | DYN_MEM |
|------|------|--------------|----------|---------|
| scaleAB_e4m3_e4m3_scalenz_quant_nz（新） | **PASS** | 4.944 | PASS | OK,OK |
| scaleAB_e4m3_e4m3_quant_nz_20250416（回归） | **PASS** | 5.172 | PASS | OK,OK |
| scaleAB_e4m3_e4m3_quant_nd_400_448_448（回归） | **PASS** | 4.624 | PASS | OK,OK |
| QuantBatchMatmulV6_mx_noalign_20250416_0073（FP4 CMCT 附加验证） | **PASS** | 6.587 | PASS | OK,OK |

- 环境与命令：容器 hrz_dev_910，CANN 9.1.0，`ttk kernel -i <repo CSV> -t <case> --plugin qbmmv4_kernel_golden.py`，未复用开发者任何日志。
- 附加验证了 FP4 MX case 以确认 CMCT 路径未被误伤（B4 运行时证据）。
- 注意：新 scaleNZ case 依赖 golden 插件的 `format_transform` 钩子（ttk 内建 NZ 变换不认识 scale-NZ 排布，无 plugin 时 INPUT_GEN_FAILURE——已实测确认，属预期行为而非缺陷）。

#### A2 逐位一致性独立复现（成功）

方法：ttk manual-data prepare/replay 机制做受控对比。
1. 以 `--seed 4242 --dump full` 跑 scaleND case，取得设备输入/输出；
2. prepare 模式生成 scaleNZ case 手工数据骨架，将 x1/x2 原样保留（md5 与 scaleND run 逐字节一致：`5547eb94...`/`c926a904...`），scale 输入用 golden 脚本 `nd_to_scale_nz` 打包、golden 用 scaleND run 的 golden（逻辑等价）；
3. replay 运行 scaleNZ case，比对设备输出。

结果：
- scaleND run 输出 md5 = `00ee9b17cf1f95ffa40f818e78b02c43`
- scaleNZ replay 输出 md5 = `00ee9b17cf1f95ffa40f818e78b02c43`
- 577,024 个 BF16 元素 `np.array_equal == True`，**逐位一致**。
- 开发者自报 md5（`42a69e9a...`）因输入数据不同不可直接比对，但"同逻辑输入 → 输出逐位一致"的结论被独立确认。

#### A3 编译产物来源验证（通过）

- 预处理产物 `#line` 指向 `/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn/.../ascendc/quant_batch_matmul_v4/arch35/`；
- vendors 部署源与仓库 commit 源 5 个核心文件 md5 三方一致（repo / built-in / vendors）；
- 编译 kernelList 含 tiling key **8209**（MX+B_TRANS+weightND+**SCALE_NZ**）与 **8465**（MX+B_TRANS+weightNZ+**SCALE_NZ**），旧源码（.bak）不可能产生 bit13 key——编译确实来自新源码。

#### A4 seed 压力测试发现（扣分主因，见问题 #1）

`--seed 4242` 下 scaleND 回归 case 出现 DYN_GOLD FAIL：577,024 元素中 5 个与 golden 不一致（4 个恰为 1 BF16 ULP，1 个绝对差 1.5e-5≪atol）。多 seed 抽样（1/7/123/4242）：1/4 触发。定性：NPU 累加顺序与 CPU golden 的 BF16 舍入边界差异，**非本改动引入**（证据：受控对比下 scaleNZ 与 scaleND 输出逐位相同，即两路径数值行为完全等价；FAIL 发生在基线 scaleND 路径本身）。但默认 seed 为时间随机（每次运行数据不同），"case PASS"具有统计性质，开发者自报 PASS 为真但不完备。

### B. 代码正确性（27/30）

#### B1 scale_ab_mx_blaze.h（通过）

`.bak_scale_nz` 与当前文件的 diff 精确等于设计基线声明：
- 模板签名 `template <bool IS_WEIGHT_NZ, bool IS_SCALE_NZ>` ✓
- `MakeLayoutScaleA`：IS_SCALE_NZ → `FrameLayoutFormat<ZZLayoutPtn, Int<SCALE_C0>>` ✓；非 NZ 分支（AutoScaleBLayout 条件 + ScaleADN/ScaleAND per IsTrans）逐字保留 ✓
- `MakeLayoutScaleB`：IS_SCALE_NZ → `FrameLayoutFormat<NNLayoutPtn, Int<SCALE_C0>>` ✓；非 NZ 分支逐字保留 ✓
- GM tensor 构造与 Slice 代码零改动（diff 无该区域行）✓
- `#include "c_api/sync/sync.h"` 位于 blaze include 之前（asc_lock 修复）✓

#### B2 越界/正确性（通过，数学推导 + 运行时双重验证）

- `SCALE_C0=2`、`MXFP_DIVISOR_SIZE=64`、`MXFP_MULTI_BASE_SIZE=2`（blaze common_utils.h 实测）→ `scaleKLen = ceil(k/64)*2` 恒为偶数；
- ZZ FrameLayout 物理排布 `[m/16][scaleKLen/2][16][2]`、NN 物理排布 `[n/16][scaleKLen/2][16][2]`（layout_pattern.h 逐 stride 推导），与声明排布及 golden 打包/解包完全一致；总长 `Align16(m/n)*scaleKLen` 与 CSV storage shape 吻合（m=184: 12×3×16×2=1152=192×6 ✓；n=3136: 196×3×16×2=18816 ✓）；
- solver `baseM/baseN = Align(min(dim,256),16)`、tail-split 的 `newTailMain = Align(...,16)` → 调度器产出的 mOffset/nOffset 恒为 16 对齐，切片落在帧边界上；m=184（11.5×16，尾块 8 行）实测精度通过，GM 侧 padded 分配保证帧对齐读取不越界；
- L1 侧（`block_mmad_qbmm_mx.h` 的 `CopyScalesInL1`）本来就是 scaleA=ZZ / scaleB=NN，与 GM 侧 ZZ/NN 配对命中 routing.h 的 `CopyGmToCbufScaleAZz2Zz`（ZZ→ZZ）/`CopyGmToCbufScaleBNn2Nn`（NN→NN）点对点直拷路径——设计基线 1 的"block mmad 与 tensor API 零改动"经 4 处文件 md5 一致性验证（include/blaze_old/built-in OPP/vendors OPP）。

#### B3 tiling key bit13 与截断机制（通过）

- 位布局：TRANS(2b)+QUANT_TYPE(4b)+OPTION_ATTRS(2b)+WEIGHTNZ(1b)+KERNEL_TEMPLATE_TYPE(4b)+SCALE_NZ(1b) → SCALE_NZ 落在 **bit 13** ✓；
- CANN 9.1.0 `template_argument.h` 的 `FastEncodeTilingKeyDirect` 确有 `minSize = std::min(declareParams.size(), args.size())` 截断——旧 5 参调用（perblock/pergroup/asw/pregroup_arch35/msd/reg_base/adaptive_sliding_window 共 8 处）编码前 5 参数，bit13 恒 0=NOT_SCALE_NZ，key 不变（SCALE_NZ 为最后声明的最高位参数，不改变前 5 参数位次）✓；
- 运行时证据：FP4 MX case（key 273）与 T_CG case（key 13/268）均正常命中编译实例；
- 新 SWAT 类 `GetTilingKey` 为 6 参调用，携带 `inputParams_.scaleNz` ✓。
- 备注：`ASCENDC_DEBUG` 构建下 `EncodeTilingKey`（lib 实现）对 SEL/DECL 参数数目匹配的校验行为未验证，部署 .so 为 release 路径，不受影响。

#### B4 scenario 收紧与 CMCT 保护（通过，附运行时证据）

- `MatchWeightQuantMxSwatScenario` 仅认 E4M3×E4M3+E8M0+E8M0；FP4 不匹配 → 落回 RegBase（BASIC_PRIORITY catch-all）→ v4.cpp 的 `#if ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN` 编译期分流保证 FP4 二进制仍走 CMCT include 链 ✓；
- FP4 MX case 实跑 PASS（6.587ms）✓；
- scaleA/scaleB 混合布局（一 ND 一 NZ）：tiling 侧 `x1ScaleNz != x2ScaleNz` 报错拒绝 + host 侧 `CheckScaleAbScaleNzInput` 同样拒绝（双重）✓；
- `AnalyzeDtype` 放行仅限 `MX+E4M3` x2，FP4 行为不变 ✓。
- **但发现校验回归洞（问题 #2）**：NZ shape 校验放在基类 `AnalyzeX1ScaleShape`，RegBase（FP4 catch-all，5 参 key，`IsCapable()==true`）同样继承。FP4 A8W4 + FRACTAL_NZ scale 组合：aclnn host `GetNDFormat` 对 NZ 原样透传且 FP4 无 scale 格式校验 → 基类 4D NZ shape 新分支放行（基线为"必须 3D"干净报错）→ RegBase key 无 bit13 → CMCT kernel 按 ND 解析 NZ 字节 → 理论上静默错读。当前无合法调用方会传该组合，但属输入校验严格性回归。

#### B5 host aclnn v5（通过）

- `CheckMxScaleNzStorageShape`：`(ceil(X/16), ceil(k/64), 16, 2)`，X=m/n 取自 view shape 倒数第二维，与 kernel 物理排布一致 ✓；
- weightNZ+scaleAB 强制 transposeX2=true + canonical weight NZ shape 校验 ✓；
- 用户原有未提交改动（IsF8F8ScaleAb、f8f8 路由 QuantBatchMatmulV4、DAV_3510 NZ x2 放行、414 行 example）已完整并入 commit，工作树 clean（git status 无已跟踪文件修改）✓。

#### B6 golden 解包（通过）

`scale_nz_to_nd`/`nd_to_scale_nz` 的 transpose/reshape 链与 `[blk][pair][16][2]` 物理排布逐元素映射一致；自 round-trip 验证 `scale_nz_to_nd(nd_to_scale_nz(x)) == x` 为 True；并被 A2 受控对比（打包后的 scale 喂给 kernel，输出与 ND scale 逐位一致）端到端证实。

### C. 规范与约束遵守（19/20）

| 项 | 结论 | 证据 |
|----|------|------|
| C1 CMakeLists 零改动 | ✓ | `git diff cd2fa9ee5f~1..cd2fa9ee5f --stat` 无任何 CMakeLists |
| C2 新分支未 push | ✓ | `feat/qbmm_v4_scaleab_scale_nz` 无 upstream 跟踪；`_91` 仍在 39e54ece7e 未动 |
| C3 OPP 备份齐全 | ✓ | built-in + vendors 两处 arch35 全部改动文件均有 `.bak_scale_nz`（部分有 `.bak_user_fix`）；tiling 库 `libcust_opmaster_rt2.0.so.bak_scale_nz` 存在；今日（09-16）CANN 树改动严格限于 qbmmv4 arch35 源 + tiling so，无其他文件被动 |
| C4 CSV 无删改 | ✓ | CSV 为文件级新增（基线 `_91` 该路径无文件、无任何 CSV 含 scaleAB case）；13 case 完整（12 基础 + 1 新），两个既有 scaleAB 回归 case 原样在内；`_result.csv` 未提交 |
| C5 build 目录 | ✓ | build//build_out/ 为 gitignored 产物；无手工内容提交。小瑕疵：仓库根目录散落未跟踪的 build_*.log 与 build_custom_tiling/（-1） |

### D. 文档与可维护性（9/10）

- 注释质量高：scale_ab 头文件含完整设计说明（路由路径、L1 期望、零改动论证）；te_compat.h 目的与退路说明清晰；tiling key 新常量命名与既有风格一致；无裸 magic number（BLOCK_CUBE_SIZE/BASIC_BLOCK_SIZE_128/256/MTE2_CACHELINE_SIZE 等具名）；
- `aclnnQuantMatmulV5.md` 补充 scaleAB NZ 直传约束 2 条（存储 shape 公式与 kernel 一致）；
- 遗留问题清单 4 条评估（均应向用户明示）：
  - (a) aiv_268/273 旧部署问题——部署卫生风险，属实；
  - (b) ttk vendors 优先取源——**已独立验证属实**（编译 #line 指向 vendors），当前 vendors==repo 一致，但意味着测试有效性依赖部署同步纪律；
  - (c) aclnn 端到端未验证——host 侧改动仅有代码审查背书 + UT example 未运行，残留风险（-1）；
  - (d) `_get_scale_macros` 未用——**已独立验证属实**（复跑未传 format_scale_nz 编译选项仍通过，功能不依赖它），属 ttk 侧死代码。

---

## 2. 独立复跑 3 case 结果表

| # | case | STATUS | PRECISION | DYN_PERF(ms) | DYN_MEM |
|---|------|--------|-----------|--------------|---------|
| 1 | scaleAB_e4m3_e4m3_scalenz_quant_nz | PASS | PASS | 4.944 | OK,OK |
| 2 | scaleAB_e4m3_e4m3_quant_nz_20250416 | PASS | PASS | 5.172 | OK,OK |
| 3 | scaleAB_e4m3_e4m3_quant_nd_400_448_448 | PASS | PASS | 4.624 | OK,OK |
| + | QuantBatchMatmulV6_mx_noalign_20250416_0073（FP4 附加） | PASS | PASS | 6.587 | OK,OK |

关键日志行：`DYN_PERF: 4.944  DYN_GOLD: PASS  DYN_MEM: OK,OK / STATUS: PASS  PRECISION_STATUS: PASS`（各 case 同格式）。

## 3. 逐位一致性复现结果

- 受控输入：x1 md5 `5547eb94a05cc0edd4a78a87f0758598`（两 run 相同）、x2 md5 `c926a9044092113e17898ce5db5c0f41`（两 run 相同）、scale 经 `nd_to_scale_nz` 打包逻辑等价（round-trip 自洽验证通过）；
- NPU 输出：scaleND `00ee9b17cf1f95ffa40f818e78b02c43` == scaleNZ replay `00ee9b17cf1f95ffa40f818e78b02c43`；
- `np.array_equal(577,024 BF16 elements) == True` → **逐位一致，独立复现成功**。

## 4. 问题列表

| # | severity | 问题 | 建议 |
|---|----------|------|------|
| 1 | **讨论** | BF16 输出 + (rtol,atol)=(0.001,0.001) 的精度判定对 1-ULP 舍入差异天然脆弱：seed 4242 下 5/577024 元素超差（4 个恰 1 ULP），默认 seed 时间随机 → "PASS"具统计性（采样 1/4 触发）。非本改动引入（bit-exact 证据链证明 scaleNZ/scaleND 数值等价，FAIL 出现在基线 scaleND 路径），属整个 SWAT Blaze 路径的测试方法学问题 | 评估 BF16 输出的比较策略：ULP-based 比较（如 ≤1-2 ULP 判过）或 `--compare stat_rel_err`，或在 CSV 中按输出 dtype 分级 tolerance；多 seed 压力纳入回归门槛 |
| 2 | **讨论** | 基类 `AnalyzeX1ScaleShape/AnalyzeX2ScaleShape` 的 scale-NZ 4D shape 放行无场景门控：FP4 A8W4 + FRACTAL_NZ scale 组合从基线的"shape dim 必须 3D"干净报错变为静默错读（RegBase catch-all 5 参 key 无 bit13，CMCT kernel 按 ND 解析 NZ 字节）。host `GetNDFormat` 对 NZ 透传且 FP4 无 scale 格式校验，路径理论可达 | NZ 分支加场景门控（仅 bDtype==E4M3 && MX 放行），或在 RegBase `CheckA8W4Params`/host 侧对非 scaleAB 场景显式拒绝 NZ scale |
| 3 | 建议 | 仓库根目录散落未跟踪构建产物（build_baseline.log / build_patched.log / build_scale_nz.log / build_custom_tiling/），ops-test-kit 遗留 debug 日志打印（`DEBUG __transform_to_original`）与 core 文件 | 清理或加 .gitignore；ttk 侧 debug 打包合入前移除 |
| 4 | 建议 | 遗留项 (c) aclnn 端到端未验证：host 改动（路由/校验）仅代码审查背书 | 合入前跑通 examples/arch35/test_aclnn_quant_matmul_v5_f8f8_scaleab_weight_nz.cpp 或 aclnn golden ST |

无阻塞级问题。未发现任何掩盖性修复（case 未删改、tolerance 未放宽为 0.001 以外值、校验未被绕过——校验反而新增了）。

## 5. 总分与判定

| 维度 | 得分 | 满分 |
|------|------|------|
| A 独立构建与精度验证 | 35 | 40 |
| B 代码正确性 | 27 | 30 |
| C 规范与约束遵守 | 19 | 20 |
| D 文档与可维护性 | 9 | 10 |
| **总分** | **89** | **100** |

**判定：PASS WITH NOTES**

- 三个指定 case 独立复跑全部 PASS、逐位一致性独立复现成功、编译来源验证通过、设计基线 6 项全部落实、规范约束零违反；
- 两个讨论级问题（#1 tolerance 统计脆弱性、#2 FP4+NZ scale 校验洞）不阻塞当前交付（当前合法调用路径不受影响），但**合入上游前应修复 #2、评估 #1**；
- 开发者自报的验证结论（3 case PASS、逐位一致、无删改、备份齐全）经独立复核**全部属实**。
