# 迭代三汇合验证报告 — fused_linear_cross_entropy_loss_grad（最终迭代联调，52 条全量套件对 HEAD 复跑）

**状态**: ✅通过

- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_9599 / arch35 / DAV_3510）
- **迭代**: 迭代三汇合验证（最终迭代联调）——主线收尾态 HEAD `f70afe5fc`（cb=1024 性能落地 + DESIGN v1.2 实证回写 + Wave2 全覆盖 UT/A2/3 隔离回归/binary.json 入库）
- **环境**: 容器 w30038782（docker，CANN 9.0.1 x86_64，Ascend950PR NPU；构建 soc_version=Ascend950PR_9599）
- **执行时间**: 2026-11-21（容器时区 05:52–06:39 UTC：干净重编 → 安装 → 全量 Real 2 轮）
- **验证方式**: tests/st Real 模式 —— NPU 上 aclnn 两段式真实执行（GetWorkspaceSize → workspace 分配 → Run → Sync → 回读）+ CPU FP64 golden 对拍；`bash run.sh` 通道（内置 vendor `set_env.bash` 自动 source，P2-6 防护）
- **代码基线**: `flceg-a5-redev` HEAD `f70afe5fc`；容器源码树与本仓库 HEAD 全量 md5 对账 **75/75 文件逐字节一致**（生产代码 + 构建脚手架 + `op_host/config` 入库 binary.json，见部署纪律 §5/§6）

---

## 1. 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证（op_host，ascend950/arch35） | 通过 | 通过率 100%（22/22，双环境：本地 CANN 9.1.0 + 容器 CANN 9.0.1；Wave2 既有记录 `tests/ut/logs/iter3w2_ut_ophost_arch35_{local,container}.log`） |
| UT 验证（op_kernel CPU 仿真，ascend950） | 通过 | 通过率 100%（12/12，双环境直跑全套 + 逐用例独立进程交叉 12/12；`iter3w2_ut_opkernel_*`） |
| UT 验证（A2/3 既有回归，ascend910b） | 通过 | 通过率 100%（11/11，`iter3w2_ut_ophost_910b_a23_regression.log`） |
| **ST 验证（NPU Real 模式，本轮汇合验证）** | **通过** | **通过率 100%（52/52，本轮 2 轮全量，判定行指纹两轮逐位一致）** |
| cb=1024 改动回归（基线 21 条） | 通过 | **本轮部署下基线 21 条（迭代一/二验收用例）输出与迭代二归档逐字节一致（130/130 行 `diff` 为空），独立复核 A1-Main 自查结论成立** |
| B 全量 52/52 复现（相对迭代二主线） | 通过 | 本轮判定行指纹与 B 于 `f948f8a0f` 上的 R1/R2 及 A1-Main cb1024 自查共 **5 轮逐位一致**（`3a58b706…`）；本轮 R1 全量日志与 B 归档 R1 整文件逐字节一致（md5 `b4709fd6…`） |

## 2. 关键指标

- **ST 总用例数: 52，通过: 52，失败: 0，ST 通过率: 100%**（145 条 `[PASS]` 判定行 / 0 `[FAIL]`）
- **确定性**: 本轮 R1（run.sh 通道）+ R2（复用构建直跑通道）判定行指纹 md5 均为 `3a58b706b7533475ac8dfacbfae6b133`；与既往 3 轮（B R1/R2 @ f948f8a0f、A1-Main cb1024 自查）合计 5 轮全量指纹逐位一致
- **容差余量**: 全部数值对拍用例 matched ratio=1.0000（门限 0.99）；fp16 常规用例 max_abs ≤ 9.77e-04，大 BT=8192 规约 WG max_abs=3.91e-3 ≤ 0.1 硬上限（余量 25×）；bf16 max_abs = 3.91e-03 ≤ 1.0（余量 256×）
- **Golden 自测**: T1~T9 全通过（失败 0 项；含 T8 D-2 给定 max 偏置、T9 NaN 传播）
- UT 总用例数: 45（op_host 22 + op_kernel 12 + A2/3 回归 11），通过: 45，失败: 0（Wave2 双环境既有记录，本轮引用）

## 3. cb=1024 改动专项复核（本次汇合点）

迭代三主线落盘后相对迭代二验收态（`f948f8a0f`）的**生产代码差异仅 2 文件**（commit `bec9f39ed`）：
`op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp`（`VEC_V_TILE_MAX` 256→1024 + 依据注释）与
`op_kernel/arch35/flceg_stage_vector.h`（UB 规划注释与 TQue 串行消费形态说明，`InitBuffer` 实参不变）。
后续 Wave2 提交仅涉及 UT/文档/清单，生产代码零改动。

| 复核项 | 结论 |
|-------|------|
| 52 条全量对 HEAD 复跑 vs B 于迭代二主线的 52/52 | 判定行指纹逐位一致（`3a58b706…`）——cb=1024 对全部 ST 用例数值零影响（cb 为 Vector 段列 tile，U 逐元素独立计算不引入跨列规约，GEMM 输入逐位不变） |
| 基线 21 条（迭代一/二验收用例）vs 迭代二归档 `iter2_st_real_npu.log` | **逐字节一致**：21 个 `[Real]` 用例块（130 行，desc/mode/shape/两条 `[PASS]` 指标行）`diff` 为空 |
| 触发 cb 改变的 golden 对拍用例（V>256：L0_001 两模式 V=512、SPC-ADD-003 V=512、SPC-ADD-004 V=1024） | V=512 用例 cb 256→512、V=1024 用例 cb 256→1024，输出指标全部与迭代二归档逐字节一致（数值零影响）；SPC-ADD-004 为确定性双跑检查，bitwise 断言通过 |

## 4. PLAN.md `iterations[3].acceptance` 对账

### 4.1 `acceptance.st`① — 全部必需用例已执行 ✅

52 条全量（迭代一 6 + 迭代二 15 + 迭代三 31），与 `tests/st/EXECUTION_LIST.md` §1–§3 注册表逐条对账，本轮 Real 全量执行无一遗漏：

| 用例组 | 数量 | 承接（EXECUTION_LIST §1–§3 全量） | 结果 |
|-------|------|-----------------------------------|------|
| 迭代一（L0 高性能 + 边界） | 6 | ITER1-HP-NORMAL-001 / ITER1-HP-BT1-002 / SPC-BND-001~004-HP | ✅ 6/6（回归，指标与迭代一/二归档逐位一致） |
| 迭代二（省显存全链 + dtype 8 + 等价） | 15 | ITER2-MS-NORMAL-001 / ITER2-MS-BT1-004 / SPC-BND-001~004-MS / SPC-DTYPE-001~008 / SPC-ADD-003 | ✅ 15/15（回归，基线 21 条逐字节一致见 §3） |
| 迭代三 boundary 15 条 spec 行 → 16 执行项 | 2 + 14 | SPC-BND-005-HP/-MS（大 BT=8192 两模式）+ SPC-ERR-001~010（ERR-008 展开 a~e 共 14 执行项） | ✅ 16/16：错误码 **161001×7 / 161002×7 精确命中**（含 ERR-010 fp32 dtype 拒绝）；大 BT IG max_abs=4.88e-4、**WG max_abs=3.91e-3 ≤ 0.1 硬上限**，双跑 bitwise 一致 |
| 迭代三 extreme 7 条 spec 行 → 11 执行项 | 11 | SPC-EXT-001-HP/-MS、002/003（NaN 传播×4）/ EXT-004（fp16 上溢）/ EXT-005、006（掩码极性×4）/ EXT-007（全零×2） | ✅ 11/11：NaN 同位匹配 + 非 NaN 位对拍；**EXT-004 解析解精确命中（IG/WG max_abs=0）**；EXT-007 两输出逐元素全 0 |
| 迭代三 SPC-ADD-002/004/006 | 4 | SPC-ADD-002（被忽略组合）/ SPC-ADD-004-HP/-MS（确定性双跑）/ SPC-ADD-006（D-2 给定 max 偏置） | ✅ 4/4：ADD-002 与基线 **bitwise 一致**（7 项断言全命中）；确定性双跑 bitwise；ADD-006 容差内通过（AP-004 反模式未发生，golden 自测 T8 锚定捕获能力） |
| **合计** | **52** | | **✅ 52/52，通过率 100%** |

### 4.2 `acceptance.st`② — A2/3 隔离回归 binary diff 为空 ✅

引用 `tests/reports/iter3-isolation-report.md`（Wave2 交付，清单归档 commit `f70afe5fc`）：

- 同一工作目录顺序构建 4 轮（HEAD `868c41e17` vs master `e03c2c959`，ascend910b + ascend910_93 各 cur/base）；
- **ascend910b / ascend910_93 kernel 二进制 + binary.json + 编译参数各 43 项 md5 全部一致，`diff` 为空**（清单归档 `tests/reports/iter3-isolation-manifests/{cur,base}_{910b,910_93}.md5`）；
- 禁止 `#ifdef` 侵入核查零命中（共享文件无 950/3510 相关条件编译）；A2/3 既有 op_host UT 11/11 无回归佐证运行期路径零改动。

### 4.3 `acceptance.st`③ — ascend950 binary.json 入库 ✅

引用 `iter3-isolation-report.md` §6 入库对账，本轮汇合验证独立复验：

| 对账项 | md5 | 一致性 |
|-------|-----|--------|
| 入库 `op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json`（本地 HEAD） | `7d774275631ba28482b099253cbea62c` | — |
| 本轮容器全新构建生成物 `build/binary/ascend950/gen/.../..._binary.json` | `7d774275631ba28482b099253cbea62c` | ✅ 一致 |
| 本轮构建实际消费输入 `build/tbe/config/ascend950/.../..._binary.json` | `7d774275631ba28482b099253cbea62c` | ✅ 一致 |
| 容器源码树 `op_host/config/ascend950/...`（本轮补齐后） | `7d774275631ba28482b099253cbea62c` | ✅ 一致 |
| 入库 op_list 8 组 bin 签名 vs 部署目录 `vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend950/...` 8×kernel bin 文件名 | `0665ab45 / 1463ec29 / 1836102b / 421d8805 / 6a63b629 / 953138c9 / 95f9e39c / d8147fd9` | ✅ 8/8 同集 |

### 4.4 `acceptance.ut` — UT 全覆盖且无回归 ✅

Wave2 双环境全 PASS（本轮引用既有日志）：op_host 22/22（arch35 tiling 11 含 cb 自适应新增 2 + 既有 10，A2/3 既有 11）、op_kernel 12/12（8/8 TilingKey 全覆盖）、逐用例独立进程交叉 12/12；覆盖复核结论与用例退役记录（CPU 仿真拆卸缺陷规避，机制改由 NPU 实证/ST 双跑承载）见 `iter3-isolation-report.md` §7。

## 5. ST 用例明细（NPU 真实执行 + golden 对拍，52 条）

容差口径: fp16 混合容差 atol=rtol=2⁻⁹≈1.95e-3、max_abs≤0.1；bf16 混合容差 atol=rtol=2⁻⁶≈1.56e-2、max_abs≤1.0；matched_ratio 门限 ≥0.99（spec.yaml `numerical_tolerance.per_dtype`，未放宽）。

### 5.1 基线 21 条（迭代一/二验收用例回归——逐字节一致，摘要）

全部 ratio=1.0000（matched 门限 0.99）；fp16 用例 max_abs ≤ 9.77e-04（IG）/ ≤ 2.44e-04（WG），bf16 变体（SPC-BND-003-MS + SPC-DTYPE-005~008）max_abs ≤ 3.91e-03——与迭代二汇合归档指标完全一致（逐字节一致证明见 §3，130/130 行 `diff` 为空）；SPC-BND-001 两模式空 tensor 双断言（numel==0 + weightGradOut 全 0）通过；SPC-ADD-003 两模式等价 6 项互拍通过。完整明细见 `iter2-integration-report.md` §ST 用例明细表。

### 5.2 迭代三新增 31 条（关键指标摘录）

| 用例 | 结果亮点 |
|------|---------|
| SPC-BND-005-HP/-MS（BT=8192 大 K 规约） | IG 32768/32768 ratio=1.0 max_abs=4.88e-4；**WG max_abs=3.91e-3 ≤ 0.1 硬上限（余量 25×）**；绑定双跑 bitwise 一致 |
| SPC-ERR-001~010（14 执行项） | 161002×7（V<128 / H 不匹配 / softmax 维不匹配 / maskedTarget 长度 / 位图覆盖不足 / labelSmoothing / fp32 dtype）+ 161001×7（MS 缺 logitsMax/sumExp、nullptr×5）精确命中 |
| SPC-EXT-001~003（NaN 传播×4 执行项） | NaN 位同位匹配；非 NaN 位 IG max_abs=2.44e-4；注入行传播断言全命中 |
| SPC-EXT-004（fp16 上溢边界） | **解析解精确命中：IG/WG max_abs=0**（max-shift 后 exp(0)=1 无溢出） |
| SPC-EXT-005/006（掩码极性×4） | 全 0（one-hot 减 1）/ 全 1（不减）双向解析锚定通过 |
| SPC-EXT-007（全零输出×2） | 两输出逐元素全 0（max_abs=0） |
| SPC-ADD-002（被忽略组合） | logitsMax 全 NaN 传入不报错，输出与基线 **bitwise 一致**（7 项断言全命中） |
| SPC-ADD-004-HP/-MS（确定性双跑） | 同配置双跑 bitwise 一致 |
| SPC-ADD-006（D-2 给定 max 偏置） | IG/WG max_abs=2.44e-4 容差内通过——算子严格使用给定 max/sum（AP-004 反模式未发生） |

- **失败用例详情**: 无
- 明细数值与用例来源（CSV#行锚定）见 `tests/st/EXECUTION_LIST.md` §3 与本轮日志 `tests/st/logs/iter3_st_real_npu_final.log`（与 B 归档 R1 整文件逐字节一致）。

## 6. 部署纪律执行记录（防陈旧产物，承接 issue_20261121 教训）

| 步骤 | 结果 |
|------|------|
| 0. 源码一致性 | 容器 `ops-nn-a5` 源码树（算子生产代码 25 文件 + 构建脚手架 + `op_host/config` 3×binary.json）与本仓库 HEAD `f70afe5fc` 全量 md5 对账 **75/75 逐字节一致**；`op_host/config` 历史同步缺口本轮补齐（见 §7 过程记录 2） |
| 1. 干净重编 .run | 全量清理 `build/`（保留 third_party 预下载件）+ `build_out/` + **全树 `kernel_meta.lock` 残留**后 `build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad -j8` 重编，BUILD_EXIT=0；产物 SHA256 `883729dc245a6168a8802d9ebad5740d5a4148a281e09fa68dc86c4d650f55b`（2026-11-21 06:35 UTC） |
| 2. 官方安装器部署 | `cann-ops-nn-custom_linux-x86_64.run --install-path=/usr/local/Ascend/ascend-toolkit/latest --quiet`，INSTALL_EXIT=0；安装日志确认 op_proto / op_impl / op_api 全量替换（`iter3f_install.log`） |
| 3. vendors md5 校验 | .run 打包 staging（`build_out/_CPack_Packages/.../packages/vendors/custom_nn`）vs 安装目录（`cann-9.0.1/vendors/custom_nn`）**417/417 文件全 MATCH，0 MISMATCH / 0 MISSING** |
| 4. kernel 形态校验 | `fused_linear_cross_entropy_loss_grad` 8 组 kernel 二进制（.o + `_high_performance.json` meta 各 8，对应 8 TilingKey 全实例化）；taskRation=1:2（MIX_AIC 双分区 mix_aic+mix_aiv）；bin 签名 8/8 与入库 binary.json op_list 同集（§4.3） |
| 5. binary.json 构建输入 | 本轮构建 cmake 配置时 `op_host/config` 尚未补齐（见 §7-2），走生成回退分支；生成 binary.json 与入库文件 md5 同值 `7d774275…` **逐字节一致**（隔离报告 §6 结论本轮复验成立）——构建输入与 HEAD 规格等价，部署有效性不受影响 |

## 7. 过程记录（非算子缺陷）

| # | 现象 | 定性 | 处置 |
|---|------|------|------|
| 1 | 首次干净重建在依赖算子 FusedMatMul kernel 编译阶段失败（TBE lock pid 冲突） | **环境残留（非算子缺陷）**：Wave2 隔离回归为“flceg 产物齐备即收”提前终止构建，在 `scripts/kernel/binary_script/kernel_meta_*/` 遗留 8 个死 pid `kernel_meta.lock`；原清理口径仅覆盖 `build/` 树 | 全树 `find … -name kernel_meta.lock -delete` 后二次干净重建，BUILD_EXIT=0；对既有部署纪律的“清理 kernel_meta.lock 残留”口径作出实例延伸（残留可出现在源树 `scripts/` 侧，不限于 `build/`） |
| 2 | 容器 `ops-nn-a5` 拷贝 `op_host/config/`（3×binary.json）缺失 | **历史同步口径缺口（非算子缺陷）**：既往容器同步未携带入库 config；历次容器构建均走 gen 回退分支且生成物与入库逐字节一致（本轮 4 处 md5 同值复验），既往部署产物有效性不受影响 | 本轮补齐 `op_host/config` 并全量 md5 对账（75/75）；后续容器同步应包含该目录 |
| 3 | 测试侧自动化脚本 `pkill -f 'build.sh'` 误杀自身（模式命中脚本名 `iter3f_rebuild.sh` 子串） | 测试执行脚本缺陷（本轮内部过程，未影响任何验证结论） | 改用进程名精确匹配（`pkill -9 asc_opc`）+ 轮询状态文件；重建照常完成 |

> 算子主线代码（kernel/host/op_api）本轮**零改动**——汇合验证以 HEAD `f70afe5fc` 原样部署原样验证通过，52/52 全 PASS 且基线 21 条与迭代二归档逐字节一致，汇合结论成立。

## 8. 执行证据索引

| 证据 | 位置 |
|------|------|
| NPU 全量执行日志（本轮 R1，run.sh 通道；与 B 归档 R1 整文件逐字节一致 md5 `b4709fd6…`） | `tests/st/logs/iter3_st_real_npu_final.log` |
| NPU 全量执行日志（本轮 R2，二进制直跑通道） | `tests/st/logs/iter3_st_real_npu_final_r2.log` |
| 两轮指纹对账 | `grep -E "\[PASS\]|\[FAIL\]" <log> | md5sum` 均为 `3a58b706b7533475ac8dfacbfae6b133`（145 PASS / 0 FAIL） |
| 基线 21 条逐字节一致（独立复核） | 本轮 R1 前 21 `[Real]` 用例块（130 行）vs `tests/st/logs/iter2_st_real_npu.log` 同提取，`diff` 为空 |
| 构建日志 / 安装日志 / vendors md5 清单（容器） | `/home/w30038782/flceg/iter3f_build.log`、`iter3f_install.log`、`opencode_stage.md5` + `opencode_md5_result.txt`（417/417 OK） |
| op_host / op_kernel / A2/3 UT 日志（双环境，Wave2 既有） | `tests/ut/logs/iter3w2_*`、`iter3_ut_*` |
| A2/3 隔离回归报告与 4 轮清单 | `tests/reports/iter3-isolation-report.md`、`tests/reports/iter3-isolation-manifests/` |
| 用例注册与来源（52 条全量） | `tests/st/EXECUTION_LIST.md` |
| 性能对比（cb=1024 收益） | `tests/reports/iter3-perf-compare.md` |
| 迭代一/二汇合基线（回归对照） | `tests/reports/iter1-integration-report.md`、`iter2-integration-report.md` |

---

## 9. 汇合验证结论

迭代三主线（HEAD `f70afe5fc`）在独立干净部署 + NPU 真实执行下，**ST Real 52/52 全 PASS（通过率 100%）**，判定行指纹与既往全部 5 轮逐位一致；cb=1024 性能改动对 52 条用例数值零影响，基线 21 条输出与迭代二归档逐字节一致（A1-Main 自查独立复核成立）；PLAN.md `iterations[3].acceptance`（ut/st 三项对账）全部满足。迭代三验证收口，`f70afe5fc` 具备验收与上库条件。
