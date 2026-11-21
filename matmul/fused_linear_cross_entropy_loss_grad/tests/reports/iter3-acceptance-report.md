# 迭代三验收报告 — fused_linear_cross_entropy_loss_grad（测试工程师独立验收·最终迭代收口）

**状态**: ✅通过

- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_958b / arch35 / DAV_3510）
- **迭代**: 迭代三（全量覆盖、性能收尾与隔离验收，PLAN.md `iterations[3]`，最终迭代验收）
- **验收人**: 测试工程师（独立验收，不采信开发自报：复核归档证据 + 容器抽查复跑 + 逐项对账）
- **验收时间**: 2026-11-21（抽查复跑于容器时钟 2026-11-21 06:52–06:53 UTC）
- **验收环境**: 容器 w30038782（docker `cann:9.0.1-950-ubuntu22.04-py3.12`，CANN 9.0.1 x86_64，NPU /dev/davinci0，经 `docker exec` 通道）
- **代码基线**: 分支 `flceg-a5-redev` HEAD `5a3892ff8`；生产代码基线 `f70afe5fc`（其后提交仅涉 tests/docs，`git diff f70afe5fc..HEAD` 对 op_host/op_kernel **零文件改动**）；本地↔容器源码 md5 对账 26/26 逐字节一致（见 §5）

---

## 1. 验证摘要

| 验证项 | 方式 | 结果 | 与汇合报告一致性 |
|-------|------|------|-----------------|
| 验收标准 ut：UT 全覆盖且无回归 | 归档 7 份 Wave2 日志复核（双环境）+ 容器独立复跑 op_host 组 | ✅ 通过（op_host 22/22 ×2 环境、op_kernel CPU 仿真 12/12 ×2 环境 + 逐用例交叉 12/12、A2/3 既有回归 11/11；复跑 22/22 用例名/判定与归档一致） | 一致 |
| 验收标准 st①：全部必需用例已执行 | EXECUTION_LIST §1–§3 注册表 ↔ 归档 2 轮 final 日志逐条对账 + 验收复跑 | ✅ 通过（52 条 case_id 对账无遗漏无多余；145 `[PASS]` / 0 `[FAIL]` / 52 `[Real]` 块） | 一致 |
| 验收标准 st②：A2/3 隔离回归 binary diff 为空 | 4 轮清单（`iter3-isolation-manifests/`）独立重算 diff | ✅ 通过（ascend910b / ascend910_93 各 43 项 md5 **逐行全文 diff 为空**，含文件名；ISOLATION VERDICT: PASS） | 一致 |
| 验收标准 st③：ascend950 binary.json 入库 | git 追踪确认 + md5 四方对账 + bin 签名比对 | ✅ 通过（`op_host/config/ascend950/..._binary.json` 已入库 md5 `7d774275…`；op_list 8 签名与部署 vendors 8×kernel bin **8/8 同集**） | 一致 |
| ST Real 全量抽查复跑（52 条，第 6 轮） | 容器 NPU 独立复跑（fresh build-real → `bash run.sh`） | ✅ 通过（52/52，指纹 `3a58b706…` 与既往 5 轮**逐位一致**；全日志与归档 final.log **整文件逐字节一致** md5 `b4709fd6…`） | 一致 |
| UT op_host 组抽查复跑 | 容器 `build.sh -u --ophost` 独立复跑 | ✅ 通过（22/22 PASSED，BUILD/RUN EXIT=0） | 一致 |
| 确定性 | 6 轮指纹对账（5 轮归档 + 1 轮验收复跑） | ✅ 全部逐位一致（`3a58b706b7533475ac8dfacbfae6b133`） | 一致（第 6 轮独立复现） |
| 精度容差口径 | spec.yaml `numerical_tolerance.per_dtype` 对照复跑日志 | ✅ 未放宽（fp16 atol=rtol=2⁻⁹/ratio≥0.99/max_abs≤0.1；bf16 2⁻⁶/≥0.99/≤1.0）；实测全 ratio=1.0000 | 一致 |
| Golden 自测 | 复跑日志 T1~T9 段复核 | ✅ T1~T9 全通过（失败 0 项，含 T8 D-2 给定 max 偏置、T9 NaN 传播） | 一致 |
| 错误码断言 | 复跑日志统计 | ✅ 161001×7 / 161002×7 精确命中（161001：MS 缺 logitsMax/sumExp、nullptr×5；161002：V<128/H/softmax/mtLen/位图/labelSmoothing/fp32） | 一致 |
| cb=1024 性能收尾（迭代三目标项） | `iter3-perf-compare.md` 复核 | ✅ 全 shape 正收益（Vector 主导形态 −13.8%，典型画像 −2.3%~−2.6%），数值零回归（52/52 指纹一致佐证） | 一致 |

## 2. 关键指标

| 指标 | 数值 |
|------|------|
| **ST 总用例数**（迭代 1 回归 6 + 迭代 2 回归 15 + 迭代 3 新增 31） | **52** |
| **ST 通过数 / 失败数 / 通过率** | **52 / 0 / 100%（52/52）** |
| ST 判定行（验收复跑轮） | 145 `[PASS]` / 0 `[FAIL]` / 52 `[Real]` 用例块 |
| **UT 总用例数**（Wave2 双环境归档 + 验收复跑） | **45**（op_host 22 + op_kernel CPU 仿真 12 + A2/3 既有回归 11） |
| **UT 通过数 / 失败数 / 通过率** | **45 / 0 / 100%**（复跑 op_host 组 22/22 与归档一致） |
| （附加）非 16 对齐 V 边界 NPU 实证 | 4/4 PASS（`iter3_vna_smoke_npu.log`，V=129/1025 双模式） |
| 确定性 | 6 轮全量判定行指纹逐位一致：`3a58b706b7533475ac8dfacbfae6b133`（B R1/R2 @f948f8a0f、A1-Main cb1024 自查、汇合 final R1/R2 @f70afe5fc、验收复跑） |
| 验收复跑整文件一致性 | 验收日志 == 归档 `iter3_st_real_npu_final.log` 整文件逐字节一致（md5 `b4709fd6f827aa49d10ccfc9e11b571d`） |
| 精度余量 | 全部数值用例 ratio=1.0000（门限 0.99）；fp16 常规 max_abs ≤ 9.77e-04、大 BT=8192 规约 WG max_abs=3.91e-3 ≤ 0.1 硬上限（余量 25×）；bf16 max_abs=3.91e-03 ≤ 1.0（余量 256×）；EXT-004/007 解析解 max_abs=0 |
| A2/3 隔离回归 | 2 soc × 43 项（8×.o + 8×meta.json + 8×param.json + 生成 binary.json + 8×编译脚本 + 10×tbe config 拷贝 + …）md5 **diff 为空** |

## 3. 验收标准逐项核对

### 3.1 ut — UT 全覆盖且无回归 ✅

**归档证据复核**（`tests/ut/logs/`，Wave2 双环境既有记录）：

| 日志 | 结果 | 关键覆盖 |
|------|------|---------|
| `iter3w2_ut_ophost_arch35_container.log` | 22/22 PASSED | arch35 tiling 11（cb 自适应进位/钳制新增 + 既有：主线/小 shape 收缩/BT0 短路/H0 短路/BT13 尾块/dtype 矩阵/KEY 编码 8 组合/分发桩接管+回退）+ A2/3 既有 11 |
| `iter3w2_ut_ophost_arch35_local.log` | 22/22 PASSED | 同上（CANN 9.1.0 本地环境一致） |
| `iter3w2_ut_opkernel_arch35_cpu_sim_{container,local}.log` | 12/12 PASSED ×2 | 8/8 TilingKey 全实例化 golden 对拍 + 双模式全链 |
| `iter3w2_ut_opkernel_pertest_dual_env.log` | 12/12 ×2 | 逐用例独立进程交叉验证（规避套件序列噪声） |
| `iter3w2_ut_ophost_910b_a23_regression.log` | 11/11 PASSED | A2/3 既有 op_host 回归（运行期路径零改动佐证） |
| `iter3_vna_smoke_npu.log` | 4/4 PASS | 非 16 对齐 V 边界 NPU 实证（V=129→cb 进位 144 / V=1025→钳制 1024，双模式） |

**覆盖结论复核**（对照隔离报告 §7）：tiling 全分支、TPL 8 KEY、双模式数据流（highPerf 全链 + memSave wave 级全链）、边界（BT=13 位图尾块/V=128 下界/V=1040 列尾/BT=1/BT=8192）+ Wave2 补齐 cb 自适应分支与非 16 对齐网格不变量——**全覆盖无缺口**；「列尾 1」「双跑确定性」两用例按 issue_20261121 定界结论退役，机制改由 NPU 实证（vna smoke）与 ST（SPC-ADD-004 双跑 bitwise）承载，退役留痕完整。

**验收复跑**（容器，06:53 UTC）：`bash build.sh -u --ophost --ops=fused_linear_cross_entropy_loss_grad --soc=ascend950 -j8` → **22/22 PASSED（EXIT=0）**，22 条用例名与归档 iter3w2 容器日志**完全一致**（LC_ALL=C sort diff 为空）。证据：`tests/ut/logs/iter3a_ut_ophost_arch35_container.log`。

### 3.2 st① — 全部必需用例已执行 ✅

- **注册对账**：EXECUTION_LIST.md §1–§3 注册 52 条（迭代一 6 + 迭代二 15 + 迭代三 31：BND-005 两模式 2 + ERR 14 执行项 + EXT 11 执行项 + ADD-002/004×2/006 共 4），`[Real]` 行 case_id 提取 52 条与注册表 **diff 为空**（无遗漏无多余）。
- **归档执行证据**：`iter3_st_real_npu_final.log`（+ `_final_r2`）两轮全量 52/52，145 `[PASS]` / 0 `[FAIL]`；迭代三 scope 全落地（boundary 15 条 spec 行 → 16 执行项、extreme 7 条 spec 行 → 11 执行项、大 BT、ADD-002/004/006、确定性 4 项 bitwise）。
- **验收复跑（第 6 轮）**：52/52 全 PASS（详见 §4）。

### 3.3 st② — A2/3 隔离回归 binary diff 为空 ✅

对 `tests/reports/iter3-isolation-manifests/{cur,base}_{910b,910_93}.md5` **独立重算**：

- ascend910b cur vs base：**逐行全文 diff 为空**（43 项，含文件名一致）；
- ascend910_93 cur vs base：**逐行全文 diff 为空**（43 项）；
- `verdict.txt`：ISOLATION VERDICT: PASS（A2/3 零影响）——与隔离报告 §3/§4 结论一致；
- 佐证链：禁止 `#ifdef` 侵入核查零命中（共享文件）+ A2/3 既有 op_host UT 11/11 无回归（运行期零改动）。

### 3.4 st③ — ascend950 binary.json 入库 ✅

| 对账项 | 结果 |
|-------|------|
| git 追踪（入库确认） | `op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json` 在 `git ls-files` 内（与 ascend910b/910_93 配置并列 3×binary.json 全入库） |
| md5 | `7d774275631ba28482b099253cbea62c`（本地 HEAD == 容器源码树 == 构建生成物 == tbe config 构建输入拷贝，四方同值） |
| op_list bin 签名 | `0665ab45 / 1463ec29 / 1836102b / 421d8805 / 6a63b629 / 953138c9 / 95f9e39c / d8147fd9` 8 组 |
| 部署 vendors 实测（验收通道独立确认） | `vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend950/fused_linear_cross_entropy_loss_grad/` 8×.o + 8×meta.json 文件名签名与 op_list **8/8 同集** |

### 3.5 迭代三目标项 — 性能收尾 ✅（非验收标准硬性项，一并复核）

`iter3-perf-compare.md`：cb=1024 tile 扩满全 shape 正收益（hp_vecbound −13.81%、hp_mid −5.97%、hp_small −8.93%、big 画像双模式 −2.3%~−2.6%），双缓冲/RegBase/GEMM 映射未采纳项均有实证留痕；数值零回归由 52/52 指纹 6 轮一致 + 基线 21 条逐字节一致双重佐证。

## 4. 容器抽查复跑（独立执行，不采信报告自述）

**ST Real 全量 52 条（第 6 轮）**——`docker exec w30038782` 通道，复用汇合验证部署产物（HEAD `f70afe5fc` 构建 .run → 官方安装器安装，vendors 8 bin 签名与入库 binary.json 同集已独立确认）：

```
rm -rf build-real && bash run.sh > logs/iter3a_st_real_npu.log
→ ST_ACCEPT_EXIT=0
→ 判定行指纹: 3a58b706b7533475ac8dfacbfae6b133（== 既往 5 轮）
→ PASS_LINES=145  FAIL_LINES=0  REAL_BLOCKS=52
→ 用例执行: 总计 52, 通过 52, 失败 0；Golden 自测: 全部通过（失败 0 项）
→ 整文件 md5: b4709fd6f827aa49d10ccfc9e11b571d（== 归档 iter3_st_real_npu_final.log，逐字节一致）
```

**UT op_host 组**：见 §3.1 验收复跑段（22/22，与归档用例集一致）。

**抽查结论**：复跑结果与汇合报告/隔离报告**完全一致**——ST 通过率 100%（52/52）、指纹第 6 轮逐位复现、UT 复跑无回归。

## 5. 部署与源码可信性核查

| 核查项 | 方法 | 结果 |
|--------|------|------|
| 本地 HEAD ↔ 容器源码树 | 生产代码 26 文件（op_host/op_kernel 全量 + 算子 CMakeLists + build.sh）+ ST cpp + run.sh md5 对账 | 26/26 全一致；ST cpp `929f6e85…`、run.sh `8c8bc6ef…`、binary.json `7d774275…` 与本地逐一吻合 |
| 生产代码基线稳定性 | `git diff --name-only f70afe5fc..HEAD -- op_host op_kernel` | **零文件改动**（其后提交仅 tests/docs/reports） |
| 部署 vendors 形态 | 8×kernel bin（.o+meta.json）文件名签名 vs 入库 binary.json op_list | 8/8 同集（`0665ab45…` 等，§3.4） |
| 复用部署有效性 | 验收复跑 52/52 NPU 真实执行 + 指纹逐位一致 | 部署产物即汇合验证轮产物（行为等价性实证） |
| NPU 设备 | /dev/davinci0 + 52/52 Real 执行成功 | 真实可用（npu-smi 容器内不可用为已知环境怪癖，沿用 iter2 验收备注口径） |

## 6. 发现的问题与处置

| # | 级别 | 问题 | 处置 |
|---|------|------|------|
| 1 | LOW（文档，验收中已修正） | EXECUTION_LIST.md §7「迭代 3：本地 Mock」行引用 `iter3_cpu_golden_selftest.log` 时判定行计数写作「145 PASS / 0 FAIL」——145 为 NPU Real 日志口径；本地 Mock 日志实测 119 `[PASS]` / 16 `[SKIP]` / 0 `[FAIL]`（自 Wave1 `bec9f39ed` 归档起未变），且同表容器 Mock 行已正确记录 119/0/16 | 验收中已修正为「119 PASS / 0 FAIL / 16 SKIP」（纯计数誊写修正，52/52 与 0 FAIL 判定不变）；§7 同步追加验收复跑证据行 |
| 2 | INFO（正面确认） | 汇合报告声称 5 轮判定行指纹 `3a58b706…` 与「R1 全量日志与 B 归档 R1 整文件逐字节一致（md5 `b4709fd6…`）」 | 独立复现成功：验收第 6 轮指纹相同、整文件 md5 相同——确定性与归档一致性结论可信 |
| 3 | INFO（过程备注） | 容器 `tests/ut/logs/` 内 iter3 系列归档日志未随源码树同步（仅 iter1/2 旧件） | 不影响验收：Wave2 日志完整归档于本仓库 `tests/ut/logs/`（验收证据源），容器侧历史工作目录非交付物 |

## 7. 结论

迭代三交付满足 PLAN.md `iterations[3].acceptance` 全部标准：

- **ut（UT 全覆盖且无回归）**: Wave2 双环境全 PASS——op_host 22/22（arch35 tiling 11 含 cb 自适应新增 + A2/3 既有 11）、op_kernel CPU 仿真 12/12（8/8 TilingKey 全实例化）+ 逐用例交叉 12/12、A2/3 回归 11/11；覆盖复核无缺口，退役机制改由 NPU 实证/ST 双跑承载且留痕完整。验收独立复跑 op_host 组 22/22 与归档用例集完全一致。**UT 通过率 100%（45/45）**。
- **st（全部必需用例已执行）**: EXECUTION_LIST §1–§3 注册 52 条全量执行，**ST 通过率 100%（52/52）**，145 PASS / 0 FAIL；错误码 161001×7/161002×7 精确命中；确定性 4 项 bitwise；大 BT WG max_abs=3.91e-3 ≤ 0.1 硬上限；EXT-004/007 解析解精确命中；容差未放宽且余量 25×~256×。
- **st（A2/3 隔离回归 binary diff 为空）**: 4 轮清单独立重算，ascend910b / ascend910_93 各 43 项逐行全文 diff 为空，ISOLATION VERDICT: PASS。
- **st（ascend950 binary.json 入库）**: git 追踪确认，md5 四方同值，op_list 8 签名与部署 vendors 8/8 同集。

抽查复跑（ST Real 全量 52 条 + UT op_host 组 22 条）与汇合报告**逐位一致**（判定行指纹 `3a58b706…` 6 轮一致、验收日志整文件逐字节等于归档 final.log）；源码与部署产物可信性独立核查通过（26/26 + 8/8 + 生产代码零漂移）。除 1 条 LOW 文档计数誊写（验收中已修正）外无任何不符项。**迭代三验收通过，`f70afe5fc`（生产代码）/ `5a3892ff8`（分支 HEAD）具备上库条件。**

## 8. 证据索引

| 证据 | 位置 |
|------|------|
| 开发汇合验证报告（验收输入） | `tests/reports/iter3-integration-report.md` |
| A2/3 隔离回归报告 + 4 轮清单 + 判定 | `tests/reports/iter3-isolation-report.md`、`tests/reports/iter3-isolation-manifests/`（`cur/base_{910b,910_93}.md5`、`verdict.txt`） |
| ST Real NPU 归档日志（最终联调 2 轮） | `tests/st/logs/iter3_st_real_npu_final.log`、`iter3_st_real_npu_final_r2.log` |
| **ST Real NPU 验收复跑日志（本次，全量 52 用例，第 6 轮，与归档 final 整文件逐字节一致）** | `tests/st/logs/iter3a_st_real_npu_acceptance_rerun.log` |
| UT Wave2 归档日志（7 份，双环境） | `tests/ut/logs/iter3w2_*`、`iter3_vna_smoke_npu.log` |
| **UT 验收复跑日志（本次，op_host 组）** | `tests/ut/logs/iter3a_ut_ophost_arch35_container.log` |
| 用例注册与来源（52 条全量 + 本次 §7 证据行追加与计数修正） | `tests/st/EXECUTION_LIST.md` |
| 入库 binary.json（ascend950） | `op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json` |
| 性能对比（cb=1024 收益） | `tests/reports/iter3-perf-compare.md` |
| 迭代一/二验收基线（对照） | `tests/reports/iter1-acceptance-report.md`、`tests/reports/iter2-acceptance-report.md` |
