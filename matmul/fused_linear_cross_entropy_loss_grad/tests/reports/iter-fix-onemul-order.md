# iter-fix-onemul-order：one-hot 乘序语义修复报告

**状态**: ✅通过（全量回归通过）  
**日期**: 2026-11-22  
**范围**: fused_linear_cross_entropy_loss_grad 全链（spec / 需求 / 设计 / Kernel / 全部 golden / 文档）

## 1. 根因

事后差分发现我方统一语义公式与库上（origin/master，权威）不一致：

| 侧 | 公式 | 乘序 |
| --- | --- | --- |
| 库上（正确，权威） | `U = (P − onehot·(1−maskBit))·grad` | **先 one-hot 减法，后行乘 grad** |
| 我方（修复前，错误） | `U = P·grad − onehot·(1−maskBit)` | 先乘后减 |

权威证据链（全部只读核对）：

- **executor golden**（`tests/assets/golden.py`，origin/master）：`_subtract_target_one_hot(grad_logits, tm, mt)` 先执行，`grad_logits = grad_logits * grad_t.unsqueeze(1)` 后执行；
- **kernel high_perf.h:197**：`updateUB.SetValue(0, softmaxForUpdateGM.GetValue(idx) − 1.0f)`（先减，写回 softmax GM），`:434` `MulVecFull` 中 `Muls(softmaxUB[...], ..., gradOutput, V)`（后行乘）；
- **kernel mem_friendly.h:689/698**：`UpdateV1` 先 `mainUB.SetValue(targetOffset, mainUB.GetValue(targetOffset) − 1.0f)`，`MulV1` 后 `Muls(mainUB[...], ..., grad, V1MainColCnt)`（且两 pass 间有 V_S/S_V 硬件事件同步）；
- **aclnn 文档公式**与标准 CE 反传数学 `dL/dlogits = g·(P−Y)` 同序。

**错误来源**：REQUIREMENTS §4.2.3 转写时将「先减后乘」颠倒为「先乘后减」。由于 `grad=1` 时两序数值等价（差仅出现在 one-hot 元素上、大小为 `1−g`），而既有测试随机数据中 golden 与 kernel 同源自洽（同一错误公式），全部历史测试（UT 38 / ST Real 56 / PyTorch ST 560 / 白盒 621）均未暴露该缺陷。

**不等价性**：`grad[i]=g≠1` 时，one-hot 位置 `j=maskedTarget[i]` 上：
- 正确：`(P[i,j] − 1)·g`
- 错误：`P[i,j]·g − 1`
- 差：`1 − g`（随 |g−1| 增大而增大，可超 fp16 容差 2^-9 数个量级）

## 2. 修复范围（15 文件）

### 2.1 语义真值（spec/需求/设计/测试设计）

| 文件 | 修订 |
| --- | --- |
| `docs/spec.yaml` | `math_semantics.formula` 的 `u` 表达式改为 `(p − onehot·(1−maskBit))·grad`（先减后乘）；formula 头注释与 `composition.primitives[].updateScale` 语义描述同步。**校验器 12-stage 重跑：overall PASS** |
| `docs/REQUIREMENTS.md` | §4.2.3 U 公式改为先减后乘 + 乘序说明段；修订记录 v1.1 |
| `docs/DESIGN.md` | §3.1 公式区、§2 两模式数据流表（步骤 1/0b 换序）、§3.5 步骤 3/4/5（减乘换序 + 段2 头）、§8 Design Contract Compute Chain 新增强制条款⑤（乘序）；修订记录 v1.3 |
| `docs/TEST.md` | §5.1 golden 构造规则 U 公式 + 乘序注释；修订记录 v1.3 |
| `tests/st/EXECUTION_LIST.md` | §5 CPU golden 构造规则同步 |

### 2.2 Kernel 实现（A5 arch35，仅本算子目录）

| 文件 | 修订 |
| --- | --- |
| `op_kernel/arch35/flceg_stage_vector.h` | **高性能链 ProcessTile**：one-hot 散射减（`SetValue(GetValue−upd)`）移到 `Duplicate+Mul` 行乘 grad 之前——Mul 操作对象为已减过的 u；**省显存链 ProcessMemSaveTile**：`Subs→Exp→Divs` 重建 P 后先做 one-hot 散射减、`Muls(g)` 移到最后。RED-5（填充区不读：Mul/Muls 计数 cols）、行尾/列尾边界逻辑、`GetMaskUpdate` 掩码双语义均不变。文件头/行内语义注释同步 |
| `op_kernel/arch35/flceg_tiling_data.h` | 段2 注释同步 |
| `op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp` | 段2 wave 编排注释同步 |

**S/V 混序安全性论证**：调序后新增的依赖为 `SetValue→Mul`（S→V）与 `Divs→SetValue`（V→S）。修复前代码已存在同形态依赖并全量 NPU 验证通过（`Mul→GetValue` V→S：grad≠1 时 one-hot 值正确性依赖它；`SetValue→Cast` S→V：one-hot 减法落盘依赖它），本 DAV_3510 + CANN 9.0.1 编译形态下 S/V 同址访问按程序序可见，调序不引入新的同步需求。

### 2.3 Golden 全链（与新语义一致）

| 文件 | 修订 |
| --- | --- |
| `tests/st/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp` | `ComputeGoldenDouble` U 公式调序（`(P − hit)·gradI`）；头注释同步。T1~T9 手算期望均为 grad=1（两序等价）或 NaN 传播（序无关），无需改动 |
| `tests/st/torch/golden.py` | `compute_golden`：先 `p[in_rows, mt[in_rows]] −= 1.0` 后 `u = p·grad`（与库上 executor golden 逐步同构）；`_golden_naive` 朴素参考同步；头注释同步 |
| `tests/whitebox/whitebox_runner.py` | `compute_golden`：先 one-hot 减 p、后行乘 grad |
| `tests/ut/op_kernel/arch35/test_fused_linear_cross_entropy_loss_grad.cpp` | 3 处 golden（`RunVectorStageCase` / 主线全链 / memSave wave 全链）调序，FP32 运算序与 kernel 完全一致（先减后乘），位级一致断言不变 |
| `tests/ut/op_kernel/arch35/flceg_ut_tpl_common.h` | TPL 全 KEY 扩展 2 处 golden（HP 全链 / MS 全链）同步调序 |
| `examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp` | CPU golden 调序（softmax 快照仍取纯 P——先快照、后减、后乘）；"减项不乘 grad"错误语义注释修正 |
| `probe/test_flceg_a5_smoke.cpp` | NPU 冒烟 golden 同步调序（重跑一致性） |

历史产物（probe 子目录穿刺工程、docs/LOG.md、tmp/、.spec-to-design/）为一次性验证记录，不改写历史。

## 3. 回归结果（容器 w30038782，Ascend950PR_958b，CANN 9.0.1，2026-11-22 实测）

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 重编部署 | 通过 | `build.sh --pkg --soc=ascend950` BUILD_EXIT=0（0 error）；官方安装器安装 vendors 后 md5 逐文件校验 **417/417 OK、0 FAIL** |
| UT 全量回归 | 通过 | **38/38**（op_host 24/24 + op_kernel CPU 仿真 14/14，exit=0；含 `vector_stage_v129_col_tail_golden` grad≠1 位级锚点、`kernel_entry_full_memsave_wave_golden` memSave 全链） |
| ST Real 全量 | 通过 | **56/56**，通过率 100%（Golden 自测 T1~T9 PASS + 锚定用例全 PASS，ST_REAL_EXIT=0） |
| PyTorch ST 全量 | 通过 | **560/560**，通过率 100%（st_torch_result.json summary: total=560 passed=560 failed=0，TORCH_EXIT=0） |
| 白盒全量 | 通过 | **621/621**，通过率 100%（`done: 621/621 passed; failed=[]`，WB_EXIT=0） |
| 语义修复专项验证 | 通过 | 见 §4（NPU 实跑显式 grad≠1 用例 HP/MS 各 1 条） |
| spec 校验器 | 通过 | validate_spec.py 12-stage：**overall PASS**（改动后重跑） |

合计 1275 条回归 + 2 条专项验证全部通过，无前序回归。

## 4. 语义修复专项验证（grad≠1 用例，NPU 实跑）

**用例构造**：grad 固定 `[2.0, 0.5, −1.25, 3.0, 0.75, −0.5, 1.5, 0.25]`（8 行全 ≠1），BT=8/V=128/H=4，掩码随机（in-range 行 [2..7]，one-hot 减法命中），HP/MS 各 1 条，经 torch adapter 两段式 aclnn 在 NPU 实跑：

| 模式 | NPU vs 新 golden（先减后乘） | NPU vs 旧 golden（先乘后减，反事实） |
| --- | --- | --- |
| highPerf | max_abs_diff = 4.88e-4 → **PASS** | max_abs_diff = **1.053** → FAIL（539× fp16 容差 2^-9） |
| memSave | max_abs_diff = 4.88e-4 → **PASS** | max_abs_diff = **1.053** → FAIL（539× 容差） |

结论：NPU 输出与新 golden 逐元素一致（差在 fp16 舍入量级内）、与旧 golden 偏差 539× 容差——**证明修复后 kernel 确按「先 one-hot 减法、后行乘 grad」执行，且该用例对乘序具备完全判别力**（若 kernel 仍是旧序，本用例以 539× 容差差值判死）。

**辅助证据**：

1. **位级锚点（CPU 仿真）**：UT `vector_stage_v129_col_tail_golden` 显式 grad `{0.5, −1.25, 2.0, 0.0, 1.0, −0.5, 3.75, 0.25}` + mask 全 0（每行命中 one-hot 减 1），断言 U 物化 **fp16 位级一致**——修复前该用例必挂（one-hot 元素差 1−g），修复后 PASS。
2. **随机数据覆盖**：ST Real / PyTorch ST / 白盒全量用例的 grad 按 D-9 `uniform(−1,1)` 随机采样（连续分布命中 1.0 概率≈0；BT≥8 用例几乎必然含 grad≠1 且含 in-range 行）。抽样复核（seed=12345，BT=8）：8/8 行 grad≠1、8/8 行 in-range、新旧 golden inputGrad 最大差 0.943（482× 容差）——全量通过即代表 NPU 输出与新语义一致。
3. **数学等价性复核**（CPU FP64）：新 golden 与权威公式 `(P − onehot·(1−bit))·grad` allclose=True；旧 golden allclose=False；两序差异仅出现在 in-range 样本 one-hot 位置、差 = `1−g`；grad≡1 时两序 allclose=True（历史测试未暴露的根因复现）。

## 5. 结论

- 根因（REQUIREMENTS §4.2.3 转写乘序颠倒）已消除，spec/需求/设计/Kernel/golden 全链统一为库上权威语义 `U = (P − onehot·(1−maskBit))·grad`。
- 全量回归（UT 38 + ST Real 56 + PyTorch ST 560 + 白盒 621 = 1275 条）通过率 100%，无前序回归。
- spec 校验器 12-stage overall PASS。
