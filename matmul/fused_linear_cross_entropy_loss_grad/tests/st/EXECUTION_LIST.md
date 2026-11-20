# fused_linear_cross_entropy_loss_grad — ST 黑盒执行清单（C++，tests/st/）

> **用例来源**：`tests/st/testcases/`（L0/L1/L2 TTK CSV + spec 锚定 CSV；**禁止使用 tests/cases/**）
> **迭代 1 范围**（PLAN.md `iterations[1].wave1.b`）：L0 基础用例 —— 高性能模式 fp16 × int64 正常 shape + 边界（BT=0 空 tensor、BT=1、V=128 下界、BT=13 位图尾块）
> **执行方式**：`bash run.sh --mock`（CPU golden 自测，无 NPU）；`bash run.sh`（NPU，汇合验证阶段执行）
> **精度口径**：spec.yaml `numerical_tolerance.per_dtype` 混合容差（fp16: atol=rtol=2⁻⁹, ratio≥0.99, max_abs≤0.1），不得放宽

## 1. 迭代 1 已实现用例（本迭代执行）

| # | case_id | 用例来源（CSV#行） | mode | dtype | BT | V | H | maskBytes | check_kind | Mock 管线自检 | NPU 执行 |
|---|---------|-------------------|------|-------|----|----|----|-----------|------------|:---:|:---:|
| 1 | `ITER1-HP-NORMAL-001` | `aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_001` | highPerf | fp16+int64 | 8 | 512 | 512 | 2 | matches_oracle | PASS | ✅ PASS（ratio=1.0，max_abs=9.77e-4） |
| 2 | `ITER1-HP-BT1-002` | `aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_004` | highPerf | fp16+int64 | 1 | 512 | 4096 | 1 | matches_oracle | PASS | ✅ PASS（ratio=1.0，max_abs=2.44e-4） |
| 3 | `SPC-BND-001-HP` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-001` | highPerf | fp16+int64 | 0 | 128 | 4 | 0 | returns_empty_with_zero_wgrad | PASS（断言① 空 + 断言② 全 0） | ✅ PASS（断言① + 断言②） |
| 4 | `SPC-BND-002-HP` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-002` | highPerf | fp16+int64 | 1 | 128 | 4 | 1 | matches_oracle | PASS | ✅ PASS（ratio=1.0，max_abs=2.44e-4） |
| 5 | `SPC-BND-003-HP` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-003` | highPerf | fp16+int64（迭代 1 子集变体） | 8 | 128 | 4 | 1 | matches_oracle | PASS | ✅ PASS（ratio=1.0，max_abs=2.44e-4） |
| 6 | `SPC-BND-004-HP` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-004` | highPerf | fp16+int64 | 13 | 128 | 4 | 2 | matches_oracle（bitmap_mixed_padding） | PASS | ✅ PASS（ratio=1.0，max_abs=2.44e-4） |

**迭代 1 验收覆盖对账**（任务验收标准：高性能 fp16×int64 正常 shape + BT=0/BT=1/V=128/BT=13 边界）：

| 验收项 | 承接 case_id |
|--------|-------------|
| 正常 shape | ITER1-HP-NORMAL-001（BT=8,H=512,V=512） |
| BT=0 空 tensor（weightGradOut 全 0 断言） | SPC-BND-001-HP |
| BT=1 | SPC-BND-002-HP、ITER1-HP-BT1-002（双 shape） |
| V=128 下界 | SPC-BND-003-HP |
| BT=13 位图尾块（padding bit 不参与计算） | SPC-BND-004-HP |

## 2. 变体与数据构造说明

- **-HP/-MS 变体约定**（TEST.md §10）：`mode=both` 的 spec 锚定用例两模式各执行 1 次。迭代 1 仅执行
  `-HP` 变体；`-MS` 变体（SPC-BND-001~004-MS）随迭代 2 省显存模式实现补齐。
- **SPC-BND-003 dtype 变体**：CSV 锚定 dtype_combo=bf16+int64；迭代 1 按 PLAN.md 迭代 1 scope 执行
  fp16+int64 子集变体；bf16 锚定变体（SPC-DTYPE-005~008 语境）留待迭代 2 四组 dtype 组合补齐。
- **TTK input_data_ranges 冲突处理**（TEST.md §10 口径）：数据构造按 §5 D 规则执行；L0_001 行内
  maskedTarget 值域 `(-1,1)` 与上游契约 `[0,V)` 冲突，按 D-3（范围内 ∈ [0,V) 随机、越界填 0）构造。
  可识别的行级 flavor 保留：L0_001 grad 恒 1 / 掩码全 0（全范围内）；L0_004 grad 恒 -1 / 掩码全 255（全越界）。
- **BT=0（D-7）**：全部输入 numel=0（targetMask `[0]`），weight/weightGradOut 正常 `[V,H]`；
  断言① inputGradOut numel==0、断言② weightGradOut 逐元素全 0。
- **位图（D-4/D-6）**：LSB-first 打包；padding bit（`BT ≤ p < maskBytes×8`）置 1（越界语义），
  golden 仅读前 BT 个 bit（T7 自测锚定）。

## 3. CPU golden 构造规则（TEST.md §5 承接，测试程序内置）

- 统一语义（FP64）：`U[i,j] = P[i,j]*grad[i] − 1{j==maskedTarget[i]}·(1−targetMask_bit[i])`；
  `inputGradOut[i,h] = Σ_j U[i,j]·weight[j,h]`；`weightGradOut[j,h] = Σ_i U[i,j]·input[i,h]`。
- **高性能模式**：P = softmaxOptional 按值直通（不再归一化/再稳定化）。
- **省显存模式**：P = exp((input·weight^T − **给定** logitsMaxOptional[i]) / **给定** sumExpLogitsOptional[i]，
  严格使用给定全局 max/sum，禁止本地重算行 max/sum（AP-004）。
- maskedTarget 越界下标按 spec formula `np.clip` 语义截断 `[0, V)`；bit=1（越界）不做 one-hot 减法（D-5）。
- golden 自测（T1~T7，Mock/Real 均执行）：手算小算例 / 一致链 HP↔MS 交叉等价 / BT=0 全 0 /
  省显存解析解（inputGrad 恒 1.0、weightGrad 恒 3750）/ 掩码极性解析解 / fp16·bf16 软件转换 /
  位图 LSB-first 与 padding bit。

## 4. 后续迭代待实现（用例驱动结构已支持，本迭代不执行）

| 迭代 | 用例组 | 来源 | 框架支持状态 |
|------|--------|------|-------------|
| 迭代 2 | SPC-DTYPE-001~008（4 dtype 组合 × 2 模式）、SPC-BND-001~004 -MS 变体、SPC-ADD-006（给定 max 偏置，D-2/AP-004）、L1 CSV 多 shape（500 条） | supplement CSV + L1 CSV | dtype/mode 枚举、MS golden、D-2 偏置构造待加 data pattern 字段 |
| 迭代 3 | SPC-EXT-001~007（NaN×3/上溢/极性×2/全零）、SPC-ERR-001~010（161001/161002 错误码）、SPC-ADD-001~005（非连续/被忽略/等价/确定性/直通）、SPC-BND-005（大 BT=8192 精度）、L2 CSV | extreme/supplement/boundary CSV + L2 CSV | check_kind 分发（raises_error/nan_propagates/equals_0.0/mode_equivalence/bitwise_reproducible）与空指针注入槽位（SLOT_*）均已实现 |

## 5. 执行证据索引

| 证据 | 位置 | 结果 |
|------|------|------|
| 本地 Mock 编译 + CPU golden 自测（g++ 10.5, x86_64） | `logs/iter1_cpu_golden_selftest.log` | Golden 自测 T1~T7 全通过；6 用例管线自检全通过 |
| 目标环境容器 Mock 编译 + 运行（w30038782，CANN 9.0.1，g++ 11，x86_64） | 开发期记录（响应日志） | 同上全通过 |
| Real 模式编译链接验证（stub 头 + 本地 CANN 9.1.0） | 开发期记录（响应日志） | 编译链接通过（libascendcl + libnnopbase + libopapi） |
| **NPU 执行（aclnn 两段式 + golden 对拍，汇合验证 2026-11-21）** | `logs/iter1_st_real_npu.log` + `../reports/iter1-integration-report.md` | **✅ 6/6 全 PASS，5 轮复验逐位一致**（容器 w30038782，部署纪律：重编 .run → 官方安装器 → vendors md5 417/417 MATCH + taskRation=1:2；测试侧修复 4 项见报告） |
