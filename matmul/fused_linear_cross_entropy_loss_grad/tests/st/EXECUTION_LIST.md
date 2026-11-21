# fused_linear_cross_entropy_loss_grad — ST 黑盒执行清单（C++，tests/st/）

> **用例来源**：`tests/st/testcases/`（L0/L1/L2 TTK CSV + spec 锚定 CSV；**禁止使用 tests/cases/**）
> **迭代 1 范围**（PLAN.md `iterations[1].wave1.b`）：L0 基础用例 —— 高性能模式 fp16 × int64 正常 shape + 边界（BT=0 空 tensor、BT=1、V=128 下界、BT=13 位图尾块）——**已验收，NPU 6/6 PASS**
> **迭代 2 范围**（PLAN.md `iterations[2].wave1.b`）：省显存模式全链 + 4 组 dtype 组合（fp16/bf16 × int64/int32，两模式）+ BT=13 位图尾块 / V=128 下界（-MS 变体）+ 两模式数学等价性
> **执行方式**：`bash run.sh --mock`（CPU golden 自测，无 NPU）；`bash run.sh`（NPU，汇合验证阶段执行）
> **精度口径**：spec.yaml `numerical_tolerance.per_dtype` 混合容差（fp16: atol=rtol=2⁻⁹, ratio≥0.99, max_abs≤0.1；bf16: atol=rtol=2⁻⁶, ratio≥0.99, max_abs≤1.0），不得放宽

## 1. 迭代 1 已实现用例（已验收）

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

## 2. 迭代 2 已实现用例（本迭代交付；已汇合验证：Mock 21/21 + NPU Real 21/21 全 PASS，3 轮复验 + 验收复跑共 4 轮逐位一致）

| # | case_id | 用例来源（CSV#行） | mode | dtype | BT | V | H | maskBytes | check_kind | Mock 管线自检 | NPU 执行 |
|---|---------|-------------------|------|-------|----|----|----|-----------|------------|:---:|:---:|
| 7 | `ITER2-MS-NORMAL-001` | `aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_001(-MS 变体)` | memSave | fp16+int64 | 8 | 512 | 512 | 2 | matches_oracle | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=9.77e-4） |
| 8 | `ITER2-MS-BT1-004` | `aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_004` | memSave | fp16+int64 | 1 | 512 | 4096 | 1 | matches_oracle | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=2.44e-4） |
| 9 | `SPC-BND-001-MS` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-001` | memSave | fp16+int64 | 0 | 128 | 4 | 0 | returns_empty_with_zero_wgrad | ✅ PASS（断言① 空 + 断言② 全 0） | ✅ PASS（断言① + 断言②） |
| 10 | `SPC-BND-002-MS` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-002` | memSave | fp16+int64 | 1 | 128 | 4 | 1 | matches_oracle | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=1.53e-5） |
| 11 | `SPC-BND-003-MS` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-003` | memSave | **bf16+int64（CSV 锚定）** | 8 | 128 | 4 | 1 | matches_oracle | ✅ PASS | ✅ PASS（bf16 ratio=1.0，max_abs=9.77e-4） |
| 12 | `SPC-BND-004-MS` | `fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-004` | memSave | fp16+int64 | 13 | 128 | 4 | 2 | matches_oracle（bitmap_mixed_padding） | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=2.44e-4） |
| 13 | `SPC-DTYPE-001` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-001` | highPerf | fp16+int64 | 64 | 256 | 64 | 8 | matches_oracle | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=4.88e-4） |
| 14 | `SPC-DTYPE-002` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-002` | memSave | fp16+int64 | 64 | 256 | 64 | 8 | matches_oracle（softmax=nullptr） | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=4.88e-4） |
| 15 | `SPC-DTYPE-003` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-003` | highPerf | fp16+int32 | 64 | 256 | 64 | 8 | matches_oracle | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=4.88e-4） |
| 16 | `SPC-DTYPE-004` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-004` | memSave | fp16+int32 | 64 | 256 | 64 | 8 | matches_oracle（softmax=nullptr） | ✅ PASS | ✅ PASS（ratio=1.0，max_abs=4.88e-4） |
| 17 | `SPC-DTYPE-005` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-005` | highPerf | bf16+int64 | 64 | 256 | 64 | 8 | matches_oracle | ✅ PASS | ✅ PASS（bf16 ratio=1.0，max_abs=3.91e-3） |
| 18 | `SPC-DTYPE-006` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-006` | memSave | bf16+int64 | 64 | 256 | 64 | 8 | matches_oracle（softmax=nullptr） | ✅ PASS | ✅ PASS（bf16 ratio=1.0，max_abs=3.91e-3） |
| 19 | `SPC-DTYPE-007` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-007` | highPerf | bf16+int32 | 64 | 256 | 64 | 8 | matches_oracle | ✅ PASS | ✅ PASS（bf16 ratio=1.0，max_abs=3.91e-3） |
| 20 | `SPC-DTYPE-008` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-008` | memSave | bf16+int32 | 64 | 256 | 64 | 8 | matches_oracle（softmax=nullptr） | ✅ PASS | ✅ PASS（bf16 ratio=1.0，max_abs=3.91e-3） |
| 21 | `SPC-ADD-003` | `fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-ADD-003` | both（等价检查内分派） | fp16+int64 | 256 | 512 | 128 | 32 | mode_equivalence | ✅ PASS（HP golden vs MS golden：IG 32768/32768 max_abs=0；WG 65536/65536 max_abs=7.63e-6） | ✅ PASS（6/6 项：HP/MS vs golden + HP↔MS 交叉互拍，IG/WG max_abs=4.88e-4/9.77e-4） |

**迭代 2 验收覆盖对账**（PLAN.md `iterations[2].acceptance.st`：省显存与高性能模式多 shape 用例 + 4 组 dtype 组合全部通过 —— Mock 侧与 NPU Real 侧均全量通过）：

| 验收项 | 承接 case_id |
|--------|-------------|
| 省显存模式正常 shape 全链（前向重算→P 重建→更新→双 GEMM） | ITER2-MS-NORMAL-001（BT=8,H=512,V=512，与迭代一 HP 正常 shape 配对） |
| 省显存 BT=0 空 tensor（weightGradOut 全 0 断言） | SPC-BND-001-MS |
| 省显存 BT=1 | SPC-BND-002-MS、ITER2-MS-BT1-004（L0_004 原生 MS 形态，H=4096） |
| 省显存 V=128 下界 | SPC-BND-003-MS（CSV 锚定 dtype bf16+int64） |
| 省显存 BT=13 位图尾块（padding bit 不参与计算） | SPC-BND-004-MS |
| 4 组 dtype × 高性能模式（dtype_policy.supported_combinations 逐格） | SPC-DTYPE-001（fp16+int64）/ 003（fp16+int32）/ 005（bf16+int64）/ 007（bf16+int32） |
| 4 组 dtype × 省显存模式（MS dtype 锚定偶数行） | SPC-DTYPE-002（fp16+int64）/ 004（fp16+int32）/ 006（bf16+int64）/ 008（bf16+int32） |
| 两模式数学等价（一致链 D-1，HP=softmax 直通与 MS=重算 P 数值自洽） | SPC-ADD-003（Mock：golden 侧交叉等价；Real：算子输出 vs 各自 golden + HP↔MS 6 项互拍） |
| 迭代一验收 LOW 建议承接（L0_004 -MS 变体补记） | ITER2-MS-BT1-004 + §3 TTK 行模式适配口径 |

## 3. 变体与数据构造说明

- **-HP/-MS 变体约定**（TEST.md §10）：`mode=both` 的 spec 锚定用例两模式各执行 1 次。迭代 1 执行 `-HP`
  变体；迭代 2 补齐 SPC-BND-001~004 的 `-MS` 变体，`both` 行全部双模式闭合。
- **TTK 行模式适配口径**（迭代一验收报告 LOW 建议承接，避免溯源歧义）：L0 TTK CSV 行按
  TEST.md §10 以张量数编码形态——10-tensor 行为高性能形态（含 softmax `[BT,V]`，如 L0_001）、
  9-tensor 行为省显存形态（softmax 省略=nullptr，如 L0_004）。跨模式消费同一行时保持
  shape/dtype/flavor 不变：softmax 按 D-1 一致链构造（→高性能，迭代一 ITER1-HP-BT1-002 即此适配）
  或置 nullptr（→省显存，迭代二 ITER2-MS-NORMAL-001 即此适配），logitsMax/sumExp 恒按 D-1
  一致链同源提供。case_id 来源标注以 `(-MS 变体)`/原生行号区分，不计入"新增用例"。
- **L0_004 -MS 变体补记**（迭代一验收 LOW 建议）：L0_004 原生即省显存锚定形态（9-tensor，
  softmax 省略）。迭代一以 `ITER1-HP-BT1-002` 复用其 shape/flavor 执行高性能半边；迭代二
  `ITER2-MS-BT1-004` 补齐原锚定形态（grad 恒 -1 / 掩码全 255 全越界 flavor 保持）。
- **SPC-BND-003 dtype 变体**：CSV 锚定 dtype_combo=bf16+int64。迭代 1 按其 scope 执行 fp16+int64
  子集变体（`-HP`）；迭代 2 `-MS` 变体采用 CSV 锚定 bf16+int64，同时补齐迭代一验收遗留的 bf16
  锚定子集变体（迭代一 EXECUTION_LIST §2 待办闭合）。
- **seed 约定**：每用例固定种子保证数据可复现；迭代 2 种子段 200001~200006（BND-MS 与 L0 行）、
  200101~200108（SPC-DTYPE）、200201（SPC-ADD-003），与迭代一种子段（100001~100006）不重叠。
- **TTK input_data_ranges 冲突处理**（TEST.md §10 口径）：数据构造按 §5 D 规则执行；L0_001 行内
  maskedTarget 值域 `(-1,1)` 与上游契约 `[0,V)` 冲突，按 D-3（范围内 ∈ [0,V) 随机、越界填 0）构造。
  可识别的行级 flavor 保留：L0_001 grad 恒 1 / 掩码全 0（全范围内）；L0_004 grad 恒 -1 / 掩码全 255（全越界）。
- **BT=0（D-7）**：全部输入 numel=0（targetMask `[0]`），weight/weightGradOut 正常 `[V,H]`；
  断言① inputGradOut numel==0、断言② weightGradOut 逐元素全 0。
- **位图（D-4/D-6）**：LSB-first 打包；padding bit（`BT ≤ p < maskBytes×8`）置 1（越界语义），
  golden 仅读前 BT 个 bit（T7 自测锚定）。
- **SPC-DTYPE 掩码极性**：normal_random 行按 D-4/D-5 混合极性（越界概率 0.3），同时覆盖
  update=1（one-hot 减 1）与 update=0（不减）两条更新路径。

## 4. CPU golden 构造规则（TEST.md §5 承接，测试程序内置）

- 统一语义（FP64）：`U[i,j] = P[i,j]*grad[i] − 1{j==maskedTarget[i]}·(1−targetMask_bit[i])`；
  `inputGradOut[i,h] = Σ_j U[i,j]·weight[j,h]`；`weightGradOut[j,h] = Σ_i U[i,j]·input[i,h]`。
- **高性能模式**：P = softmaxOptional 按值直通（不再归一化/再稳定化）。
- **省显存模式**：P = exp((input·weight^T − **给定** logitsMaxOptional[i]) / **给定** sumExpLogitsOptional[i]，
  严格使用给定全局 max/sum，禁止本地重算行 max/sum（AP-004）。
- maskedTarget 越界下标按 spec formula `np.clip` 语义截断 `[0, V)`；bit=1（越界）不做 one-hot 减法（D-5）。
- golden 自测（T1~T7，Mock/Real 均执行）：手算小算例 / 一致链 HP↔MS 交叉等价 / BT=0 全 0 /
  省显存解析解（inputGrad 恒 1.0、weightGrad 恒 3750）/ 掩码极性解析解 / fp16·bf16 软件转换 /
  位图 LSB-first 与 padding bit。
- **两模式等价 golden 侧验证**（迭代 2 新增，MODE_EQUIVALENCE 的 Mock 路径）：一致链 D-1 同批数据下，
  HP golden（softmax 直通，与重算链同源产出）与 MS golden（给定 max/sum 重算 P）交叉比对容差内等价；
  Real 阶段另执行算子输出 vs 各自 golden + HP↔MS 6 项互拍。

## 5. 后续迭代待实现（用例驱动结构已支持）

| 迭代 | 用例组 | 来源 | 框架支持状态 |
|------|--------|------|-------------|
| 迭代 3（PLAN.md iterations[3].wave1.b） | SPC-EXT-001~007（NaN×3/上溢/极性×2/全零）、SPC-ERR-001~010（161001/161002 错误码）、SPC-ADD-001/002/004/005（非连续/被忽略/确定性/直通）、SPC-BND-005（大 BT=8192 精度）、L2 CSV | extreme/supplement/boundary CSV + L2 CSV | check_kind 分发（raises_error/nan_propagates/equals_0.0/bitwise_reproducible）与空指针注入槽位（SLOT_*）均已实现 |
| 排期顺延（非 PLAN.md 迭代 2 scope，本清单前版误列于迭代 2 行，现按 PLAN.md `iterations[2].wave1.b` 实际 scope 对账修正） | SPC-ADD-006（省显存给定 max 偏置，D-2/AP-004 反模式检测）、L1 CSV 多 shape（500 条） | supplement CSV + L1 CSV | D-2 偏置构造（logitsMax=本地行 max+Δ、sumExp=本卡部分和×2）需 data pattern 扩展字段；L1 批量注册需 CSV 解析；随迭代 3 或主 Agent 排期补齐 |

## 6. 执行证据索引

| 证据 | 位置 | 结果 |
|------|------|------|
| 迭代 1：本地 Mock 编译 + CPU golden 自测（g++ 10.5, x86_64） | `logs/iter1_cpu_golden_selftest.log` | Golden 自测 T1~T7 全通过；6 用例管线自检全通过 |
| 迭代 1：目标环境容器 Mock 编译 + 运行（w30038782，CANN 9.0.1，g++ 11） | 开发期记录（响应日志） | 同上全通过 |
| 迭代 1：Real 模式编译链接验证（stub 头 + 本地 CANN 9.1.0） | 开发期记录（响应日志） | 编译链接通过（libascendcl + libnnopbase + libopapi） |
| **迭代 1：NPU 执行（aclnn 两段式 + golden 对拍，汇合验证 2026-11-21）** | `logs/iter1_st_real_npu.log` + `../reports/iter1-integration-report.md` | **✅ 6/6 全 PASS，5 轮复验逐位一致**（容器 w30038782，部署纪律：重编 .run → 官方安装器 → vendors md5 417/417 MATCH + taskRation=1:2；测试侧修复 4 项见报告） |
| **迭代 2：本地 Mock 编译 + CPU golden 自测（g++ 10.5, x86_64，2026-11-21）** | `logs/iter2_cpu_golden_selftest.log` | **✅ 21/21（迭代 1+2 累计）全 PASS**：Golden 自测 T1~T7 通过；迭代 2 新增 15 用例管线自检全通过（SPC-ADD-003 golden 交叉等价 IG max_abs=0 / WG max_abs=7.63e-6） |
| **迭代 2：容器 Mock 复验（w30038782，CANN 9.0.1，g++ 11.4，2026-11-21）** | `logs/iter2_container_mock.log` | **✅ 同上全通过（EXIT=0，73 PASS / 0 FAIL）**；源码 md5 与本地一致（3bade0b9a4771ea754618cb99a1a848e） |
| **迭代 2：Real 模式编译链接验证（仓内 aclnn 头 + 本地 CANN 9.1.0，2026-11-21）** | 开发期记录（响应日志） | 编译链接通过（libascendcl + libopapi + libnnopbase，`-Wl,-rpath-link` 解间接依赖；两段式符号 U 引用即运行时解析 libcust_opapi.so，符合符号劫持防护设计） |
| **迭代 2：NPU Real 执行（aclnn 两段式 + golden 对拍，汇合验证 2026-11-21）** | `logs/iter2_st_real_npu.log`（+ `_r2/_r3` 复验轮）+ `../reports/iter2-integration-report.md` | **✅ 21/21 全 PASS（迭代 1 回归 6 + 迭代 2 新增 15），3 轮全量复验逐位一致**（容器 w30038782；部署纪律：重编 .run → 官方安装器 → vendors md5 417/417 MATCH + taskRation=1:2 + 8 kernel 二进制；全部 ratio=1.0000，fp16 max_abs≤9.77e-04、bf16 max_abs≤3.91e-03，均远优于门限；验收对账：省显存/高性能多 shape ✅ + 4 组 dtype 组合 ✅ + 两模式等价 ✅） |
| **迭代 2：验收抽查复跑（测试工程师独立验收，2026-11-21）** | `logs/iter2_st_real_npu_acceptance_rerun.log` + `../reports/iter2-acceptance-report.md` | **✅ 21/21 全 PASS（第 4 轮，判定行指纹 be426241 与归档 3 轮逐位一致）**；UT 抽查 op_host 组 21/21（`../ut/logs/iter2_wave2_ut_ophost_arch35_acceptance_rerun.log`） |
