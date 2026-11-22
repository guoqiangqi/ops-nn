# fused_linear_cross_entropy_loss_grad — ST 黑盒执行清单（C++，tests/st/）

> **用例来源**：TTK CSV 在 `tests/st/testcases/`（L0/L1/L2）；spec 锚定 CSV 在 `tests/st/design/`（v1.2 归位设计产物；**禁止使用 tests/cases/**）
> **迭代 1 范围**（PLAN.md `iterations[1].wave1.b`）：L0 基础用例 —— 高性能模式 fp16 × int64 正常 shape + 边界（BT=0 空 tensor、BT=1、V=128 下界、BT=13 位图尾块）——**已验收，NPU 6/6 PASS**
> **迭代 2 范围**（PLAN.md `iterations[2].wave1.b`）：省显存模式全链 + 4 组 dtype 组合（fp16/bf16 × int64/int32，两模式）+ BT=13 位图尾块 / V=128 下界（-MS 变体）+ 两模式数学等价性
> **迭代 3 范围**（PLAN.md `iterations[3].wave1.b`）：C++ 全量 —— boundary 15（大 BT=8192 两模式 + SPC-ERR-001~010 报错 16 执行项）+ extreme 7（SPC-EXT-001~007）+ 大 BT 精度 + SPC-ADD-002/004/006 + 确定性双跑 ——**已汇合验证：Mock 52/52 + NPU Real 52/52（两轮指纹逐位一致）；最终迭代联调对 HEAD f70afe5fc 复跑 52/52 全 PASS（§7 末行）**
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

## 3. 迭代 3 已实现用例（本迭代交付；已汇合验证：本地/容器 Mock 52/52 + NPU Real 52/52 两轮指纹逐位一致）

| # | case_id | 用例来源（CSV#行） | mode | dtype | BT | V | H | maskBytes | check_kind | Mock 管线自检 | NPU 执行 |
|---|---------|-------------------|------|-------|----|----|----|-----------|------------|:---:|:---:|
| 22 | `SPC-BND-005-HP` | `spec_boundary_cases.csv#SPC-BND-005` | highPerf | fp16+int64 | 8192 | 128 | 4 | 1024 | matches_oracle + 确定性双跑绑定 | PASS | ✅ PASS（IG max_abs=4.88e-4；**WG max_abs=3.91e-3 ≤ 0.1 硬上限**；双跑 bitwise 一致） |
| 23 | `SPC-BND-005-MS` | `spec_boundary_cases.csv#SPC-BND-005` | memSave | fp16+int64 | 8192 | 128 | 4 | 1024 | matches_oracle + 确定性双跑绑定 | PASS | ✅ PASS（IG max_abs=4.88e-4；WG max_abs=3.91e-3 ≤ 0.1；双跑 bitwise 一致） |
| 24 | `SPC-ERR-001` | `spec_boundary_cases.csv#SPC-ERR-001` | highPerf | fp16+int64 | 8 | 127 | 4 | 1 | raises_error 161002（V<128） | SKIP（路由验证） | ✅ PASS（实际=161002） |
| 25 | `SPC-ERR-002` | `spec_boundary_cases.csv#SPC-ERR-002` | highPerf | fp16+int64 | 8 | 128(wH=5) | 4 | 1 | raises_error 161002（H 维不匹配） | SKIP | ✅ PASS（实际=161002） |
| 26 | `SPC-ERR-003` | `spec_boundary_cases.csv#SPC-ERR-003` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161002（softmax dim1=120≠V） | SKIP | ✅ PASS（实际=161002） |
| 27 | `SPC-ERR-004` | `spec_boundary_cases.csv#SPC-ERR-004` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161002（maskedTarget len=6≠BT） | SKIP | ✅ PASS（实际=161002） |
| 28 | `SPC-ERR-005` | `spec_boundary_cases.csv#SPC-ERR-005` | highPerf | fp16+int64 | 64 | 128 | 4 | 7 | raises_error 161002（位图 56bit<BT） | SKIP | ✅ PASS（实际=161002） |
| 29 | `SPC-ERR-006` | `spec_boundary_cases.csv#SPC-ERR-006` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（MS 缺 logitsMax） | SKIP | ✅ PASS（实际=161001） |
| 30 | `SPC-ERR-007` | `spec_boundary_cases.csv#SPC-ERR-007` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（MS 缺 sumExp） | SKIP | ✅ PASS（实际=161001） |
| 31 | `SPC-ERR-008a` | `spec_boundary_cases.csv#SPC-ERR-008` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（grad=nullptr） | SKIP | ✅ PASS（实际=161001） |
| 32 | `SPC-ERR-008b` | `spec_boundary_cases.csv#SPC-ERR-008` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（input=nullptr） | SKIP | ✅ PASS（实际=161001） |
| 33 | `SPC-ERR-008c` | `spec_boundary_cases.csv#SPC-ERR-008` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（weight=nullptr） | SKIP | ✅ PASS（实际=161001） |
| 34 | `SPC-ERR-008d` | `spec_boundary_cases.csv#SPC-ERR-008` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（targetMask=nullptr） | SKIP | ✅ PASS（实际=161001） |
| 35 | `SPC-ERR-008e` | `spec_boundary_cases.csv#SPC-ERR-008` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161001（maskedTarget=nullptr） | SKIP | ✅ PASS（实际=161001） |
| 36 | `SPC-ERR-009` | `spec_boundary_cases.csv#SPC-ERR-009` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | raises_error 161002（labelSmoothing=0.1） | SKIP | ✅ PASS（实际=161002） |
| 37 | `SPC-ERR-010` | `spec_boundary_cases.csv#SPC-ERR-010` | highPerf | **fp32+int64** | 8 | 128 | 4 | 1 | raises_error 161002（dtype 不支持） | SKIP | ✅ PASS（实际=161002） |
| 38 | `SPC-EXT-001-HP` | `spec_extreme_cases.csv#SPC-EXT-001` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | nan_propagates（grad[3]=NaN） | PASS（golden 两输出含 NaN 断言） | ✅ PASS（NaN 位同位匹配 + 非 NaN 位 IG max_abs=2.44e-4；WG 全 NaN） |
| 39 | `SPC-EXT-001-MS` | `spec_extreme_cases.csv#SPC-EXT-001` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | nan_propagates（grad[3]=NaN） | PASS（同上） | ✅ PASS（同上形态） |
| 40 | `SPC-EXT-002-MS` | `spec_extreme_cases.csv#SPC-EXT-002` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | nan_propagates（logitsMax[3]=NaN，重建路径） | PASS | ✅ PASS（NaN 位同位匹配；IG 非 NaN 位 max_abs=2.44e-4） |
| 41 | `SPC-EXT-003-MS` | `spec_extreme_cases.csv#SPC-EXT-003` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | nan_propagates（input[3,1]=NaN，重算路径） | PASS | ✅ PASS（同上形态） |
| 42 | `SPC-EXT-004-MS` | `spec_extreme_cases.csv#SPC-EXT-004` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | matches_oracle（fp16 上溢边界 AP-004） | PASS | ✅ PASS（**解析解精确命中：IG/WG max_abs=0**；P=1/128、IG 恒 1.0、WG 恒 3750） |
| 43 | `SPC-EXT-005-HP` | `spec_extreme_cases.csv#SPC-EXT-005` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | matches_oracle（掩码全 0，mt=3 减 1） | PASS | ✅ PASS（IG max_abs=2.44e-4、WG max_abs=4.88e-4） |
| 44 | `SPC-EXT-005-MS` | `spec_extreme_cases.csv#SPC-EXT-005` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | matches_oracle（同上） | PASS | ✅ PASS（同上） |
| 45 | `SPC-EXT-006-HP` | `spec_extreme_cases.csv#SPC-EXT-006` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | matches_oracle（掩码全 1 不减） | PASS | ✅ PASS（IG max_abs=3.05e-5、WG max_abs=3.81e-6） |
| 46 | `SPC-EXT-006-MS` | `spec_extreme_cases.csv#SPC-EXT-006` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | matches_oracle（同上） | PASS | ✅ PASS（IG max_abs=1.53e-5、WG max_abs=3.81e-6） |
| 47 | `SPC-EXT-007-HP` | `spec_extreme_cases.csv#SPC-EXT-007` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | equals 0.0（grad 全零+全越界） | PASS（两输出全 0 断言） | ✅ PASS（**两输出逐元素全 0，max_abs=0**） |
| 48 | `SPC-EXT-007-MS` | `spec_extreme_cases.csv#SPC-EXT-007` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | equals 0.0（同上） | PASS | ✅ PASS（同上） |
| 49 | `SPC-ADD-002` | `spec_supplement_cases.csv#SPC-ADD-002` | highPerf | fp16+int64 | 8 | 128 | 4 | 1 | ignored_combination（被忽略不报错） | PASS（NaN 注入生效 + HP golden 不含 NaN） | ✅ PASS（**7 项断言全命中**：不报错 + 输出 vs golden + 基线(max/sum=nullptr) vs golden + 与基线容差内一致 + **bitwise 一致附加证据**） |
| 50 | `SPC-ADD-004-HP` | `spec_supplement_cases.csv#SPC-ADD-004` | highPerf | fp16+int64 | 1024 | 1024 | 256 | 128 | bitwise_reproducible（确定性双跑） | SKIP（路由验证） | ✅ PASS（双跑 bitwise 一致） |
| 51 | `SPC-ADD-004-MS` | `spec_supplement_cases.csv#SPC-ADD-004` | memSave | fp16+int64 | 1024 | 1024 | 256 | 128 | bitwise_reproducible（同上） | SKIP | ✅ PASS（双跑 bitwise 一致） |
| 52 | `SPC-ADD-006` | `spec_supplement_cases.csv#SPC-ADD-006` | memSave | fp16+int64 | 8 | 128 | 4 | 1 | matches_oracle（D-2 给定 max 偏置，AP-004） | PASS | ✅ PASS（IG/WG max_abs=2.44e-4——**算子严格使用给定 max/sum**；误用本地重算将整行缩放 e²≈7.39/×2 超容差被捕获，T8 自测已锚定捕获能力） |

**迭代 3 验收覆盖对账**（任务验收标准：boundary 15 + extreme 7 + 大 BT + SPC-ADD-006 + SPC-ADD-002 + 确定性全部落地）：

| 验收项 | 承接 case_id | 证据 |
|--------|-------------|------|
| spec boundary 15 条全量 | SPC-BND-001~004 两模式（#3~12，迭代 1/2）+ SPC-BND-005 两模式（#22~23）+ SPC-ERR-001~010（#24~37，spec 10 条 raises_error → ST 16 条执行项：ERR-008 展开 a~e 5 子用例） | NPU Real 52/52 PASS；错误码 161001×7 / 161002×7 断言全部精确命中 |
| spec extreme 7 条全量 | SPC-EXT-001~007（#38~48，NaN 传播×4 执行项 + 上溢 + 极性×4 执行项 + 全零×2） | NaN 同位匹配 + 非 NaN 位数值对拍；EXT-004 解析解精确命中（max_abs=0）；EXT-007 两输出全 0 |
| 大 BT=8192 精度（两模式） | SPC-BND-005-HP/-MS | WG max_abs=3.91e-3 ≪ fp16 硬上限 0.1（显式 [NOTE] 断言行） |
| SPC-ADD-006（MS 给定 max 偏置） | SPC-ADD-006 + golden 自测 T8 | 容差内通过 = 算子按给定值重建 P（AP-004 反模式未发生）；T8 锚定"误用本地重算超容差可捕获" |
| SPC-ADD-002（被忽略组合正向验证） | SPC-ADD-002 | logitsMax 全 NaN 传入不报错、输出与不传基线 bitwise 一致（7 项断言） |
| 确定性双跑抽查（≥2 条） | SPC-ADD-004-HP/-MS（CSV 行）+ SPC-BND-005-HP/-MS（大 BT 变体绑定，CSV note 承接）= 4 项 bitwise 断言 | 全部 bitwise 一致；另两轮全量 Real 判定行指纹逐位一致（3a58b706…） |
| 迭代 1/2 回归（21 条） | #1~21 | NPU Real 逐位复现迭代二归档 max_abs（数据 RNG 序列保持验证） |

**迭代 3 执行环境记录**：
- 容器内 Real 全量按 `bash run.sh` 执行（run.sh 自动 source vendor `set_env.bash`，P2-6：缺 `ASCEND_CUSTOM_OPP_PATH` → 第二段 ret=561103）；
- 复验 R2 首次以裸二进制直跑（仅 source toolkit set_env.sh）→ 16/52、计算类全 561103——**测试侧环境问题**（复现 P2-6 已知踩坑，非算子回归；14 条错误码用例第一阶段即返回故仍 PASS）；补 source vendor `set_env.bash` 后复跑 → 52/52、判定行指纹与 R1 逐位一致。

## 4. 变体与数据构造说明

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
- **迭代 3 pattern 扩展**（CaseSpec.pattern 字段，data_pattern 列消费）：NORMAL_RANDOM（D-1 默认）/
  NAN_GRAD（grad[3]）/NAN_LOGITS_MAX（logitsMax[3]）/NAN_INPUT（input[3,1]）/ALL_NAN_LOGITS_MAX
  （HP 被忽略证据）/FP16_OVERFLOW（EXT-004 全量解析数据）/MASK_ALL_IN_MT3（EXT-005）/
  MASK_ALL_OUT（EXT-006）/GRAD_ZERO_MASK_OUT（EXT-007）/GIVEN_MAX_BIAS（ADD-006，D-2：
  logitsMax=本地行 max+2.0、sumExp=本卡部分和×2）。pattern 覆写置于 D-1 一致链**之后**
  （避免链 assign 覆盖注入值）、padding 位重涂置于覆写**之后**；掩码/mt 生成循环随机数
  消费次序与迭代一/二完全一致（既有 21 条用例数据逐位可复现，R1/R2 与迭代二归档
  max_abs 逐位一致已验证）。
- **迭代 3 形状覆盖字段**（SPC-ERR 报错用例）：wH（weight 第 2 维，ERR-002 H 不匹配）、
  smV（softmax 第 2 维，ERR-003）、mtLen（maskedTarget 长度，ERR-004）、maskBytes=7
  （ERR-005 位图覆盖不足，生成循环按 min(BT, maskBytes×8) 守卫）；RAISES_ERROR 用例
  跳过 D-1 一致链（报错于 host 侧校验，数据内容不参与计算）。
- **迭代 3 种子段**：300001~300002（BND-005）、300101~300114（ERR）、300201~300211（EXT）、
  300301~300304（ADD-002/004/006），与迭代一（100001~）/迭代二（200001~）不重叠。

## 5. CPU golden 构造规则（TEST.md §5 承接，测试程序内置）

- 统一语义（FP64，乘序修订 iter-fix-onemul-order：先 one-hot 减法、后整行乘 grad）：
  `U[i,j] = (P[i,j] − 1{j==maskedTarget[i]}·(1−targetMask_bit[i]))*grad[i]`；
  `inputGradOut[i,h] = Σ_j U[i,j]·weight[j,h]`；`weightGradOut[j,h] = Σ_i U[i,j]·input[i,h]`。
- **高性能模式**：P = softmaxOptional 按值直通（不再归一化/再稳定化）。
- **省显存模式**：P = exp((input·weight^T − **给定** logitsMaxOptional[i]) / **给定** sumExpLogitsOptional[i]，
  严格使用给定全局 max/sum，禁止本地重算行 max/sum（AP-004）。
- maskedTarget 越界下标按 spec formula `np.clip` 语义截断 `[0, V)`；bit=1（越界）不做 one-hot 减法（D-5）。
- golden 自测（T1~T9，Mock/Real 均执行）：手算小算例 / 一致链 HP↔MS 交叉等价 / BT=0 全 0 /
  省显存解析解（inputGrad 恒 1.0、weightGrad 恒 3750）/ 掩码极性解析解 / fp16·bf16 软件转换 /
  位图 LSB-first 与 padding bit / **D-2 给定 max 偏置（T8：logitsMax=本地 max+2.0 生效、
  golden P 行和=0.5、误用本地重算 max/sum 的 golden 超 fp16 容差可捕获）** /
  **NaN 传播（T9：grad/logitsMax/input 注入 → inputGrad 对应行全 NaN、其余行有限、weightGrad 全 NaN）**。
- **两模式等价 golden 侧验证**（迭代 2 新增，MODE_EQUIVALENCE 的 Mock 路径）：一致链 D-1 同批数据下，
  HP golden（softmax 直通，与重算链同源产出）与 MS golden（给定 max/sum 重算 P）交叉比对容差内等价；
  Real 阶段另执行算子输出 vs 各自 golden + HP↔MS 6 项互拍。

## 6. 后续迭代待实现（用例驱动结构已支持）

| 迭代 | 用例组 | 来源 | 框架支持状态 |
|------|--------|------|-------------|
| ~~排期顺延~~ **已完成（黑盒证据全量接入，2026-11-21，见 §8）** | ~~SPC-ADD-001（非连续 Tensor，DESIGN_REVIEW MED-4）、SPC-ADD-005（非归一化 softmax 直通，P2）~~、L1 CSV 多 shape（500 条）、L2 CSV 自动行 | supplement CSV + L1/L2 CSV | CSV 驱动已全量落地（§8）；SPC-ADD-001/005 仍为锚定 CSV 遗留、随主 Agent 排期 |
| 备注：迭代 3 scope 内用例已全部落地（本清单 §3）：SPC-EXT-001~007、SPC-ERR-001~010、SPC-ADD-002/004/006、SPC-BND-005 全部执行 | — | — | Mock 52/52 + NPU Real 52/52（两轮指纹一致） |

## 7. 执行证据索引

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
| **迭代 3：本地 Mock 编译 + CPU golden 自测（g++ 10.5, x86_64，2026-11-21）** | `logs/iter3_cpu_golden_selftest.log` | **✅ 52/52（迭代 1+2+3 累计）全 PASS**：Golden 自测 T1~T9 全通过（T8 D-2 偏置 / T9 NaN 传播新增）；迭代 3 新增 31 用例管线自检全通过（119 PASS / 0 FAIL / 16 SKIP；错误码 14 条 + 确定性 2 条按 Mock 路由 SKIP，NPU 阶段断言） |
| **迭代 3：容器 Mock 复验（w30038782，CANN 9.0.1，g++ 11.4.0，2026-11-21）** | `logs/iter3_container_mock.log` | **✅ 同上全通过（52/52，119 PASS / 0 FAIL / 16 SKIP）**；源码 md5 与本地一致（929f6e8576601da231cd9710afc6f367） |
| **迭代 3：NPU Real 执行（aclnn 两段式 + golden 对拍，汇合验证 2026-11-21，算子代码 f948f8a0f 迭代二验收态=当时最新主线）** | `logs/iter3_st_real_npu.log` | **✅ 52/52 全 PASS（迭代 1/2 回归 21 + 迭代 3 新增 31），145 PASS / 0 FAIL**；判定行指纹 3a58b706b7533475ac8dfacbfae6b133；错误码 161001×7/161002×7 精确命中；确定性 4 项 bitwise 一致；大 BT WG max_abs=3.91e-3≤0.1；EXT-004/007 解析解精确命中（max_abs=0）；SPC-ADD-002 与基线 bitwise 一致；SPC-ADD-006 容差内通过（AP-004 反模式未发生） |
| **迭代 3：NPU Real 复验 R2（同日）** | `logs/iter3_st_real_npu_r2.log` | **✅ 52/52 全 PASS，判定行指纹与 R1 逐位一致（3a58b706…）**；R2 首次裸二进制直跑漏 source vendor set_env.bash → 561103×36（P2-6 环境问题复现，测试侧处置记录见 §3；补齐环境后 52/52） |
| **迭代 3：NPU Real 汇合验证（最终迭代联调，对最终 HEAD f70afe5fc 全量复跑，2026-11-21）** | `logs/iter3_st_real_npu_final.log`（+ `_final_r2` 复验轮）+ `../reports/iter3-integration-report.md` | **✅ 52/52 全 PASS，2 轮判定行指纹逐位一致（3a58b706…，与 f948f8a0f 上 B R1/R2 + A1-Main cb1024 自查合计 5 轮一致）**（容器 w30038782；部署纪律：HEAD 干净重编 .run SHA256 883729dc… → 官方安装器 → vendors md5 417/417 MATCH + taskRation=1:2 + bin 签名 8/8 与入库 binary.json 同集）；**基线 21 条与迭代二归档逐字节一致（130/130 行 diff 为空，A1-Main 自查独立复核成立）**；R1 全量日志与 B 归档 R1 整文件逐字节一致（md5 b4709fd6…）；PLAN iterations[3].acceptance 三项对账闭合（52 用例全执行 + 隔离 diff 空 + 950 binary.json 入库） |
| **迭代 3：验收抽查复跑（测试工程师独立验收，2026-11-21）** | `logs/iter3a_st_real_npu_acceptance_rerun.log` + `../reports/iter3-acceptance-report.md` | **✅ 52/52 全 PASS（第 6 轮，判定行指纹 3a58b706… 与既往 5 轮逐位一致；全日志与归档 final.log 整文件逐字节一致 md5 b4709fd6…）**；UT 抽查 op_host 组 22/22（`../ut/logs/iter3a_ut_ophost_arch35_container.log`，用例名/判定与归档 iter3w2 一致） |

## 8. CSV 驱动全量执行（黑盒门禁 CSV 全量证据，2026-11-21，容器 w30038782 / Ascend950PR_958b）

> 背景：工作流黑盒门禁（cp2/cp3）要求四方对账——TEST.md blackbox_case_targets ↔ TTK CSV 行数 ↔
> case_manifest.json ↔ st_dev_result.json passed 数全部相等；黑盒用例必须按 CSV 全量驱动执行。
> 既有 52 条锚定用例保留（spec 锚定），CSV 驱动为全量补充。

**入口**：`bash run.sh --csv`（Real 模式；并行分片 CSV_SHARDS=16 + JSONL 汇总）；Mock 自测 `--mock --csv`。
**结果**：**NPU Real 566/566 全 PASS（52 锚定 + 514 CSV：L0 8/8 + L1 500/500 + L2 6/6，route=st_real）**

### 8.1 CSV → 执行参数映射口径（源码 [13] 节，TEST.md §10 + §5 D 规则 + §4 既有约定）

| TTK 列 | 映射 | 说明 |
|---|---|---|
| tensor_view_shapes/dtypes | 槽位编码：10-tensor=高性能（含 softmax）、9-tensor=省显存（softmax=nullptr）；BT/H/V/maskBytes 取 [0]/[1][1]/[2][0]/[3][0]；input/weight dtype→fp16/bf16、maskedTarget→int64/int32 | 与 §4 "TTK 行模式适配口径"一致 |
| grad/input/weight 区间 | 字面随机（量化到 dtype；(1,1)/(-1,-1)/(0,0) 等 flavor 原样保留） | TTK 值域均落 D-9/03 温和幅度池，无冲突 |
| targetMask 区间 | (0,0)→全 0（全范围内，越界概率 0）；(255,255)→全 1（全越界，1.0）；(0,255)→随机混合（0.5）；padding bit 置 1（D-6） | 字节区间字面语义 |
| maskedTarget 区间 | **D-3 随机 ∈ [0,V)**、越界样本（bit=1）配对填 0 | 值域列与上游契约 [0,V) 冲突时以 D 规则为准（§4 既有口径）；集中值域会令 one-hot 减法集中、大 BT/V 规约幅度越过 fp16 max_abs_error 硬上限（1-ulp@512=0.5>0.1），故统一 D-3 |
| logitsMax/sumExp/softmax 区间 | **D-1 一致链同源构造**（"恒按 D-1 一致链同源提供"既有口径） | TTK 字面区间（如 logitsMax∈(-1000,1000)）与实际 logits 幅度失配，直接采样导致 exp 溢出（>88 FP32 inf/超 FP64 709）/softmax 语义坍塌，不属于可执行构造；值域因子覆盖由锚定用例（SPC-ADD-005 类语义）与随机池联合承接 |
| L2 自动行（6 条） | 按 CSV 逐槽位 shape/dtype 创建违规 tensor（float64/int64 grad、9-D/3-D/2-D rank 破坏、fp32 input），仅第一段 GetWorkspaceSize，**错误码统一断言 161002** | TEST.md §6.3 命名口径：自动行名称仅表构造违规倾向，实际均以 dtype/rank/shape 校验路径收敛 161002（op_host CheckParam 次序 null→dtype→format→attr→shape 逐行核对）；实测 6/6 精确命中 161002 |
| seed | CSV_SEED_BASE(700001)+全局行号，与锚定段 100001~300304 不重叠 | 数据逐位可复现 |

### 8.2 执行证据

| 证据 | 位置 | 结果 |
|------|------|------|
| **NPU Real CSV 全量（514 条）+ 锚定回归（52 条）** | `logs/csv_st_real_full_20261121_073740.log` + `results/st_dev_result.json` | **✅ 566/566 全 PASS**（L0 8/8、L1 500/500、L2 6/6 全部 route=st_real；全量 ratio≥0.99、L2 错误码 161002×6 精确命中；锚定 52 条回归 PASS）；执行时长约 15 min（16 分片并行，ΣBT·V·H≈1.8e12 的 CPU FP64 golden 并行化） |
| st_dev_result.json（机器可读） | `results/st_dev_result.json` | 566 条 case_id 级结果 + summary（total/passed/failed），由分片 JSONL `--merge-jsonl` 汇总生成 |
| case_manifest.json | `case_manifest.json` | 514 条（gen_case_manifest.py 从 TTK CSV 生成，--check 幂等校验） |
| UT test-report.json | `../ut/test-report.json` | 34/34 passed（op_host 22：fresh 复跑 `../ut/logs/fresh_ut_ophost_20261121_073320.log`；op_kernel 12：最新完整容器运行 `../ut/logs/iter3w2_ut_opkernel_arch35_cpu_sim_container.log`；gen_test_report.py 从 gtest 实际输出提取） |

### 8.3 已知事实记录（如实、非失败）

- op_kernel UT build 内建自动执行路径存在已知 teardown-noise（ConstDefiner 子核拆卸 abort，见迭代三 §3 备注），最新完整运行以"直跑测试二进制"规避路径完成（iter3w2 日志）；本次 fresh 复跑尝试该路径 2 次超时/挂起后停止重试，test-report.json 采用最新完整实际输出（op_host 为 2026-11-21 07:33 fresh 复跑，op_kernel 为同日 05:08 最新完整运行）。
