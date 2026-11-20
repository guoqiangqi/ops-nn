# fused_linear_cross_entropy_loss_grad 测试设计评审报告（TEST_REVIEW.md）

> **复审轮次**：R1（针对 v1.0 评审 ❌ 修复后的定向复核 + 全量一致性回归）· CP2 前置
> **评审对象**：`docs/TEST.md` **v1.1** + `tests/st/testcases/` 8 个用例文件（L0/L1/L2 TTK CSV ×3 + spec 锚定 CSV ×3 + 覆盖率报告 ×2）
> **评审依据**：`docs/spec.yaml`（结构化字段唯一真值源）+ `docs/REQUIREMENTS.md`（背景/承接对账）+ `docs/DESIGN.md`（一致性核对）
> **评审人**：ascendc-ops-test-design-reviewer（独立评审，只评审不修改）
> **评审日期**：2026-11-20（v1.0 首审 / v1.1 复审同日）

---

**状态**: ✅通过

**条款总数**: 7 | 通过: 7 | 发现问题(HIGH): 0 | 需关注(MED): 0（另 LOW: 0）

> ✅ 依据：上轮 5 项问题（1 HIGH + 1 MED + 3 LOW）经 tester 修复（TEST.md v1.1 + 三张锚定 CSV + 生成脚本 `gen_spec_anchor_cases.py` 源头同步）后全部定向复核关闭；L0/L1/L2 TTK 与覆盖率报告 git diff 为空（上轮全量校验结论持续有效）；修复后全量程序化校验 **595 项断言零违例**（锚定 CSV 36 行 ↔ spec 一致性 + mode/shapes 编码互洽 + tolerance_dtype 口径 + SPC-ADD-006 曝露性数学验证 + TTK 抽查）。CP2 阻断解除。

---

## 上轮问题复核结论（5/5 关闭）

| # | 上轮问题 | 严重度 | 修复核验 | 结论 |
|---|---------|--------|---------|------|
| 1 | SPC-DTYPE-002/004/006/008 四条 MS 锚定行 shapes 误携 softmax（mode 与编码矛盾→假通过风险） | HIGH | ① supplement CSV 四条 MS 行 shapes 已删 `softmax=[64,256]`，notes 追加"softmaxOptional=nullptr（省显存模式，shapes 省略编码）"；② TEST.md §10 新增"spec 锚定 CSV 可选 tensor 编码约定"（softmax 存在性以 mode 列为准 / logitsMax·sumExp 以 shapes 省略=nullptr 为准，both 行 MS 变体执行时置 nullptr）；③ 生成脚本源头按 mode 分支生成 shapes（修复非表面临时改动）；④ 全量编码互洽校验：36 条锚定行 mode×shapes 零违例——memorySaving 行（DTYPE-002/004/006/008、EXT-002~004、ADD-006、ERR-006/007）均不含 softmax，highPerf/both 行均含，ERR-006 恰省略 logitsMax、ERR-007 恰省略 sumExp；HP 对照行（001/003/005/007）仍正确携带 | ✅ 关闭 |
| 2 | D-2 给定 max 偏置构造未落例（AP-004"不得本地重算 max"全用例集不可观测） | MED | ① 新增 **SPC-ADD-006**（supplement 13→14，L1/P0/matches_oracle/float16）：logitsMax=本地行 max+Δ（Δ=+2.0）、sumExp=本卡部分和×2（模拟他卡贡献）、golden 按给定值重建 P，字段完整（14 列全非空）、MS 行 shapes 省略 softmax 合规；② TEST.md 四处同步：§2 numerical_stability 映射行"由 SPC-ADD-006 锚定执行"、§5.2 D-2 标注锚定用例、§6.2/§9.6 验收清单收录；③ **曝露性数学验证（程序化）**：模拟 D-2 构造下 AP-004 反模式（误用本地重算 max）→ P 整行缩放 e²≈7.39（相对误差 639%，超 fp16 rtol 2⁻⁹ 约 3271 倍），实测 P 层 matched_ratio=0.23、inputGradOut=0.00、weightGradOut=0.02，全部远低于 0.99 判定阈→**必然暴露**；误重算 sum 反模式 → 整行缩放 ×2 同样暴露（mr 0.56/0.00/0.19）；正确实现与 golden 恒等（mr=1.0）**无误报**；golden P 行和=0.5 为词表并行合法形态（本卡部分和<全局和），构造自洽；shifted logits ≤ −Δ，exp 无溢出风险 | ✅ 关闭 |
| 3 | 因子计数口径不一（TEST.md §3.2 "54 因子（value_range 12）" vs 覆盖报告 total_factors: 51） | LOW | §3.2 新增"因子计数口径对账"：54（04_测试因子.yaml 定义口径）− 3（input/weight/maskedTarget 的 per-dtype value_range 变体在覆盖统计中合并 12→9）= 51（覆盖报告统计口径），声明两口径无因子缺失；实测 L0/L1 覆盖报告 `total_factors: 51` 与声明一致 | ✅ 关闭 |
| 4 | tolerance_dtype 命名跨文件不统一（fp16/bf16 vs float16/bfloat16）+ SPC-ERR-010 携带无意义 fp32 | LOW | ① 三张锚定 CSV tolerance_dtype 全部统一为 spec `numerical_tolerance.per_dtype` 键名 float16/bfloat16（36 行逐行校验，与 dtype_combo 一致性通过）；② 10 条 raises_error 行该列全部置空；③ §10 新增"tolerance_dtype 命名口径"（含历史别名等价映射 fp16⟷float16、bf16⟷bfloat16）；④ 生成脚本源头同步 | ✅ 关闭 |
| 5 | L2 自动行命名与实际触发路径不对应（仅第 6 行有重定向声明） | LOW | §6.3 新增"命名口径说明"：L2 自动行名称仅表构造违规倾向（grad_dim/format_exception/shape_dim_error 实际均以 rank/shape 违规路径收敛），错误码统一按 161002 断言、不以行名推断错误类别 | ✅ 关闭 |

## spec.yaml 测试映射核对

TEST.md §2「spec.yaml 测试映射」章节**存在且完整**（强制规则 T4 不触发）：7 项必查映射齐全，另含 6 项扩展映射。

| spec 字段 | TEST.md 承接位置 | 状态 |
|-----------|-----------------|------|
| dtype_policy.supported_combinations | §2 表 + §3.3（C-TYPE-001~003）+ §6.1（SPC-DTYPE-001~008）+ supplement CSV 8 行（4 组合 × 2 模式，R1 后编码零违例） | ✓ |
| outputs[].shape_rule / dtype_rule | §3.3（C-SHAPE-008~010：softmax/两输出 shape 推导）+ 全部用例携带推导 shape | ✓ |
| broadcast（none / fixed_contract） | §2（不生成输入间广播用例，固定契约对齐约束表达） | ✓ |
| boundary_conditions（15 条） | §2 + §6.4 矩阵 + spec_boundary_cases.csv（SPC-BND-001~005、SPC-ERR-001~010，1:1；synthesize 逐项程序化比对一致） | ✓ |
| extreme_inputs（7 条） | §2 + §6.4 矩阵 + spec_extreme_cases.csv（SPC-EXT-001~007，1:1；shapes/dtype/patterns/check 程序化比对一致） | ✓ |
| numerical_tolerance.per_dtype | §4 精度验收标准 + per-case tolerance_dtype 列（R1 后统一 spec 键名，逐行校验通过） | ✓ |
| math_semantics.reference_oracle（absent: true） | §2 + §5.1/§5.2/§5.3（替代 golden 显式声明） | ✓（记录见条款 TEST-SPEC-5） |
| determinism（required/tree/bitwise_reproducible=false） | §2 + §6.2（SPC-ADD-004）+ §9.5 | ✓ |
| semantic_cases（highPerformance/memorySaving） | §2 + §3.2/§3.3（C-MODE）+ SPC-ADD-002/003/005/006 + SPC-ERR-006/007 + DTYPE-001~008（R1 后 mode×shapes 编码全量互洽） | ✓ |
| numerical_stability（given_max_subtraction / AP-004） | §2 + §5.2（D-2）+ SPC-EXT-004 + **SPC-ADD-006（R1 新增，AP-004 暴露路径已落例且程序化验证可观测）** | ✓ |
| attributes（labelSmoothing ∈ [0,0]） | §3.3（03 参数定义 value_range [[0,0]]）+ SPC-ERR-009 | ✓ |
| op.error_codes（4 语义类，10 条 raises_error case） | §6.3（SPC-ERR-001~010，161001×3 spec case / 161002×7；361001 排除理由充分） | ✓ |
| platform_constraints（950PR/950DT） | §1.1 运行环境 + §2（361001 在 A5 目标平台不触发、不生成用例） | ✓ |

## 用例覆盖核对

> R1 程序化全量回归：锚定 CSV 36 行（boundary 15 + extreme 7 + supplement 14）与 spec synthesize 逐项比对**零违例**；L0/L1/L2 TTK git diff 为空（514 行上轮校验结论持续有效），抽查行数 8/500/6、L1 模式分布 HP 255 / MS 245 与 §6.2 声明精确一致、L0 自动 8 行恰为 4 组合 × 2 模式全格覆盖；coverage report total_factors 51 与 §3.2 对账声明一致。

| spec 项 | 期望覆盖 | 实际用例数 | 覆盖状态 |
|---------|---------|-----------|---------|
| dtype 组合: fp16+int64 | L0 + L1 | 锚定 2（DTYPE-001 HP / DTYPE-002 MS）+ 自动 L0 2 + L1 92 | ✓ |
| dtype 组合: fp16+int32 | L0 + L1 | 锚定 2（DTYPE-003/004）+ 自动 L0 2 + L1 159 | ✓ |
| dtype 组合: bf16+int64 | L0 + L1 | 锚定 2（DTYPE-005/006）+ 自动 L0 2 + L1 155 | ✓ |
| dtype 组合: bf16+int32 | L0 + L1 | 锚定 2（DTYPE-007/008）+ 自动 L0 2 + L1 94 | ✓ |
| boundary[1] BT=0 空 tensor | L0 | SPC-BND-001 ×1（-HP/-MS 双变体；weightGradOut [V,H] 全 0 显式断言，承接②） | ✓ |
| boundary[2] BT=1 | L0 | SPC-BND-002 ×1（双模式） | ✓ |
| boundary[3] V=128 下界 | L0 | SPC-BND-003 ×1（双模式） | ✓ |
| boundary[4] BT=13 位图尾块 | L0 | SPC-BND-004 ×1（bitmap_mixed_padding） | ✓ |
| boundary[5] BT=8192 大 BT 规约 | L0 | SPC-BND-005 ×1（max_abs_error 硬上限 + 确定性双跑） | ✓ |
| boundary[6]~[10] shape 报错 ×5 | L2 | SPC-ERR-001~005 各 1（161002） | ✓ |
| boundary[11]/[12] MS 缺 max/sum | L2 | SPC-ERR-006/007 各 1（161001；shapes 正确省略对应 tensor，R1 编码校验通过） | ✓ |
| boundary[13] 非可选输入空指针 | L2 | SPC-ERR-008a~e 共 5 子用例（161001） | ✓ |
| boundary[14] labelSmoothing≠0 | L2 | SPC-ERR-009 ×1（161002，label_smoothing=0.1） | ✓ |
| boundary[15] dtype 不支持 | L2 | SPC-ERR-010 ×1（161002，tolerance_dtype 已置空）+ L2 自动 dtype 行补充 | ✓ |
| extreme[1] grad NaN | L1 | SPC-EXT-001 ×1（双模式；NaN 传播形态断言正确） | ✓ |
| extreme[2] logitsMax NaN | L1 | SPC-EXT-002 ×1（MS 专属，softmax 正确省略） | ✓ |
| extreme[3] input NaN | L1 | SPC-EXT-003 ×1（MS 专属；HP 差异已注明为模式语义） | ✓ |
| extreme[4] fp16 上溢边界（AP-004 exp 稳定） | L1 | SPC-EXT-004 ×1（7 项 all_same pattern 与 spec 逐项一致；期望解析解自洽） | ✓ |
| extreme[5] targetMask 全 0 | L1 | SPC-EXT-005 ×1（双模式） | ✓ |
| extreme[6] targetMask 全 1 | L1 | SPC-EXT-006 ×1（双模式，与 005 构成极性对拍） | ✓ |
| extreme[7] 全零输出 | L1 | SPC-EXT-007 ×1（equals 0.0） | ✓ |
| determinism 同配置 bitwise | L1 | SPC-ADD-004 ×1 + SPC-BND-005 双跑变体；跨 tiling 不保证 bitwise 的口径与 spec 一致 | ✓ |
| numerical_stability AP-004 反模式（给定 max 偏置暴露） | L1 | **SPC-ADD-006 ×1（R1 新增：P 缩放 7.39 倍超容差 3271 倍可观测，程序化验证通过）** | ✓ |
| semantic_cases 两模式等价/分派/被忽略 | L1 | SPC-ADD-003（等价）/ SPC-ADD-002（被忽略·正向）/ SPC-ADD-005（HP 直通） | ✓ |

## 条款评审明细

| 条款 | 结论 | 关键证据 |
|------|------|---------|
| **TEST-SPEC-1** spec 测试映射 | ✓ 通过 | §2 章节完整（7 必查 + 6 扩展）；「测试来源边界声明」与 spec notes 一致；numerical_stability 映射行声称的 AP-004 暴露路径**已由 SPC-ADD-006 落例**（R1 关闭上轮问题 2），映射保真度闭合 |
| **TEST-SPEC-2** dtype 覆盖 | ✓ 通过 | 4 组合 × 2 模式覆盖事实完整（锚定 8 + 自动 L0 8 + L1 500）；R1 全量编码互洽校验（36 行 mode×shapes + dtype 矩阵 8 格 ↔ spec supported_combinations）**零违例**——上轮问题 1（HIGH）修复确认，假通过风险消除 |
| **TEST-SPEC-3** 边界/极端覆盖 | ✓ 通过 | boundary 15 + extreme 7 逐条 1:1 锚定，R1 程序化 synthesize 逐项比对零违例；EXT-002~004 的 MS 专属省略 softmax 与 §10 新约定一致；ERR-006/007 的 nullptr 省略编码与 spec synthesize 及 §10 约定互洽 |
| **TEST-SPEC-4** 精度判据 | ✓ 通过 | §4 与 spec `numerical_tolerance.per_dtype` 逐字一致（fp16 2⁻⁹/0.99/0.1；bf16 2⁻⁶/0.99/1.0；程序化复核通过）；tolerance_dtype 全量统一 spec 键名 float16/bfloat16 且 raises_error 行置空（上轮问题 4 关闭）；大 BT 硬上限断言落至 SPC-BND-005 |
| **TEST-SPEC-5** oracle 一致性 | ✓ 通过 | spec `reference_oracle.absent=true` → TEST.md §2/§5 显式声明替代 golden（CPU 高精度实现，两模式分别构造 P）且与 spec `math_semantics.formula` 逐式一致。**【按条款要求记录】替代 golden 来源 = TEST.md §5（统一语义 CPU 高精度实现，两模式分别构造 P），与 spec absent 声明链闭合，CP2 不阻断**。R1 补充：SPC-ADD-006 的 golden 按给定 max/sum 重建 P，与 spec formula"必须使用给定全局 max/sum"逐式一致 |
| **TEST-COV-1** 用例分级 | ✓ 通过 | L0 = 自动 8 + 锚定 13（BND-001~005 + DTYPE-001~008，全 P0）；L1 = 自动 500 + 锚定 13（EXT-001~007 + ADD-001~006）；L2 = 自动 6 + 锚定 11（ERR-001~010，008 展开 5）。关键路径在 L0，extreme/AP-004 专项→L1、错误→L2 分级合理；因子计数口径对账已补（54−3=51 ↔ 覆盖报告，上轮问题 3 关闭）；L2 行命名口径已补（上轮问题 5 关闭） |
| **TEST-REQ-1** 需求承接 | ✓ 通过 | 验收口径全部可追溯：大 BT 万级 token（BND-005）｜空 tensor 断言（BND-001）｜非连续（ADD-001）｜确定性（ADD-004）｜错误码 10 条精确断言（ERR-001~010）｜两模式等价（ADD-003）｜"不得本地重算 max"可观测（ADD-006）｜labelSmoothing=0｜V≥128｜位图 LSB-first/尾部 padding（D-4/D-6 + BND-004）｜性能定性不编造（§8）｜隔离回归（§9.7 工程交付项）。**5 项前序承接逐项核对通过**（见下节） |

### 前序承接对账（5/5 通过）

| # | 承接要求 | 核对结果 |
|---|---------|---------|
| ① | 两模式 golden 分别构造 P | ✓ §5.1/§5.3 差异表 + D-1/D-2/D-8 + SPC-ADD-003；一致链构造下两模式理论等价的论证正确 |
| ② | BT=0 weightGradOut 全 0 断言（SPC-BND-001） | ✓ check_kind=returns_empty_with_zero_wgrad + D-7 |
| ③ | HP+logitsMax/sumExp 非空=被忽略不报错，不得生成报错用例 | ✓ SPC-ADD-002 唯一相关用例为正向验证（logitsMax 注 NaN 强化被忽略证据）；全用例集扫描确认无该组合报错用例 |
| ④ | 非连续输入用例（SPC-ADD-001） | ✓ stride 切片构造合法，golden 按逻辑 shape |
| ⑤ | 错误码 10 条（SPC-ERR-001~010） | ✓ 161001（3 spec case → 7 执行）/161002（7）精确断言，与 §5.3 错误码表一致 |

## 问题清单

| 条款 ID | 严重度 | 证据（位置） | spec.yaml 依据 | 修复建议 |
|---------|--------|--------------|---------------|----------|
| （无未决问题） | — | — | — | 上轮 5 项问题已全部修复关闭（TEST.md v1.1 + 锚定 CSV + 生成脚本源头），本轮无新增问题 |

## 评审方法与范围声明

- **T1 合规**：仅评审 Markdown 测试设计文档与测试用例表（TEST.md v1.1 + 8 个 CSV/YAML 用例产物），未评审任何 .cpp/.h/.py 实现代码（`design/gen_spec_anchor_cases.py` 仅作为"修复同步源头"的证据核对其 diff 与 CSV 一致性，不做代码评审）；
- **R1 程序化校验（595 项断言，零违例）**：① 锚定 CSV 36 行 ↔ spec 全量一致性（boundary 15 条 synthesize 逐项、extreme 7 条 shapes/dtype/patterns/check 逐项、EXT-004 七项 all_same 逐项、supplement dtype 矩阵 8 格 ↔ supported_combinations）；② mode×shapes 编码互洽全量（MS 行无 softmax、HP/both 行有 softmax、ERR-006/007 省略指向正确）；③ tolerance_dtype 口径全量（spec 键名 + raises_error 置空 + 与 dtype_combo 一致）；④ 容差数值 ↔ spec per_dtype；⑤ SPC-ADD-006 曝露性数学模拟（AP-004 缩放 7.39/重算 sum 缩放 2/正确实现恒等/golden 行和 0.5 自洽）；⑥ TTK 抽查（8/500/6 行、HP 255/MS 245、L0 四组合×两模式全格）；
- **修复完整性核验**：git diff 确认修复集 = TEST.md + gen_spec_anchor_cases.py + 三张锚定 CSV，L0/L1/L2 TTK 与 coverage report 零改动（上轮 514 行 TTK 全量校验结论持续有效）；CSV 与脚本源头 diff 逐行比对一致（修复落在生成源头，非表面临时改动）；
- **DESIGN.md 一致性**：determinism tree/容差数值/大 BT 精度/BT=0 断言/禁原子归约等关键点与 TEST.md、spec.yaml 三方一致（上轮结论，相关文件未变）。

## 结论与 CP2 处置建议

- **判定**：✅通过（上轮阻断项全部关闭，无新增问题）；
- **修复质量评价**：5 项修复均为源头修复（TEST.md 声明 + 生成脚本 + CSV 三方同步），无表面临时改动；SPC-ADD-006 使 AP-004 反模式从"全用例集不可观测"变为"P 层缩放 7.39 倍/输出层 matched_ratio≈0 的强曝露"，且无误报风险；
- **CP2 处置**：**放行**——测试设计（TEST.md v1.1 + 8 个用例产物）通过独立评审，可进入实现阶段；
- **后续提示（非阻断，供实现/测试工程参考）**：① 测试工程消费锚定 CSV 时按 §10 编码约定解析可选 tensor（省略=nullptr、softmax 以 mode 列为准）；② SPC-ADD-006 的 Δ=+2.0 与 sumExp×2 为文档化构造参数，测试工程实现 D-2 时保持数值一致以确保曝露性。
