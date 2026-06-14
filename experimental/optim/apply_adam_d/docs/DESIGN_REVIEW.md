# ApplyAdamD 方案设计评审报告（1.3R / ascend910b SoC 扩展）

> 评审对象：`experimental/optim/apply_adam_d/docs/DESIGN.md`（v1.0）
> 评审依据：`REQUIREMENTS.md` + `spec.yaml`（9-stage 全 PASS）+ `PLAN.md`；asc-devkit 官方 API 文档（含配图）；现有 `optim/apply_adam_d` arch35 真值源 + 相邻 experimental 算子。
> 评审方法：条款级评审；每处关键 API 经 `asc-devkit/docs/api/context/` 官方文档逐参数演练 + 配图细读；UB 预算手工核算；需求/ spec 承接逐项核对。
> 评审人：ascendc-ops-architect（场景四）｜日期：2026-06-14

---

**状态**: ✅通过

**条款总数**: 12 | 通过: 12 | 发现问题(HIGH): 0 | 需关注(MED): 2 | 提示(LOW): 1

**spec ↔ REQUIREMENTS（spec-owned 字段）冲突**: 无。supported_chips（[Ascend910B] ↔ §2 DAV_2201）、dtype（{fp32,fp16,bf16} ↔ §4.3）、numerical_tolerance（fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3 max_relative ↔ §4.4）、shape/原地语义、formula 均一致。**主 Agent 无需因 spec 冲突终止流程。**

---

## 1. 条款级评审结论

| 条款 ID | 维度 | 结论 | 关键证据 |
|---------|------|------|---------|
| DESIGN-ALGO-1 | 数学公式语义一致 | ✅ | §1.3 / §3.4.4 公式与 spec.math_semantics.formula、arch35 `apply_adam_d_dag.h`（`CalcMt`/`CalcVt`/`CalcVarT`/`CalcVarTNesterov`）、golden 三方一致。已确认：m_new/v_new 先更新；两分支分母均用更新后 v_new；nesterov 分子用更新后 m_new（arch35 `OpVarT=CalcVarTNesterov(…, OpMt, OpVt, …)`，OpMt=m_new）。 |
| DESIGN-ALGO-2 | 边界条件显式承接 | ✅ | §2.4 + §8 覆盖 rank0(EnsureNotScalar→[1])、空 tensor(totalNum=0→Process 早退)、高 rank(拍平 GetShapeSize)、NaN 传播(FP32 自然 Muls/Add/Sqrt/Div 传播)。spec 5 boundary + 4 extreme 全部承接。 |
| DESIGN-TIL-1 | 多核切分均衡 | ✅ | §3.3 `GetCoreNumAiv()` 动态取核数（**未写死**，符合 REQUIREMENTS §8.2）；blockFactor 32B 对齐 + 尾核处理余量；usedCoreNum=CeilDiv(totalNum,blockFactor) + SetBlockDim。 |
| DESIGN-TIL-2 | UB 预算 ≤ 可用 + 显式列表 | ✅ | §3.7 预算表存在且未超限（见 §3 手工核算）。fp32 峰值 144KB / fp16 143KB ≤ 192KB（DAV_2201）。 |
| DESIGN-TIL-3 | TilingKey 与分支一一对应 | ✅ | §3.1 表：6 组合 = 3 dtype(C_DT_FLOAT16/BF16/FLOAT 互斥) × 2 useNesterov(0/1 互斥)，无遗漏、无重叠；tiling 读 var dtype 选 D_T、读 use_nesterov attr 选 USE_NESTEROV。 |
| DESIGN-API-1 | 算术/归约/转换 API 参数演练 | ✅ | Add/Sub/Mul/Div/Muls/Adds/Sqrt/Cast/Duplicate/DataCopyPad 全部经官方文档 count-based level-2 签名 + A2 平台 + dtype + 配图核对（见 §2 演练记录）。 |
| DESIGN-API-2 | dtype × 平台可用性 | ✅ | A2(DAV_2201) 支持 half/bfloat16_t/float；**Div/Sqrt 在 A2 仅 half/float（不含 bf16）**→ 验证 §3.5/§8.1「内部统一 FP32 计算」为强约束（bf16 必先 Cast-up）。Cast 矩阵：half/bf16→float=CAST_NONE，float→half/bf16 含 CAST_RINT，均 A2 可用。 |
| DESIGN-API-3 | 约束（对齐/range/tmpBuffer） | ✅ | DataCopyPad `{1, currentNum*sizeof(T),0,0,0}`：blockCount=1∈[1,4095]、blockLen(bytes) ≤ 2304×4=9216 ≪ 2097151；非 32B 尾块由框架补 dummy/搬出丢弃（配图 datacopypad1/2 证实）。无 256B 对齐类约束。 |
| DESIGN-BRANCH-1 | §2.3/§2.4 分支覆盖完备 | ✅ | dtype(3) × useNesterov(2) + rank 退化 + 空 tensor + 对齐/非对齐尾块，全覆盖；退化场景由 tiling+kernel 运行时处理，不增 TilingKey，合理。 |
| DESIGN-REQ-1 | REQUIREMENTS §4 规格承接 | ✅ | 10in/3out/2attr、同形约束、标量约束、同 dtype、原地/ref、精度阈值均承接（§3.1/§3.4.1/§3.8）。kernel 入口 15 GM_ADDR(10+3+ws+tiling) 与 arch35 proto 10in/3out 一致。 |
| **DESIGN-SPEC-1** | **DESIGN ↔ spec.yaml 一一对应** | **✅** | **§8「spec.yaml 一致性映射」章节存在且完整**（见 §4 核对表）；5 个最易误用字段全部以 spec 为准承接，无从 REQUIREMENTS 重新解释后覆盖 spec 的情形。 |
| DESIGN-PERF-1 | 流水线/DoubleBuffer 论证 | ✅ | §4：BUFFER_NUM=2 三级流水(MTE2/V/MTE3)重叠 + 多核 + 标量仅 Init 读一次；带宽受限 Elementwise，软目标 ≤0.6× 基线（非门禁）。 |

---

## 2. API 演练记录（每处关键 API 经官方文档 + 配图核对）

> 文档根：`asc-devkit/docs/api/context/`。✅ = 签名/平台/dtype 与 DESIGN 一致且约束满足。

| API | 文档路径 | 已读配图 | 关键参数演练（count-based level-2，A2/DAV_2201） | 结论 |
|-----|----------|----------|-------------------------------------------------|------|
| Add | `Add.md` | `figures/zh-cn_formulaimage_…557.png`（公式图：dst=src0+src1） | `void Add(LocalTensor<T>& dst, src0, src1, const int32_t& count)`；A2 dtype: half/int16/int32/float → FP32 计算用 float ✅ | ✅ |
| Sub | `Sub.md` | `…6989.png`（公式图） | `Sub(dst, src0, src1, count)`；A2: half/int16/int32/float ✅ | ✅ |
| Mul | `Mul.md` | `…426.png`（公式图） | `Mul(dst, src0, src1, count)`；A2: half/int16/int32/float（grad² 用 float）✅ | ✅ |
| Div | `Div.md` | `…1762.png`（公式图） | `Div(dst, src0, src1, count)`；**A2 仅 half/float（无 bf16）** → DESIGN 全程 FP32，Div 操作数恒 float ✅ | ✅ |
| Muls | `Muls.md` | `…8114.png`（公式图） | 命中 `Muls(dst, src, const U& scalarValue, count)` 重载（DESIGN §3.6 即此）；A2: half/int16/float/int32 ✅ | ✅ |
| Adds | `Adds.md` | `…8626.png`（公式图） | `Adds(dst, src, const U& scalarValue, count)`（epsilon 加法）；A2: half/int16/float/int32 ✅ | ✅ |
| Sqrt | `Sqrt.md` | `…7362.png`（公式图） | `Sqrt(dst, src, count)`；**A2 仅 half/float** → sqrt(v_new) 在 float 上算 ✅ | ✅ |
| Cast | `Cast.md` | `流水任务运行示意图-1.png`(bf16 位布局 1+8+7)、`-2.png`(舍入规则 S/E/M/待舍入位) | `Cast(LocalTensor<T>& dst, LocalTensor<U>& src, const RoundMode& roundMode, uint32_t count)`；矩阵：**half→float / bf16→float = CAST_NONE**（无损不舍入），**float→half / float→bf16 含 CAST_RINT** → DESIGN §3.5 Cast-up CAST_NONE / Cast-down CAST_RINT 全 A2 可用 ✅ | ✅ |
| Duplicate | `Duplicate.md` | 无内嵌图 | `Duplicate(dst, scalar, count)`（仅 lr_t 1 元素 sqrt 辅助，对标 `apply_adam_w_v2_fp.h::ScalarPow`）✅ | ✅ |
| DataCopyPad | `DataCopyPad(ISASI).md` | `datacopypad1.png`(对齐64B)、`datacopypad2.png`(非对齐47B dummy补齐/丢弃) | 入：`DataCopyPad(LocalTensor<T>&, GlobalTensor<T>&, DataCopyExtParams&, DataCopyPadExtParams<T>&)`；出：3 参 `DataCopyPad(GlobalTensor<T>&, LocalTensor<T>&, DataCopyExtParams&)`；blockCount∈[1,4095]、blockLen(**字节**)∈[1,2097151]；DESIGN `{1, currentNum*sizeof(T),0,0,0}` 全部在范围内；非 32B 尾块框架自动补 dummy（UB 侧）/搬出丢弃，`{false,0,0,0}` 不填充 → 单块平铺搬运正确 ✅ | ✅ |
| 标量 GM 读 | `kernel_tensor`(SetGlobalBuffer) + UB GetValue | — | DESIGN 用 `DataCopyPad`→UB→`LocalTensor::GetValue(0)`→`ToFloat`，**规避黑名单 `GlobalTensor::GetValue()`**（`apply_adam_w_v2_fp.h` 直用 GlobalTensor::GetValue 作备选）；仅 Init 一次性 6 标量，非热路径 ✅ | ✅ |

---

## 3. UB 预算手工核算（DAV_2201 UB=192KB；npu-arch 真值）

**bytePerElem 复核**：
- FP32：输入队列 4×2×4 + 输出队列 3×2×4 + tmpA/tmpB 2×1×4 = 32+24+8 = **64 B** ✓（无 Cast 缓冲，reinterpret）
- FP16/BF16：输入 4×2×2 + 输出 3×2×2 + Cast-up 4×1×4 + tmp 2×1×4 = 16+12+16+8 = **52 B** ✓

**ubFactor / 峰值复核**（availableUb = 192-48 = 144KB = 147456 B）：
- fp32：FloorAlign(147456/64, 256) = FloorAlign(2304,256) = **2304**；峰值 2304×64 = 147456 B = 144KB ≤ 192KB ✓
- fp16/bf16：FloorAlign(147456/52, 256) = FloorAlign(2835,256) = **2816**；峰值 2816×52 = 146432 B ≈ 143KB ≤ 192KB ✓

**FP16/BF16 路径 scratch 自洽性**：4 Cast 缓冲(castVar/M/V/Grad) + 2 tmp 足以承载 m_new(→castM)、v_new(→castV)、numerator(tmpA)、denom(tmpB)、var_new(→castVar) 的原位计算，castGrad 贯穿 m_new/v_new/nesterov 分子，无覆盖冲突。✓
**结论**：UB 预算表完整且未超限（满足强制规则 C4）。RESERVED_UB=48KB 偏保守（仅降 ubFactor、增 loop，安全侧）。

---

## 4. DESIGN-SPEC-1 / spec.yaml 一致性映射核对（重点 5 字段）

| spec-owned 字段（最易误用） | spec 取值 | DESIGN 承接 | 一致性 |
|---|---|---|---|
| `dtype_policy.supported_combinations` | 3 组合，10 输入与 3 输出同 dtype（fp32/fp16/bf16） | §3.1 D_T 三档 + §3.5 dtype 表 + §3.3 tiling CheckDtype | ✓ 未覆盖、未扩展 |
| `outputs[].shape_rule`（var/m/v.shape = grad.shape） | 3 输出原地 inplace_with | §3.8 infershape 各拷贝对应输入 shape + §3.4.5 原地写回 | ✓ |
| `numerical_tolerance.per_dtype` | fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3，max_relative | §3.5 内部 FP32 保证 + §5.2 + 移交 1.4 按此判定 | ✓ 数值逐项相等 |
| `boundary_conditions`（5 case） | rank2/rank1[1]/rank0[]/空[0]/高rank[2,3,4,5] | §2.4 分支 + §3.3 tiling + §3.4.5 Process 早退 | ✓ |
| `extreme_inputs`（4 case） | grad全0 / eps极小 / beta1_power近1 / grad含NaN传播 | §3.4.4 FP32 自然计算 + NaN 传播 + §5.2 eps floor(可选,不改正常值) | ✓ |

其余 spec-owned 字段（op.category/paradigms、platform_constraints、inputs/attributes、broadcast、math_semantics、determinism、numerical_stability、error_codes）均在 §8 表逐项承接，结论一致。**DESIGN §8「spec.yaml 一致性映射」章节存在、完整、无反向覆盖** → DESIGN-SPEC-1 ✅。

---

## 5. 问题清单（非阻塞；MED/LOW 建议在穿刺/实现阶段闭环）

| 条款/位置 | 严重度 | 证据(DESIGN位置) | 文档依据 | 修复建议 |
|---------|--------|------------------|----------|----------|
| 构建/注册参照失准 + 共享配置影响未分析 | **MED** | §2.2/§3.9「对标 apply_centered_rms_prop flat op_host + ascend910b 单芯片 1:1 锁步」；§5.1 拟「为 ascend910b 增补 ascendc_config.json 编译单元」 | 实测：相邻 experimental optim 算子（apply_adamax/adadelta/apply_centered_rms_prop）**全部 AddConfig("ascend950")、examples/arch35/、且均不在 `scripts/kernel/binary_config/ascendc_config.json`**。现有 ascendc_config 第 139 行 ApplyAdamD = ascend950 + atvoss 选项 | DESIGN 把 ascend950(arch35) 算子当作 ascend910b 的 1:1 锁步参照不成立——本 SoC 路径在 experimental/optim 树内**无现成 ascend910b 先例**。建议 **穿刺4** 优先实证「reference experimental 算子如何出 kernel（既不在 ascendc_config 也无 op_kernel/CMakeLists）」，再决定是否动共享 `ascendc_config.json`；并补析「向共享 ascendc_config 的 ApplyAdamD 条目加 ascend910b 是否影响主仓(ENABLE_EXPERIMENTAL=OFF, 仅 ascend950, 无 arch22 kernel)构建」。风险已被 §5.1 标 HIGH 并指派 穿刺4，**不阻塞设计退出**。 |
| 标量来源参照需澄清 | LOW | §3.3「对标 apply_adamax_tiling.cpp」 | apply_adamax 把 5 标量按 **Attr**（`GetAttrPointer`）烘焙进 TilingData；ApplyAdamD 的 6 标量是 **GM 张量输入**（proto `.INPUT(beta1_power)…`），host tiling 不可读其值 | DESIGN §3.2/§3.4.3 已正确判定「标量为运行期 GM 张量、kernel 侧读取」并规避 `ParseScalarAttrs`，方向正确。仅建议在 §3.3 注明「对标仅取 adamax 的多核/UB 切分部分；标量解析不适用」，避免实现者误搬 ParseScalarAttrs。 |

> 说明：上述 2 项均不构成条款 FAIL（C4 UB 预算达标、C5 需求承接齐全），状态判定为 ✅通过。HIGH 工程风险（OpType 共用 + auto_sync/atvoss）已被 DESIGN §5.1 识别并指派 PLAN 迭代一 穿刺4 闭环，符合设计阶段「风险识别 + 可执行穿刺方案」要求。

---

## 6. 重点关注项回应（任务指定）

1. **标量按 GM[1] 张量读取 / 3 dtype 内部 FP32 / 6 TilingKey / 普通向量原语自洽性**：✅ 自洽且必要。
   - 标量 GM 读：因 proto 将 6 标量定义为张量输入（非 attr），host 无法读值，kernel 侧 `DataCopyPad`→UB→`GetValue`→`ToFloat` 是正确路径，且规避了黑名单 `GlobalTensor::GetValue`；precedent `apply_adam_w_v2_fp.h` 证实可行。
   - 内部 FP32：被 API 文档强证——A2 上 **Div/Sqrt 不支持 bf16**，bf16/fp16 必须 Cast-up 到 float 才能完成 sqrt/除法；Cast 矩阵确认 up=CAST_NONE、down=CAST_RINT 在 A2 全可用。
   - 6 TilingKey：3 dtype × 2 useNesterov 完整且互斥不重叠。
   - dtype/boundary 全覆盖：spec 3 dtype 组合 + 5 boundary + 4 extreme 全部承接。
2. **HIGH 风险（ascendc_config ApplyAdamD ascend950-only+atvoss 与 ascend910b 注册冲突）是否有可执行穿刺**：✅ PLAN 迭代一 穿刺4 已指派，含「CMakeLists(aclnn_exclude) + ascendc_config ascend910b 增补 + auto_sync/PipeBarrier 策略 + 不带 atvoss」。建议按本报告 §5 MED 项**拓宽穿刺4 范围**（先实证 reference 出 kernel 机制、再评估共享配置对主仓构建的影响）。该风险不阻塞设计退出，但应在迭代一作为最高优先穿刺。

---

## 7. 评审结论

DESIGN.md 在算法语义、Tiling（多核/UB/TilingKey）、API 选型与平台/ dtype 可用性、分支覆盖、需求与 spec 承接（含 §8 一致性映射）各维度均满足条款要求；所有关键 API 经官方文档逐参数演练 + 配图核对通过；UB 预算手工核算未超限；spec 与 REQUIREMENTS 在 spec-owned 字段无冲突。1 项 HIGH 工程风险已被识别并指派可执行穿刺，2 项 MED/LOW 为参照精度/穿刺范围的改进建议，均不阻塞。**评审通过，可进入迭代开发（CP2 后）。**
