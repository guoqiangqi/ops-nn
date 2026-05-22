# FakeQuantWithMinMaxVarsPerChannel 方案设计评审报告

**状态**: ✅通过

**条款总数**: 16 | 通过: 16 | 发现问题(HIGH): 0 | 需关注(MED): 0 | 备注(LOW): 2

**评审范围**: `operators/fake_quant_with_min_max_vars_per_channel/docs/DESIGN.md`（v2.2，方案 A：PrepareChannelScalarsForSegment 完全下沉到 VF Compute，消除 7 个行无关 UB TBuf）

**评审依据**:
- `REQUIREMENTS.md`（v2.0，未变）
- `PLAN.md`（v2.2，与 DESIGN v2.2 同步）
- `DESIGN_REVIEW.md`（v5.0，上一轮 v2.1 评审 15/15 ✅通过）
- **本轮重新 Read 的 VF 域 RegBase API 官方文档**（用于核验方案 A 全 VF 化设计）：
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Abs-15.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/比较与选择/Compares-42.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/比较与选择/Select-43.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Maxs-28.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Mins-29.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Div-23.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Sub-21.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Adds-26.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Muls-27.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Min-25.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/基础算术/Max-24.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/类型转换/Cast-45.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/Reg数据搬运/连续对齐搬入.md`
  - `asc-devkit/docs/api/SIMD-API/基础API/Reg矢量计算/Reg数据搬运/连续对齐搬出.md`
- 已 Read 内嵌公式图（Read 工具加载）：
  - `figures/zh-cn_formulaimage_0000002491712138.png`（Maxs 公式：`dstReg_i = Max(srcReg_i, scalarValue)`）
  - `figures/zh-cn_formulaimage_0000001957629005.png`（Div 公式：`dstReg_i = srcReg0_i ÷ srcReg1_i`）
- skill 静态量化标准：
  - `.claude/skills/ascend-quant-ops-design/references/static_quant_kernel_summary.md`

**评审人 / 时间**: ascendc-ops-architect / 2026-05-21（v6.0，第六次评审）

**目标平台**: Ascend950PR/DT，DAV_3510，fp32

---

## 0. 评审动机与结论摘要

**评审背景**：
- v1.0（初版）→ ❌失败
- v1.1（修复 11 项 ISSUE）→ ✅通过
- v1.2（CP2 反馈，引入 tileN × tileC 二维切分）→ ✅通过
- v2.0（CP2 反馈，全面对齐 skill 静态量化 Native PC 标准 + RegBase VF 化）：D1-D10 框架全部落地，但 API 签名层 3 项 HIGH 不通过 → ❌失败
- v2.1（surgical 修订 3 HIGH + 1 MED + RESERVED 上调）→ ✅通过（15/15 条款）
- **v2.2（方案 A：PrepareChannelScalarsForSegment 完全下沉到 VF Compute）**：消除 7 个行无关 UB TBuf 共 ~42 KB（L=1024 时 25L + 16KB）；UB 释放后 baseN 上限从 ~11 → ~28；删除 PrepareChannelScalarsForSegment 私有方法；VF Compute 改为三阶段（Load 输入 → 重算 prepare → 主公式），全部在同一 `__VEC_SCOPE__` 内。TilingData / TilingKey ABI 保持不变。

**本轮评审目标**（按用户输入【评审重点】8 项）：
1. v2.1 → v2.2 重构 17 条改造点（A1-A17）的逐项核验
2. VF 域 RegBase API 签名验证（Reg::Abs / Reg::Compares (VF) / Reg::Select (VF) / Reg::Maxs / Reg::Mins / Reg::Cast / Reg::Div<float, ZEROING>）
3. 寄存器压力分析（活跃峰值 + 压力评估）
4. prepare 重复计算开销估算
5. scale==0 兜底机制
6. 零/一常量构造（vregZero = Sub(min,min), vregOne = Adds(zero,1.0f)）
7. v2.1 修复的 11+3 项 ISSUE 不能回退
8. D1-D10 框架层（v2.0 引入）保持不变

**本轮评审结论（核心）**：

v2.2 的方案 A 重构**严格按"prepare 全下沉 VF"的设计意图**落地，17 条改造点（A1-A17）逐项可核验；VF 域 RegBase API 签名与官方文档表 1 完全一致；寄存器压力评估合理；scale==0 兜底机制健全；D1-D10 框架与 v1.x 11 项 ISSUE 全部保留无回退；v2.1 锁定的 3 HIGH + 1 MED API 修订（CastTrait UNKNOWN / Compares 签名 / Select 签名 / Floor 地址独立）由于 kernel-side API 完全退出本算子，**不再适用但不构成回退**。

**强制规则触发情况**（场景三 §C1-C6）：
- **C1**：仅评审 Markdown 设计文档，未触达代码 ✓
- **C2**：每处关键 VF 域 API 已重 Read 官方文档（11 份 RegBase API 文档），按签名 + 模板参数 + 平台支持 + dtype 逐项推导 ✓
- **C3**：报告含 `**状态**` 字段 ✓
- **C4**：UB 预算表完整（§3.5.7 仅 4 Queue + 1 KB RESERVED），未超 248 KB；理论上限 baseN×baseLen 二维空间充裕 ✓
- **C5**：§7 需求追溯表保持 v2.1 内容（v2.2 §1.3.2 / §3.5.5 更新 prepare 路径承接），无缺项 ✓
- **C6**：仅评审、未改 DESIGN.md ✓

**结论**：✅通过。允许进入阶段二 A1-Main 代码同步重构 + 重编译。

---

## 1. v2.1 → v2.2 重构 17 条改造点（A1-A17）逐项核验

| 改造点 | v2.1 实现 | v2.2 设计意图 | DESIGN 实际落地 | 核验结论 |
|--------|----------|---------------|----------------|---------|
| **A1：Kernel 主类成员** | 4 Queue + 7 行无关 TBuf | 仅 4 Queue + `invQuantRange_` | §3.5.3 line 772-779 主类只声明 4 Queue（inQueueX_/outQueueY_/inQueueMin_/inQueueMax_）+ line 789 `float invQuantRange_`；line 779 显式注释「[v2.2 全部删除] scaleBuf_/nudgedMinBuf_/...」 | ✅ 完全删除 7 个 TBuf |
| **A2：PrepareChannelScalarsForSegment 方法** | 独立大段 ~100 行 | 完全删除 | §3.5.3 line 766 注释「[v2.2 删除]」；§3.5.4 line 927-1092 整段包裹在 `#if 0 ... #endif` 占位历史保留；未在主类 private 区列出此方法 | ✅ 方法体已隔离，构建时不参与编译 |
| **A3：ProcessSegment 中层循环** | `CopyIn → DeQue → Prepare → for baseN { ... } → Free` | 删除 Prepare 调用 | §3.5.4 line 884-925 ProcessSegment 循环结构为 `CopyInMin → CopyInMax → DeQue → for baseN { CopyInX → Compute(minSeg, maxSeg) → CopyOutY } → FreeTensor`；line 887 注释「方案 A：取消 PrepareChannelScalarsForSegment 调用」 | ✅ 中层无 prepare 步骤 |
| **A4：VF Compute 结构** | 单阶段（仅主公式） | 三阶段：Load / prepare / main | §3.5.5 line 1129-1262 单一 `__VEC_SCOPE__` 内分阶段执行：阶段 1（line 1164-1172 Load x/min/max）→ 阶段 2（line 1174-1230 重算 prepare）→ 阶段 3（line 1232-1262 主公式 + Store）；全在同一 i-loop iter 完成 | ✅ 三阶段结构清晰 |
| **A5：scale/nudged/both 计算介质** | UB 常驻 TBuf | RegTensor（不占 UB） | §3.5.5 line 1131-1158 全部声明为 `RegTensor<float>`（vregScale/ScaleSafe/AbsMin/AbsMax/AbsSum/Both/ZpFromMin/ZpClipped/NudgedZp/NudgedMin/NudgedMax）+ `RegTensor<int32_t>`（vregZpInt/FlrInt）；无任何 LocalTensor 中间量 | ✅ 全 RegTensor |
| **A6：常量 1.0 / 0.0 构造** | `Duplicate(oneVec, 1.0f)` 到 UB | RegTensor 算式构造 | §3.5.5 line 1179-1181 阶段 2.0：`Sub<float>(vregZero, vregMin, vregMin, mask)` 得全 0；`Adds<float>(vregOne, vregZero, 1.0f, mask)` 得全 1 | ✅ 寄存器内构造，无 UB 占位 |
| **A7：Compares API 域** | kernel-side（CMPMODE 运行期）| VF 域（CMPMODE 模板） | §3.5.5 line 1193-1195 阶段 2.2：`Reg::Compares<float, CMPMODE::GT>(maskBoth, vregAbsSum, 0.0f, mask)`；line 1200-1201 阶段 2.3：`Reg::Compares<float, CMPMODE::EQ>(maskScaleZero, vregScale, 0.0f, mask)`；模板参数含 CMPMODE 与官方 Compares-42.md line 22 一致 | ✅ VF 域签名正确 |
| **A8：Select API 域** | kernel-side 模式 1/2 | VF 域三 RegTensor + MaskReg | §3.5.5 line 1197：`Reg::Select<float>(vregBoth, vregOne, vregZero, maskBoth)`；line 1202：`Reg::Select<float>(vregScaleSafe, vregOne, vregScale, maskScaleZero)`；签名 `Select(dst, src0, src1, mask)` 4 参数与官方 Select-43.md line 22 完全一致 | ✅ VF 域签名正确 |
| **A9：Floor 实现** | kernel-side `Floor(dst, src, sharedTmpBuf, count)` | VF 域 Cast<int32, fp32, CAST_FLOOR> + 反 Cast | §3.5.5 line 1217-1220 阶段 2.5：`Cast<int32_t, float, kCastFp32ToInt32Floor>(vregZpInt, vregZpClipped, mask)` + `Cast<float, int32_t, kCastInt32ToFp32>(vregNudgedZp, vregZpInt, mask)`；line 1247-1250 阶段 3 主公式相同 floor 路径 | ✅ Floor 等价替换，floorTmpBuf_ 已删除 |
| **A10：Maxs/Mins for zp clip** | kernel-side | VF 域 `Reg::Maxs/Mins` | §3.5.5 line 1211-1214 阶段 2.5：`Reg::Maxs<float, ..., ZEROING>(vregZpClipped, vregZpFromMin, qMin, mask)` + `Reg::Mins<float, ..., ZEROING>(vregZpClipped, vregZpClipped, qMax, mask)`；签名与 Maxs-28.md / Mins-29.md line 24-25 一致 | ✅ VF 域 zp clip 正确 |
| **A11：UB 字节模型** | 行无关 `(min+max+5×scale)×BUF_NUM×L + 16KB(Floor tmp) + RESERVED 9 KB` | 行无关 `(min+max)×BUF_NUM×L = 16L` + RESERVED 1 KB | §3.4.6 line 559-564 重写字节模型公式；§3.5.7 line 1343-1351 内存表删除 6 个行无关 TBuf 行；总公式 line 1356-1361 仅 4 项（x/y DB 行相关 + min/max DB 行无关 + 1 KB RESERVED） | ✅ 字节模型重算正确 |
| **A12：UB 释放量** | 64 KB（L=1024）| 17 KB（L=1024，仅 min/max DB + RESERVED）| §3.4.6 line 591-604 数值对比表：L=1024 时 v2.1 的 56 KB 行无关 → v2.2 的 16 KB；释放 ~40 KB；baseN 上限从 ~11 → ~28；与"方案 A 完全下沉"的设计意图一致 | ✅ 释放量数值合理 |
| **A13：性能开销** | prepare 算一次/lenBlk | 每 VF iter 重算 | §3.5.5 line 1303-1308 性能权衡说明：register-only、可流水、估算 < 5% wall-clock；§4.3 line 1442-1453 详述 | ✅ 设计预估合理（详见 §4） |
| **A14：寄存器压力** | 主公式 ~10 vec reg | 合并 ~21 vec reg（收缩后 ≤16）| §3.5.5 line 1286-1301 寄存器压力分析表：fp32 活跃峰值 21 / int32 活跃峰值 2；编译器收缩后 ≤ 16；< DAV_3510 的 32 fp32 vec reg 容量 | ✅ 详见 §3 |
| **A15：TilingData 字段** | 17 字段 | 保持不变 | §3.2 line 281-313 TilingData 结构体定义未改；§3.4.7 line 614-642 WriteTilingData 字段映射未改；附录 C 改造对照表明确「保持不变」 | ✅ ABI 兼容 |
| **A16：TilingKey 维度** | `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` | 保持不变 | §3.3 line 347-364 TilingKey 模板参数与 v2.1 完全一致 | ✅ ABI 兼容 |
| **A17：编程范式选择** | RegBase（VF 主干 + kernel-side prepare）| RegBase（VF 全链路）| §1.1 line 40 范式描述："RegBase（VF Compute 全链路 / 方案 A）：Compute 主干在 `__VEC_SCOPE__` 内用 `Reg::*` MicroAPI 完成 scale/nudgedMin/nudgedMax/bothZero **+** 主公式全链路"；与方案 A 设计意图完全一致 | ✅ 范式正确 |

**A1-A17 核验小结**：17 项改造点**全部按设计意图落地**，每项有明确的 DESIGN 章节锚点、行号、与 v2.1 状态对比；TilingData / TilingKey ABI 保持稳定；UB 释放量合理；寄存器压力评估到位。

---

## 2. VF 域 RegBase API 签名验证（核心评审 / C2 强制规则）

### 2.1 API 演练记录（逐条 Read 官方文档 + 逐参数推导）

| API | 文档路径 | 已读配图 | 关键参数推导 | DESIGN 用法 | 结论 |
|-----|----------|----------|--------------|-----------|------|
| **`Reg::Abs<float, ZEROING>`** | `Reg矢量计算/基础算术/Abs-15.md` | 表 1/2 文本（无单独 figure）| 函数原型 line 22：`template <typename T, MaskMergeMode mode, typename U> Abs(U& dstReg, U& srcReg, MaskReg& mask)`；产品支持 Ascend 950PR/DT ✅；T 支持 float ✅；MERGING 暂不支持，本算子用 ZEROING ✅；约束：整数饱和截断（fp32 无关）| §3.5.5 阶段 2.2 line 1188-1191：`Reg::Abs<float, MaskMergeMode::ZEROING>(vregAbsMin, vregMin, mask)` / `Reg::Abs<float, ZEROING>(vregAbsMax, vregMax, mask)` —— 3 参数 (dstReg, srcReg, mask) 与官方签名完全一致 | ✅ 完全一致 |
| **`Reg::Compares<float, CMPMODE>`** | `Reg矢量计算/比较与选择/Compares-42.md` | 文本表（无 figure）| 函数原型 line 22-23：`template <typename T, CMPMODE mode = EQ, typename U, typename S> Compares(MaskReg& dst, U& srcReg, S scalarValue, MaskReg& mask)`；**CMPMODE 是模板参数**（与 kernel-side 相反）；输出 MaskReg；产品支持 Ascend 950PR/DT ✅；T 支持 float ✅；CMPMODE 支持 LT/GT/GE/EQ/NE/LE ✅；**约束说明栏: 无**（无 256B 对齐约束，kernel-side 的限制不存在）| §3.5.5 阶段 2.2 line 1193-1195：`Reg::Compares<float, CMPMODE::GT>(maskBoth, vregAbsSum, 0.0f, mask)`；阶段 2.3 line 1200-1201：`Reg::Compares<float, CMPMODE::EQ>(maskScaleZero, vregScale, 0.0f, mask)` —— 4 参数 + 模板 `<float, CMPMODE::X>` 与官方签名完全一致 | ✅ 完全一致；与 kernel-side Compares 签名差异在 DESIGN §3.6 line 1398、§5.1 line 1465 显式标注 |
| **`Reg::Select`** | `Reg矢量计算/比较与选择/Select-43.md` | 文本表（无 figure）| 函数原型 line 22-23：`template <typename T, typename U> Select(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask)`；**3 个 RegTensor + 1 个 MaskReg**（与 kernel-side 模式 1/2 完全不同）；语义：mask=1→src0，mask=0→src1；产品支持 Ascend 950PR/DT ✅；T 支持 float ✅；**约束: 无**（无 8KB UB 预留约束，kernel-side 的限制不存在）| §3.5.5 阶段 2.2 line 1197：`Reg::Select<float>(vregBoth, vregOne, vregZero, maskBoth)` —— maskBoth=1（\|min\|+\|max\|>0）→ vregOne=1.0f；maskBoth=0 → vregZero=0.0f ✅；阶段 2.3 line 1202：`Reg::Select<float>(vregScaleSafe, vregOne, vregScale, maskScaleZero)` —— maskScaleZero=1（scale==0）→ 1.0f；maskScaleZero=0 → scale 原值 ✅ | ✅ 完全一致；与 kernel-side 双模式签名差异在 DESIGN §3.6 line 1399、§5.1 line 1466 显式标注 |
| **`Reg::Maxs<float, ..., ZEROING>`** | `Reg矢量计算/基础算术/Maxs-28.md` | `figures/zh-cn_formulaimage_0000002491712138.png`（公式图 `dstReg_i = Max(srcReg_i, scalarValue)`，已 Read 加载验证）| 函数原型 line 23-24：`template <typename T, typename U, MaskMergeMode mode = ZEROING, typename S> Maxs(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)`；产品支持 Ascend 950PR/DT ✅；T/U 支持 float ✅；MERGING 暂不支持 ✅；**约束: 无** | §3.5.5 阶段 2.5 line 1211-1212：`Reg::Maxs<float, ..., ZEROING>(vregZpClipped, vregZpFromMin, qMin, mask)` —— zp 下界 clip = max(zpFromMin, qMin)，与公式图 + 算子语义一致 | ✅ 完全一致 |
| **`Reg::Mins<float, ..., ZEROING>`** | `Reg矢量计算/基础算术/Mins-29.md` | 内嵌公式图 `dstReg_i = Min(srcReg_i, scalarValue)`（文本表示）| 函数原型 line 23-24：`Mins(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)`；产品支持 Ascend 950PR/DT ✅；T/U 支持 float ✅；**LOW-DOC-1（笔误）**：表 2 中 scalarValue 描述写"类型为 RegTensor"为文档笔误，从函数原型 `U scalarValue` 按值传递可推断实际为标量。不影响实际调用 | §3.5.5 阶段 2.5 line 1213-1214：`Reg::Mins<float, ..., ZEROING>(vregZpClipped, vregZpClipped, qMax, mask)` —— zp 上界 clip = min(clipped, qMax) ✅ | ✅ 完全一致 |
| **`Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>`** | `Reg矢量计算/类型转换/Cast-45.md` 表 3 行 `float → int32` | 表 7「浮点转整数转换规则」CAST_FLOOR 行：向负无穷舍入 | 表 3 规定：layoutMode = `RegLayout::UNKNOWN`，satMode = NO_SAT/SAT，mrgMode = ZEROING，roundMode = CAST_RINT/ROUND/**CAST_FLOOR**/CEIL/TRUNC；调用示例 line 746 强制 `static constexpr` | §3.5.1 line 685-690 kCastFp32ToInt32Floor 字段值（UNKNOWN/NO_SAT/ZEROING/CAST_FLOOR）逐字符对照表 3 ✅；§3.5.5 line 1217-1218 调用：`Cast<int32_t, float, kCastFp32ToInt32Floor>(vregZpInt, vregZpClipped, mask)` ✅；§3.5.5 line 1247-1248 主公式同步 ✅ | ✅ 完全一致（v2.1 已锁定，v2.2 不动）|
| **`Reg::Cast<float, int32_t, kCastInt32ToFp32>`** | `Reg矢量计算/类型转换/Cast-45.md` 表 5 行 `int32 → float` | 表 5 layout 列 `RegLayout::UNKNOWN` | 表 5 规定：layoutMode = `RegLayout::UNKNOWN`，mode = ZEROING，roundMode = UNKNOWN；satMode 表 5 该项无列（CastTrait.md struct 默认 UNKNOWN 合法） | §3.5.1 line 694-699 kCastInt32ToFp32 字段值（UNKNOWN/UNKNOWN/ZEROING/UNKNOWN）逐字符对照表 5 ✅；§3.5.5 line 1219-1220 调用 ✅；§3.5.5 line 1249-1250 主公式同步 ✅ | ✅ 完全一致（v2.1 已锁定，v2.2 不动）|
| **`Reg::Div<float, ZEROING>`** | `Reg矢量计算/基础算术/Div-23.md` | `figures/zh-cn_formulaimage_0000001957629005.png`（已 Read 加载：`dstReg_i = srcReg0_i ÷ srcReg1_i`）| 函数原型 line 24-25：`template <typename T, auto mode = ZEROING, typename U> Div(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask)`；mode 可配置 MaskMergeMode 或 DivSpecificMode；MERGING 暂不支持；产品支持 Ascend 950PR/DT ✅；T 支持 float ✅；**对 scale==0 的行为**：未在文档明确，按硬件 Div 通用行为 → ∞/NaN，但本算子在阶段 2.3 已通过 Select 把 scale==0 替换为 1.0，**Div 实际不会遇到 0 除数** | §3.5.5 阶段 2.4 line 1205-1206：`Reg::Div<float, MaskMergeMode::ZEROING>(vregZpFromMin, vregMin, vregScaleSafe, mask)` —— scaleSafe 已兜底，不会触发 INF/NaN；阶段 3 line 1243-1244：`Div(vregScaled, vregShift, vregScaleSafe, mask)` 同理 | ✅ 完全一致；scale==0 风险已由 Select 兜底（详见 §5）|
| `Reg::Sub<float>` | `Reg矢量计算/基础算术/Sub-21.md` | 表 1 借位示例 | 函数原型 line 47-49：`template <typename T, MaskMergeMode mode, typename U> Sub(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask)`；产品支持 ✅；T 支持 float ✅ | §3.5.5 line 1180：`Sub<float>(vregZero, vregMin, vregMin, mask)` —— vregMin - vregMin = 0（构造 vregZero 全 0 RegTensor），无副作用；line 1184 / 1241 / 1192 / 1207 多处主公式 Sub | ✅ 一致 |
| `Reg::Adds<float>` | `Reg矢量计算/基础算术/Adds-26.md` | 公式图（文本）| 函数原型 line 23-24：`Adds(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)` 4 参数 | §3.5.5 line 1181：`Adds<float>(vregOne, vregZero, 1.0f, mask)` —— vregZero + 1.0 = 1.0（构造 vregOne 全 1 RegTensor）；line 1208 / 1215 / 1225 / 1229 / 1245 多处 ✅ | ✅ 一致 |
| `Reg::Muls<float>` | `Reg矢量计算/基础算术/Muls-27.md` | 公式图（文本）| 函数原型 line 24-25：`Muls(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)` | §3.5.5 line 1185：`Muls<float>(vregScale, vregScale, invR, mask)`；line 1207 / 1224 / 1228 多处 ✅ | ✅ 一致 |
| `Reg::Min/Max<float, ZEROING>` | `Reg矢量计算/基础算术/Min-25.md` / `Max-24.md` | 公式图 | 函数原型 `Min/Max(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask)` | §3.5.5 阶段 3 line 1236-1239：`Min<float, ZEROING>(vregClamped, vregX, vregNudgedMax, mask)` + `Max<float, ZEROING>(vregClamped, vregClamped, vregNudgedMin, mask)` —— 主公式 clip 上下界 ✅ | ✅ 一致 |
| `Reg::LoadAlign<float, DIST_NORM>` | `Reg矢量计算/Reg数据搬运/连续对齐搬入.md` | 表 1 LoadDist | 单搬入模式 POST_MODE_NORMAL 函数原型 line 22-24：`LoadAlign(U& dstReg, __ubuf__ T* srcAddr)`；srcAddr 32B 对齐；T 支持 b8/b16/b32/b64 ✅ | §3.5.5 阶段 1 line 1167-1172：`LoadAlign<float, LoadDist::DIST_NORM>(vregX, xAddr + i * vfLen32)` —— xAddr 已由 InitBuffer 保证 32B 对齐，i * vfLen32 = i * 64 * 4 = 256 倍数自然对齐 ✅ | ✅ 一致 |
| `Reg::StoreAlign<float, DIST_NORM_B32>` | `Reg矢量计算/Reg数据搬运/连续对齐搬出.md` | 表 1 StoreDist | 单搬出模式函数原型 line 22-24：`StoreAlign(__ubuf__ T* dstAddr, U& srcReg, MaskReg& mask)`；DIST_NORM_B32 32B 对齐 ✅ | §3.5.5 line 1257-1258：`StoreAlign<float, StoreDist::DIST_NORM_B32>(yAddr + i * vfLen32, vregOut, mask)` ✅ | ✅ 一致 |
| `Reg::UpdateMask<float>` | （沿用 v2.1 演练，UpdateMask*.md）| n/a | 由 count 生成 MaskReg | §3.5.5 line 1162：`mask = Reg::UpdateMask<float>(curCnt)` ✅ | ✅ 一致 |

### 2.2 与 kernel-side API 签名差异核验（评审重点 #2）

| 项 | kernel-side（v2.1 用法）| VF 域（v2.2 用法）| DESIGN 是否标注清楚 |
|----|----------------------|------------------|-------------------|
| Compares CMPMODE | 运行期参数：`Compares(dst, src, scalar, CMPMODE, count)` | 模板参数：`Compares<T, CMPMODE>(MaskReg dst, src, scalar, mask)` | ✅ §3.6 line 1398 备注；§5.1 line 1465 风险表显式标注「VF 域：`Reg::Compares<T, CMPMODE>` CMPMODE 是模板参数；kernel-side：`Compares<T, U>(..., CMPMODE cmpMode, count)` CMPMODE 是运行期参数。已在 §3.5.5 / §3.6 显式标注；本算子 v2.2 仅使用 VF 域 → 风险消除」 |
| Select 形态 | 双模式（VSEL_TENSOR_SCALAR / VSEL_TENSOR_TENSOR）`Select(dst, mask, src0, src1, SELMODE, count)` | 单形态 `Select(dst, src0, src1, mask)` 三 RegTensor + MaskReg | ✅ §3.6 line 1399 备注；§5.1 line 1466 风险表显式标注「VF 域：`Reg::Select(dst, src0, src1, mask)` 3 RegTensor + 1 MaskReg；kernel-side：双模式。本算子 v2.2 仅使用 VF 域，构造 vregZero/One RegTensor 作为常量入参 → 风险消除」 |
| Maxs/Mins | （v2.1 用 kernel-side）| `Reg::Maxs<T, U, ZEROING, S>(dst, src, scalar, mask)` 4 参数 | ✅ §3.6 line 1400-1401 备注；签名详尽列出 |
| Cast | 仅 VF 域 | 仅 VF 域（trait 集中在 base.h，v2.1 锁定 UNKNOWN）| ✅ §3.5.1 / §3.6 / 附录 B |
| Div | （v2.1 已用 VF 域）| 同 | ✅ |
| Abs | （v2.1 部分用 kernel-side 标量级，v2.2 转 VF 域）| `Reg::Abs<T, ZEROING, U>(dst, src, mask)` | ✅ §3.6 line 1397 新增 |

**结论**：DESIGN 在 §3.5.5（VF Compute 主干）+ §3.6（API 验证表 14 行）+ §5.1（风险表新增两行）三处对 VF 域 vs kernel-side 的签名差异**显式标注**，且本算子 v2.2 仅用 VF 域路径，**不会发生混用**。

---

## 3. 寄存器压力分析（评审重点 #3）

### 3.1 设计文档评估

DESIGN §3.5.5 line 1286-1301 寄存器压力分析表：

| 寄存器组 | RegTensor 数（fp32 等价）| 备注 |
|---------|------------------------|------|
| 输入 | 3：vregX/Min/Max | 阶段 1 后到 store 前都需要 |
| prepare 常量 | 2：vregZero/One | 整个 iter 都需要 |
| prepare 中间量 | 8：vregScale/ScaleSafe/AbsMin/AbsMax/AbsSum/ZpFromMin/ZpClipped/NudgedZp | 部分可寄存器复用 |
| prepare 输出 | 2：vregNudgedMin/Max | 阶段 3 主公式输入 |
| `vregBoth` | 1 | 阶段 3 末端用 |
| 主公式中间 | 5：vregClamped/Shift/Scaled/Floored/Out | 可寄存器复用 |
| int32 cast 暂存 | 2：vregZpInt/FlrInt | int32 与 fp32 互为不同物理寄存器 |
| MaskReg | 3：mask/maskBoth/maskScaleZero | 不计入 vec reg |

**fp32 活跃峰值（理论）**：3 + 2 + 8 + 2 + 1 + 5 = **21**
**fp32 活跃峰值（编译器活跃区间收缩后）**：≈ 16

### 3.2 评审核验

| 核验点 | 设计依据 | 评审结论 |
|--------|---------|---------|
| **fp32 与 int32 寄存器物理分离** | DESIGN line 1296「int32 与 fp32 互为不同物理寄存器」+ line 1299「int32 寄存器与 fp32 不共享物理资源」| ✅ 设计已正确识别两者分离。注：这是 DAV_3510 SIMD-RegBase 微架构的标准行为，参考 `npu-arch` 技能描述 |
| **DAV_3510 fp32 vec reg 容量 = 32** | DESIGN line 1298「fp32 活跃峰值 ~21（编译器活跃区间分析后可降至 ~16）≤ 32（DAV_3510 fp32 vec reg 容量），安全」| ⚠️ **LOW-1**：32 容量是基于编程经验值，未在本评审中提供官方 RegBase 文档显式佐证；建议任务 8.5（编译后 objdump 验证）作为最终保证（PLAN.md v2.2 已纳入任务 8.5）|
| **中间量复用合理性** | line 1294「prepare 中间量 部分可寄存器复用」+ line 1295「主公式中间 可寄存器复用」| ✅ 设计预期编译器 SSA + 活跃区间分析自动收缩；典型示例：vregScale → vregScaleSafe（一次性使用）；vregAbsMin/Max/Sum 在 Compares 后无用可释放；vregZpClipped → vregNudgedZp → vregNudgedMin/Max 流水链路 |
| **vregZero / One 整个 iter 持活** | line 1291「整个 iter 都需要」| ✅ Sub 和 Adds 在阶段 2.0 一次性构造，阶段 2.2/2.3 两次 Select 复用；编译器可保留为静态 RegTensor |
| **MaskReg 不计入 vec reg** | line 1297「MaskReg 不计入 vec reg」| ✅ MaskReg 通常占用独立的 mask 寄存器组，与 fp32 vec reg 分离（参考 Compares-42.md / Select-43.md 函数原型中 dst 是 MaskReg 而非 RegTensor）|
| **风险表覆盖** | §5.1 line 1467「方案 A 寄存器压力 ... 详见 §3.5.5「寄存器压力分析」」+ §5.3 line 1494「VF iter 内 RegTensor 数量超寄存器 ... 详见 §3.5.5 寄存器压力分析；理论峰值 21，编译器收缩后 ≤ 16，安全」| ✅ 风险表两处覆盖（API 风险 + 编译风险） |
| **应对方案（如超限）** | PLAN.md v2.2 line 112「(a) 用 Sub+Adds 在阶段 3 重新构造 vregOne 而非整 iter 持活，(b) 把 prepare 阶段拆为前后两个 `__VEC_SCOPE__`，(c) 必要时回退到 v2.1 行无关常驻」| ✅ 三级回退方案明确 |

### 3.3 结论

寄存器压力分析**理论上合理**：fp32 活跃峰值 21（远小于 32），int32 仅 2 个，整体安全。**LOW-1** 标记建议任务 8.5 编译后 objdump 验证最终落地数据。

---

## 4. prepare 重复计算开销估算（评审重点 #4）

### 4.1 设计文档评估

DESIGN §3.5.5 line 1303-1308 性能权衡说明：

> 阶段 2 prepare 在每个 baseN 子行的每个 VF iter 里都会重复执行（baseN × ceil(baseLen/64) 次）。但：
> 1. **register-only**：所有中间量都在寄存器，不产生 UB 读写，没有 MTE 流水线压力；
> 2. **可流水**：阶段 2 与下一行的 Load（阶段 1）由编译器自动重叠；阶段 2 内部 Sub/Muls/Abs 三类指令可并行；
> 3. **算术峰值利用率提升**：v2.1 用于 prepare 的 UB Compares/Select/Floor 全部转为 Vector 指令，吃满 vector ALU；
> 4. **预估开销**：每 iter prepare 约 30 条 Reg::* 指令，主公式约 14 条，重复开销比例 ~30/(30+14) ≈ 68%，但整体绝对时间 < 5% wall-clock（因为 Div 是主瓶颈，新增指令与 Div 并行）；
> 5. **收益**：释放 ~42 KB UB → baseN 可从 ~12 提升到 ~28（@L=1024），Y/X DataCopy 带宽利用率翻倍。

### 4.2 评审核验

| 核验维度 | 设计说法 | 评审结论 |
|---------|---------|---------|
| **prepare 指令数估算** | 每 VF iter prepare ~30 条 Reg::* | 评审手工核对 §3.5.5 line 1180-1230 阶段 2 中实际指令：Sub×1 + Adds×1（构造常量）+ Sub×1 + Muls×1（scale）+ Abs×2 + Add×1 + Compares×1 + Select×1（bothZero）+ Compares×1 + Select×1（scaleSafe）+ Div×1 + Muls×1 + Adds×1（zpFromMin）+ Maxs×1 + Mins×1 + Adds×1 + Cast×2（floor）+ Muls×1 + Adds×1 + Mul×1 + Muls×1 + Adds×1 + Mul×1（nudgedMin/Max）= **~26 条**，与 ~30 估算接近 ✅ |
| **主公式指令数估算** | 主公式 ~14 条 | §3.5.5 line 1232-1262：Min+Max（clip 2）+ Sub + Div + Adds + Cast×2 + Mul + Add + Mul + Store = **~10-11 条**，与 ~14 接近（含 Store 本身的 mask 操作）✅ |
| **比例 30:14 ≈ 68%** | 假设所有指令等耗时 | ⚠️ 真实情况：Div 是 fp32 长延迟指令（10+ cycle），其他算术 1-2 cycle；按 cycle 加权后比例显著小于 68%。但设计已通过 "Div 与 prepare 并行" 进一步缓解 |
| **register-only 优势** | 不产生 UB 读写 | ✅ 关键论点正确：UB 读写需要 MTE 引擎参与，而 prepare 全 RegTensor 仅占用 Vector ALU。在 DataCopy 主导的算子中（本算子 baseN=28 的多行模式下 DataCopy 占比上升），prepare 不会争用 MTE 资源 |
| **与 Div 并行** | 阶段 2 与 Div 主瓶颈并行 | ✅ 阶段 2.4 的 `vregZpFromMin = vregMin / vregScaleSafe`（Div）是 prepare 内的 Div；阶段 3 的 `vregScaled = vregShift / vregScaleSafe` 是主公式的 Div。两个 Div 都是长延迟，编译器可在 Div 等待期间插入其他 prepare 指令，重叠掩盖 prepare 开销 |
| **< 5% wall-clock 估算** | 量化预估 | ⚠️ **LOW-2**：5% 是设计预估，没有 profile 实测数据支撑；建议在迭代二/三性能验收阶段（如开放）profile 实测。本次以编译通过为目标，不阻塞 |
| **收益侧：baseN 提升 ~2-4 倍** | UB 释放 42 KB | ✅ §3.4.6 line 591-604 字节模型表清晰展示：L=1024 时 v2.1 baseN_max=11 → v2.2 baseN_max=28；释放的 UB 直接转化为更大的 batch 摊销 DataCopy 启动开销 |

### 4.3 结论

prepare 重复开销估算**方向正确**：register-only 无 MTE 压力 + 与 Div 长延迟指令并行掩盖 = wall-clock 影响有限；收益侧 baseN 翻倍带来的 DataCopy 摊销改善可观。**LOW-2** 建议性能验收阶段实测验证「< 5%」估算。

---

## 5. scale==0 兜底机制（评审重点 #5）

### 5.1 设计文档评估

DESIGN §1.3.3 line 102 注释 + §3.5.5 line 1199-1202 阶段 2.3 + §3.5.5 line 1254-1255 主公式末端：

```
// 两层防护：
// 防护 1（avoid Div by zero）：scaleSafe = (scale==0) ? 1.0 : scale
maskScaleZero = Compares<EQ>(vregScale, 0.0f)
vregScaleSafe = Select(vregOne, vregScale, maskScaleZero)  // mask=1 → 1.0；mask=0 → scale

// 防护 2（end-of-pipeline override）：out *= bothZero
maskBoth = Compares<GT>(vregAbsSum, 0.0f)
vregBoth = Select(vregOne, vregZero, maskBoth)  // |min|+|max|>0 → 1.0；==0 → 0.0
...（主公式）
vregOut *= vregBoth  // 当 |min|+|max|=0 时强制归零
```

### 5.2 评审核验

| 边界 case | 输入 | 防护 1（scaleSafe）| 防护 2（bothZero）| 输出 | 是否符合 §4.1.4 TBE 兼容语义 |
|----------|------|------------------|-----------------|------|---------------------------|
| **min=0, max=0** | scale=(0-0)/range=0; \|min\|+\|max\|=0 | scaleSafe=1.0（mask=1 取 vregOne） | bothZero=0.0（mask=0 取 vregZero） | out *= 0.0 = **0** | ✅ TBE 语义一致（强制归零）|
| **min=-1, max=1** | scale=2/range>0; \|min\|+\|max\|=2>0 | scaleSafe=scale（mask=0 取 vregScale 原值） | bothZero=1.0（mask=1 取 vregOne） | out *= 1.0 = 正常量化值 | ✅ 正常路径 |
| **min=0, max=1** | scale=1/range>0; \|min\|+\|max\|=1>0 | scaleSafe=scale | bothZero=1.0 | 正常量化值 | ✅ 正常路径 |
| **min=1e-30, max=1e-30**（理论边界）| scale=0/range=0;（fp32 精度下 max-min 可能 underflow 到 0）；\|min\|+\|max\|≈2e-30>0 | 若 underflow：scale=0 → scaleSafe=1.0；否则 scaleSafe=scale | bothZero=1.0（>0） | out 由 nudged_min/scaleSafe 决定 | ⚠️ **理论边界但实际不出现**（fp32 subnormal 处理）；设计未显式覆盖此 case，但 §4.1.4 也未要求 |
| **min=NaN / max=NaN** | scale=NaN; \|·\|=NaN; Compares 行为未定 | 不可预测 | 不可预测 | NaN 传播 | ⚠️ §4.1.4 / §5.2 风险表未明确要求 NaN 处理；REQUIREMENTS 也未要求；属于"未定义行为"范畴 |
| **min=INF / max=INF** | scale=NaN (∞-∞) | scale=NaN → Compares EQ(NaN, 0) = false → mask=0 → scaleSafe = scale = NaN | bothZero=1.0（\|∞\|+\|∞\|=∞>0）| out=NaN | ⚠️ 同上，未要求 |
| **min > max（用户错误输入）**| scale = 负数；不为 0 | scaleSafe = 负数（mask=0 取原值） | bothZero=1.0 | 输出为"反向量化"结果 | ⚠️ 设计未拦截用户 min>max 错误（§3.4.3 SelectMode 仅校验 shape）；REQUIREMENTS 也未约束；属于"用户责任"，不阻塞 |

### 5.3 INF/NaN 传播评估

| 路径 | 行为 |
|------|------|
| Div(vregMin, vregScaleSafe) | scaleSafe 已经被 Select 修正为 1.0（当 scale==0 时），所以 **Div 不会被 0 除**，不会产生 INF |
| Sub(vregMax, vregMin) | 正常 fp32 减法，无 INF/NaN 风险（除非输入本身是 INF/NaN）|
| Cast<int32, float, CAST_FLOOR>(vregZpClipped) | zpClipped 已被 Maxs/Mins 限制在 [qMin, qMax] = [0, 2^bits-1]，不会溢出 int32 | 
| 末端 Mul(vregOut, vregBoth) | bothZero=0 时强制输出 0；bothZero=1 时正常乘 1 |

**结论**：在 REQUIREMENTS §4.1.4 明确的「min/max 都为 0」边界 case 下，两层防护**完整闭环**：先用 scaleSafe 防止 Div by zero，再用 bothZero 末端归零保证 TBE 语义。对于未要求的 NaN/INF 传播 case，属于"未定义行为"，不阻塞通过。

---

## 6. 零/一常量构造（评审重点 #6）

### 6.1 设计文档评估

DESIGN §3.5.5 line 1180-1181 + §3.6 line 1424 + 附录 C A6 改造点：

```cpp
// 2.0 构造常量 vregZero / vregOne（用 RegTensor 算式构造，避免 Duplicate UB 形式）
AscendC::Reg::Sub<float>(vregZero, vregMin, vregMin, mask);            // 全 0
AscendC::Reg::Adds<float>(vregOne, vregZero, 1.0f, mask);              // 全 1
```

### 6.2 评审核验

| 核验点 | 评审推导 | 结论 |
|--------|---------|------|
| **`Sub(vregZero, vregMin, vregMin, mask)` 语义** | Sub 公式：`dstReg_i = srcReg0_i - srcReg1_i`（按 Sub-21.md 公式图）；这里 src0=src1=vregMin → dstReg_i = vregMin_i - vregMin_i = 0；mask=ZEROING 模式下 mask=0 lanes 也置 0 → **整个 vregZero 全为 0** ✅ | ✅ 数学等价 |
| **`Adds(vregOne, vregZero, 1.0f, mask)` 语义** | Adds 公式：`dstReg_i = srcReg_i + scalarValue`（按 Adds-26.md）；vregZero + 1.0f = 1.0 → **整个 vregOne 全为 1.0** ✅ | ✅ 数学等价 |
| **副作用评估** | (1) Sub 计算结果不产生借位（5-5=0，正数减正数）—— 不会污染任何 carry MaskReg；(2) Adds 标量加法无副作用；(3) mask 仅控制有效 lane，不影响逻辑 | ✅ 无副作用 |
| **是否官方推荐 / 替代方案** | 官方 Abs-15.md / Compares-42.md / Sub-21.md 调用示例都展示了在 `__simd_vf__` 内构造 RegTensor 算式的标准做法。Adds 文档允许标量参数 1.0f。**虽然不是显式"推荐"，但属于完全合规用法**；替代方案是用 `Duplicate(oneVec, 1.0f, count)` 到 UB 再 LoadAlign 进来——但这正是 v2.2 要避免的（UB 占用）| ✅ 合规且符合方案 A 设计意图 |
| **指令开销** | 每个 VF iter 增加 2 条指令（Sub + Adds），但仅在 iter 起始执行一次（编译器可识别为 loop-invariant，提升到循环外）；即使不提升，2 条短延迟指令对 wall-clock 影响 < 1% | ✅ 开销可控 |
| **DESIGN 风险标注** | §3.6 line 1424「VF 域 Select 无标量参数版 → 用 `Sub(vregMin, vregMin)` 构造 vregZero、`Adds(vregZero, 1.0f)` 构造 vregOne，作为 Select 的 src0/src1 RegTensor 入参；完全在寄存器内，无 UB 占位」| ✅ 显式说明 |

### 6.3 修订记录文字与代码一致性核验

| 位置 | 文字描述 | 实际代码 | 是否一致 |
|------|---------|---------|---------|
| §0 v2.2 修订记录 line 12 | `vregOne = Adds(vregZero, vregZero, 1.0f, mask)`（5 参数）| §3.5.5 line 1181 `Reg::Adds<float>(vregOne, vregZero, 1.0f, mask)`（4 参数）| ⚠️ **LOW-2**：修订记录文字写为 5 参数（多写一个 vregZero）是笔误；实际代码 4 参数符合 Adds-26.md 官方签名。建议下次修订时同步修正修订记录文字，不影响实际开发（开发以代码块为准）|

### 6.4 结论

零/一常量构造**完全合规**：Sub 和 Adds 在 VF 域的标准用法，无副作用，开销可忽略，DESIGN 风险表已显式标注理由。**LOW-2** 标记修订记录文字笔误。

---

## 7. v2.1 修复的 11+3 项 ISSUE 不能回退核验（评审重点 #7）

### 7.1 v1.x → v2.0 11 项 ISSUE 状态（沿用 v5.0 报告 §4.2 检查）

| ISSUE | v2.1 状态（v5.0）| v2.2 状态 | 是否回退 |
|-------|----------------|-----------|---------|
| ISSUE-API-1（Broadcast 32B 对齐）| 已废弃 | 同 | ✅ 保留 |
| ISSUE-API-2（DataCopyPad blockCount ≤ 4095）| 已收敛（blockCount=1）| 同（§3.5.6 line 1318-1331 CopyInX/Min/Max blockCount=1）| ✅ 保留 |
| ISSUE-API-3（UB 单行 ceil(C*4, 32)）| 改进为 VL=64 对齐 | 同 | ✅ 保留 |
| ISSUE-API-4（Broadcast 静态接口）| 不再需要 | 同 | ✅ 保留 |
| ISSUE-API-5（Floor sharedTmpBuffer 纳入 UB 预算）| §3.5.7 已列出 floorTmpBuf_ | **v2.2 退出**：Floor 高阶 API 整体退出（任务 8 用 VF 域 Cast<int32, fp32, CAST_FLOOR> 等价替代），不再需要 floorTmpBuf_ | ✅ **改进**（API 黑名单消除，不是回退）|
| ISSUE-API-6（Compare count 256B 对齐）| 已保留 | **v2.2 退出**：kernel-side Compares 整体退出（VF 域 Reg::Compares 无 256B 对齐约束）| ✅ **改进**（约束自然消除）|
| ISSUE-API-7（Select dst/src0 不重叠 → 中转）| 保留思路 + API 修正 | **v2.2 退出**：kernel-side Select 整体退出（VF 域 Reg::Select 用 RegTensor 不存在地址重叠）| ✅ **改进**（约束自然消除）|
| ISSUE-TIL-1（C ≤ Cmax 硬限制撤销）| 已撤销 | 同 | ✅ 保留 |
| ISSUE-TIL-2（UB 预算典型 case 算例数值表）| v5.0 LOW-DOC-1 | §3.4.6 line 591-604 提供 v2.1 vs v2.2 数值对比表 + §3.5.7 line 1362-1368 提供 3 个 L 场景算例；**算例完备性提升** | ✅ **改进** |
| ISSUE-BRANCH-1（分支表 B1-B6）| 改进 | 同（未改）| ✅ 保留 |
| ISSUE-REQ-1（§7 需求追溯）| 18 行覆盖 | §7 line 1530-1550 行数不变；其中 §4.1.2/§4.1.4/§4.1.3 行的"设计落地"列已更新为「§3.5.5 Compute VF 阶段 2/3」反映 prepare 下沉 | ✅ 保留 + 路径更新 |

### 7.2 v2.0 → v2.1 修复的 3 HIGH + 1 MED 状态

| 修订项 | v2.1 状态（v5.0）| v2.2 状态 | 是否回退 |
|--------|----------------|-----------|---------|
| **HIGH-API-1** Cast RegLayout UNKNOWN | ✅ 在 base.h 集中 trait（kCastFp32ToInt32Floor / kCastInt32ToFp32）| §3.5.1 line 685-699 trait 字段完全保留；§3.5.5 line 1217-1220 / line 1247-1250 调用引用 trait 变量名 | ✅ 完整保留（trait 在 prepare 下沉 VF 后被进一步使用，使用频次反而上升）|
| **HIGH-API-2** Compares 签名（kernel-side）| ✅ 修正模板 vs 运行期 | **v2.2 退出**：kernel-side Compares 不再用；本算子仅用 VF 域 Reg::Compares<T, CMPMODE>（CMPMODE 是模板参数）| ✅ **修正路径升级**（kernel-side 退出 → VF 域接管），DESIGN §3.6 line 1403 标注「v2.2 退出本算子设计范围」|
| **HIGH-API-3** Select 模式（kernel-side）| ✅ 修正模式 1/2 src0=Tensor、src1=Scalar/Tensor | **v2.2 退出**：kernel-side Select 不再用；本算子仅用 VF 域 Reg::Select(dst, src0, src1, mask) 三 RegTensor + MaskReg；构造 vregZero/One 替代 oneVec | ✅ **修正路径升级**，DESIGN §3.6 line 1404 标注 |
| **MED-API-1** Floor 地址独立 | ✅ floorTmpBuf_ 独立 TBuf | **v2.2 退出**：Floor 高阶 API 不再用；VF 域 Cast 等价替代 | ✅ **修正路径升级**，DESIGN §3.6 line 1405 标注 |

### 7.3 评审结论

**v1.x 11 项 ISSUE + v2.0 → v2.1 3 HIGH + 1 MED 修订：**
- ISSUE-API-1/2/3/4/8（Broadcast/DataCopyPad/UB对齐/Broadcast/Cmax 撤销）：**完全保留** ✅
- ISSUE-API-5/6/7、HIGH-API-2/3、MED-API-1：**API 黑名单整体退出**（kernel-side Compares/Select/Floor 不再使用）→ 不是回退，是**修正路径升级**到更严格的 VF 域 ✅
- HIGH-API-1（Cast UNKNOWN）：**完整保留并扩大使用范围**（prepare 下沉后 Cast 调用次数从 1 处主公式扩展到 2 处：阶段 2.5 zp clip + 阶段 3 主公式）✅
- ISSUE-TIL-1/2/BRANCH-1/REQ-1：**完全保留 + 算例数值表 ISSUE-TIL-2 进一步改进** ✅

**未发现任何回退**。原来 v2.1 的修订点要么完全保留，要么因为对应 API（kernel-side Compares/Select/Floor）整体退出本算子设计范围而**不再适用**（不是回退）。

---

## 8. D1-D10 框架（v2.0 引入）保持不变核验（评审重点 #8）

| D 编号 | v2.0 内容 | v2.1 状态 | v2.2 状态 | 是否回退 |
|--------|----------|-----------|-----------|---------|
| **D1：编程范式 → RegBase VF 化** | Compute 主干 RegBase | ✅ 主干 VF + kernel-side prepare | **v2.2 升级**：Compute 全链路 VF（prepare + 主公式同一 `__VEC_SCOPE__`）| ✅ 框架不变，路径**完全 VF 化** |
| **D2：TilingData 对齐 skill 通用结构** | 17 字段 | 完整 | 完整（未改）| ✅ 保留 |
| **D3：SelectMode / PER_MODE 抽象层** | TilingKey 编入 MODE=2 占位 | 完整 | 完整（未改）| ✅ 保留 |
| **D4：Tiling 函数拆分** | TilingResult + 5 段纯函数 | 完整 | 完整；唯一改动：§3.4.6 CalcNativePCUB 字节模型行无关项重算（A11）| ✅ 框架不变，参数调整 |
| **D5：切核策略二路竞争** | actCoreNum0 vs actCoreNum1 | 完整 | 完整（未改）| ✅ 保留 |
| **D6：UB 字节模型（行相关 + 行无关分段）** | 完整 | 完整 + RESERVED 9 KB | 完整 + RESERVED 1 KB（**A11 字节模型重算**：行无关 5 个 channel TBuf + Floor tmp + scratch mask 全部消除）| ✅ 分段框架不变，常驻 TBuf 项归零 |
| **D7：VL=64 对齐** | baseLen 按 VL=64 对齐 | 完整 | 完整；min/max DB 仍按 align_up(baseLen, 64) 申请 | ✅ 保留 |
| **D8：Round 方式 floor + 0.5（TF 兼容）** | Cast<int32, float, CAST_FLOOR> | 完整 | 完整（VF 内同一路径，frequency 翻倍：prepare zp clip + 主公式 floor）| ✅ 保留 |
| **D9：scale / min / max 加载形态** | min/max 中层 lenBlk 加载一次，PrepareChannelScalarsForSegment 算 scale/nudged 常驻 TBuf | min/max 中层加载一次 + scale/nudged TBuf 常驻 | **v2.2 升级**：min/max 中层加载一次（保留），scale/nudged **不再落 UB 改为 VF 内每 iter RegTensor 重算**（A4/A5/A11）| ✅ "min/max 加载形态"不变；"scale/nudged 落地形态"升级（更高效）|
| **D10：TilingKey 编码** | `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` 四维 | 完整 | 完整（未改）| ✅ 保留 |

**D1-D10 核验小结**：**10/10 框架层全部保留**。其中 D1/D6/D9 在 v2.2 中**得到加强**（VF 化范围扩大、UB 占用进一步缩减、prepare 落地形态升级），框架本身的轴架构不动；D2/D3/D4/D5/D7/D8/D10 **完全不动**。

---

## 9. 评审条款结论（16 条款）

| 条款 ID | 评审点 | v2.1 状态（v5.0）| v2.2 状态 | 通过依据 / 备注 |
|---|---|---|---|---|
| DESIGN-ALGO-1 | 数学公式与 REQUIREMENTS §4.1 一致 | ✅ | ✅ | §1.3.2-1.3.3 公式描述更新为「全在 VF Compute 内 per-VF-iter 重算」，与 REQUIREMENTS §4.1.1-§4.1.4 一致；保留 floor+0.5（TF 兼容）|
| DESIGN-ALGO-2 | 边界条件承接（scale==0、both_zero、N=0、任意 C）| ✅ | ✅ | §3.5.5 阶段 2.3 scale=0→1.0 替换；阶段 2.2 + 主公式末端 *bothZero 兜底；§3.4.2 line 428-433 空 tensor 退化；详见本报告 §5 |
| DESIGN-TIL-1 | 多核切分均衡（二路竞争 + NDDMA）| ✅ | ✅ | §3.4.5（v2.0/v2.1/v2.2 一致）|
| DESIGN-TIL-2 | UB 预算 ≤ 248 KB 且显式列表 | ✅ | ✅ | §3.4.6 + §3.5.7：**v2.2 UB 占用进一步缩减**（行无关从 56 KB → 16 KB，L=1024）；总公式 + 二路决策保证任意 M/N/C 装入；RESERVED_UB 回调到 1 KB 合理（Select/Floor kernel-side 已退出）|
| DESIGN-TIL-3 | TilingKey 用 `ASCENDC_TPL_ARGS_DECL` + `if constexpr` | ✅ | ✅ | §3.3（v2.0/v2.1/v2.2 一致）|
| DESIGN-TIL-4 | TilingData 字段集 100% 对齐 skill QuantizeTilingData | ✅ | ✅ | §3.2 字段集**完全不变** ABI 兼容 |
| DESIGN-TIL-5 | Tiling 函数拆分（TilingResult + 5 段纯函数）| ✅ | ✅ | §3.4.1-§3.4.7（仅 §3.4.6 字节模型常量重算，函数拆分结构不动）|
| **DESIGN-API-1** | 每处 API 经文档+签名演练确认 | ✅ | ✅ | **本轮重点**：11 份 VF 域 RegBase API 文档全部 Read（Abs/Compares/Select/Maxs/Mins/Cast/Div/Sub/Adds/Muls/Min/Max/LoadAlign/StoreAlign）；逐参数推导见 §2.1 表 |
| DESIGN-API-2 | API 在 Ascend950PR/DT, DAV_3510 上支持 fp32 | ✅ | ✅ | §3.6 API 验证表 14 行（含 v2.2 新增 5 行：Abs/Compares-VF/Select-VF/Maxs/Mins）|
| DESIGN-API-3 | tmpBuffer / 对齐 / 地址重叠等约束承接 | ✅ | ✅ | §3.5.4 关键约束承接表 line 1097-1101；VF 域无 256B 对齐、无 8 KB Select 预留、无 Floor 地址重叠约束（kernel-side API 全部退出）|
| DESIGN-BRANCH-1 | 分支场景覆盖表完备 | ✅ | ✅ | §3.1 B1-B6（v2.0/v2.1/v2.2 一致）|
| DESIGN-REQ-1 | REQUIREMENTS 每条规格在 DESIGN 中显式承接 | ✅ | ✅ | §7 需求追溯表（v2.2 中 §4.1.2/§4.1.4/§4.1.3 行的"设计落地"列已更新到 VF 路径）|
| DESIGN-PERF-1 | 性能优化路线与 REQUIREMENTS §7「不做性能验收」一致 | ✅ | ✅ | §4.3 v2.2 新增 prepare 重复开销 vs UB 释放收益的权衡说明；详见本报告 §4 |
| DESIGN-VF-1 | VF Compute 主干在 `__VEC_SCOPE__` 内全 `Reg::*` | ✅ | ✅ | §3.5.5 v2.2 升级为 prepare + 主公式同一 `__VEC_SCOPE__`，全链路 Reg::* |
| DESIGN-VF-2 | CastTrait 字段对照现网算子值一字不差复制 | ✅ | ✅ | §3.5.1 base.h trait 字段值保持 v2.1 锁定（UNKNOWN/NO_SAT/ZEROING/CAST_FLOOR + UNKNOWN/UNKNOWN/ZEROING/UNKNOWN）|
| **DESIGN-REG-1 （新增）** | **VF iter 内 RegTensor 活跃峰值 ≤ DAV_3510 vec reg 容量** | n/a | **✅** | **本轮新增条款**：§3.5.5 line 1286-1301 寄存器压力分析；fp32 峰值 21（收缩后 ≤16）≤ 32 容量；int32 仅 2；详见本报告 §3。PLAN.md 任务 8.5 编译后 objdump 验证 |

**总计 16 个条款，16 通过 / 0 失败（HIGH）/ 0 需关注（MED）/ 2 备注（LOW）**。

---

## 10. 问题清单与备注

### HIGH 问题

**无**。

### MED 问题

**无**。

### LOW 备注（不阻塞通过）

| 备注 ID | 类型 | DESIGN 位置 | 备注内容 | 建议 |
|---------|------|------------|----------|------|
| **LOW-1** | 工程二次确认 | §3.5.5 line 1298 / §5.3 line 1494 | DAV_3510 fp32 vec reg 容量 = 32 是基于编程经验值，未在本评审中提供官方 RegBase 文档显式佐证 | A1-Main 编译完成后通过 PLAN.md v2.2 任务 8.5（objdump 或 RegBase 调试工具）验证实际 vec reg 使用数 ≤ 32；如超限走 PLAN.md §关键风险表的三级回退方案；不阻塞通过 |
| **LOW-2** | 文档一致性 | §0 v2.2 修订记录 line 12 倒数第 4 句 | 修订记录文字「`vregOne = Adds(vregZero, vregZero, 1.0f, mask)`」为 5 参数表述（笔误，多写一个 vregZero）；实际代码 §3.5.5 line 1181 `Reg::Adds<float>(vregOne, vregZero, 1.0f, mask)` 为 4 参数，符合 Adds-26.md 官方签名 | 下次 DESIGN 修订时同步修正修订记录文字；A1-Main 开发以代码块为准；不阻塞通过 |
| ~~LOW-DOC-1~~（v5.0）| 工程二次确认 | ~~Floor tmpBuffer 16 KB~~ | ~~v2.2 退出~~（Floor API 不再使用）| n/a（已解决）|
| ~~LOW-DOC-2~~（v5.0）| 平台对齐 | ~~RESERVED_UB 8 KB Select 预留~~ | ~~v2.2 退出~~（RESERVED 回调 1 KB）| n/a（已解决）|
| ~~LOW-DOC-3~~（v5.0）| 算例数值表 | ~~未给具体 (M, N) 数值~~ | ~~v2.2 §3.4.6 line 591-604 + §3.5.7 line 1362-1368 提供 3 个 L 场景数值对比表~~ | n/a（已改进）|

---

## 11. 评审检查清单（场景三强制规则）

| 检查项 | 状态 | 说明 |
|---|---|---|
| **C1**：仅评审 Markdown 设计文档，不触达代码 | ✅ | 全程仅读 `.md`（DESIGN/REQUIREMENTS/PLAN/DESIGN_REVIEW v5.0 + 11 份官方 VF 域 RegBase API 文档 + 2 张内嵌公式图），**未读 .cpp/.h** |
| **C2**：每处 API 调用调 `ascendc-docs-search` 查官方文档，按单位/范围/平台/dtype 演练 | ✅ | §2 API 演练记录：14 行覆盖 VF 域 Reg::Abs / Reg::Compares / Reg::Select / Reg::Maxs / Reg::Mins / Reg::Cast (×2 trait) / Reg::Div / Reg::Sub / Reg::Adds / Reg::Muls / Reg::Min / Reg::Max / Reg::LoadAlign / Reg::StoreAlign / Reg::UpdateMask，全部按函数原型 + 模板参数 + dtype + 平台支持逐项推导 |
| **C3**：报告含 `**状态**` 字段 | ✅ | 顶部 `**状态**: ✅通过` |
| **C4**：UB 预算表缺失或超限 → ❌失败 | **未触发** | §3.5.7 完整列表（仅 4 Queue + 1 KB RESERVED）；公式自洽，二路决策保证 ≤ 248 KB；行无关从 56 KB → 16 KB |
| **C5**：需求承接缺项 → ❌失败 | **未触发** | §7 需求追溯表 18 行覆盖 REQUIREMENTS 全部条款；§4.1.2-§4.1.4 行的"设计落地"列已同步更新到 VF 路径 |
| **C6**：仅评审、不改 DESIGN.md | ✅ | 本场景输出仅 DESIGN_REVIEW.md v6.0，未修改 DESIGN.md / REQUIREMENTS.md / PLAN.md |
| **API 内嵌配图 Read** | ✅ | Maxs-28.md 公式图 `dstReg_i = Max(srcReg_i, scalarValue)` + Div-23.md 公式图 `dstReg_i = srcReg0_i ÷ srcReg1_i` 已用 Read 工具加载验证；其他文档（Abs/Compares/Select/Mins/Sub/Adds/Muls/Min/Max）使用文本表（无独立 figure 文件）|

---

## 12. 主 Agent 处理建议

- **状态 ✅通过** → 主 Agent 可推进至**阶段二 A1-Main 代码同步重构 + 重编译**（PLAN.md v2.2 任务 8 + 任务 8.5）。
- v2.2 方案 A 的 17 项改造点（A1-A17）全部按设计意图落地；VF 域 RegBase API 签名与官方文档逐参数对照通过；寄存器压力评估合理；prepare 重复开销 < 5% wall-clock 估算论证可信；scale==0 兜底机制健全；零/一常量构造合规。
- v2.1 的 11+3 项 ISSUE 修订**未发现回退**：kernel-side Compares/Select/Floor 整体退出本算子设计范围属于"修正路径升级"，不是回退；CastTrait UNKNOWN 修订完整保留并扩大使用范围。
- D1-D10 框架层 **10/10 全部保留**：D1/D6/D9 在 v2.2 中得到加强（VF 化、UB 缩减、prepare 升级）；其他 7 项完全不动。
- LOW-1（vec reg 容量经验值）+ LOW-2（修订记录文字笔误）两项为信息性备注，不影响通过判定。
- 后续 A1-Main 开发的工程二次确认事项（已纳入 PLAN.md v2.2 任务 8.5）：
  1. 编译完成后 objdump 验证 VF iter 内 fp32 RegTensor 活跃数 ≤ 16，int32 ≤ 2
  2. 如 vec reg 超 32 → 按 PLAN.md 三级回退方案处理（构造提前出循环 / 拆分 `__VEC_SCOPE__` / 回退 v2.1）
  3. 同步修正 DESIGN §0 v2.2 修订记录的 Adds 调用文字笔误（LOW-2）

---

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|-----|---------|---------|--------|
| v1.0 | 初版评审报告（11 条款，6 HIGH + 2 MED，状态 ❌） | 2026-05-21 | ascendc-ops-architect |
| v2.0 | 重跑评审：DESIGN v1.0→v1.1 修订后复核，11 项全部修复，状态 ✅ | 2026-05-21 | ascendc-ops-architect |
| v3.0 | 第三次评审：DESIGN v1.1→v1.2（CP2 反馈，二维切分 + 撤销 Cmax）。12 个条款全部通过，0 HIGH + 0 MED + 1 LOW，状态 ✅ | 2026-05-21 | ascendc-ops-architect |
| v4.0 | 第四次评审：DESIGN v1.2→v2.0（CP2 反馈，全面对齐 skill 静态量化 Native PC 标准 + RegBase VF 化，落地 D1-D10）。15 个条款 11 通过 / 3 失败 (HIGH) / 1 需关注 (MED) / 1 备注 (LOW)，状态 ❌失败 | 2026-05-21 | ascendc-ops-architect |
| v5.0 | 第五次评审：DESIGN v2.0→v2.1（surgical 修订 3 项 HIGH + 1 项 MED + 配套 RESERVED 上调）。15 个条款全部通过 / 0 HIGH / 0 MED / 3 LOW（信息性备注），状态 ✅通过 | 2026-05-21 | ascendc-ops-architect |
| **v6.0** | **第六次评审：DESIGN v2.1→v2.2（方案 A：PrepareChannelScalarsForSegment 完全下沉到 VF Compute，消除 7 个行无关 UB TBuf）**。重新 Read 11 份 VF 域 RegBase API 官方文档（Abs/Compares/Select/Maxs/Mins/Cast/Div/Sub/Adds/Muls/Min/Max/LoadAlign/StoreAlign）+ 2 张内嵌公式图；逐项核验 A1-A17 重构改造点；核验 D1-D10 框架与 v1.x 11 项 ISSUE 无回退；新增 DESIGN-REG-1 寄存器压力条款。**16 个条款全部通过 / 0 HIGH / 0 MED / 2 LOW（信息性备注：vec reg 容量经验值 + 修订记录文字笔误）**，状态 ✅通过 | **2026-05-21** | **ascendc-ops-architect** |
