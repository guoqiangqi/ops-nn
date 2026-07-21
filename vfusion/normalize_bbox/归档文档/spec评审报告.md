# NormalizeBBox spec.yaml 自审报告（工作流阶段 1.2.5R）

> ⚠️ **快照提示（2026-07-21）**：本报告为归档时点自审；归档后 bf16 / rank 2~8 / op_graph 已落地，裁定⑤（不含 bf16）与「boxes 固定 3 维」已被超越，详见《归档说明.md》。


**状态**: ✅通过

**spec.yaml 路径**: /home/r00944405/NormalizeBBox/ops-nn/vfusion/normalize_bbox/docs/spec.yaml
**REQUIREMENTS.md 路径**: /home/r00944405/NormalizeBBox/ops-nn/vfusion/normalize_bbox/docs/REQUIREMENTS.md

**评审时间**: 2026-07-09
**评审范围**: 13 条 SPEC-* 条款级机器可判项（spec ↔ REQUIREMENTS）；本场景只读、不修改 spec.yaml。
**前置校验**: 9-stage L0 校验 stage 1-8 全 PASS，stage 9 SKIP（reference_oracle.absent=true，语义由 formula fp64 求值 + boundary/extreme case 承担，非缺陷）。

---

## 13 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---------|------|-------------|------------------|------------|
| SPEC-CHIP-1 | ✓ | `[Ascend950PR, Ascend950DT]` | §2 Ascend 950（Ascend950DT / Ascend950PR，SocVersion ASCEND950） | 芯片集合与需求目标芯片相等，⊆ 关系成立 |
| SPEC-DAV-1 | ⚠ | v1 暂缓 | §2 `DAV_3510`（`__NPU_ARCH__=3510`） | `dav_macros` 尚未纳入 op-spec schema；由 REQUIREMENTS §2 / DESIGN 承载，不阻塞 |
| SPEC-DTYPE-1 | ✓ | 输入 dtype 集：boxes∈{float32, float16}, shape_hw∈{int32} | §4.3 dtype 矩阵：fp16 / fp32（boxes/y），shape_hw 固定 int32，**不含 bf16** | supported_combinations 恰含 {fp32→fp32, fp16→fp16}，无 bf16 组合，与裁定 ⑤ 集合相等 |
| SPEC-DTYPE-2 | ✓ | boxes.dtype_set=`[float16, float32]`；shape_hw.dtype_set=`[int32]` | §4.2/§4.3 输入 dtype | 每个 input 的 dtype_set 覆盖需求数据类型，bf16 正确排除 |
| SPEC-IO-1 | ✓ | inputs: `boxes`, `shape_hw`（2 张量）；attributes: `reversed_box`；outputs: `y` | §5.1/§5.2 ACLNN 参数列表：`boxes`, `shapeHw`, `reversedBox`(attr), `y` | 张量输入数=2、输出数=1、名字集合对齐；`reversed_box` 正确建模为 bool 属性（非张量）；snake_case↔camelCase 为命名规约转换，语义一致 |
| SPEC-ARG-1 | ⚠ | v1 暂缓 | §5.1 参数顺序 | `interface_binding.arg_order` 尚未纳入 schema，待扩展后启用 |
| SPEC-ERROR-1 | ✓ | `[shape_mismatch, dtype_not_supported, null_input]` | §9 异常/数值：非 3 维 / shape_hw[1]≠3 / boxes 坐标维≠4 / batch 不一致 → 报错；dtype 越界 → 报错；h/w=0 → inf/nan（非错误） | 全部报错场景（4 类 shape 错 + 1 类 dtype 错）被 {shape_mismatch, dtype_not_supported} 覆盖，⊇ 关系成立；null_input 为额外超集项；h/w=0 正确归入 extreme_inputs 非错误路径 |
| SPEC-PERF-1 | ⚠ | v1 暂缓 | §4.4 精度容差 / §7.1 性能 | `performance_baseline` 尚未纳入 schema，待扩展后启用（精度容差已由 numerical_tolerance 承接，见下方补充核对） |
| SPEC-RES-1 | ⚠ | v1 暂缓 | §10.2 资源约束（UB≤248KB、workspace、核数动态） | `performance_budget` 尚未纳入 schema；资源约束由 REQUIREMENTS §10.2 / DESIGN 承载 |
| SPEC-FORMULA-1 | ✓ | formula 引用 `shape_hw`(np.take h/w)、`boxes`、`reversed_box` | §4.1 数学公式 `y = boxes / [h,w,h,w]` | formula 引用全部 input name（boxes, shape_hw）+ 属性 reversed_box，字符串包含成立 |
| SPEC-PARADIGM-1 | ✓ | category=`elementwise`；paradigms=`[Elementwise]` | §4.1 主范式：Elementwise（逐 batch 广播除法） | category 必含范式 Elementwise 齐全；REQUIREMENTS 自身即标注主范式为 Elementwise。"广播"指 formula 内除数向量 D↔boxes 的 numpy 右对齐广播（broadcast.kind=numpy 建模），**非两个原始输入张量之间**的广播，故无需追加 Broadcast 修饰范式，建模自洽 |
| SPEC-LIFECYCLE-1 | ✓ | `experimental` | §1 首版 AscendC 重实现；§2 本机为编译/仿真开发机（无物理 NPU，npu-smi/asys 不可用，仅 cannsim） | experimental 与实际成熟度一致：首版跨架构重写、无法上板验证、仅仿真。§4.1 "vfusion 稳定区"指**目标维护目录（归属）**，非当前成熟度声明，二者不冲突 |
| SPEC-INTERFACE-1 | ⚠ | v1 暂缓 | §3/§5/§6 接口绑定（ACLNN + GE IR） | `interface_binding.*` 尚未纳入 schema，待扩展后启用 |

图例：✓=通过 / ⚠=v1 暂缓（schema 未定义字段，不阻塞）/ ❌=失败

**统计**：13 条 | 通过(✓) 7 | v1 暂缓(⚠) 6 | 失败(❌) 0

---

## CP1 六项裁定专项核对（REQUIREMENTS §11）

| 裁定 | 内容 | spec.yaml 承接位置 | 核对 |
|------|------|-------------------|------|
| ① | 保留 `shape_hw[1]==3`，第 3 列占位不计算 | `shape_constraints.global_constraints[1]`（`shape_hw.shape[1]==3`）+ boundary case "shape_hw 第 2 维 != 3 → 报错"；formula 仅取 `np.take(shape_hw,0)`/`(shape_hw,1)`，第 3 元素不参与 | ✓ 忠实 |
| ② | reversed_box 可选、默认 false | `attributes[0]`: `reversed_box`, type=bool, default=false；boundary/extreme case 双 layout 均覆盖 | ✓ 忠实 |
| ③ | 除零不防护，保持 inf/nan | `numerical_stability.required=false`（无 clamp/技术）；extreme_inputs "h 或 w = 0 → 除零不防护，产生 inf/nan"；formula 直接 `boxes / divisor` 无防护分支 | ✓ 忠实 |
| ④ | 坐标顺序 `[y_min, x_min, y_max, x_max]`，偶位/h 奇位/w | formula `d = np.stack([h, w, h, w], axis=-1)`（位置 0/2=h、1/3=w）；inputs[0].description 显式标注坐标序 | ✓ 忠实 |
| ⑤ | 仅 fp16 + fp32（不含 bf16） | `dtype_policy.supported_combinations` 恰 2 行 {fp32→fp32, fp16→fp16}；boundary case "bfloat16 → dtype_not_supported" 反向锁定 | ✓ 忠实 |
| ⑥ | 精度基线 = numpy fp64 高精度参考；容差 fp32 1e-4 / fp16 1e-3 | `numerical_tolerance.per_dtype`（float32 rtol/atol=1e-4，float16 rtol/atol=1e-3，metric=max_relative）；`reference_oracle` framework=numpy + absent=true + fp64 求值说明 | ✓ 忠实 |

---

## 重点核对项（本算子易漏项）结论

1. **dtype 矩阵仅 {fp16→fp16, fp32→fp32}，无 bf16** — ✓（SPEC-DTYPE-1/2 + 裁定 ⑤ + bf16 报错 boundary case 三重锁定）。
2. **reversed_box 可选、默认 false** — ✓（attributes 默认值 + 双 layout case，裁定 ②）。
3. **除零不防护、保持 inf/nan** — ✓（numerical_stability.required=false + extreme case + formula 无防护，裁定 ③）。
4. **坐标顺序 [y_min,x_min,y_max,x_max]、偶位/h 奇位/w** — ✓（formula `[h,w,h,w]`，裁定 ④）。
5. **精度基线 numpy fp64、容差 fp32 1e-4 / fp16 1e-3** — ✓（numerical_tolerance + reference_oracle 说明，裁定 ⑥）。
6. **shape_hw[1]==3 约束保留、第 3 列不计算** — ✓（global_constraints + boundary case + formula 只取 index 0/1，裁定 ①）。
7. **芯片 Ascend 950（950PR/950DT）** — ✓（SPEC-CHIP-1）。
8. **"逐 batch 广播除法"显式除数向量建模忠实性** — ✓：formula 显式 `np.take` 逐 batch 标量化 (h,w) → `np.stack([h,w,h,w])` 构造周期 4 除数 → `expand_dims` 按 layout 摆位（false→(batch,1,4)、true→(batch,4,1)）→ `boxes / divisor` 右对齐广播。数学语义（每 batch 独立 (h,w)、坐标交替除、双 layout）完整保留。stage 5 通过是因 broadcast.kind=numpy 描述的是**除数 D↔boxes**（真实广播关系），而 shape_hw 在 shape.symbolic 中折叠为 `...shapehw` 不透明维——此建模避免校验器错误地把两个原始输入张量做 numpy 广播，**是对语义的忠实抽象而非歪曲**。
9. **lifecycle=experimental 与实际成熟度一致** — ✓：本机无物理 NPU、仅 cannsim 仿真、首版跨架构重实现，标 experimental 合理；"稳定区"是目标目录归属，非成熟度声明。

---

## 非阻塞观察（advisory，不影响状态判定）

- **[OBS-1] shape_hw 折叠维建模的机器可判范围**：`shape_hw.shape[:1]==boxes.shape[:1]`（batch 一致）与 `shape_hw.shape[1]==3` 因 `symbolic: ["...shapehw"]` 折叠，无法在 stage 3 shape_closure 中机器求解，改由 `global_constraints` + boundary_conditions（"boxes.batch != shape_hw.batch → 报错"、"shape_hw 第 2 维 != 3 → 报错"）承载。这是当前校验器 2 输入 numpy 广播能力下的合理取舍，语义未丢失；建议 DESIGN 阶段在 Tiling/InferShape 中显式落实该两项 host 侧校验。
- **[OBS-2] SPEC-PERF-1 / SPEC-RES-1 / SPEC-DAV-1 / SPEC-ARG-1 / SPEC-INTERFACE-1 均为 v1 schema 未定义字段**（`performance_baseline` / `performance_budget` / `dav_macros` / `interface_binding.*`），本轮暂缓。相应真值（DAV_3510、UB≤248KB、ACLNN/GE IR 绑定、参数顺序、性能容差）已在 REQUIREMENTS §2/§5/§6/§10 承载，进入 DESIGN 阶段由设计文档承接，无需写回 spec.yaml。

---

## 问题清单（仅状态=❌时必填）

无 —— 无 ❌ 条款。7 条机器可判条款全 ✓，6 条为 v1 schema 暂缓项（⚠，不阻塞）。

---

**结论**：spec.yaml 与 REQUIREMENTS.md（含 §11 CP1 六项锁定裁定）在全部机器可判条款上一致，L0 数学契约忠实锁定了逐 batch 周期-4 除数广播语义、双 layout、除零不防护、fp16/fp32 dtype 矩阵、numpy fp64 精度基线与 Ascend 950 平台约束。**状态=✅通过**，可自动进入工作流 1.3 方案设计 ‖ 1.4 测试设计。
