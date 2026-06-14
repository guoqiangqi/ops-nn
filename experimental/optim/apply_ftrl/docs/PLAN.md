# ApplyFtrl 迭代执行计划（ascend910b）

> 配套 `DESIGN.md`。Elementwise 单一 tiling 策略已裁剪：迭代一穿刺聚焦 **TilingKey 分支
> (PAD_TAIL on/off × HAS_L1 on/off) × 代表 dtype(fp16)**，规模可控；**不**按 reduction/sort 多策略铺开。
> TilingKey 模板键 = `D_T_VAR` × `PAD_TAIL` × `HAS_L1`（见 DESIGN §3.1）。

## 迭代一穿刺列表

> 单 dtype = **fp16**（算子主 dtype；fp32/bf16 留迭代三）。Memory Strategy 统一 = DataCopyPad（GM↔UB，对齐容忍）
> + 内部 fp32 计算（fp16 入口 Cast→fp32、末尾 Cast→fp16）+ IN/OUT 双缓冲(depth2) + UB chunk(≤2048)。
> 验证骨架：registry-invoke 签名 + 模板键分发 + 三输出原地写回 ABI + `_pow` 分解 + sign/gate。

| 任务类型 | task_name | TilingKey（dtype,PAD_TAIL,HAS_L1） | Dtype | Memory Strategy |
|---------|-----------|-----------------------------------|-------|-----------------|
| 主线 | apply_ftrl_fp16_align_l1 | (FLOAT16, 0, 1) | FLOAT16 | DataCopyPad + fp32内算 + 双缓冲 + chunk≤2048；完整 sign+软阈值+gate（对齐尾块） |
| 穿刺1 | apply_ftrl_fp16_pad_l1 | (FLOAT16, 1, 1) | FLOAT16 | 同主线，**非对齐尾块**（验证 DataCopyPad tail + pad 1.0 稳定性，accum pad 防 Ln(0)） |
| 穿刺2 | apply_ftrl_fp16_align_nol1 | (FLOAT16, 0, 0) | FLOAT16 | 同主线，**HAS_L1=0 快路**（静态裁掉 sign+gate，`var=-linear_t/quadratic`） |
| 穿刺3 | apply_ftrl_fp16_empty | (FLOAT16, 0, 1) | FLOAT16 | **空 Tensor / 0 元素**：tiling 短路(blockFactor=ubFactor=0, SetBlockDim(1))，kernel Process() 直接返回，不写越界 |

**并行要求**：主线 + 穿刺1 + 穿刺2 + 穿刺3 必须同一次响应发起。

> 穿刺设计意图：
> - 主线验证**完整算法链**（accum_new → `_pow` → linear_t → quadratic → sign → gate → 三输出原地写回）；
> - 穿刺1 验证 **PAD_TAIL=1** 尾块 padding 稳定性（幂奇点护栏）；
> - 穿刺2 验证 **HAS_L1=0** 模板键的静态裁剪正确（fast path 与通用路径数值一致）；
> - 穿刺3 验证 **空 Tensor 边界**（spec boundary「空 Tensor 直通」）。

## 迭代二整合目标

整合迭代一穿刺：在 **fp16** 上打通全部 TilingKey 组合 `(FLOAT16, {0,1}, {0,1})` 共 4 组，形成统一 kernel 类
`ApplyFtrl<T, PAD_TAIL, HAS_L1>` + 统一 tiling（多核均分 + UB chunk + `ASCENDC_TPL_SEL_PARAM`）。
预埋（编译可实例化、暂以 fp16 主验）fp32 / bf16 的 `D_T_VAR` 分支与标量借道 Cast 路径。
目标：单 dtype(fp16) 下 TilingKey 分支 100% 覆盖 + UT(host tiling 分支 + kernel CPU 孪生) 通过。

## 迭代二穿刺列表

> 验证迭代三任务（多 dtype + 边界 + 奇点），列定义按 Elementwise 特性裁剪。

| 任务类型 | 验证目标 | TilingKey（dtype,PAD,L1） | Memory Strategy | 说明 |
|---------|---------|--------------------------|-----------------|------|
| 穿刺1 | **fp32 直算路径** | (FLOAT, 0/1, 1) | ReinterpretCast IN→fp32（无独立源 buffer）+ 双缓冲 | 验证 fp32 路径 UB 预算（最紧 162KB ≤184KB）+ 数值（容差 1.22e-4） |
| 穿刺2 | **bf16 + 标量借道 Cast** | (BF16, 0/1, 1) | 入口 Cast→fp32 + 标量 LocalTensor+Vector Cast 借道（规避 bisheng bf16 scalar cast）+ 末尾 Cast→bf16 | 验证 §3.5 bf16 标量借道；容差 7.81e-3 |
| 穿刺3 | **scalar 0-D vs 1-D 广播** | (FLOAT16, 0, 1) | lr/l1/l2/lr_power 分别取 0-D 与 [1]，均按 1 元素读取 | 验证 spec boundary「0-D 标量」「1 元素 1-D 标量」 |
| 穿刺4 | **幂/除零奇点行为** | (FLOAT, 0, 1) | 构造 accum_new=0&lr_power>0 / lr=0 / grad含NaN | 验证 spec extreme_inputs：产 Inf/NaN 且与 TF 一致（调用方规避，算子不校验） |

## 迭代三全覆盖目标

> 整合迭代二穿刺结果 → 全功能覆盖。

| 覆盖维度 | 内容 | 说明 |
|---------|------|------|
| 全 dtype | FLOAT16 / FLOAT / BF16 | 各 dtype × `PAD_TAIL{0,1}` × `HAS_L1{0,1}`（3×2×2=12 TilingKey 组合全实例化） |
| 边界 case | 空 Tensor(0 元素) / 标量 0-D / 标量 1 元素 1-D / shape 不一致(报错) / dtype 不一致或非{bf16,fp16,fp32}(报错) | 对应 spec `boundary_conditions` 5 条 |
| 极端输入 | grad 含 NaN(传播) / accum_new=0&lr_power>0(产 NaN) / lr=0(产 NaN) | 对应 spec `extreme_inputs` 3 条；行为与 TF 原生一致 |
| 广播用例 | lr/l1/l2/lr_power 标量广播到张量 shape（0-D 与 1 元素 1-D 两形态） | spec `broadcast.kind=numpy`（仅 scalar 广播） |
| invariant | accum 输出 ≥ 0（前置 accum≥0 ⇒ accum_new=accum+g²≥0） | spec `invariants.accum_out_nonneg` |
| 精度 | fp16 MERE<9.77e-4 / bf16<7.81e-3 / fp32<1.22e-4（MARE<10×） | spec `numerical_tolerance.per_dtype`（社区单标杆，CPU golden 按公式 fp64/fp32 实现） |
| 原地更新 ABI | var→var_out；accum/linear→input ref 原地写回 | 三输出均参与精度比对 |

## 穿刺结果判定

| 状态 | 处理 |
|------|------|
| ✅ 成功 | 复用代码（并入统一 kernel 类 / tiling） |
| ⚠️ 部分成功 | 参考逻辑（保留思路，修正后并入下一迭代） |
| ❌ 失败 | 下一迭代重做（隔离失败穿刺，不阻断其余穿刺合入） |

> 判定口径：穿刺以 **UT（CPU 孪生 `ICPU_RUN_KF` + host tiling 分支）** 跑通为成功最低线；
> 数值正确性以对应 dtype 的 spec 容差判定；ABI 正确性以三输出（var/accum/linear）均原地更新且与 CPU golden 一致判定。
