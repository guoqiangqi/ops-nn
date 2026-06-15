# ApplyFtrl 穿刺汇总（PROBE_SUMMARY）

> 判定口径：编译通过 + 真实 NPU 运行 + 三输出比对达标（按 spec 容差）。运行环境必须 = NPU（非 Mock）。

## 迭代一穿刺结果

| 任务 | TilingKey (dtype,PAD_TAIL,HAS_L1) | 状态 | 运行环境 | 重试次数 |
|------|-----------------------------------|------|----------|----------|
| apply_ftrl_fp16_pad_l1 | (FLOAT16, 1, 1) | ✅ 通过 | NPU (910B3) | 0 |
| apply_ftrl_fp16_align_nol1 | (FLOAT16, 0, 0) | ✅ 通过 | NPU (910B3) | 0 |
| apply_ftrl_fp16_empty | (FLOAT16, 0, 1) 空Tensor | ✅ 通过 | NPU (910B3) | 0 |

**迭代一穿刺成功率：3/3 = 100%**

### 关键发现（须并入迭代二整合主线 + 同步更正 DESIGN §3.8）
1. **DataCopyPad 256B pad 不可行**（穿刺1、穿刺3 共同定位）：`DataCopyPad` 的 `rightPadding` 上限为单个 32B block（fp16 ≤15~16 元素），跨多 block 直接 pad 到 256B 触发 **507035 向量核异常**。
   - **修正方案（已 NPU 验证）**：两级对齐 —— DMA 尾块 `DataCopyPad` 仅补到 32B（rightPad≤15）+ 在 fp32 域用 `Duplicate` 把缺口 [32B, 256B) 填安全值（accum=1.0 防 Ln(0)，其余 0.0）。
   - apply_proximal_adagrad 同族模板存在同源潜在缺陷，整合时一并修正。
2. **CompareScalar/Select count 须 256B 对齐**（API 强约束，已确认）—— 与 DESIGN MED-2 一致。
3. **MERE/MARE 指标对 golden 近零元素脆弱**（大 N 下 var/linear 偶发飙升，已证为指标/数据特性非 kernel 缺陷）—— 建议 ST/UT 规避近零 golden 或对近零值用绝对容差。
4. **HAS_L1=0 快路** `var=-linear_t/quadratic` 与通用路径(l1=0) golden 逐元素完全一致（max|Δ|=0）—— 可安全静态裁剪。

## 迭代二穿刺结果（验证迭代三任务）

> 均直接运行主线 op_kernel/apply_ftrl.h（与正式构建同一计算源码），真实 NPU 三输出比对。

| 任务 | TilingKey / 场景 | 状态 | 运行环境 | 重试次数 |
|------|------------------|------|----------|----------|
| apply_ftrl_fp32_direct | (FLOAT, {0,1}, 1) fp32 直算 ReinterpretCast | ✅ 通过 (8/8) | NPU (910B3) | 0 |
| apply_ftrl_bf16_scalar_cast | (BF16, {0,1}, 1) 标量借道 Cast | ✅ 通过 (9/9) | NPU (910B3) | 0 |
| apply_ftrl_scalar_broadcast | (FLOAT16,0,1) scalar 0-D vs [1] | ✅ 通过 (8/8) | NPU (910B3) | 0 |
| apply_ftrl_singularity | (FLOAT,0,1) 幂/除零/NaN 奇点 | ✅ 通过 (3/3) | NPU (910B3) | 0 |

**迭代二穿刺成功率：4/4 = 100%**

### 迭代二关键结论
1. **fp32 直算**：ReinterpretCast IN→fp32 + 双缓冲 + fp32 两级尾块对齐（DMA 块=8 元素/32B）；UB 最紧 170KB≤184KB 硬件确认（余 14KB）；容差 1.22e-4 全过（accum 近 bit-exact）。
2. **bf16 标量借道 Cast**（DESIGN §3.5）：lr/l1/l2/lr_power 经 DataCopyPad→LocalTensor<bf16>→Vector Cast→fp32 借道，真实 NPU 编译+运行通过，未被 bisheng "bf16 scalar cast" 阻断，三输出达 bf16 ulp（容差 7.81e-3，裕量~20×）。
3. **scalar 0-D vs [1]**：两形态 GM 载荷相同（1 元素），host 仅解析张量端口、kernel GetValue(0) 广播；12/12 输出逐字节一致 → 迭代三只需一份标量逻辑。
4. **奇点行为**：accum_new=0&lr_power>0 / lr=0 / grad-NaN 下不崩溃，Inf/NaN 位置（含 ±Inf 符号位）与 IEEE golden 逐元素一致，符合 TF/canndev 原生语义与"算子内不校验"契约。
5. **精度判定口径（重要，迭代三 ST/UT 须采用）**：纯 MERE/MARE 对 golden 近零元素（|g|<1e-2）过罚（fp16 ULP 级绝对误差被相对放大）。权威判定改用 **spec 组合 rtol+atol**（近零元素走绝对容差 atol=对应 dtype threshold，bf16 atol 按刻度放大 ~2e-2），已在多个穿刺验证 nz_fail=0。
