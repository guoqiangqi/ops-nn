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
