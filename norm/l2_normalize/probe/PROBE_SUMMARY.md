# PROBE_SUMMARY — l2_normalize 迭代一穿刺汇总

> 生成时间：2026-09-02（Wave 1 完成后由主 Agent 汇总）
> 运行环境说明：实机 Ascend950PR_9579 当前 NPU Alarm（8C4BA00C，容器内不可 reset），
> 4 项穿刺均以 cannsim 仿真（camodel）运行验证，未冒充 NPU 实测；NPU 实测待设备恢复后在联调阶段补跑。

| 任务 | 状态 | 重试次数 |
|------|------|----------|
| probe_elewise | ✅ | 0 |
| probe_ar_split_d | ✅ | 0 |
| probe_ara_strided | ✅ | 0 |
| probe_multi_seg | ✅ | 0 |

## 结果明细

| 任务 | TilingKey | 验证方式 | 精度结果 | 关键结论 |
|------|-----------|----------|----------|----------|
| probe_elewise | ELEWISE(1000) | cannsim 3 case | matched_ratio=1.0、max_abs_error=0.0（bitwise 级） | 空 axis 逐元素 VF 链 + FP16 Cast 组件 + 多 tile 流水成立；UB 公式精确贴合 |
| probe_ar_split_d | AR_SPLIT_D(7010) | cannsim 4 case | matched_ratio=1.0、max_abs_error≤7.63e-6 | 两遍扫描 + 行累加器 + 跨 chunk 累加正确；公式顺序经 eps=1e6 数值判别验证 |
| probe_ara_strided | ARA_STRIDED(7020) | cannsim 5 case | matched_ratio=1.0、max_abs_error≤1.22e-4 | RA 列向归约 + rChunk 两步推导 + repeat≤255 成立；分载跨批 Add 验证 |
| probe_multi_seg | MULTI_SEG(7030) | cannsim 9 case × 2 轮 | matched_ratio=1.0、max_abs_error≤2.44e-4、bitwise 一致 | 嵌套展开 + 段间累加器成立；发现 DAV_3510 累加器 32B 对齐硬约束（见 issue_20260903_multi-seg-acc-alignment_01.md，迭代二整合必须采纳） |

## 迭代二整合必读

1. CANN 9.2.0 相对 9.1.0 的 4 处 API 差异（RoundMode 命名空间、__gm__ 形参、KERNEL_TASK_TYPE_DEFAULT、uint16_t 循环归纳）——各穿刺 RESULT.md 已记录适配方案。
2. MULTI_SEG 累加器 32B 对齐约束与 tiling 求解次序——issue_20260903_multi-seg-acc-alignment_01.md。
3. AR_SPLIT_D 的结构等价偏离（Pass2 现算 Maxs→Sqrt 替代 Pass1 末尾写回）——probe_ar_split_d/RESULT.md「关键发现与偏差记录」。
