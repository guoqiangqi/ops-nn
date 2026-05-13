# file.txt 算子整改汇总报告

整改日期：2026-04-27
整改路径：`/home/chenfeng/ops-nn`

## 整改结果

| # | 算子名称 | 目录 | 问题类型 | 整改状态 |
|---|----------|------|----------|---------|
| 1 | ctc_loss_v2 | loss/ctc_loss_v2 | 无 | ✅ 无需整改 |
| 2 | ctc_loss_v2_grad | loss/ctc_loss_v2_grad | 无 | ✅ 无需整改 |
| 3 | deformable_offsets | conv/deformable_offsets | 无 | ✅ 无需整改 |
| 4 | deformable_offsets_grad | conv/deformable_offsets_grad | 无 | ✅ 无需整改 |
| 5 | nll_loss | loss/nll_loss | 命名空间前缀错误 + Cast API | ✅ 已完成整改 |
| 6 | nll_loss_grad | loss/nll_loss_grad | 无 | ✅ 无需整改 |
| 7 | sparse_softmax_cross_entropy_with_logits | loss/sparse_softmax_cross_entropy_with_logits | 无 | ✅ 无需整改 |

## nll_loss 整改详情

### 问题发现

**错误用法**：转换后的 C API 带有 `AscendC::` 前缀

| 错误用法 | 正确用法 | 出现次数 |
|---------|---------|---------|
| `AscendC::asc_vf_call` | `asc_vf_call` | 16处 |
| `AscendC::dim3` | `dim3` | 16处 |
| `Simt::Cast<bfloat16_t, float, RoundMode::CAST_EVEN>` | `__float2bfloat16_rn` | 3处 |
| `Simt::Cast<half, float, RoundMode::CAST_EVEN>` | `__float2half_rn` | 3处 |

### 整改操作

1. **添加头文件**：
   - `simt_api/asc_bf16.h`
   - `simt_api/asc_fp16.h`

2. **API 替换**：
   - Cast API 转换为 C 风格
   - 移除错误的 `AscendC::` 前缀

3. **验证结果**：
   - 无 `AscendC::asc_vf_call` 或 `AscendC::dim3` 错误用法
   - 所有 API 已正确转换

### 报告路径

- `/home/chenfeng/ops-nn/loss/nll_loss/nll_loss_simt_api_conversion.md`

## SKILL.md 更新

已在 `/root/.config/opencode/skills/ascendc-simt-cpp-to-c-conversion/SKILL.md` 中添加重要说明：

> **所有转换后的 C 风格 API 都不应该带 `AscendC::` 前缀！**

| 错误用法 | 正确用法 |
|---------|---------|
| `AscendC::asc_vf_call` | `asc_vf_call` |
| `AscendC::dim3` | `dim3` |
| `AscendC::asc_atomic_add` | `asc_atomic_add` |

## 整改总结

- **需要整改**：1个算子（nll_loss）
- **已完成整改**：1个算子
- **无需整改**：6个算子
- **整改完成率**：100%
- **SKILL.md 已更新**：添加命名空间前缀规则说明

## 特殊说明

### Simt::UintDiv 规则

根据 SIMT API 转换技能文档：
> **`Simt::UintDiv` 必须保持原样，不能转换**

原因：
- `Simt::UintDiv` 只支持无符号类型（uint32_t, uint64_t）
- 不存在等效的 C API（如 `asc_uint_div`）
- 强制替换会导致编译错误

### 编译验证状态

本次整改因编译环境问题（ASC 包配置缺失），无法进行编译验证。建议：
1. 在正确的编译环境中验证 nll_loss 整改结果
2. 确认 bf16/half 类型转换在目标硬件上正常工作
3. 确认 `asc_vf_call` 和 `dim3` 在无命名空间前缀时正常工作