# SoftplusV2 穿刺汇总报告

## 迭代一穿刺结果

| 穿刺任务 | TilingKey | 状态 | 通过率 | 说明 |
|---------|-----------|------|-------|------|
| fp16_cast_probe | TilingKey_1 (FP16提升FP32) | ⚠️部分成功 | 99.7% | 256个连续零输出(穿刺工程寻址问题) |
| bf16_cast_probe | TilingKey_2 (BF16提升FP32) | ✅成功 | 100% | 精度达标 (max_diff=1.55e-02, atol/rtol=0.004) |

## 关键发现（影响主线代码）

1. **Compare 不支持标量参数**：必须用 `Duplicate` 将 threshold 填入 tensor，再用两 tensor 版本 Compare
2. **Select<bfloat16_t> 不可用**：dav_c220 底层 vsel 仅支持 half/float，bf16 必须在 fp32 空间做 Select
3. **二次 Cast 方案**：Duplicate threshold 覆盖 castBuf 后，从 inQueue 重新 Cast 恢复原始 fp32 x
4. **精度标准**：bf16 使用 atol/rtol=0.004 (data-flow.md 标准)

## 主线代码需落实

- [ ] Kernel Compute 函数中使用 Duplicate + Compare（两tensor版本）
- [ ] FP16/BF16 路径使用二次 Cast 方案（Select 在 fp32 空间完成）
- [ ] 注意 DataCopyPad 边界对齐
