# Issue: ComputeReduceBufSize 实现公式与 DESIGN §3.9 及自身注释不一致（保守方向偏差）

## 基本信息

| 项目 | 内容 |
|------|------|
| **日期** | 2026-09-03 |
| **发现来源** | l2_normalize 迭代一 UT 开发（AR_FULLLOAD 全载阈值推导交叉验证时发现） |
| **等级** | 低（正确性安全——预留只多不少；但造成窄边界带的路由与设计演算不一致，且代码与自身注释矛盾） |
| **状态** | **已闭环（2026-09-03，迭代二 A1-Main 整合，处置建议方案 1「对齐设计公式」）**：host `ComputeReduceBufSize` 改为 `CeilDiv(repeats, 8) * 8 * 4`，与 DESIGN §3.9、代码注释、kernel 侧 `L2NormalizeRegbase::ComputeReduceBufSize`（l2_normalize_regbase_common.h）三方一致；rSize=12032 边界带按设计不等式回到 AR_FULLLOAD 判定；op_host tiling UT 复跑 47/47 无回归（既有标定点全部不受影响，与 issue 预判一致） |

## 问题描述

`op_host/arch35/l2_normalize_tiling.cpp:251-256` 的 `ComputeReduceBufSize`：

```cpp
// 注释（与 DESIGN.md §3.9 一致）：
// repeats = ceil(len / 64); bytes = ceil(repeats / 8) * 8 * 4; floor 4096.
static int64_t ComputeReduceBufSize(int64_t rLengthAlign)
{
    int64_t repeats = CeilDiv(rLengthAlign, VL_FP32);
    int64_t tmpBufSize = CeilAlign(repeats, static_cast<int64_t>(8)) * 8 * FLOAT_BYTE;  // ← 与注释不符
    return std::max(tmpBufSize, REDUCE_TMPBUF_MIN);
}
```

- **实现**：`CeilAlign(repeats, 8) * 8 * 4` = 把 repeats 向上对齐到 8 的倍数再 ×32B
  （例：repeats=180 → 184×32 = **5888B**）
- **设计（DESIGN.md §3.9 / 注释 / ascendc-tiling-design reduction/tiling-fields.md 权威公式）**：
  `ceil(repeats / 8) * 8 * 4` = repeats 个 fp32 按 32B 块对齐
  （例：repeats=180 → 23×32 = **736B**，floor 4096 生效）

两者在 repeats > 128（即 U·B > 8192 元素）时分叉，实现比设计大最多约 8 倍。

## 影响分析

1. **正确性：安全**。实现预留 ≥ 设计要求；且本算子 AR_FULLLOAD 选定的调用形态
   （`ReduceSum<float, Pattern::Reduce::AR, true>` + colsAlign2VL 128 元素对齐 → B×4%32==0）在
   3510 实现里 `isReuseSource=true` 分支不触碰 tmpAddr（addr=srcAddr，见
   `reduce_common_ar_reuse_align_3510_impl.h:302` 附近），物理需求为 0，两侧公式均安全。
2. **行为偏差（可观察）**：在 U·B ∈ (8192, ~12288] 的窄边界带，全载阈值判定比设计更保守。
   具体例子（fp32、UB=248KB、UB_RESERVED=8KB）：
   - rSize=12032（[2,12032] axis=[1]）：DESIGN §3.10 不等式 U=1 可行 → 设计判 AR_FULLLOAD；
     实现侧 `ComputeReduceBufSize(12032)=6144` → U=1 越界 → 实际路由 **AR_SPLIT_D**。
   - rSize=768 的 ubFactorN：实现 15、设计演算 15（该点恰好一致）；rSize=1（colsAlign2VL=128）
     的 ubFactorN：实现 93、设计 94。
   - 多数标定点（R=1024/4096/11904/12288、fp16 R=1024/4096）两侧一致，故迭代一 UT 在标定点
     全部通过；UT 对非一致点只做「预算内」断言、不做极大性断言，避免把实现偏差固化为契约。
3. **性能**：ubFactorN 偶尔比设计小 1（行批次略小），或更早落到 SPLIT_D；影响可忽略。

## 处置建议（供设计评审选择其一）

1. **对齐设计公式**（推荐）：把实现改为 `CeilDiv(repeats, 8) * 8 * 4`，与 DESIGN §3.9、注释、
   tiling-fields.md 权威公式一致；同步在 UT 补 rSize=12032 边界用例（期望 AR_FULLLOAD U=1）。
2. **采纳保守公式**：若评审认为应对抗未来 API 内部变化（tmpBuf 需求上行）而保留 8 倍余量，
   则需修订 DESIGN.md §3.9/§3.10 公式与数值演算、以及代码注释，使三者自洽；UT 维持现状。

## 关联

- 迭代一 UT 报告：`tests/reports/ut_iter1_op_host_tiling_summary.md`（遗留与说明第 3 条）
- UT 中设计公式独立复刻：`tests/ut/op_host/arch35/test_l2_normalize_tiling.cpp` 的
  `ComputeReduceBufSizeDesign` / `ArFullLoadBytesDesign`
