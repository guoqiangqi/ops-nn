# 精度诊断报告: SwigluMxQuant (Fix 4 — FP8 output byte interleaving)

## 错误类型
精度错误 — FP8 输出字节交错排列（Interleave 在 FP8 路径误用）

## failure_origin
implementation_error

## 精度测试结果
- 失败 dtype: FP8 E4M3FN、FP8 E5M2（所有 FP8 路径）
- FP4 路径: PASS
- 错误表现: actual 偶数位字节与 golden 几乎完全匹配，奇数位是另一组值
- 量化数值本身正确，仅字节排列顺序错误

## 根因分析

### 原因
在 `swiglu_mx_quant_mxquant_tailaxis_vf.h` Pass 2 ComputeData 中，`Interleave(vdExp0, vdExp1, vdExp0, vdExp1)` 被放在 FP4/FP8 `if constexpr` 分支之前，对两个路径都生效。

**数据流分析**：
1. `DIST_DINTLV_B16` 加载 256 个 BF16 元素，de-interleave 成 vdExp0（偶数元素 0,2,4,...）和 vdExp1（奇数元素 1,3,5,...）
2. 乘以 halfScale（正确，在 de-interleaved 空间操作不影响结果）
3. **问题行**: `Interleave(vdExp0, vdExp1, vdExp0, vdExp1)` 把 even/odd 混回去
4. FP8 4-layout Cast 模式的设计意图：
   - vdExp0（应为偶数元素）→ BF16→FP32 ZERO/ONE → FP8 at positions 0, 2
   - vdExp1（应为奇数元素）→ BF16→FP32 ZERO/ONE → FP8 at positions 1, 3
   - 4 个字节位置 (0,1,2,3) Add 合并后 DIST_NORM_B8 写出，自动重建正确顺序

步骤 3 的 Interleave 导致 vdExp0/vdExp1 不再是纯 even/odd 分离的数据，4-layout Cast 的映射失效，产生"偶数字节匹配、奇数字节不匹配"的交错输出。

**FP4 路径**使用 `DIST_PACK4_B32` 写出，该 Store 模式期望数据已按原始顺序排列，因此需要 Interleave。FP4 正确。

**参考实现验证**：`DynamicMxQuantTailAxisFP8::ComputeData`（dynamic_mx_quant_tail_axis_fp8.h 第 491-512 行）在 FP8 路径中不调用 Interleave，直接对 de-interleaved 的 vdExp0/vdExp1 执行 4-layout Cast。

### 涉及文件
- `swiglu_mx_quant_mxquant_tailaxis_vf.h:213` — Interleave 在 FP4/FP8 公共路径调用（应仅在 FP4 内）

### 参考
- `dynamic_mx_quant_tail_axis_fp8.h:491-512` — ComputeData BF16 分支，无 Interleave

## 已执行修复

### 修改 1: op_kernel/arch35/swiglu_mx_quant_mxquant_tailaxis_vf.h
**原因**: Interleave 仅 FP4 路径需要；FP8 的 4-layout Cast 模式自行处理 de-interleaved→sequential 映射

```diff
-            // Interleave back to original element order
-            AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
-
-            if constexpr (isFp4) {
+            if constexpr (isFp4) {
+                // Interleave back to original element order (only needed for FP4 path,
+                // which uses DIST_PACK4_B32 store that expects sequential data).
+                // FP8 path uses 4-layout Cast (ZERO/ONE/TWO/THREE) which reconstructs
+                // the correct byte order from de-interleaved vdExp0/vdExp1 directly.
+                AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
```

## 验证建议
- 重新编译: `bash build.sh --pkg --soc=ascend950 --ops=swiglu_mx_quant -j16`
- 重新执行精度测试，重点验证:
  - FP8 E4M3FN（dstType=40）: 字节顺序应与 golden 完全匹配
  - FP8 E5M2（dstType=41）: 字节顺序应与 golden 完全匹配
  - FP4 E2M1/E1M2（dstType=35/36）: 确认不受影响（Interleave 仍在 FP4 分支内执行）

## 预防建议
- FP8 的 4-layout Cast（ZERO/ONE/TWO/THREE）+ Add + DIST_NORM_B8 是一种特殊的 Pack-Store 模式，内置了 de-interleave→sequential 的映射，使用时不应在上游调用 Interleave
- 当 FP4 和 FP8 共享前置逻辑但使用不同 Store 模式时，注意不同 Store 模式对输入数据排列的要求不同，需在各自分支内分别处理数据排列
