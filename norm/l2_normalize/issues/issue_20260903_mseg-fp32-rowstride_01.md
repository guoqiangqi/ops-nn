# Issue: MULTI_SEG 内段行距 fp16 粒度硬编码导致 fp32 非对齐列错位（迭代二 ST 发现）

## 基本信息

| 项目 | 内容 |
|------|------|
| **日期** | 2026-09-03 |
| **发现来源** | l2_normalize 迭代二 B 轨道 ST kernel 级直调（tests/st/direct_invoke，MULTI_SEG fp32 用例 `l2_normalize_L0_tk_mseg_2x3x4_ax02_fp32`，cannsim） |
| **等级** | 高（fp32 双 binary 变体下 MULTI_SEG/ARA 内段非 16 倍数列宽必然精度错误；fp16 不受影响） |
| **状态** | **已修复并验证**：probe kernel `MsXRowStride<T>` dtype 感知化（本 issue，ST 侧修复）；主线整合版（迭代二 a1_main）经核实已采用等价的 `xNumBlock` dtype 感知行距（`l2_normalize_regbase_multi_seg.h:111/150/284/353/464/508`），两侧实现一致 |

## 问题描述

`probe_multi_seg/op_kernel/l2_normalize_multi_seg_kernel.asc` 的内段（AR block / ARA tile）行距按
**fp16 粒度硬编码**：

```cpp
uint64_t rowStrideX = MsAlignUp(colC, (uint64_t)HALF_NUM_BLOCK);  // 恒按 16 元素对齐
```

而 `CopyInTile`/`CopyOutTile` 的 `DataCopyPad(rightPadding=true)` 目的侧行距实际为
**ceil(cols × es, 32B) / es**（按 dtype 的 32B 块对齐）：

- fp16（es=2）：`AlignUp(cols, 16)` 元素 —— 与硬编码一致，**无缺陷**（穿刺 9 用例全部验证于 fp16）；
- fp32（es=4）：实际行距 `AlignUp(cols, 8)` 元素 —— 当 `cols` 非 16 倍数时与硬编码的
  `AlignUp(cols, 16)` 不一致 → kernel 计算读取（`MsLoadAndCast`）与写回（`MsStoreY`）使用错误行距，
  与 `CopyOutTile` 的 32B 口径源读取错位。

### 复现证据（cannsim，主线整合前 probe kernel）

| shape | axis | dtype | 结果 |
|---|---|---|---|
| (2,3,4) | (0,2) | float32 | **FAIL**（ratio=0.667，maxAbs=5.85e-01；j=1 行输出全零 = 除以错误分母） |
| (2,3,8) | (0,2) | float32 | **FAIL**（同型错位） |
| (2,3,16) | (0,2) | float32 | PASS（cols=16 倍数时两种口径巧合一致） |
| (2,3,4) | (0,2) | float16 | PASS（fp16 口径恒一致） |
| (2,3,4,5) | (1,3) | float32 | **FAIL**（innerCols=5 非 16 倍数） |

## 根因

穿刺 kernel 以 fp16 单 dtype 撰写（迭代一 scope），行距粒度直接引用 `HALF_NUM_BLOCK`（16）而未随
dtype 模板参数化；`xRowStrideMax_`（InitBuffer 容量推导）与 4 处内段 `rowStrideX` 同病。fp32 双
binary 变体（binary.json `L2Normalize_float32`）路径在迭代二才启用，该缺陷由迭代二 ST 的
「fp32 用例至少各路由 1 条」验收项首次暴露。

## 解决方案（已验证）

行距按 dtype 的 32B 块粒度推导（新增 helper，替换 5 处硬编码）：

```cpp
// 行距 = ceil(cols*es, 32B)/es：fp16 = 16 元素粒度（与原实现逐值等价），fp32 = 8 元素粒度
template <typename T>
__aicore__ inline uint64_t MsXRowStride(uint64_t cols)
{
    return MsAlignUp(cols * sizeof(T), 32UL) / sizeof(T);
}
```

**fp16 等价性证明**：`AlignUp(c×2, 32)/2 = ceil(c/16)×16 = AlignUp(c, 16)` —— fp16 行为逐值不变，
迭代一穿刺 9 用例的验证证据保持有效。

### 修复后验证（cannsim）

| shape | axis | dtype | 结果 |
|---|---|---|---|
| (2,3,4) / (2,3,8) / (2,3,16) | (0,2) | float32 | 全部 PASS（maxAbs ≤ 5.84e-08） |
| (2,3,4) | (0,2) | float16 | PASS（maxAbs 2.25e-04，与修复前一致） |
| (2,3,4,5) | (1,3) | fp16 / fp32 | 双 dtype PASS |
| (2,3,10,2048) / (2,)*8×[1,3,5,7] | — | float16 | PASS（穿刺原 9 用例形态回归） |

主线整合版（`op_kernel/arch35/l2_normalize_regbase_multi_seg.h`）已独立采用等价方案
（`xNumBlock = IsSameType<T_X, float> ? FP32_BLOCK : HALF_NUM_BLOCK`），与本修复数学一致
（`AlignUp(c×4,32)/4 = AlignUp(c,8) = AlignUp(c, FP32_BLOCK)`）；ST 直调 harness 已切换为零拷贝引用
主线 kernel（`tests/st/direct_invoke`），主线侧 fp32 MULTI_SEG 用例在统一 harness 下复测 PASS。

## 对主线/后续的要求

1. **无主线整改项**（整合版已正确）；本 issue 作为 ST 独立发现 + probe/主线一致性对齐记录；
2. ARA_STRIDED 主线 kernel 的 `alignedCols` 已 dtype 感知（`numBlock` 分支），同类问题不存在；
3. 后续若从 probe 目录二次搬运代码（而非主线），必须携带本修复——probe 与主线现于一处不一致即报警。

## 关联

- 发现载体：`tests/st/direct_invoke/op_host/l2n_st_mseg.asc`（probe 版 harness，后被主线零拷贝 harness 取代）+ `scripts/run_st_kernel_level.py`
- 主线等价实现：`op_kernel/arch35/l2_normalize_regbase_multi_seg.h:111-113`（xNumBlock）
- 同族先例：`issue_20260903_multi-seg-acc-alignment_01.md`（累加器 32B 对齐——本 issue 同为 32B 粒度约束的漏网侧）
