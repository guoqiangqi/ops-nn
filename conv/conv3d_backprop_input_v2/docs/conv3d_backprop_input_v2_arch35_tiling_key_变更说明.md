# conv3d_backprop_input_v2 arch35 模板简化 tilingKey 变更说明

## 1. 变更概述

本次提交对 `conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h` 进行了模板参数简化：

1. **删除模板参数** `groupConvMode` 与 `isBasicBlockTiling`。
2. **删除枚举值** `TPL_TRANSPOSE_ONLY`（loadB2Condition = 3）。
3. **删除 3 个模板组合**（低频 ORIGIN / TRANSPOSE_ONLY 场景），模板总数由 16 个降为 13 个。

## 2. tilingKey 编码规则变化

| 版本 | 参数 | 位布局 |
|---|---|---|
| 旧（5 参） | `GET_TPL_TILING_KEY(loadB2, split, groupMode, basicBlock, loadB1)` | `loadB2(bit0-7) | split<<8 | groupMode<<16 | basicBlock<<24 | loadB1<<25` |
| 新（3 参） | `GET_TPL_TILING_KEY(loadB2, split, loadB1)` | `loadB2(bit0-7) | split<<8 | loadB1<<16` |

> 因去掉 `groupConvMode`（原 bit16-23）与 `isBasicBlockTiling`（原 bit24）两个位段，`loadB1Condition` 由 bit25 前移到 bit16，所有保留模板的 tilingKey 均变小。

## 3. 枚举值定义

```cpp
// loadB2Condition
#define TPL_NO_TRANSPOSE_NO_REVERSE 0
#define TPL_TRANSPOSE_AND_REVERSE 1
#define TPL_REVERSE_ONLY 2
// #define TPL_TRANSPOSE_ONLY 3        // 已删除

// kernelSplitMode
#define TPL_NO_SPLIT_KERNEL 0
#define TPL_SPLIT_KERNEL_HW 1
#define TPL_SPLIT_KERNEL_H 2

// loadB1Condition
#define TPL_GM_TO_L1 0
#define TPL_VEC_TO_L1_C04 1
#define TPL_GM_TO_L1_NO_HK 2
#define TPL_GM_TO_L1_NO_HK_WK 3
#define TPL_SMALL_KERNEL 4
#define TPL_POLYPHASE 5

// groupConvMode（已删除）
// #define TPL_GROUP_MODE_ORIGIN 0
// #define TPL_GROUP_MODE_ENLARGE 1
```

## 4. 模板 tilingKey 变更汇总（十进制）

| # | loadB2 | split | groupMode | basicBlock | loadB1 | 旧 tilingKey | 新 tilingKey | 状态 |
|---|---|---|---|---|---|---|---|---|
| 1 | REVERSE_ONLY(2) | NO_SPLIT | ENLARGE | 1 | GM_TO_L1 | 16842754 | 2 | 保留（合并） |
| 2 | NO_TRANSPOSE_NO_REVERSE(0) | NO_SPLIT | ENLARGE | 1 | GM_TO_L1 | 16842752 | 0 | 保留（合并） |
| 3 | TRANSPOSE_AND_REVERSE(1) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1 | 16777217 | 1 | 保留 |
| 4 | REVERSE_ONLY(2) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1 | 16777218 | — | **删除** |
| 5 | TRANSPOSE_ONLY(3) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1 | 16777219 | — | **删除** |
| 6 | REVERSE_ONLY(2) | SPLIT_HW | ORIGIN | 1 | GM_TO_L1 | 16777474 | 258 | 保留 |
| 7 | REVERSE_ONLY(2) | SPLIT_H | ORIGIN | 1 | GM_TO_L1 | 16777730 | 514 | 保留 |
| 8 | NO_TRANSPOSE_NO_REVERSE(0) | NO_SPLIT | ORIGIN | 1 | VEC_TO_L1_C04 | 50331648 | 65536 | 保留 |
| 9 | NO_TRANSPOSE_NO_REVERSE(0) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1 | 16777216 | — | **删除** |
| 10 | TRANSPOSE_AND_REVERSE(1) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1_NO_HK | 83886081 | 131073 | 保留 |
| 11 | REVERSE_ONLY(2) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1_NO_HK | 83886082 | 131074 | 保留 |
| 12 | TRANSPOSE_AND_REVERSE(1) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1_NO_HK_WK | 117440513 | 196609 | 保留 |
| 13 | REVERSE_ONLY(2) | NO_SPLIT | ORIGIN | 1 | GM_TO_L1_NO_HK_WK | 117440514 | 196610 | 保留 |
| 14 | REVERSE_ONLY(2) | NO_SPLIT | ORIGIN | 1 | SMALL_KERNEL | 150994946 | 262146 | 保留 |
| 15 | NO_TRANSPOSE_NO_REVERSE(0) | NO_SPLIT | ORIGIN | 1 | SMALL_KERNEL | 150994944 | 262144 | 保留 |
| 16 | TRANSPOSE_AND_REVERSE(1) | NO_SPLIT | ORIGIN | 1 | POLYPHASE | 184549377 | 327681 | 保留 |

## 5. 删除的 3 个模板

| 模板参数组合 | 旧 tilingKey |
|---|---|
| REVERSE_ONLY / NO_SPLIT / ORIGIN / basicBlock / GM_TO_L1 | 16777218 |
| TRANSPOSE_ONLY / NO_SPLIT / ORIGIN / basicBlock / GM_TO_L1 | 16777219 |
| NO_TRANSPOSE_NO_REVERSE / NO_SPLIT / ORIGIN / basicBlock / GM_TO_L1 | 16777216 |

## 6. 模板合并情况

- 旧 #1（REVERSE_ONLY + ENLARGE）与旧 #4（REVERSE_ONLY + ORIGIN）→ 合并为新 #1（REVERSE_ONLY / NO_SPLIT / GM_TO_L1），tilingKey = 2。
- 旧 #2（NO_TRANSPOSE_NO_REVERSE + ENLARGE）与旧 #9（NO_TRANSPOSE_NO_REVERSE + ORIGIN）→ 合并为新 #2（NO_TRANSPOSE_NO_REVERSE / NO_SPLIT / GM_TO_L1），tilingKey = 0。

## 7. 结论

1. 模板总数由 **16 → 13**。
2. 删除 3 个模板：旧 tilingKey `16777216`、`16777218`、`16777219`。
3. 其余 13 个模板全部因去掉 `groupConvMode` / `isBasicBlockTiling` 位段而 tilingKey 改变（值整体变小）。
4. `groupConvMode` 的 ORIGIN / ENLARGE 区分被移除，对应场景在 kernel 侧不再通过 tilingKey 区分。
