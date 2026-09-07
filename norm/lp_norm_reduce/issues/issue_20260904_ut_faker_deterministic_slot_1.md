# Issue: TilingContextFaker 无法向 TilingContext::GetDeterministicLevel 传递确定性等级（槽位错位）

- **创建日期**: 2026-09-04
- **来源阶段**: 迭代二 A2 tiling UT（test_lp_norm_reduce_tiling_arch35.cpp 用例 9）
- **等级**: 低（仅影响 UT 断言强度，不影响主线算子行为）
- **状态**: open（UT 基建缺口，本算子侧已绕行，需 faker/CANN 侧修复后补强断言）

## 问题描述

`ops-nn/tests/ut/common/tiling_context_faker.*` 无法使被测 tiling 函数通过
`gert::TilingContext::GetDeterministicLevel()` 读到非 0 确定性等级，导致
batchInvariant（`GetDeterministicLevel()==3`）分支在 UT 层不可测。

## 证据（2026-09-04 gdb 实测）

1. faker 的 `DeterministicInfo(int32_t)`（→ builder `Deterministic`）与
   `DeterministicLevelInfo(int32_t)`（→ builder `DeterministicLevel`）两种入口、
   任意调用顺序（含 conv3d_backprop_filter_v2 先例的"先 Deterministic 后 CompileInfo"顺序），
   `GetDeterministicLevel()` 均返回 0
2. TilingContext 读取端（exe_graph/runtime/tiling_context.h L480-489）固定读取
   `GetInput(computeNodeInfo->GetInputsNum() + GetOutputsNum() + 4)`；
   本例 inputs=1/outputs=1 → 读 `GetInput(6)`
3. faker Build 后实际槽位：`GetInput(2..5)` 为 4 个非空 Chain（2=compileInfo 已验证），
   `GetInput(6) == nullptr` —— builder 产生的槽位数比读取端预期少 2 个
   （读取端布局含 tiling_func 等中间槽，builder 稀疏排布未补齐）
4. 读取端对 null 槽返回 `INT32_MAX`，而实测主线路径返回 0（另一处不一致，待 faker 侧一并澄清）

## 影响面

- 本算子：`lp_norm_reduce_tiling_arch35.cpp` 的 batchInvariant 位断言降级为"两档均 SUCCESS"
  （用例 9 注释已说明）；主线 batchInvariant 分派由 NPU 真机 TTK 链路看护
  （迭代一 9/9 BINARY_MATCH + 穿刺 bitwise 确定性复跑）
- 其他算子：`conv3d_backprop_filter_v2` 等 UT 调用 `DeterministicInfo` 但未断言其生效，
  暂不受影响；后续需要 UT 级 deterministic 断言的算子都会撞上

## 建议修复方向（faker/CANN 侧）

- faker Build 时按读取端布局补齐中间槽位（tiling_func 等），使 Deterministic/DeterministicLevel
  落到 `index+4`；或提供直写槽位 API
- 修复后回补本算子用例 9 的 tiling key 互异断言（`EXPECT_NE(kDefault, kDet3)`）
