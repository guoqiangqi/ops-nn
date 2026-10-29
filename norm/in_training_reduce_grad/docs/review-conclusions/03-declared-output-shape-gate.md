# 检视意见核查结论 03：IsFullyKnown 前置削弱「声明输出 shape 一致性」校验

- 来源：op-interface-review，[P3]
- 对象：`norm/in_training_reduce_grad/op_host/in_training_reduce_grad_infershape.cpp:172`

## 评审意见原文

> IsFullyKnown(pdXShape) 前置条件削弱了「声明输出 shape 一致性」校验：KnownDimsEqual 已对未知维(-1/-2)放行，故 IsFullyKnown 门控仅当 pd_x 全已知时才生效，「部分未知但已知维不一致」的声明输出会被绕过。建议去掉 IsFullyKnown 前置，直接 KnownDimsEqual(pdXShape, xShape)。

## 核查结论

**现象接纳、字面修法不接纳。** 绕过场景属实；但按评审字面建议直接去掉门控会误拒两类合法场景，需改用「rank 已声明」门控。

### 1. 绕过场景属实

`infershape.cpp:172` 现条件 `!IsUnknownRank(xShape) && IsFullyKnown(pdXShape) && !KnownDimsEqual(...)`：

- `IsFullyKnown`（`:98-107`）要求全部维已知，且显式对 `DimNum==0` 返回 false；
- `KnownDimsEqual`（`:60-73`）本就将 -1/-2 当通配（`IsKnownDim(dim) = dim >= 0`），但先做 rank 相等比较。

故声明 `pd_x=(2,-1,8,999)` vs `x=(2,4,8,34)`（已知维 999≠34 冲突）时 `IsFullyKnown=false` → 校验被跳过，随后 `:181 *pdXShape = *xShape` 静默覆盖。

### 2. 字面修法的两处误拒回归

`KnownDimsEqual` 第一步是 rank 比较，去掉门控后：

1. **pd_x 声明为未知 rank `{-2}`**（DimNum=1）：rank 1≠4 → 误拒。动态图输出按 -2 标记是本仓明确语义（`IsUnknownRank` 分支与透传设计均支持）；
2. **pd_x 未预置（DimNum=0 空形状）**：rank 0≠4 → 误拒。`IsFullyKnown` 中 `if (GetDimNum()==0) return false;` 是作者显式设计的跳过分支，gert 流程输出 shape 不预置时会被误伤。

### 3. 正确修法（最小改动）

门控从「全已知」收紧为「rank 已声明」：

```cpp
const bool pdRankDeclared = pdXShape->GetDimNum() != 0 && !IsUnknownRank(pdXShape);
if (!IsUnknownRank(xShape) && pdRankDeclared && !KnownDimsEqual(pdXShape, xShape)) {
```

效果：部分未知但已知维冲突 → 拒绝（补上绕过）；`{-2}`/空 → 仍跳过（无回归）；通配维仍放行；声明 rank≠4（如 `{2,4,8}`，现有 UT 已覆盖）仍拒绝。同时 `IsFullyKnown` 失去唯一调用点（仅 `:172`），应一并删除。

### 4. 配套 UT

1. `pd_x=(2,-1,8,999)` vs `x=(2,4,8,34)` → `GRAPH_FAILED`（新行为见证）；
2. `pd_x={-2}`（未知 rank）+ 已知 x → `GRAPH_SUCCESS`（防字面修法回归）；
3. 可选：`pd_x=(2,-1,8,34)` 通配一致 → `SUCCESS`。

## 功能影响

**无。** 三点依据：

1. `infershape.cpp:181` 无条件 `*pdXShape = *xShape`，声明 shape 恒被覆写为 x 的 shape，内存按推断后 shape 分配——绕过只是"少报一次错"，不是"算错"；
2. 运行期 tiling 有同语义兜底校验（`op_host/arch35/in_training_reduce_grad_tiling_arch35.cpp:425-433`：pd_x rank==dy rank + 已知维逐维相等、-1/-2 通配），冲突在执行期仍会被拒绝；
3. 该检查为本 PR 新增（commit `7bfbad107`），之前不存在，属新增校验自身覆盖不全，非存量功能回归，且触发需人为构造。

## 处置建议

P3、非阻塞。按第 3 节修法 + 第 4 节 UT 出小补丁（先补 UT 见证再改门控）；若本 PR 冻结，回复评审：现象确认、字面修法有回归风险、功能无损、转入后续小修。
