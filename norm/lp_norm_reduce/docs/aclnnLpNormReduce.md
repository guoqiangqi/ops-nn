# aclnnLpNormReduce 接口说明（不适用声明）

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √（仅 GEIR 图模式） |

## 功能说明

**本算子无 aclnn 公开接口，本文件为流程占位声明，不提供任何 aclnn API。**

依据：

1. canndev 侧 LpNormReduce 仅有 level0 内部组合接口（`l0op::LpNormReduce`，位于 `ops/built-in/op_api/src/level0/lp_norm_reduce.cpp`），无公开 aclnn 入口。
2. 按长尾算子开发规则：三仓（ops-nn/ops-math/ops-transformer）无此算子文件夹 → 新建开发场景，**不需要适配 aclnn 接口**。
3. 调用形态与 V1 同族算子 LpNormUpdate 一致：**仅 GEIR 图模式调用**（通过算子 IR 构图，见 `op_graph/lp_norm_reduce_proto.h`）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:--------|:--------|:-----|
| GEIR 图模式 | `examples/test_geir_lp_norm_reduce.cpp` | 通过[算子 IR](../op_graph/lp_norm_reduce_proto.h) 构图方式调用 LpNormReduce 算子。 |
