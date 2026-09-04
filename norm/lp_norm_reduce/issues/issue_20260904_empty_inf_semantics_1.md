# Issue: 空 Tensor × p=±inf 报错口径分歧（totalNum==0 但归约维非空）

- **创建日期**: 2026-09-04
- **来源阶段**: 1.4 测试设计（TEST.md §6.3 L2 #5/#6 风险标记）
- **等级**: 中（影响 tiling 实现一条检查分支 + 2 条 L2 用例判定 + UT 断言）
- **状态**: resolved（2026-09-04，主 Agent 裁定 Option 2）

## 决议记录（2026-09-04）

**裁定：Option 2 —— 对齐 torch/REQUIREMENTS/canndev 契约原文口径**，tiling 期报错条件收窄为：

```
p=±inf AND (任一归约维长度==0 OR (axes 为空 AND totalNum==0)) → OP_LOGE + GRAPH_FAILED
```

依据（三方一致，DESIGN 原条件为设计不精确）：
1. canndev 契约原文仅枚举两种报错场景："reduce the whole tensor"（axes 空且 totalNum==0）与 "reduce over an empty dimension"（归约维长度 0）；`[0,4]×[-1]`（非归约维空、归约维非空）不在其列
2. torch 2.7.1 实测：`linalg.vector_norm(empty(0,4), ord=inf, dim=-1)` 返回空 Tensor 不报错（算子兼容性目标为 PyTorch）
3. 报错域扩大 = 支持面窄于 canndev 公开契约，违反长尾算子开发红线

落实项：
- DESIGN §3.4 步骤 3 检查条件修正（design-fix）
- TEST.md §6.3/§7/§10.2 与 L2 #5/#6 改判"正常返回空 Tensor"并移入 L1，UT 断言同步（(0,4)×[-1]×±inf 期望空输出不报错）
- spec.yaml 补 b8 形态 × ±inf 用例（returns_empty）——由 tester 评估是否补入（spec 为真值源，建议补）

## 问题描述

对 `x.shape=(0,4), axes=[-1], p=±inf`（**totalNum==0 但归约维（axis 1，长度 4）非空**）的期望行为，两份权威文档口径不一致：

| 文档 | 口径 | 对该形态的判定 |
| --- | --- | --- |
| REQUIREMENTS §8.1.7（引 canndev 契约原文 + "与 torch 行为一致"） | "p=±inf 且**全量 reduce 或 reduce 维长度为 0** → 报错" | **不报错**（非全量 reduce、归约维非空）；torch 实测 `linalg.vector_norm(empty(0,4), ord=inf, dim=-1)` 返回空 Tensor 不报错 |
| DESIGN §3.4 步骤 3（设计定案） | `(totalNum==0 \|\| 任一归约维长度==0) && p=±inf → OP_LOGE + GRAPH_FAILED` | **报错**（totalNum==0 命中） |

spec.yaml 本身未钉死该形态：`boundary_conditions` 的 raises_error case 仅覆盖 b4/b5（全空×全量 reduce）与 b7（归约维长度 0）；b8（同 shape × p=2 → 输出空 Tensor）不含 ±inf 变体。

## 测试设计侧处置（已落地）

- L2 #5/#6（`lp_norm_reduce_L2_exproerr_*_emptybatch2d_axneg_b8c_*`）**锚定 DESIGN 定案行为（报错）**，remark 中标记分歧；
- L1 保留 b8 正向锚定（同 shape × p=2 → 输出空 Tensor）构成对照；
- pool 已剔除该形态 × ±inf 的正常用例（不误判任何一方）。

## 建议决议路径（二选一）

1. **维持 DESIGN 口径（当前测试锚定）**：tiling 检查保持 `totalNum==0 || 归约维长度==0`；接受与 torch 的行为差异（契约域内行为，README 注明即可）。
2. **对齐 torch/REQUIREMENTS 口径**：tiling 检查收窄为 `任一归约维长度==0 || (axes 为空 && totalNum==0)`；届时 L2 #5/#6 改判"正常返回空 Tensor"并移入 L1，UT 断言同步修改。

## 影响面

- `op_host/arch35/lp_norm_reduce_tiling_arch35.cpp` 空输入检查条件（1 处）；
- `tests/st/testcases/lp_norm_reduce_l2_test_cases.csv` #5/#6 判定；
- `tests/ut/op_host/arch35/test_lp_norm_reduce_tiling_arch35.cpp` 空输入报错断言（(0,4)×[-1]×±inf 分支）；
- TEST.md §6.3 / §7 / §10.2 相应更新。
