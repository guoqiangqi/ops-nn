# LambApplyWeightAssign ST 用例（Phase 6 scaffold；Phase 7C 落地）

> ST 真实跑在 NPU/CANN ascend950 上；Phase 6 只生成占位骨架，
> 端到端可执行的 ST 主路径由 Phase 7C 完成（参考 math/lamb_apply_optimizer_assign/tests/st/）。

## 算子规格

- 5 路 input（顺序与 OpDef / apt.cpp 一致）：
  - `wNorm`     (scalar (1,))
  - `gNorm`     (scalar (1,))
  - `inputLr`   (scalar (1,))
  - `update`    (主张量)
  - `inputParam`(主张量)
- 1 路 output：`outParam`（与 max_bro_shape 同形）
- dtype：`{DT_FLOAT, DT_FLOAT16}`（bf16 禁用 / Phase 1 §1.1.4 冻结）

## 基本 case 计划（Phase 7C 实施）

| # | 场景 | 主张量 shape | 单档 (fp32/fp16) |
|---|------|--------------|------------------|
| 1 | BERT-large 4D fp32 | (2,3,1024,4096) | fp32 |
| 2 | BERT-large 4D fp16 | (2,3,1024,4096) | fp16 |
| 3 | 小 shape 单核 fp32 | (2,3) | fp32 |
| 4 | RANK=5 fp32 | (2,3,4,5,6) | fp32 |
| 5 | RANK=8 fp32 | (2,2,2,2,2,2,2,2) | fp32 |
| 6 | 全 1 squeeze fp32 | (1,4,1,6) | fp32 |

## 数值参考

- Golden：与 `verify/test_golden.py`（Phase 3/4 已生成）共用
- 精度阈值：fp32 atol=1e-5/rtol=1e-5；fp16 atol=1e-3/rtol=1e-3（与 LambApplyOptimizerAssign 同档）
