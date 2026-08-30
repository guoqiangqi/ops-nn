---
iteration_count: 1
iterations:
  - id: 1
    goal: "主动兼容完整旧 Reduce 链并完成全覆盖"
    wave1:
      a1_main:
        scope: "复核并实现七类 p 模板、完整 int64 指数、BF16、动态 axes/rank 和空 Tensor 语义"
      a1_p: []
      b:
        scope: "L0+L1 三 dtype、边界、精度、泛化和旧链用例"
    wave2:
      a2:
        scope: "Host/infer/tiling/kernel 全覆盖 UT 与代码终检"
    acceptance:
      ut: "全部新增和既有 UT 通过，关键非法输入均被拒绝"
      st: "完整旧链和 LpNormReduce 全部必需 TTK 用例通过"
---

# lp_norm_reduce 迭代执行计划

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人（gitId） |
| --- | --- | --- | --- |
| v1.0 | 基于主动兼容旧链的spec.yaml生成迭代计划 | 2026-08-29 | raoliang_sac |

## 全覆盖目标

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | FP16、FP32、BF16 输入输出同 dtype | `dtype_policy.supported_combinations` | 三种 dtype 均覆盖七类 `p` 分支 |
| shape/broadcast | rank 0~8、动态 shape/rank、空 axes、负轴、重复轴、keepdim；无广播 | `outputs[].shape_rule`、`broadcast` | 覆盖 A/AR/ARA/ARAR 等 ReduceSch pattern |
| `p` 契约 | 0/1/2/3/一般正整数/INT32_MAX/INT32_MIN、2147483648、INT64_MAX、有限负非法 | `attributes`、`boundary_conditions` | 一般阶必须验证 int64 无损下发 |
| boundary/extreme | rank-0、轴长 1、空归约域、非归约零维、全零、轴越界 | `boundary_conditions`、`extreme_inputs` | 无穷空归约域必须拒绝 |
| precision | FP16/FP32/BF16 mixed tolerance，matched ratio 0.99 | `numerical_tolerance.per_dtype` | golden 用 torch 基础算子组合 |
| compatibility | `LpNormReduce -> LpNormUpdate` GEIR 旧链 | REQUIREMENTS | 不新增 aclnn，新图仍引导迁移到 V2 |

执行顺序：先完成 Host 契约和七模板实现，再补 UT/TTK case，随后整编、运行精度/边界/泛化测试，最后执行 CI 与代码终检并生成 `docs/TEST.md`。

| 任务 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | Reduce pattern + P0/P1/P2/P3/P±Inf/POther | float16/float32/bfloat16 | rank 0~8、动态 axes、empty、各 Reduce pattern | ReduceSch 预算，POther 无 Power shared tmp | 七模板整编和全覆盖用例通过 |

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 三 dtype 整编通过；完整 int64、动态轴和空 Tensor 核心用例通过 | 进入全量 TTK、CI 和交付件终检 |
| 部分成功 | 常见模板通过但 SIMT/某 dtype 或 Reduce pattern 有明确失败 | 保留证据，修正实现后重新执行全覆盖，不缩减已确认规格 |
| 失败 | API/资源路径无法实现 spec 或完整旧链不闭环 | 回到方案设计修订并说明硬性冲突；不得静默回退为 float 指数 |
