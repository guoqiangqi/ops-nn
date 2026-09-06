---
iteration_count: 1
iterations:
  - id: 1
    goal: "主动兼容完整旧Reduce链并完成全覆盖"
    wave1:
      a1_main:
        scope: "复核并实现七类p模板、完整int64指数、BF16、动态axes/rank和空Tensor语义"
      a1_p: []
      b:
        scope: "L0+L1三dtype、边界、精度、泛化和旧链用例"
    wave2:
      a2:
        scope: "Host/infer/tiling/kernel全覆盖UT与代码终检"
    acceptance:
      ut: "全部新增和既有UT通过，关键非法输入均被拒绝"
      st: "完整旧链和LpNormReduce全部必需TTK用例通过"
---

# lp_norm_reduce迭代执行计划

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人（gitId） |
| --- | --- | --- | --- |
| v1.0 | 基于主动兼容旧链的spec.yaml生成迭代计划 | 2026-08-29 | raoliang_sac |

## 全覆盖目标

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全dtype | FP16、FP32、BF16输入输出同dtype | `dtype_policy.supported_combinations` | 三种dtype均覆盖七类`p`分支 |
| shape/broadcast | rank 0~8、动态shape/rank、空axes、负轴、重复轴、keepdim；无广播 | `outputs[].shape_rule`、`broadcast` | 覆盖A/AR/ARA/两段归约轴等ReduceSch pattern |
| `p`契约 | 0/1/2/3/一般正整数/INT32_MAX/INT32_MIN、2147483648、INT64_MAX、有限负非法 | `attributes`、`boundary_conditions` | 一般阶必须验证int64无损下发 |
| boundary/extreme | rank-0、轴长1、空归约域、非归约零维、全零、轴越界 | `boundary_conditions`、`extreme_inputs` | 无穷空归约域必须拒绝 |
| precision | FP16/FP32/BF16 mixed tolerance，matched ratio 0.99 | `numerical_tolerance.per_dtype` | golden用torch基础算子组合 |
| compatibility | FLOAT16/FLOAT `LpNormReduce -> LpNormUpdate` GEIR旧链 | REQUIREMENTS | 复用目标CANN随包旧Update；BFLOAT16只验Reduce单节点，不新增aclnn，新图仍引导迁移到V2 |

执行顺序：先完成Host契约和七模板实现，再补UT/TTK case，随后整编、运行精度/边界/泛化测试，最后执行CI与代码终检并生成`docs/TEST.md`。

| 任务 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | Reduce pattern + P0/P1/P2/P3/P±Inf/POther | float16/float32/bfloat16 | rank 0~8、动态axes、empty、各Reduce pattern | ReduceSch预算，POther无Power shared tmp | 七模板整编和全覆盖用例通过 |

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 三dtype整编通过；完整int64、动态轴和空Tensor核心用例通过 | 进入全量TTK、CI和交付件终检 |
| 部分成功 | 常见模板通过但SIMT/某dtype或Reduce pattern有明确失败 | 保留证据，修正实现后重新执行全覆盖，不缩减已确认规格 |
| 失败 | API/资源路径无法实现spec或完整旧链不闭环 | 回到方案设计修订并说明硬性冲突；不得静默回退为float指数 |
