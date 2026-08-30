---
iteration_count: 1
iterations:
  - id: 1
    goal: "补齐主动兼容完整旧链的 Update 后半段并完成全覆盖"
    wave1:
      a1_main:
        scope: "修正 int64 p 分支、恢复 p=0、拒绝有限负值、补齐 BF16 和空 Tensor 安全路径"
      a1_p: []
      b:
        scope: "L0+L1 三 dtype、epsilon、边界、精度和 Reduce→Update 链用例"
    wave2:
      a2:
        scope: "Host/infer/tiling/kernel 全覆盖 UT 与代码终检"
    acceptance:
      ut: "全部新增和既有 UT 通过，属性与模板分支覆盖完整"
      st: "LpNormUpdate 单算子及完整旧链全部必需 TTK 用例通过"
---

# lp_norm_update 迭代执行计划

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人（gitId） |
| --- | --- | --- | --- |
| v1.0 | 基于完整旧链兼容spec.yaml生成迭代计划 | 2026-08-29 | raoliang_sac |

## 全覆盖目标

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | FP16、FP32、BF16 输入输出同 dtype | `dtype_policy.supported_combinations` | 三种 dtype 覆盖 identity/sqrt/power |
| shape/broadcast | rank 0~8、动态 shape/rank、空 Tensor、尾块；无广播 | `outputs[].shape_rule`、`broadcast` | 输出 shape 必须逐维等于输入 |
| `p` 契约 | 0/1/2/一般正整数/INT32_MAX/INT32_MIN、2147483648、INT64_MAX、有限负非法 | `attributes`、`boundary_conditions` | 模板判断按 int64 原值 |
| epsilon | 0、小非零、1e-7、较大值、负值非法；FP16/BF16 差异 | `math_semantics`、`boundary_conditions` | FP16 小非零提升，BF16 原值 |
| boundary/extreme | rank-0、空 Tensor、FP16 65504、全零、单核/多核 | `boundary_conditions`、`extreme_inputs` | 空路径不得初始化 Power tmp |
| precision | FP16/FP32/BF16 mixed tolerance，matched ratio 0.99 | `numerical_tolerance.per_dtype` | golden 用 torch 基础算子组合 |
| compatibility | `LpNormReduce -> LpNormUpdate` GEIR 旧链 | REQUIREMENTS | 不新增 aclnn，新图引导迁移 V2 |

执行顺序：先修 Host 的 int64 契约和空路径，再补 BF16 Kernel/OpDef，随后补 UT/TTK/golden 与完整链 case，最后执行整编、精度/边界/泛化、CI 和代码终检并生成 `docs/TEST.md`。

| 任务 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | IDENTITY/SQRT/POWER | float16/float32/bfloat16 | rank 0~8、empty、尾块、单核/多核 | 单 buffer；POWER 使用配套 shared tmp；empty 强制 IDENTITY | 三模板整编、属性边界和完整链通过 |

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 三 dtype × 三模板整编通过；p/epsilon/empty 核心用例和完整链通过 | 进入全量 CI 与交付件终检 |
| 部分成功 | FP16/FP32 通过但 BF16、Power 或空路径存在明确失败 | 保留证据并修正实现，不缩减已确认规格 |
| 失败 | API/资源路径无法实现 spec 或旧链不闭环 | 回到方案设计修订并说明硬性冲突；不得恢复有限负 p 或删除 p=0 |
