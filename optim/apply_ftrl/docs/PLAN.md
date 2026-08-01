---
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
iteration_count: 1
iterations:
  - id: 1
    goal: "单迭代全量：RegBase kernel 重写 + host tiling 复用 + UT + ST 全量覆盖"
    wave1:
      a1_main:
        scope: "RegBase kernel 全功能实现（elementwise 全载模板 + __VEC_SCOPE__ 计算体）：FTRL 五步计算链（accum_new/linear/quadratic/var 分支/accum 回写）、Power 经 Exp(Neg(lr_power)·Ln(accum)) 恒等分解、|linear|>l1 分支 Select、sign(0)=0 双 Compare、三路原地回写（var/accum/linear）、全链 FP32 中间 + 末端 Cast；host 复用 ElewiseBaseTiling（schMode 0/1 两 TilingKey，编译期 ASCENDC_TPL_ARGS_DECL 分发），覆盖 bf16/fp16/fp32 三 dtype"
      a1_p:
        - task_name: "probe_power_decompose"
          tiling_key: "schMode_0"
          dtype: "float32"
          memory_strategy: "复用 ElewiseBaseTiling 反推 tileLen；中间量寄存器内消解，输入4+输出3路 UB double_buffer"
      b:
        scope: "L0 基础 ST 用例：4 张量同形标准路径（var.shape=[8]）、rank=0 标量张量（[]）、空 tensor（[0]）三类核心场景，覆盖 float32 主 dtype"
    wave2:
      a2:
        scope: "全覆盖 UT：host tiling（CheckScalarShape/CheckSameShape/CheckSameDtype + schMode 0/1 分发）+ kernel 计算链（Power 分解、分支 Select、sign(0)=0、三路原地）全路径覆盖，三 dtype 全覆盖"
    acceptance:
      ut: "UT 全覆盖且无回归：host 校验分支 + kernel 计算路径全覆盖，三 dtype（bf16/fp16/fp32）均通过"
      st: "全部必需 ST 用例已执行：boundary（10 项）+ extreme（5 项）+ 三 dtype supported_combinations 全覆盖，精度按 numerical_tolerance MERE/MARE 单标杆达标"
---

# apply_ftrl 迭代执行计划

本计划用于生成 `apply_ftrl` 的迭代执行安排，与 `DESIGN.md` 的模板划分（schMode 0/1 两 TilingKey）、TilingKey 策略和 `spec.yaml` 字段保持一致。

**背景**：`apply_ftrl` RegBase 重写（DAV_3510 / arch35）。DESIGN_PREP 判定 TilingKey 基线 = 2（`schMode ∈ {0,1}`），TilingKey 数量 2 ≤ 3 → **iteration_count = 1（单迭代全量，无需穿刺分迭代）**。单迭代内完成 RegBase kernel 重写 + host tiling 复用 + UT + ST 全量覆盖；其中 Power 恒等分解（`accum^(-lr_power) = exp((-lr_power)·ln(accum))`）为本算子最大功能一致性风险点，在 wave1 内单列一个功能穿刺任务（`probe_power_decompose`）先行验证精度对齐，不单独成迭代。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始迭代计划（RegBase 重写，单迭代全量） | 2026-07-28 | huang-qiang |

## 全覆盖目标

单迭代内完成全量覆盖。各覆盖维度均取自 `spec.yaml`（真值源），验收标准与 DESIGN.md §5 精度要求、§8 功能一致性清单对齐。

| TilingKey | Dtype | Memory Strategy | 验收点 |
| --- | --- | --- | --- |
| schMode 0 / schMode 1（编译期 `ASCENDC_TPL_ARGS_DECL` 分发） | bfloat16 / float16 / float32（8 输入同 dtype，FP32 中间计算） | 复用 `ElewiseBaseTiling` 反推 tileLen；中间量寄存器内消解，输入 4 路 + 输出 3 路 UB double_buffer | UT + ST 全覆盖，精度按 `numerical_tolerance` MERE/MARE 单标杆达标 |

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | bfloat16 / float16 / float32 三种 `supported_combinations`（8 输入同 dtype，输出 var dtype = 输入 var dtype，无隐式提升） | `dtype_policy.supported_combinations` | 三 dtype 通过 kernel 内 `DTYPE_VAR` 模板参数 + FP32 中间计算统一承接，不额外拆 TilingKey；三 dtype 均须验证功能一致 |
| shape/broadcast | 4 张量（var/accum/linear/grad）严格同形不广播（`shape(var)==shape(accum)==shape(linear)==shape(grad)`）；4 标量（lr/l1/l2/lr_power）按标量语义广播到张量 shape（`numel==1`，Duplicate 寄存器广播，非 tensor-tensor broadcast） | `outputs[].shape_rule` + `broadcast: numpy` + `shape_constraints` | 覆盖标准 shape [8]、rank=0 标量张量 []、多维 [4,8]（标量广播）、空 [0] |
| boundary | 10 项边界：4 张量同形标准路径 [8]、rank=0 标量张量 []、空 tensor [0]（returns_empty）、跨调用状态保持（三路原地回写 [8]）、标量按 size-1 广播 [4,8]、张量间不可广播 [2,3]（raises_error / shape_mismatch）、\|linear\|==l1 相等边界（走 else 分支 var=0）、sign(0)=0、lr=0 退化（除以 lr 产 Inf/NaN，与基线一致）、accum=0 且 lr_power!=0 退化（Inf，与基线一致） | `boundary_conditions` | 每项按 `machine_check` 断言（matches_oracle / returns_empty / raises_error） |
| extreme | 5 项极端输入：grad 含 NaN（produces_nan 整张量）、grad 含 +inf（grad² 溢出 +inf 传播）、全零输入（退化路径）、全 True mask（\|linear\|>l1 处处成立，走真分支 (sign·l1−linear)/quadratic）、全 False mask（\|linear\|<=l1 处处成立，var 处处 0，matches_invariant var_zero_in_else_branch） | `extreme_inputs` | Inf/NaN 传播须与 DAG 基线逐位/精度一致（含 Power 分解退化行为对齐） |
| precision | MERE/MARE 单标杆：bfloat16 rtol/atol 7.8e-03、float16 9.8e-04、float32 1.3e-04（metric=max_relative）；判定 MERE < Threshold 且 MARE < 10×Threshold | `numerical_tolerance.per_dtype` | 标杆为 FP32 CPU Golden（含 \|linear\|>l1 分支 + sign(0)=0 + var=0 分支）；验收标准与 TEST.md / DESIGN §5 一致 |
| determinism | 各元素独立计算，多核元素级切分不改变单元素结果（无 Reduce / 无跨核依赖），bitwise_reproducible | `determinism` | RegBase 多核切分（BlockDim=elewiseTiling.blockNum）须保持逐元素确定性 |

## 穿刺结果判定

`probe_power_decompose`（Power 恒等分解精度穿刺，wave1.a1_p）与整体迭代的判定标准如下：

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 编译通过，核心用例通过；Power 分解 `exp((-lr_power)·ln(accum))` 在三 dtype 下与 DAG 基线 `Power` 的数值差异落在 `numerical_tolerance` 内，退化输入（accum=0 且 lr_power!=0 → Inf）行为与基线一致；设计假设成立 | 复用到主线 kernel，闭合功能一致性清单 |
| 部分成功 | 部分 case 通过，存在明确限制（如某 dtype 下 Power 分解精度接近阈值、或特定退化输入 Inf/NaN 传播存在可解释偏差） | 记录限制，调整 kernel 实现（如中间量精度编排）后在本迭代内收敛，不新增迭代 |
| 失败 | 编译失败、精度失败（Power 分解超出 tolerance）或资源预算不可行（UB 超容） | 归档问题，回到方案设计修订（DESIGN_PREP §3.2 Power 替代方案 / §4 UB 预算重评估） |
