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
    goal: "A5 RegBase kernel 全量实现：单迭代完成 fp32/fp16/bf16 三 dtype TilingKey + op_def AddConfig(\"ascend950\") + config/ascend950 binary config"
    wave1:
      a1_main:
        scope: "op_kernel/arch35/ RegBase 全功能实现（fp32/fp16/bf16 三 TilingKey，ASCENDC_TPL_ARGS_DECL/ASCENDC_TPL_SEL_PARAM 编译期路由）+ op_host op_def 新增 AddConfig(\"ascend950\") + op_host/config/ascend950/fused_sgd_binary.json；逐项对齐 A2/A3 数学语义与分支结构"
      a1_p: []
      b:
        scope: "C++ 全量 ST 用例：覆盖 fp32/fp16/bf16 三 dtype、正常/rank0/空 tensor/跨调用状态保持 shape 场景、有/无动量与 nesterov/maximize 分支（ttk 测试工具 /workspace/huangqiang/hq_claude/ops-test-kit）"
    wave2:
      a2:
        scope: "全覆盖 UT：op_host（infershape/tiling）+ op_api dtype 分支 + op_kernel 三 TilingKey 与条件分支覆盖，不回归 A2/A3"
    acceptance:
      ut: "UT 全覆盖且无回归（A2/A3 既有 UT 与 A5 新增 UT 全通过）"
      st: "fp32/fp16/bf16 三 dtype 全部必需用例执行，精度满足 MERE/MARE Threshold（fp32=2^-13、fp16=2^-10、bf16=2^-7）"
---

# fused_sgd 迭代执行计划

本计划用于生成 `operators/fused_sgd/docs/PLAN.md`，与 `DESIGN.md` 的模板划分、TilingKey 和 `spec.yaml` 字段保持一致。

**本次范围（硬约束，来自 DESIGN_PREP §0 / REQUIREMENTS §0）**：仅新增 Atlas A5（Ascend 950 / DAV_3510）平台的 RegBase kernel 实现；功能 / 数学语义 / dtype 矩阵 / 边界 / 错误码与现有 A2/A3 完全一致，A2/A3（Ascend C 高阶 API）实现不改动、并存。

**迭代数决策（iteration_count = 1）**：DESIGN_PREP §2.2 给出 TilingKey 基线数量 = 3（仅按 dtype 划分：float32 / float16 / bfloat16，params/grads/x 同 dtype）。TilingKey ≤ 3 → `iteration_count = 1`，**无需穿刺**，单迭代直接完成全量实现与全覆盖测试。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始迭代计划（A5 RegBase 单迭代全覆盖） | 2026-07-28 | huang-qiang |

<!-- 以下章节根据 iteration_count = 1 动态生成：仅"全覆盖目标"与"穿刺结果判定" -->

## 全覆盖目标

单迭代直接实现 fp32/fp16/bf16 三 dtype TilingKey 的 A5 RegBase kernel，并完成 op_def 平台注册与 A5 binary config，随即进行全量 dtype / shape / 边界 / 精度覆盖测试。

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | float32 / float16 / bfloat16 三组合（params/grads/x 同 dtype，grad_scale 恒 float32） | spec.yaml `dtype_policy.supported_combinations` | 对应 3 个 TilingKey（DESIGN_PREP §2.2）；fp16/bf16 走 load→cast fp32→fp32 计算→cast RINT 回窄类型，fp32 全程直算，输出 dtype 与输入一致 |
| shape/broadcast | 逐 tensor 逐元素同 shape，无广播主路径；grad_scale=[1] 标量在 Init 阶段 `GetValue(0)` 读入求倒数（实现为 `Muls(1/grad_scale)`，不物化广播） | spec.yaml `outputs[].shape_rule`、`broadcast`、`shape_constraints` | 覆盖正常 shape、rank=0 标量退化（`[]`）、空 tensor（`[0]` 跳过）、跨调用状态保持（连续两次调用动量 buffer 前后一致） |
| boundary/extreme | 空 TensorList no-op、单 tensor 元素数 0 跳过、null 必填输入报错、dtype 不支持报错、同索引 shape 不一致报错、属性越界（lr/momentum/weight_decay<0、grad_scale=0）报错；NaN/+inf 逐元素传播、全零输入 | spec.yaml `boundary_conditions`、`extreme_inputs` | 有效边界与数值极端输入均纳入；报错类型对齐错误码 null_input / dtype_not_supported / shape_mismatch / attribute_value_out_of_range |
| precision | fp32=2^-13(≈1.22e-4)、fp16=2^-10(≈9.77e-4)、bf16=2^-7(≈7.81e-3) 的 MERE/MARE Threshold 单标杆比对；通过标准 MERE < Threshold 且 MARE < 10×Threshold | spec.yaml `numerical_tolerance.per_dtype` | A5 精度基线 = A2/A3（低精度输入 FP32 中间计算 + CAST_RINT 回写）；oracle 为 torch `torch._fused_sgd_`，验收标准与 TEST.md 一致 |
| 条件分支 | gradScale / maximize / weightDecay / useMomentum(有无动量) / isFirstStep(首步) / nesterov / dampening 各分支组合 | spec.yaml `math_semantics.formula`、`composition`；REQUIREMENTS §8.1 | 须与 A2/A3 逐一对齐：缩放生效时回写缩放后 grads；nesterov 在动量写回 GM 之后再算 `g_final = ḡ + μ·v_next`；无动量分支 `g_final = ḡ`；首步且有动量时 `v_next = ḡ` |

**Dtype × TilingKey × Memory Strategy 对照（本迭代逐 Dtype 的 UB/buffer 策略，来源 DESIGN_PREP §2.2 / §4.2）**：

| Dtype（params/grads/x） | TilingKey / 计算模板 | Memory Strategy（UB / buffer 策略） |
| --- | --- | --- |
| float32 | FP32 分支 `<float, float>` | 全程 fp32 直算，无 cast 中间；inQue/outQue 各三份 `coreCalcMax*sizeof(float)`，Double Buffer（`BUFFER_NUM=2`） |
| float16 | FP16 分支 `<half, float>` | load→cast fp32→fp32 计算→cast RINT 回 half；inQue = 窄类型三份 + fp32 三份，outQue = fp32 三份（需 K=3 份 fp32 中间），Double Buffer |
| bfloat16 | BF16 分支 `<bfloat16_t, float>` | load→cast fp32→fp32 计算→cast RINT 回 bf16；UB 布局同 fp16（窄类型三份 + fp32 三份），Double Buffer |

> `coreCalcMax` 由 tiling 依可用 UB（`PlatformAscendC` 返回）反算，保证各 Dtype 分支总 UB 使用 ≤ 可用 UB；核数用 `GetBlockDim()` 动态获取，不写死（DESIGN_PREP §4.2 / §4.3）。

**交付件清单（本迭代产出）**：

| 交付件 | 位置 | 动作 |
| --- | --- | --- |
| A5 RegBase kernel body | `op_kernel/arch35/fused_sgd_regbase.h` | 新增（Init/Process/CopyIn/Compute/CopyOut + VF 融合链） |
| A5 arch35 入口 | `op_kernel/arch35/fused_sgd.cpp` | 新增（TilingKey 路由，`ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL_PARAM` 编译期 `if constexpr`，禁用 `TILING_KEY_IS`） |
| op_def 平台注册 | `op_host/fused_sgd_def.cpp` | 新增 `AddConfig("ascend950")`（dtype/format 矩阵与 A2/A3 一致） |
| A5 binary config | `op_host/config/ascend950/fused_sgd_binary.json` | 新增（参考 `config/ascend910b/`） |
| A5 ST 用例 | `tests/`（ttk 工具：`/workspace/huangqiang/hq_claude/ops-test-kit`） | 新增 fp32/fp16/bf16 全覆盖用例 |
| A5 UT 用例 | `tests/ut/` | 新增/补充 op_host、op_api、op_kernel 覆盖 |

## 穿刺结果判定

> 本迭代 `iteration_count = 1`、无穿刺任务（`wave1.a1_p` 为空）。下表为通用完成判定标准，用于判断本迭代主线实现与全覆盖测试是否达标，以及未达标时的处理路径。

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 三 dtype TilingKey 编译通过；全量 ST/UT 用例通过；精度满足 MERE/MARE Threshold；A2/A3 无回归 | 迭代收尾，进入编译部署与检视 |
| 部分成功 | 部分 case 通过但存在明确限制（如某 dtype 精度临界或某边界 case 未达标） | 记录限制，定位并修复对应 TilingKey / 分支后重跑，不新增迭代 |
| 失败 | 编译失败、精度失败或 UB 预算不可行（UB 使用超可用容量）、或与 A2/A3 语义不一致 | 归档问题，回到方案设计修订（DESIGN_PREP / DESIGN.md），修正 TilingKey 划分或 UB 布局 / 分支结构后重做 |
