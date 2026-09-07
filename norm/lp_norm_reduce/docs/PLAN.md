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
iteration_count: 3
iterations:
  - id: 1
    goal: "骨架搭建：工程骨架 + P2 主路径（fp16/fp32）打通"
    wave1:
      a1_main:
        scope: "工程骨架与 P2 主路径：CMakeLists/op_graph/op_host/op_kernel/tests 目录 + REG_OP 复用（op_nn_proto_extend.h 已存在，不新增不修改）+ def/InferShape + arch35 tiling/kernel（P2，TemplateNum=2），fp16 主 dtype，axes=空全轴归约核心正常 shape"
      a1_p:
        - task_name: "probe_p2_fp32_fullaxis"
          tiling_key: "P2（TemplateNum=2）"
          dtype: "float32"
          memory_strategy: "double_buffer（atvoss ReduceSch 内建乒乓双缓冲，UB 由框架统一规划）"
        - task_name: "probe_p2_fp16_inner_axis"
          tiling_key: "P2（TemplateNum=2）"
          dtype: "float16"
          memory_strategy: "double_buffer（atvoss ReduceSch 内建乒乓双缓冲，UB 由框架统一规划）"
      b:
        scope: "TTK 冒烟 L0 基础用例：P2 × fp16/fp32 ×（axes=空全轴 / 内层轴负轴归一），golden 按 7 分支语义 numpy 独立实现（tests/assets/golden.py）"
    wave2:
      a2:
        scope: "InferShape UT 核心路径（test_lp_norm_reduce_infershape.cpp）：axes 空→全轴、负轴归一、keepdim true/false"
    acceptance:
      ut: "InferShape UT 核心路径通过（axes 空→全轴 / 负轴归一 / keepdim）"
      st: "TTK 冒烟 P2 用例通过（fp16/fp32 × 全轴 / 内层轴）"

  - id: 2
    goal: "策略整合：全 7 分支 + bf16 + tiling 全矩阵 + 边界落地"
    wave1:
      a1_main:
        scope: "整合迭代一穿刺结论 → 全 7 分支 TemplateNum（P0/P1/P2/P3/P_NINF/P_INF/P_OTHER）kernel/tiling 实例化矩阵 + bf16 per-dtype binary + p 为 Int 属性的整数比较分派（INT_MAX→P_INF、INT_MIN→P_NINF、0/1/2/3、其他含负 p→P_OTHER）+ 空 Tensor × ±inf tiling 期报错 + 重复 axes 归一去重"
      a1_p:
        - task_name: "probe_p0_bf16"
          tiling_key: "P0（TemplateNum=0）"
          dtype: "bfloat16"
          memory_strategy: "double_buffer（框架内建乒乓双缓冲）"
        - task_name: "probe_pinf_bf16"
          tiling_key: "P_INF（TemplateNum=5）"
          dtype: "bfloat16"
          memory_strategy: "double_buffer（框架内建乒乓双缓冲）"
        - task_name: "probe_pninf_bf16"
          tiling_key: "P_NINF（TemplateNum=4）"
          dtype: "bfloat16"
          memory_strategy: "double_buffer（框架内建乒乓双缓冲）"
        - task_name: "probe_pother_negp_bf16"
          tiling_key: "P_OTHER（TemplateNum=6）"
          dtype: "bfloat16"
          memory_strategy: "double_buffer（框架内建乒乓 + Power tmpBuffer 预留，GetPowerTmpBufferFactorSize）"
        - task_name: "probe_geir_dyn"
          tiling_key: "P2（TemplateNum=2）"
          dtype: "float16"
          memory_strategy: "double_buffer（框架内建乒乓双缓冲）"
      b:
        scope: "TTK 用例扩展：全 7 分支 × 3 dtype 多 shape + 空 Tensor（sum 类输出 0 / ±inf 报错）+ 负 p + 重复 axes 边界"
    wave2:
      a2:
        scope: "tiling UT 全矩阵（test_lp_norm_reduce_tiling_arch35.cpp）：7 分支 × 3 dtype 实例化 + 空 Tensor ±inf 报错断言 + p=INT_MAX/INT_MIN 边界 + 重复 axes 去重 + batchInvariant 确定性分支（GetDeterministicLevel()==3）"
    acceptance:
      ut: "tiling UT 全矩阵覆盖达标（含空 Tensor ±inf 报错断言、p=INT_MAX/INT_MIN、重复 axes 去重）"
      st: "全 7 分支 × 3 dtype 多 shape 与边界用例通过"

  - id: 3
    goal: "全量覆盖：GEIR 样例 + ST 全量 + 交付收尾"
    wave1:
      a1_main:
        scope: "全功能收尾：GEIR 静/动态图样例（examples/test_geir_lp_norm_reduce.cpp，动态图看护 InferShape/InferDataType）+ README（负 p / axes 含 shape=1 维精度差 caveat）+ binary 交付（bfloat16/float16/float32 三条 x≡y per-dtype binary）"
      a1_p: []
      b:
        scope: "C++ 全量用例：ST 全量（spec.yaml boundary_conditions 全部 case + extreme_inputs 全部 case + 正常 shape 全组合，容差按 numerical_tolerance 验收）+ GEIR 静/动态图样例运行"
    wave2:
      a2:
        scope: "全覆盖 UT 回归：InferShape + tiling UT 无回归 + GEIR 样例看护结论复核"
    acceptance:
      ut: "UT 全覆盖且无回归"
      st: "全部必需用例已执行（ST 全量通过，容差按 spec.yaml numerical_tolerance 口径）"
---

# lp_norm_reduce 迭代执行计划

本计划基于 `docs/spec.yaml`（L0 数学契约）与 `docs/DESIGN_PREP.md`（设计准备结论）生成，与 `DESIGN.md` 的模板划分、TilingKey 策略及 spec.yaml 字段保持一致。

**iteration_count 依据**：本算子 TilingKey 的算子侧可控分派维度为 TemplateNum（4 bit，0..6 共 7 档：P0=0 / P1=1 / P2=2 / P3=3 / P_NINF=4 / P_INF=5 / P_OTHER=6，编号照抄 V2 `lp_norm_v2_dag.h` L29-35），TilingKey 数量 = 7 ≥ 7 → iteration_count = 3。TilingKey 其余组成维度（IsContiguous / BatchInvariant / PatternID / LoopARCount / LoopInnerARCount）由 atvoss 框架内建；dtype 不进 TilingKey，由 per-dtype binary（bfloat16 / float16 / float32 三条，x ≡ y）在 binary 匹配阶段分派。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始迭代计划 | 2026-09-04 | raoliang_sac |

## 迭代一穿刺列表

目标：完成单 dtype、核心 shape、核心 TilingKey 的骨架搭建，并并行穿刺其他关键 TilingKey。

主线在 P2 分支（默认 p=2 对应的平方和路径）上搭建工程骨架并打通 fp16 主 dtype 的全轴归约主路径；穿刺覆盖 fp32 per-dtype binary 与非全轴（内层轴 + 负轴归一）路径。

| 任务类型 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | P2（TemplateNum=2） | float16 | 核心正常 shape：axes=空（全轴归约，如 [2,3] → 0 维标量；0 维标量输入 storage shape 按 1 维处理） | double_buffer（atvoss ReduceSch 内建乒乓双缓冲，UB 由框架统一规划；workspace 16MB 仅 group 归约模式使用） | 编译通过 + TTK 冒烟 L0 核心用例通过（FP16 容差 rtol/atol 1e-3） |
| 穿刺1 | P2（TemplateNum=2） | float32 | axes=空全轴归约，验证 float32 per-dtype binary（x ≡ y，全程 FP32） | double_buffer（同主线） | fp32 binary 编译运行通过，结果与 golden 一致（FP32 容差 rtol/atol 1e-4） |
| 穿刺2 | P2（TemplateNum=2） | float16 | axes=[-1] 内层轴 + 负轴归一（如 [2,3]），验证非全轴路径与 axes 属性处理 | double_buffer（同主线） | 非全轴路径结果正确；穿刺结论可复用到其余 6 个分支 |

## 迭代二整合目标

迭代一在 P2 分支上验证了框架接入方式（`ReduceSch` 模板 + `TilingPrepare` + `Tiling4ReduceOp` + `GEN_REDUCE_TILING_KEY`）、fp16/fp32 双 binary、全轴/内层轴路径与框架 Buffer/乒乓流水假设。迭代二将这些结论整合到主线，实现多 TilingKey（TemplateNum 0..6）与 3 dtype × 多 shape 覆盖：

1. 以 P2 的 DAG 组装与 tiling 框架为模板，扩展到全部 7 个 TemplateNum 分支（P0/P1/P2/P3/P_NINF/P_INF/P_OTHER），按实例化矩阵落地：求和类分支 FP16/BF16 升 FP32 计算累加后 cast 回原 dtype（RINT）；P_INF/P_NINF 的 FP16 不升精度直算。
2. 补齐 bfloat16 per-dtype binary（dtype 支持面红线，不得窄于 canndev 公开契约），bf16 按家族先例走 `Dag<half, float, half>` 结构等价用法（DESIGN_PREP §3.5(a) 白盒结论，本迭代穿刺实测回归）。
3. 落地相对 V2 的实质差异：p 为 Int 属性的整数比较分派（规范 `GetInt` 返回 int64，无 INT_MIN 溢出）、空 Tensor × p=±inf 的 tiling 期报错（`OP_LOGE` + `GRAPH_FAILED`）、重复 axes 归一+保序去重、负 p 统一进 P_OTHER（`Vec::Power` 路径，数学正确）。
4. tiling UT 覆盖全矩阵，含确定性分支（batchInvariant 由 `GetDeterministicLevel()==3` 决定，累加顺序 stable_in_axis、bitwise 可复现）。

## 迭代二穿刺列表

目标：提前验证迭代三的难点，例如全 dtype、复杂边界、广播、动态 shape 或性能路径。

针对本算子：bf16 关键分支（DESIGN_PREP 风险 #1 残留实测）、负 p Power 路径精度（风险 #4）、空 Tensor × ±inf 报错路径（风险 #3）与 GEIR 动态图 InferShape/InferDataType 看护（迭代三难点前置）。输入规格均取自 spec.yaml boundary_conditions / extreme_inputs 切片。

| 任务类型 | 验证目标 | 输入规格 | dtype | 预期结论 |
| --- | --- | --- | --- | --- |
| 穿刺1 | P0 非零计数路径（Compare EQ + Select 计数语义，0^0 记 0）× bf16 升精度计算链 | x.shape=[4]（全非零 → 计数 4.0）及含零元素输入，p=0，axes=[] | bfloat16 | 成功：非零计数为精确非负整数，逐位一致（bitwise） |
| 穿刺2 | P_INF（p=INT_MAX=2147483647）max 路径 × bf16 升精度结构等价（Dag<half, float, half> 先例） | x.shape=[4]（all_same 2.5），p=2147483647，axes=[] | bfloat16 | 成功：max 路径无累加误差，误差仅来自升精度与输出 cast 舍入；否则形成风险结论 |
| 穿刺3 | P_NINF（p=INT_MIN=-2147483648）min 路径 + 空 Tensor × ±inf tiling 期报错 | x.shape=[4]（all_same 2.5），p=-2147483648；空 Tensor [0,4] 与归约维长度 0 的 [2,0,3]，p=±inf 映射值 | bfloat16 | 成功：min 路径正确；空输入 × ±inf 报错（attribute_value_out_of_range）；sum 类分支空输入输出 0（单位元） |
| 穿刺4 | P_OTHER 负 p Power 路径（Vec::Power + GetPowerTmpBufferFactorSize tmpBuffer 预留） | x.shape=[4]（all_same 2.0），p=-1，axes=[]（期望 2.0）；另测含 0 元素输入 → +inf 不报错 | bfloat16 | 成功：Σ 负幂结果正确；负 p 含 0 元素 → +inf（BF16 容差 rtol/atol 5e-3）；超差 case 按风险结论单独评估（README caveat） |
| 穿刺5 | GEIR 动态图 InferShape/InferDataType（迭代三难点前置验证） | 动态 desc 构图，axes=[]/[-1]、keepdim true/false（InferShape 规则：axes 空→全轴、负轴归一、keepdim 语义） | float16 | 成功：动态图推导与静态一致；失败则回到方案设计修订样例策略 |

## 迭代三全覆盖目标

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | float16→float16、float32→float32、bfloat16→bfloat16（x ≡ y 三组合，per-dtype binary 三条） | spec.yaml `dtype_policy.supported_combinations` | 覆盖所有输出 dtype；FP16/BF16 内部升 FP32 计算累加（accumulator_dtype=float32）后 cast 回原 dtype；BF16 为支持面红线 |
| shape/broadcast | y.shape = np.reduce_shape(x.shape, axis=有效归约轴集, keepdims=keepdim)；axes 空→全轴、负轴归一（axis+rank）、keepdim true/false、重复 axes 归一+保序去重；broadcast = none | spec.yaml `outputs[].shape_rule` + `broadcast` | 覆盖正常 shape、0 维标量输入（storage shape 按 1 维处理）、keepdim 两态与边界 case；本算子无广播 |
| boundary/extreme | boundary_conditions 全部 17 case（reduce_axis_size_1 / rank_zero_scalar / empty_tensor×{p=2, ±inf 报错} / 归约维长度 0 / 非归约维为 0 / 负轴归一 / keepdim / axes 空 / p∈{INT_MAX, INT_MIN, 0, 1, 3, -1}）+ extreme_inputs 全部 5 case（NaN 传播 / 全零输入 / 负 p 含 0 元素→+inf / fp16 上溢 60000→+inf / 重复 axes 去重） | spec.yaml `boundary_conditions` + `extreme_inputs` | 覆盖有效边界和数值极端输入；空 Tensor × p=±inf 报错（error_codes: attribute_value_out_of_range）在 tiling 期拦截 |
| precision | FP16 (rtol 1e-3, atol 1e-3)、BF16 (5e-3, 5e-3)、FP32 (1e-4, 1e-4)，metric=max_relative；混合容差判定 + matched_ratio ≥ 0.99 + max_abs_error ≤ 1e-3 | spec.yaml `numerical_tolerance.per_dtype` | 验收标准与 TEST.md 一致；P0 逐位一致、P_INF/P_NINF 无累加误差、P_OTHER（含负 p）超差 case 单独评估；确定性要求 stable_in_axis / bitwise_reproducible |

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 编译通过，核心用例通过，设计假设成立 | 复用到主线 |
| 部分成功 | 部分 case 通过，存在明确限制 | 记录限制，调整后续迭代范围 |
| 失败 | 编译失败、精度失败或资源预算不可行 | 归档问题，下一迭代重做或回到方案设计修订 |
