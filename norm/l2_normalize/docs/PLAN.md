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
iteration_count: 2
iterations:
  - id: 1
    goal: "骨架搭建与关键 TilingKey 穿刺"
    wave1:
      a1_main:
        scope: "AR_FULLLOAD 主线骨架（float16）：Host tiling 合轴与 ASCENDC_TPL 分发框架 + RegBase 四层结构"
      a1_p:
        - task_name: "probe_elewise"
          tiling_key: "ELEWISE"
          dtype: "float16"
          memory_strategy: "double_buffer（FP16→FP32 寄存器内 Cast，不物化 FP32 中间 buffer）"
        - task_name: "probe_ar_split_d"
          tiling_key: "AR_SPLIT_D"
          dtype: "float16"
          memory_strategy: "double_buffer + 每行 1 个 fp32 行累加器（两遍扫描）"
        - task_name: "probe_ara_strided"
          tiling_key: "ARA_STRIDED"
          dtype: "float16"
          memory_strategy: "double_buffer + 分母向量 + Pattern::Reduce::RA tmpBuffer"
        - task_name: "probe_multi_seg"
          tiling_key: "MULTI_SEG"
          dtype: "float16"
          memory_strategy: "double_buffer + 段间 partial 累加器（最内 A0 列向量口径，复用 AR/ARA 局部 buffer）"
      b:
        scope: "L0 基础用例（float16 核心 shape，FP64 golden 混合容差）"
    wave2:
      a2:
        scope: "核心路径 UT（tiling 合轴/TilingKey 判定 + AR_FULLLOAD kernel 逻辑）"
    acceptance:
      ut: "tiling 判定与主线路径 UT 通过"
      st: "float16 L0 核心用例通过"

  - id: 2
    goal: "策略整合与全覆盖"
    wave1:
      a1_main:
        scope: "整合迭代一穿刺结果 → 6 TilingKey 全实现（含 EMPTY 兜底）+ float16/float32 双 binary"
      a1_p: []
      b:
        scope: "全量 ST 用例（boundary_conditions + extreme_inputs + 已知 rank 动态 shape）"
    wave2:
      a2:
        scope: "全 TilingKey 分支 UT + infershape UT（无回归）"
    acceptance:
      ut: "全分支 UT 覆盖且无回归"
      st: "全部必需用例已执行"
---

# l2_normalize 迭代执行计划

本计划为 `l2_normalize` 的迭代执行计划，与 `DESIGN.md` 的模板划分、TilingKey 策略及 `spec.yaml` 字段保持一致，并与 `DESIGN.md` 第 7 节迭代规划保持同一划分。

**iteration_count 依据**：`DESIGN_PREP.md` 模板选型给出 TilingKey 共 6 个（`ELEWISE` / `AR_FULLLOAD` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG` / `EMPTY`），落入 4~6 区间，因此 **iteration_count = 2（必须穿刺）**。dtype（float16/float32）**不进 TilingKey DECL**（DECL 仅 `partition`/`mode` 两个 uint 维度）：经 `binary.json` 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）+ 框架按输入 dtype 选择变体，kernel 侧以编译期 `DTYPE_X` 实例化区分（同族 grad `l2_normalize_grad.cpp:17` 注释同机制），不占用 6 个模板 TilingKey 计数。

**技术路线承接**：DAV_3510 / arch35 / ascend950，RegBase（SIMD-Regbase）路线，四层模型（Host tiling → kernel outer shell → UB pipeline → VF 寄存器计算）。TilingKey 分发一律使用模板参数机制（`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`，kernel 入口编译期 `if constexpr` 分发），禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始迭代计划 | 2026-09-02 | CANNBot（spec-to-design） |

## 迭代一穿刺列表

目标：完成单 dtype（float16）、核心 shape、核心 TilingKey（`AR_FULLLOAD`）的骨架搭建，并并行穿刺其余关键 TilingKey。

| 任务类型 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | `AR_FULLLOAD`（参考编码 7000） | float16 | 合轴后单段 R 且 R 为尾轴（inner==1）、R ≤ 运行时全载阈值（按 UB 动态推导）；示例 x.shape=[128, 768]、axis=[-1] | 双缓冲 `inQueueX`/`outQueueY`（`InitBuffer(que, 2, ...)`）+ `sqBuf`/`tmpSumBuf`（TBuf） | 编译通过 + L0 核心用例通过（FP64 golden、混合容差） |
| 穿刺1 | `ELEWISE`（1000） | float16 | `axis=[]` 空 axis 逐元素路径（spec boundary case 1）；示例 x.shape=[4096]、axis=[]（展平 1D 多 tile 流水） | 双缓冲；FP16→FP32 在 VF 寄存器内 Cast，不物化 FP32 中间 buffer | 穿刺结果可复用或形成风险结论（编译通过 + golden 比对 + UB 预算成立） |
| 穿刺2 | `AR_SPLIT_D`（7010） | float16 | 尾轴归约且 R > 运行时全载阈值（按 UB 动态推导，禁止硬编码）；示例 x.shape=[8, 65536]、axis=[1] | 两遍扫描（Pass1 按行分块累加 x²，Pass2 重读 x 各块、按完整分母写 y）+ 每行 1 个 fp32 行累加器 | 同上；重点验证跨 chunk partial 累加与尾 chunk 边界（最后 chunk 用有效长度） |
| 穿刺3 | `ARA_STRIDED`（7020） | float16 | R 非尾轴（合轴后 (A1, R, A0) 且 A0>1）；示例 x.shape=[4, 64, 128]、axis=[1] | 双缓冲 `[R, colAlign]` tile + 分母向量（colAlign）+ `Pattern::Reduce::RA` tmpBuffer（按 `ComputeReduceBufSize` 折算，最小 4KB） | 同上；重点验证 `srcShape` 使用 `alignedCols`（32B 对齐）与 repeatTime ≤ 255 约束 |
| 穿刺4 | `MULTI_SEG`（7030） | float16 | 非连续多轴归约（合轴后 R 段数 ≥ 2，ARAR 等）；spec boundary case 4：x.shape=[2, 3, 4]、axis=[0, 2] | 复用 AR/ARA 局部 buffer + 段间 partial 累加器（最内 A0 列向量口径：恒按 `alignedCols × 4B` 分配核算，AR 段行标量为列向量单槽退化形态，与 DESIGN §3.5(5)/§3.9 统一）；正确性优先，允许多遍扫描 | 同上；重点验证非连续轴 stride 搬运与段间累加次序稳定（determinism） |

**主线选择说明**：`AR_FULLLOAD` 是 Norm 类最典型路径（尾轴归约），一次打通 RegBase 四层全链——`DataCopyPad` GM↔UB 搬运、`ReduceSum<Pattern::Reduce::AR>` 批量行归约、VF 层 `Maxs(eps) → Sqrt → Div`、`DataCopy<LoadDist::DIST_BRC_B32>` 分母广播（零物化广播 buffer）；该链路成立即覆盖最多共享代码，其余 TilingKey 可在其上做局部替换。

**`EMPTY`（参考编码 8000）不设穿刺**：空 Tensor（`totalNum == 0`）行为属 spec `pending_device_probe`，该分支仅作 Host tiling 不越界的保护（不访问数据、直接返回），在迭代二主线整合时实现；不对外承诺语义，不生成正/负向断言。

**关键避坑（穿刺与主线共同适用）**：

1. **公式顺序红线**：本算子分母为 `sqrt(max(sq, eps))`，与同族 `l2_normalize_grad` 的 `max(sqrt(sq), eps)` **顺序相反**；以 spec `math_semantics` 为唯一真值，严禁照抄 grad 的 Sqrt/Maxs 顺序。
2. **有效长度 vs 对齐长度**：`DataCopyPad blockLen` 与 Reduce API `count` 用有效长度（rLength），UB 内 rowOffset 与 Buffer 大小用对齐后长度（rLengthAlign）；AR 行 stride 需 2VL（fp32 128 元素）对齐。
3. **尾数正确性**：归约 buffer 用 `Duplicate` 预清零防止非 VL 对齐尾 lane 污染；VF store 用 `MaskReg` 控制有效通道。
4. **核数与 UB 动态获取**：Host `GetCoreNumAiv()` / `GetCoreMemSize(CoreMemType::UB, ...)`，kernel `GetBlockIdx()` 裁剪；不出现 DAV_3510 核数/UB 容量字面量。

## 迭代二整合与全覆盖目标

**整合目标**：迭代一主线（`AR_FULLLOAD`）骨架与 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`）中判定为"成功"的结果直接整合进主线，落地 6 个 TilingKey 全实现（补齐 `EMPTY` 兜底分支）；同时完成 dtype 扩展——由迭代一的单 dtype float16 扩展到 float16/float32 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`），FP32 输入路径无 Cast 直算，FP16 路径保留 FP32 中间计算。部分成功/失败的穿刺项按"穿刺结果判定"处理：记录限制并调整范围，或归档问题回到方案设计修订。

**Host 侧同步完成**：负轴按 rank 转正、axis 越界拒绝（`attribute_value_out_of_range`）、rank 1-8 校验（`shape_mismatch`）、`eps` 不做任何值域校验、重复轴等价去重（与 canndev classifier 一致，不作为对外承诺能力）、已知 rank 动态 shape 的一进一出推导（shape/shape range/dtype 传播，对齐 canndev `OneInOneOutDynamicInfer`）。ST 用例落点 `tests/st/arch35/ttk_kernel_l2_normalize_st.csv`，UT 落点 `tests/ut/op_host/`（tiling UT + infershape UT）。

**全覆盖目标**：

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | `x: float16 → y: float16`；`x: float32 → y: float32`；accumulator_dtype: float32 | spec.yaml `dtype_policy.supported_combinations` | 双 binary 变体；FP16 经 FP32 中间计算（VF 寄存器 Cast），覆盖所有输出 dtype |
| shape/broadcast | `y.shape = x.shape`（ND、rank 1-8、已知 rank 动态维）；非空 axis 时算子内部广播：keepdims 分母 → x.shape | spec.yaml `outputs[].shape_rule` + `broadcast.internal_broadcast` | 覆盖正常 shape、rank 边界（1 与 8）、单轴/多轴/负轴/空 axis；外部输入间 broadcast 为 none（单输入算子） |
| boundary/extreme | boundary_conditions 11 条（空 axis 逐元素、reduce 轴长度 1、单个负轴、多轴 keepdims 广播、eps=0、eps<0、axis 正/负向越界、rank=0、空 Tensor probe、rank=9）+ extreme_inputs 4 条（全零输入、fp16 上溢 60000.0、subnormal、min/max 交替） | spec.yaml | 正向 case 与 FP64 oracle 比对；负向 case 断言错误码（axis 越界 → `attribute_value_out_of_range`；rank=0/9 → `shape_mismatch`）；空 Tensor 属 `pending_device_probe`，仅 EMPTY 兜底、不生成正/负向断言 |
| precision | float16：rtol=atol=0.001953125、max_abs_error_limit=0.1；float32：rtol=0.0009765625、atol=0.0000152587890625、max_abs_error_limit=0.01；matched_ratio ≥ 0.99 | spec.yaml `numerical_tolerance.per_dtype` | FP64 canndev 公式 golden（`abs(actual-golden) <= atol + rtol * abs(golden)`）；验收标准与 TEST.md 一致 |

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 编译通过，核心用例通过，设计假设成立 | 复用到主线 |
| 部分成功 | 部分 case 通过，存在明确限制 | 记录限制，调整后续迭代范围 |
| 失败 | 编译失败、精度失败或资源预算不可行 | 归档问题，下一迭代重做或回到方案设计修订 |
