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
    goal: "POC 闭合与高性能模式骨架"
    wave1:
      a1_main:
        scope: "P-1~P-3 POC 闭合（AscendC::Matmul KFC 用法组合与 asc_opc 编译、def 950 块 ExtendCfgInfo、GEMM→Vector→GEMM 段间同步编排）→ 高性能模式单 TilingKey 主线：Vector 更新链（行广播乘 grad、one-hot 行散射减）→ U 物化 GM workspace → dgrad/wgrad 双 GEMM 骨架打通"
      a1_p:
        - task_name: "probe_memsave_fp16_int64"
          tiling_key: "TilingKey(mode=memSave, dtype=fp16, idx=int64)"
          dtype: "float16"
          memory_strategy: "U 物化 workspace + logits tile 双缓冲"
        - task_name: "probe_highperf_bf16_int64"
          tiling_key: "TilingKey(mode=highPerf, dtype=bf16, idx=int64)"
          dtype: "bfloat16"
          memory_strategy: "U 物化 workspace + UB 单缓冲"
        - task_name: "probe_highperf_fp16_int32"
          tiling_key: "TilingKey(mode=highPerf, dtype=fp16, idx=int32)"
          dtype: "float16"
          memory_strategy: "U 物化 workspace + UB 单缓冲"
      b:
        scope: "L0 基础用例：高性能模式 fp16 × int64 正常 shape + 边界（BT=0 空 tensor、BT=1、V=128 下界、BT=13 位图尾块）"
    wave2:
      a2:
        scope: "核心路径 UT：arch35 tiling 计算（MatmulApiTiling ×3 + vector 编排参数）、ASCENDC_TPL 模板分发、U 物化与双 GEMM 数据流、BT=0 短路路径"
    acceptance:
      ut: "核心路径 UT 通过（tiling 计算、模板分发、空 tensor 短路）"
      st: "P-1/P-2/P-3 POC 闭合 + 高性能模式 fp16 × int64 L0 用例通过"

  - id: 2
    goal: "省显存模式整合与全 TilingKey 覆盖"
    wave1:
      a1_main:
        scope: "整合迭代一穿刺结果 → 省显存模式全链（fwdGemm 按 BT-tile 分块产出 logits tile → 减全局 logitsMaxOptional → Exp → 除全局 sumExpLogitsOptional → 更新链 → 双 GEMM），8 个 TilingKey（mode × input-dtype × maskedTarget-dtype）全模板实例化（ASCENDC_TPL_SEL 编译期分发）"
      a1_p:
        - task_name: "probe_large_bt_precision"
          tiling_key: "TilingKey(mode=highPerf, dtype=fp16, idx=int64)"
          dtype: "float16"
          memory_strategy: "U 物化 workspace + UB 双缓冲块"
        - task_name: "probe_regbase_vector"
          tiling_key: "全 TilingKey 共享（Vector 段实现路线对比）"
          dtype: "float16"
          memory_strategy: "RegBase（__VEC_SCOPE__）向量域 vs MemBase 兼容基线对比"
      b:
        scope: "C++ 多 shape 用例：省显存模式全链 + 4 组 dtype 组合（fp16/bf16 × int64/int32）、BT=13 位图尾块、V=128 下界、两模式数学等价性"
    wave2:
      a2:
        scope: "Tiling 分支 UT 覆盖：8/8 TilingKey 分发正确性与 tiling 数据（3×TCubeTiling + vector 参数，≤ 共享注册 max_tiling_data_size）核算"
    acceptance:
      ut: "Tiling 分支 UT 覆盖达标（8/8 TilingKey）"
      st: "省显存模式与高性能模式多 shape 用例通过，4 组 dtype 组合全部通过"

  - id: 3
    goal: "全量覆盖、性能收尾与隔离验收"
    wave1:
      a1_main:
        scope: "全功能收尾：性能优化落地（tile 扩满、双缓冲流水、Vector 段路线定稿）、空 tensor（BT=0）短路路径加固（weightGradOut 全 0 输出）、大 BT 精度加固"
      a1_p: []
      b:
        scope: "C++ 全量用例：boundary 14 条 + extreme 7 条（NaN 传播、fp16 上溢边界、targetMask 全 0/全 1、全零输出）+ 大 BT=8192 精度用例"
    wave2:
      a2:
        scope: "全覆盖 UT 无回归 + A2/3 隔离回归（ascend910b/ascend910_93 构建前后 kernel 二进制与 binary.json diff 为空）+ ascend950 binary.json 入库"
    acceptance:
      ut: "UT 全覆盖且无回归"
      st: "全部必需用例已执行；A2/3 隔离回归 binary diff 为空；ascend950 binary.json 入库"
---

# fused_linear_cross_entropy_loss_grad 迭代执行计划

本迭代执行计划与 `DESIGN.md` 的模板划分、TilingKey 策略及 `spec.yaml` 字段保持一致，事实来源限于 spec.yaml 切片与设计准备结论（`DESIGN_PREP.md`）。关键基线：

- **TilingKey 基线 8** = mode（highPerf 高性能 / memSave 省显存）× input dtype（fp16 / bf16）× maskedTarget dtype（int64 / int32）三个模板化维度组合；targetMask 的 bool/uint8 双签名、尾块/非对齐、BT=0 空 tensor 等均由运行时参数或 op_api 校验处理，不进入 TilingKey。
- **iteration_count = 3**：TilingKey 8 ≥ 7，按迭代数决策规则强制划分 3 个迭代，与 `DESIGN.md` §7 迭代规划为同一划分。
- **POC 前置**：P-1（`AscendC::Matmul` 在 DAV_3510 KFC 路径下的用法组合与 asc_opc 编译）、P-2（def 950 块 ExtendCfgInfo 语义）、P-3（GEMM→Vector→GEMM 段间全核同步编排）为迭代一主线内容；闭合前相关 API 在 `DESIGN.md` §3.7 保持"待验证"状态。
- **实现路线**（承接 `DESIGN_PREP.md` 路线结论）：GEMM 段走标准 `AscendC::Matmul` 高阶 API（DAV_3510 KFC 路径）+ host 侧 `MatmulApiTiling`；Vector 段基线为经典 MemBase 兼容 API（Exp/Div/行广播乘/one-hot 行散射减），RegBase（`__VEC_SCOPE__`）为性能优化备选。Blaze/tensor_api 在目标环境（CANN 9.0.1 容器）与仓构建体系中均无源不可达，不采纳；直调 MMAD 为后备性能升级路线。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始迭代计划（TilingKey 基线 8 → 3 迭代） | 2026-11-20 | luzx66 |

## 迭代一穿刺列表

目标：完成 POC 闭合（P-1/P-2/P-3）与高性能模式单 dtype、核心 shape、核心 TilingKey 的骨架搭建，并并行穿刺省显存模式 prologue、bf16 dtype、maskedTarget int32 三个关键维度。

| 任务类型 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | TilingKey(mode=highPerf, dtype=fp16, idx=int64) | fp16（input/weight/两输出；grad/softmaxOptional FP32，targetMask uint8，maskedTarget int64） | 正常 shape（BT=8、H=4、V=128，softmaxOptional=[8,128]）+ 边界 BT=0 空 tensor、BT=1、BT=13 位图尾块 | U 全量物化 GM workspace（host GetWorkspaceSize 动态计算）；Vector 段 UB 单缓冲块处理 | `build.sh --soc=ascend950` 编译通过 + L0 核心用例通过；P-1/P-2/P-3 POC 闭合 |
| 穿刺1 | TilingKey(mode=memSave, dtype=fp16, idx=int64) | fp16（logitsMaxOptional/sumExpLogitsOptional FP32 必填，softmaxOptional 为空指针） | 省显存模式正常 shape + BT=13 位图尾块（仅读前 BT 个 bit） | U 物化 workspace + logits tile 双缓冲（fwdGemm→Vector 按 BT-tile 流水衔接，不物化全量 logits） | 省显存 prologue（fwdGemm 分块产出 + max-shift Exp + Div 归一化重建 P）可复用或形成风险结论 |
| 穿刺2 | TilingKey(mode=highPerf, dtype=bf16, idx=int64) | bf16（Matmul 模板 A/B/C dtype 实例化，FP32 累加） | 正常 shape + BT=1 单 token | 同主线（U 按 bf16 物化） | bf16 全链（Matmul 模板实例化/累加/输出单次舍入）可复用或形成风险结论 |
| 穿刺3 | TilingKey(mode=highPerf, dtype=fp16, idx=int32) | fp16（maskedTarget 为 int32） | 正常 shape | 同主线 | maskedTarget int32 读取策略可复用或形成风险结论，为 TilingKey 收敛决策提供证据 |

收敛空间说明：若 `DESIGN.md` §3.2 定稿将 maskedTarget 统一按 int64 语义读取（int32 输入零开销扩展），TilingKey 可由 8 收敛为 4；届时 iteration_count 须由 3 回到方案设计修订为 2，并同步修订 `DESIGN.md` §7 迭代规划与本计划。基线按 8 规划。

## 迭代二整合目标

整合迭代一成功穿刺项到主线，实现省显存模式全链与 8 个 TilingKey 全覆盖：

- **省显存模式全链整合**：穿刺1 的 prologue 整合进单一 kernel 入口三段编排——fwdGemm（`input[BT,H]·weight^T[H,V]`，FP32 累加）按 BT-tile 分块产出 logits tile → 减全局 `logitsMaxOptional`（all-reduce 结果，禁止本地重算行 max）→ Exp（max-shift 后结果 ≤1，数值稳定）→ 除全局 `sumExpLogitsOptional` 重建 P → 更新链（P 行广播乘 grad、one-hot 行散射减 `1−maskBit`）→ U 物化 → dgrad/wgrad 双 GEMM。高性能模式无 prologue，P 直通 `softmaxOptional`（按值原样消费，不再归一化）。
- **dtype/索引维度整合**：穿刺2/3 的 bf16 与 int32 结论整合为 8 个 TilingKey 模板实例化（`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 编译期 `if constexpr` 分发；禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`）。
- **双 GEMM 完整**：dgrad `U[BT,V]·weight[V,H]`（K=V）与 wgrad `U^T·input`（K=BT 大 K 规约，`SetTensorA(U, isTransposeA=true)` 直接表达转置，U 单一物化双 GEMM 复用，零额外转置搬运）；确定性策略落地——两 GEMM 均只按 M/N 切多核、K 维不跨核切分，单 tile 内 K 循环固定序 FP32 L0C 累加，禁用 enAtomic 原子归约，输出前仅一次 FP32→FP16/BF16 舍入。
- **单 dtype 多 shape 覆盖**：fp16 主线多 shape 用例（含 BT 非 8 倍数位图尾块、V=128 下界）先行，随后扩展 4 组 dtype 组合 × 2 模式全矩阵用例。

## 迭代二穿刺列表

目标：提前验证迭代三的难点——大 BT 规约精度与确定性、性能优化路径（Vector 段 RegBase 对比、tile 扩满/双缓冲流水）、A2/3 隔离回归前置。

| 任务类型 | 验证目标 | 输入规格 | dtype | 预期结论 |
| --- | --- | --- | --- | --- |
| 穿刺1 | wgradGemm K=BT（万级）大 K 规约精度 + 同配置确定性（固定切分 + 固定序 FP32 累加 + 单次舍入，双跑输出一致性） | spec boundary 大 BT 用例：BT=8192、V=128、H=4、softmaxOptional=[8192,128]；grad_weight 绝对误差随 BT 线性累积，须验证不越 dtype 硬上限 | fp16（rtol=atol=1.953125e-3（2^-9）、max_relative、required_matched_ratio=0.99、max_abs_error_limit=0.1） | 成功：精度满足容差；风险：超限按 ops-precision-standard 流程上报，必要时评估确定性两阶段 split-K（workspace 累加 + 固定顺序归并）替代策略并回到方案设计修订 |
| 穿刺2 | 性能路径：Vector 段 RegBase（`__VEC_SCOPE__` 标量寻址行散射）vs MemBase 兼容基线对比；tile 扩满（UB 248KB 预算内尽量用满）与双缓冲流水收益；两 GEMM 任务形状不同的多核负载均衡 | 典型负载形态 BT=8192、V=16384（128K 词表/8 卡分片）、H=4096（REQUIREMENTS §10.1 画像） | fp16 | 形成迭代三性能优化路线结论（成功/风险/需修订），对齐定性目标：整体效率与 A2/3 相当或更优，不引入明显性能回退 |
| 穿刺3 | A2/3 隔离回归前置：共享层最小注册修改（def.cpp 新增 `AddConfig("ascend950")` 块、tiling.cpp 运行期 soc 分发桩、CMakeLists）对既有构建零影响 | 双 soc 回归构建（ascend910b + ascend910_93）前后 kernel 二进制与 binary.json diff | 不适用（构建产物对比） | 成功：binary diff 为空（隔离验收前置闭合）；风险：diff 非空则回到工程接入方案修订 |

## 迭代三全覆盖目标

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | 4 组有效组合（input/weight/两输出 ∈ {fp16, bf16} × maskedTarget ∈ {int64, int32}）× 2 模式 = 8 TilingKey 全实例化 | spec.yaml `dtype_policy.supported_combinations` | 覆盖所有输出 dtype（输出跟随 input dtype）；targetMask bool/uint8 双签名由 def 950 块声明同集，kernel 统一按 1 字节 LSB-first 位图处理 |
| shape/broadcast | 输入间无广播（`broadcast.kind=none`、`input_alignment=fixed_contract`）；覆盖正常 shape 与 BT=0 空 tensor（inputGradOut 空 [0,H]、weightGradOut [V,H] 全 0）、BT=1、V=128 下界、BT=13 位图尾块（尾部 padding bit 置 1）、大 BT=8192；报错类（V<128、H 维不匹配、softmaxOptional 第 2 维不匹配、maskedTarget 长度不一致、targetMask 字节数×8<BT → 161002） | spec.yaml `outputs[].shape_rule`、`broadcast`、`boundary_conditions` | 报错类由共享 op_api 参数校验自动继承（161001 空指针 / 161002 参数非法），A5 零改动；空 tensor 走 tiling 短路直写 |
| boundary/extreme | boundary 14 条 + extreme 7 条：NaN 传播（grad/logitsMaxOptional/input_ 注入 NaN）、fp16 上溢边界（input=6e4 使 logits=2.4e5 超 65504，max-shift 后 exp(0)=1 无溢出）、targetMask 全 0（范围内 one-hot 减 1）/全 1（全越界不减）、grad 全零且全越界（两输出全零） | spec.yaml `boundary_conditions`、`extreme_inputs` | 覆盖有效边界与数值极端输入；两模式在相同数学输入下输出等价须同批验证 |
| precision | fp16：rtol=atol=1.953125e-3（2^-9）、metric=max_relative、required_matched_ratio=0.99、max_abs_error_limit=0.1；bf16：rtol=atol=1.5625e-2（2^-6）、required_matched_ratio=0.99、max_abs_error_limit=1.0 | spec.yaml `numerical_tolerance.per_dtype` | 验收标准与 TEST.md 一致；grad_weight 为对 BT 求和的规约型输出，ST 必须覆盖万级 token 大 BT 用例验证 max_abs_error 不越上限 |

迭代三除上表 spec 覆盖维度外，还须完成工程交付验收（A5 独立开发硬性验收项）：

- **A2/3 隔离回归**：`build.sh --soc=ascend910b,ascend910_93` 回归构建，前后 kernel 二进制与 binary.json diff 为空（共享层最小注册修改零影响，含禁止 #ifdef 侵入核查）；
- **ascend950 binary.json 入库**：950 构建产物拷贝至 `op_host/config/ascend950/` 并提交；
- **确定性抽查**：同配置双跑输出一致性（spec determinism：同配置固定顺序成立，跨 tiling 配置不保证 bitwise 一致）。

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 编译通过，核心用例通过，设计假设成立 | 复用到主线 |
| 部分成功 | 部分 case 通过，存在明确限制 | 记录限制，调整后续迭代范围 |
| 失败 | 编译失败、精度失败或资源预算不可行 | 归档问题，下一迭代重做或回到方案设计修订 |

本算子穿刺失败时的具体处置：

- **P-1（Matmul KFC 用法组合）POC 失败**：启动后备路线 B——直调 MMAD（`kernel_operator_mm_intf.h`，容器内已验证存在），3 个 GEMM 全手写 + 确定性/尾块自管，回到 `DESIGN.md` §3.1 路线修订。
- **大 BT 精度穿刺失败**：按 ops-precision-standard 流程上报，不得擅自放宽容差；评估确定性两阶段 split-K（固定顺序合并）后回到方案设计修订。
- **TilingKey 收敛为 4**（maskedTarget 统一 int64 读取成立）：iteration_count 由 3 修订为 2，本计划整体回到方案设计修订。
- **验证纪律**：`DESIGN_PREP.md` 未验证清单（P-1/P-2/P-3、V-3 细粒度 Iterate 尾块调用面）全部纳入迭代一/二闭合；闭合前任何相关 API 结论不得从"待验证"改为"已验证"。
