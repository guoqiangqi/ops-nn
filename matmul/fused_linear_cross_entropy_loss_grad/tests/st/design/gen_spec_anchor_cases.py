#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 spec 锚定用例表（boundary 15 条 / extreme 7 条 / supplement 补充锚定）
1:1 映射 docs/spec.yaml 的 boundary_conditions 与 extreme_inputs，
使用 csv.writer 自动处理引号转义，供 ST 测试工程直接消费。
"""
import csv
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testcases")

HEADER = [
    "case_id", "level", "spec_ref", "title", "mode", "dtype_combo",
    "shapes", "data_pattern", "label_smoothing", "check_kind",
    "expect_error_code", "tolerance_dtype", "priority", "notes",
]

# shapes 简写：logitsMax=logitsMaxOptional, sumExp=sumExpLogitsOptional, softmax=softmaxOptional
BASE_S8 = "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,128]"


def rows_boundary():
    b = []
    b.append([
        "SPC-BND-001", "L0", "boundary_conditions[1]",
        "空 tensor BT=0：inputGradOut 空 [0,H]，weightGradOut [V,H] 全 0",
        "both", "fp16+int64",
        "grad=[0];input=[0,4];weight=[128,4];targetMask=[0];maskedTarget=[0];logitsMax=[0];sumExp=[0];softmax=[0,128]",
        "normal_random", "0", "returns_empty_with_zero_wgrad", "", "float16", "P0",
        "执行不报错；断言(1) inputGradOut.shape==[0,4] 且 numel==0；断言(2) weightGradOut.shape==[128,4] "
        "且逐元素全 0（对 0 行求和的数学结果，SPEC_REVIEW 附加提示要求补全该断言）；两模式各执行 1 次（-HP/-MS 变体）",
    ])
    b.append([
        "SPC-BND-002", "L0", "boundary_conditions[2]",
        "BT=1 单 token（batch 维 size-1，列广播退化）",
        "both", "fp16+int64",
        "grad=[1];input=[1,4];weight=[128,4];targetMask=[1];maskedTarget=[1];logitsMax=[1];sumExp=[1];softmax=[1,128]",
        "normal_random", "0", "matches_oracle", "", "float16", "P0",
        "targetMask 1 字节 8 bit：bit0 为样本位、bit1~7 padding 置 1（数据构造规则 D-4）；两模式各 1 次",
    ])
    b.append([
        "SPC-BND-003", "L0", "boundary_conditions[3]",
        "V=128 最小词汇表分片（V ≥ 128 下界）",
        "both", "bf16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,128]",
        "normal_random", "0", "matches_oracle", "", "bfloat16", "P0",
        "V 下界锚定（129+ 由自动 L0/L1 用例覆盖）；两模式各 1 次",
    ])
    b.append([
        "SPC-BND-004", "L0", "boundary_conditions[4]",
        "BT 非 8 的倍数（BT=13）：位图 2 字节 16 bit ≥ 13，尾部 padding bit 置 1（越界语义），算子仅读前 13 个 bit",
        "both", "fp16+int64",
        "grad=[13];input=[13,4];weight=[128,4];targetMask=[2];maskedTarget=[13];logitsMax=[13];sumExp=[13];softmax=[13,128]",
        "bitmap_mixed_padding", "0", "matches_oracle", "", "float16", "P0",
        "位图 LSB-first：bit0~12 有效样本（0/1 混合）、bit13~15 padding=1；padding 位不参与计算（读取越界 padding "
        "导致输出差异即缺陷）；两模式各 1 次",
    ])
    b.append([
        "SPC-BND-005", "L0", "boundary_conditions[5]",
        "大 BT=8192：grad_weight 对 BT 维大 K 规约（FP32 累加 + 确定性 tree），max_abs_error 不得越过 dtype 硬上限",
        "both", "fp16+int64",
        "grad=[8192];input=[8192,4];weight=[128,4];targetMask=[1024];maskedTarget=[8192];logitsMax=[8192];sumExp=[8192];softmax=[8192,128]",
        "normal_random", "0", "matches_oracle", "", "float16", "P0",
        "重点断言 weightGradOut：混合容差之外 max_abs_error ≤ 0.1（fp16 硬上限）；spec 明确 ST 必须覆盖万级 token "
        "（8192 量级）用例；两模式各 1 次；确定性双跑见 SPC-ADD-004",
    ])
    b.append([
        "SPC-ERR-001", "L2", "boundary_conditions[6]",
        "V < 128（weight 第 1 维 127）→ 参数校验报错",
        "highPerf", "fp16+int64",
        "grad=[8];input=[8,4];weight=[127,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,127]",
        "normal_random", "0", "raises_error", "161002", "", "P0",
        "V=127 违反 V ≥ 128；GetWorkspaceSize 阶段返回 ACLNN_ERR_PARAM_INVALID（shape 不在支持范围）；错误先于模式分派触发、与模式无关（spec synthesize 提供全量输入，softmax 存在时实际为高性能模式）",
    ])
    b.append([
        "SPC-ERR-002", "L2", "boundary_conditions[7]",
        "H 维不匹配：input.dim1=4 ≠ weight.dim1=5（两 GEMM 输出第 2 维冲突）→ 参数校验报错",
        "highPerf", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,5];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,128]",
        "normal_random", "0", "raises_error", "161002", "", "P0",
        "H 维对齐失败（05 约束 C-SHAPE-002 的反向破坏）；错误于参数校验阶段触发、与模式无关（spec synthesize 提供全量输入）",
    ])
    b.append([
        "SPC-ERR-003", "L2", "boundary_conditions[8]",
        "softmaxOptional 第 2 维 120 ≠ weight 第 1 维 128（dgrad GEMM K 维不匹配）→ 参数校验报错",
        "highPerf", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,120]",
        "normal_random", "0", "raises_error", "161002", "", "P0",
        "高性能模式（logitsMax/sumExp 按基线语义被忽略，spec synthesize 提供全量输入）；softmaxOptional=[8,120] 与 V=128 不符（05 约束 C-SHAPE-008 的反向破坏，dgrad GEMM K 维不匹配）",
    ])
    b.append([
        "SPC-ERR-004", "L2", "boundary_conditions[9]",
        "maskedTarget 长度 6 与 grad/BT=8 不一致 → 参数校验报错",
        "highPerf", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[6];logitsMax=[8];sumExp=[8];softmax=[8,128]",
        "normal_random", "0", "raises_error", "161002", "", "P0",
        "BT 维对齐失败（05 约束 C-SHAPE-004 的反向破坏）；错误于参数校验阶段触发、与模式无关（spec synthesize 提供全量输入）",
    ])
    b.append([
        "SPC-ERR-005", "L2", "boundary_conditions[10]",
        "targetMask 字节数×8 < BT（BT=64 仅 7 字节 56 bit）→ 参数校验报错",
        "highPerf", "fp16+int64",
        "grad=[64];input=[64,4];weight=[128,4];targetMask=[7];maskedTarget=[64];logitsMax=[64];sumExp=[64];softmax=[64,128]",
        "normal_random", "0", "raises_error", "161002", "", "P0",
        "位图覆盖不足（05 约束 C-SHAPE-007 的反向破坏）：56 bit < 64 样本；错误于参数校验阶段触发、与模式无关（spec synthesize 提供全量输入）",
    ])
    b.append([
        "SPC-ERR-006", "L2", "boundary_conditions[11]",
        "省显存模式（softmax 为 nullptr）且 logitsMaxOptional 为空指针 → 参数校验报错",
        "memorySaving", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];sumExp=[8]",
        "normal_random", "0", "raises_error", "161001", "", "P0",
        "softmaxOptional=nullptr 且 logitsMaxOptional=nullptr（sumExp 有效）：模式组合不满足 → "
        "ACLNN_ERR_PARAM_NULLPTR",
    ])
    b.append([
        "SPC-ERR-007", "L2", "boundary_conditions[12]",
        "省显存模式（softmax 为 nullptr）且 sumExpLogitsOptional 为空指针 → 参数校验报错",
        "memorySaving", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8]",
        "normal_random", "0", "raises_error", "161001", "", "P0",
        "softmaxOptional=nullptr 且 sumExpLogitsOptional=nullptr（logitsMax 有效）：模式组合不满足 → "
        "ACLNN_ERR_PARAM_NULLPTR",
    ])
    b.append([
        "SPC-ERR-008", "L2", "boundary_conditions[13]",
        "非可选输入（grad/input/weight/targetMask/maskedTarget）逐个置空指针 → 参数校验报错",
        "highPerf", "fp16+int64",
        BASE_S8,
        "nullptr_matrix", "0", "raises_error", "161001", "", "P0",
        "展开 5 条子用例（-a grad / -b input / -c weight / -d targetMask / -e maskedTarget 逐一 nullptr，其余参数"
        "合法）：spec 计 1 条 case、ST 按 5 条执行；输出张量仍需合法创建；错误于参数校验阶段触发、与模式无关"
        "（spec synthesize 提供全量输入）",
    ])
    b.append([
        "SPC-ERR-009", "L2", "boundary_conditions[14]",
        "labelSmoothing=0.1 ≠ 0 → 参数校验报错",
        "highPerf", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,128]",
        "normal_random", "0.1", "raises_error", "161002", "", "P0",
        "attribute_value_out_of_range：machine_constraint [0.0, 0.0] 仅支持 0；错误于参数校验阶段触发、与模式无关（spec synthesize 提供全量输入）",
    ])
    b.append([
        "SPC-ERR-010", "L2", "boundary_conditions[15]",
        "input/weight/输出 dtype 不在 {FP16,BF16}（input 为 FP32）→ 参数校验报错",
        "highPerf", "fp32+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8];softmax=[8,128]",
        "normal_random", "0", "raises_error", "161002", "", "P0",
        "input=FP32、weight=FP32（dtype 随 input）、输出 FP32：dtype_not_supported；错误于参数校验阶段触发、与模式无关（spec synthesize 提供全量输入）；自动 L2 亦有 dtype 类补充用例",
    ])
    return b


def rows_extreme():
    e = []
    e.append([
        "SPC-EXT-001", "L1", "extreme_inputs[1]",
        "grad 单元素 NaN → 该 token 行梯度 NaN，向两输出传播",
        "both", "fp16+int64", BASE_S8,
        "inject_nan_one_element@grad[3]", "0", "nan_propagates", "", "float16", "P0",
        "NaN-aware 比对（同位 NaN 视为匹配）：inputGradOut 第 3 行全 NaN（行间独立）；weightGradOut 因 BT 维规约"
        "混入 NaN（第 3 行贡献进全部元素，逐元素含 NaN 位置符合传播语义）；两模式各 1 次",
    ])
    e.append([
        "SPC-EXT-002", "L1", "extreme_inputs[2]",
        "logitsMaxOptional 单元素 NaN（省显存模式重建路径）→ softmax 重建 NaN，向两输出传播",
        "memorySaving", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8]",
        "inject_nan_one_element@logitsMax[3]", "0", "nan_propagates", "", "float16", "P0",
        "softmaxOptional=nullptr（省显存模式专属）：P[3,:]=NaN → inputGradOut 第 3 行 NaN、weightGradOut 含 NaN；"
        "高性能模式下 logitsMax 被忽略不传播（被忽略语义正向验证见 SPC-ADD-002）",
    ])
    e.append([
        "SPC-EXT-003", "L1", "extreme_inputs[3]",
        "input 单元素 NaN → logits 行 NaN → softmax 重建 NaN，向两输出传播",
        "memorySaving", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8]",
        "inject_nan_one_element@input[3,1]", "0", "nan_propagates", "", "float16", "P0",
        "省显存模式：logits 第 3 行 NaN → P 第 3 行 NaN → 两输出均含 NaN；注：高性能模式下 input 不参与重建、"
        "仅进入 wgradGemm（仅 weightGradOut 含 NaN、inputGradOut 第 3 行正常）——该差异为两模式的模式语义、非缺陷",
    ])
    e.append([
        "SPC-EXT-004", "L1", "extreme_inputs[4]",
        "fp16 上溢边界：input=6e4 使 logits=2.4e5 超 fp16 上限 65504，max-shift 后 exp(0)=1 无溢出（验证 AP-004）；"
        "targetMask 全 1 → inputGradOut 恒 1.0、weightGradOut=BT*60000/128=3750",
        "memorySaving", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8]",
        "all_same:input=60000.0;weight=1.0;logitsMax=240000.0;sumExp=128.0;grad=1.0;targetMask=255;maskedTarget=0",
        "0", "matches_oracle", "", "float16", "P0",
        "省显存模式重算链数值稳定验证（AP-004：exp 前减给定全局 max、exp 结果 ∈ (0,1]）；期望解析解：P=1/128 均匀、"
        "U=P*grad、inputGradOut 逐元素恒 1.0、weightGradOut 逐元素恒 3750（均 fp16 可表示、不溢出）；"
        "高性能模式变体可选：softmaxOptional=1/128 均匀直通",
    ])
    e.append([
        "SPC-EXT-005", "L1", "extreme_inputs[5]",
        "targetMask 全 0（全部样本在本卡分片范围内）→ softmax_update=1，每行在 maskedTarget 位置做 one-hot 减 1（标准 CE 梯度）",
        "both", "fp16+int64", BASE_S8,
        "all_same:targetMask=0;maskedTarget=3", "0", "matches_oracle", "", "float16", "P0",
        "掩码极性正向锚定：bit=0 → update=1 → U[i,3] -= 1（全部样本掩到第 3 列）；对更新项缺失/符号错误类缺陷敏感；"
        "两模式各 1 次",
    ])
    e.append([
        "SPC-EXT-006", "L1", "extreme_inputs[6]",
        "targetMask 全 1（全部样本越出本卡分片范围）→ softmax_update=0，不做 one-hot 减法，U = P*grad",
        "both", "fp16+int64", BASE_S8,
        "all_same:targetMask=255", "0", "matches_oracle", "", "float16", "P0",
        "掩码极性反向锚定：bit=1 → update=0 → 本卡不减 1；与 SPC-EXT-005 构成极性对拍；两模式各 1 次",
    ])
    e.append([
        "SPC-EXT-007", "L1", "extreme_inputs[7]",
        "grad 全零且 targetMask 全 1（全部越界）→ U ≡ 0，两输出全零",
        "both", "fp16+int64", BASE_S8,
        "all_zero:grad;all_same:targetMask=255", "0", "equals", "0.0", "float16", "P0",
        "machine_check equals 0.0：inputGradOut 与 weightGradOut 逐元素 == 0；对掩码极性接反（错做减 1 → U 非零）"
        "与更新项缺失类缺陷敏感；两模式各 1 次",
    ])
    return e


def rows_supplement():
    s = []
    # dtype 组合矩阵直通：spec dtype_policy.supported_combinations 4 组 × 2 模式 = 8 条（L0 门槛）
    combos = [
        ("fp16+int64", "float16", "int64"),
        ("fp16+int32", "float16", "int32"),
        ("bf16+int64", "bfloat16", "int64"),
        ("bf16+int32", "bfloat16", "int32"),
    ]
    i = 1
    for combo, tol, _ in combos:
        for mode, mode_name in (("highPerf", "高性能"), ("memorySaving", "省显存")):
            # 可选 tensor 编码约定（TEST.md §10，TEST_REVIEW 问题 1 修复）：
            # 省显存模式 softmaxOptional=nullptr，shapes 省略 softmax 字段
            if mode == "memorySaving":
                shapes = (
                    "grad=[64];input=[64,64];weight=[256,64];targetMask=[8];maskedTarget=[64];"
                    "logitsMax=[64];sumExp=[64]"
                )
                extra_note = "；softmaxOptional=nullptr（省显存模式，shapes 省略编码）"
            else:
                shapes = (
                    "grad=[64];input=[64,64];weight=[256,64];targetMask=[8];maskedTarget=[64];"
                    "logitsMax=[64];sumExp=[64];softmax=[64,256]"
                )
                extra_note = ""
            s.append([
                f"SPC-DTYPE-{i:03d}", "L0", "dtype_policy.supported_combinations",
                f"4 组 dtype 组合直通：{combo} × {mode_name}模式",
                mode, combo, shapes,
                "normal_random", "0", "matches_oracle", "", tol, "P0",
                "dtype_policy.supported_combinations 矩阵逐格锚定（输出 dtype 跟随 input）；"
                "maskedTarget int32/int64 均须验证" + extra_note,
            ])
            i += 1
    s.append([
        "SPC-ADD-001", "L1", "REQUIREMENTS §4.3.2 / DESIGN_REVIEW MED-4",
        "非连续 Tensor 输入（全参数非连续 √ 基线声明）：input 行切片、weight 列切片、softmaxOptional 转置视图等",
        "both", "fp16+int64",
        "grad=[8];input=[8,4](stride=[5,1]);weight=[128,4](stride=[1,520]);targetMask=[1];maskedTarget=[8];"
        "logitsMax=[8];sumExp=[8];softmax=[8,128](stride=[256,1])",
        "noncontiguous_stride", "0", "matches_oracle", "", "float16", "P0",
        "DESIGN_REVIEW MED-4 要求补 1 条非连续输入用例锚定：构造合法 stride 非连续视图（如从更大 buffer 切片），"
        "golden 按逻辑 shape 计算；基线参数表全部 tensor 非连续列为 √；两模式各 1 次（-HP/-MS 变体）",
    ])
    s.append([
        "SPC-ADD-002", "L1", "SPEC_REVIEW 附加提示①③ / semantic_cases",
        "高性能模式 + logitsMax/sumExp 非空：被忽略不报错，输出与不传时一致",
        "highPerf", "fp16+int64", BASE_S8,
        "normal_random+logitsMax注入NaN", "0", "matches_oracle", "", "float16", "P0",
        "softmaxOptional 有效且 logitsMax/sumExp 同时传入（可注入 NaN/极端值以强化被忽略证据）：(1) 不报错；"
        "(2) 输出与同数据不传 logitsMax/sumExp 的高性能基线输出一致（bitwise 或容差内）；"
        "严禁将该组合生成报错用例（SPEC_REVIEW 附加提示③）",
    ])
    s.append([
        "SPC-ADD-003", "L1", "spec semantic_cases / REQUIREMENTS §4.1",
        "两模式数学等价：相同 input/weight/grad/targetMask 一致链数据下，HP 与 MS 输出均与 golden 一致",
        "both", "fp16+int64",
        "grad=[256];input=[256,128];weight=[512,128];targetMask=[32];maskedTarget=[256];"
        "logitsMax=[256];sumExp=[256];softmax=[256,512]",
        "consistent_chain", "0", "mode_equivalence", "", "float16", "P1",
        "golden 一致链构造（数据构造规则 D-1）：由 input/weight 重算 logits → 行 max/sum → softmaxOptional 与 "
        "logitsMax/sumExp 同源；两模式各自 P 构造后与 golden 比对（SPEC_REVIEW 附加提示①），并可选交叉互拍",
    ])
    s.append([
        "SPC-ADD-004", "L1", "determinism / REQUIREMENTS §8.3",
        "确定性：同配置重复执行输出 bitwise 一致",
        "both", "fp16+int64",
        "grad=[1024];input=[1024,256];weight=[1024,256];targetMask=[128];maskedTarget=[1024];"
        "logitsMax=[1024];sumExp=[1024];softmax=[1024,1024]",
        "normal_random", "0", "bitwise_reproducible", "", "float16", "P1",
        "spec determinism.required=true、accumulation_order=tree：同一用例连续执行 ≥ 2 次逐元素 bitwise 一致"
        "（同 tiling 配置固定累加顺序；跨 tiling 配置不保证 bitwise 是 spec 声明的合法行为）；"
        "大 BT 变体绑定 SPC-BND-005 双跑",
    ])
    s.append([
        "SPC-ADD-005", "L1", "spec math_semantics.formula 注释（HP 直通语义）",
        "高性能模式 softmaxOptional 按值原样消费：非归一化 softmax 输入不再归一化",
        "highPerf", "fp16+int64", BASE_S8,
        "non_normalized_softmax", "0", "matches_oracle", "", "float16", "P2",
        "构造每行和 ≠ 1 的 softmaxOptional（如行和=2）：golden 按 P=softmax 直通计算（不再归一化）；"
        "若实现错误地做了再归一化，输出差异即被捕获；省显存模式不受影响（其 P 由重算链归一化）",
    ])
    # TEST_REVIEW 问题 2（MED）修复：D-2 给定 max 偏置构造落例（AP-004 反模式检测）
    # 一致链 D-1 下 MS 给定 max ≡ 本地 max、误用本地重算 max 不可观测，必须由偏置构造暴露
    s.append([
        "SPC-ADD-006", "L1", "spec numerical_stability.given_max_subtraction（AP-004）/ TEST_REVIEW 问题 2",
        "省显存模式给定 max 偏置：logitsMax=本地行 max+Δ 且 sumExp 含他卡贡献，golden 按给定值重建 P（AP-004 反模式检测）",
        "memorySaving", "fp16+int64",
        "grad=[8];input=[8,4];weight=[128,4];targetMask=[1];maskedTarget=[8];logitsMax=[8];sumExp=[8]",
        "given_max_bias(Δ=+2.0;sumExp=本卡部分和×2)", "0", "matches_oracle", "", "float16", "P0",
        "数据构造规则 D-2 落例：(1) input/weight 随机（D-1 温和幅度），CPU 重算 logits=input·weight^T；"
        "(2) logitsMax[i]=本地行 max[i]+Δ（Δ=+2.0，模拟跨卡 all-reduce 后全局 max ≥ 本卡 max）；"
        "(3) sumExp[i]=Σ_j exp(logits[i,j]−logitsMax[i]) 的本卡部分和×2（模拟他卡对全局 sum 的贡献）；"
        "softmaxOptional=nullptr（省显存模式，shapes 按 TEST.md §10 编码约定省略）。"
        "golden 按给定值重建 P[i,j]=exp(logits[i,j]−logitsMax[i])/sumExp[i]"
        "（本卡行和 0.5<1，词表并行合法形态）；实现若误用本地重算 max 替代给定值（AP-004）→ "
        "P 整行缩放 e^Δ≈7.39、若误重算 sum 替代给定值 → 整行缩放=2，均远超 fp16 容差（2^-9）即被捕获",
    ])
    return s


def write_csv(name, rows):
    path = os.path.join(OUT_DIR, name)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"[OK] {path} ({len(rows)} 条)")


if __name__ == "__main__":
    write_csv("fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv", rows_boundary())
    write_csv("fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv", rows_extreme())
    write_csv("fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv", rows_supplement())
