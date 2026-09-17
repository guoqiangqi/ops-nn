/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_host/in_training_update_grad_gamma_beta_def.cpp
 * =============================================================================
 * Role: Operator definition for INTrainingUpdateGradGammaBeta.  Registers the operator's metadata
 *        (inputs, outputs, supported formats, AICore configuration) with the
 *        CANN operator definition registry through its registration macro.
 *
 * Contents:
 *   - class INTrainingUpdateGradGammaBeta : public OpDef — defines the operator's input/output
 *     signature, format constraints, dynamic shape/rank flags, precision mode,
 *     and the tiling function binding.
 *   - The registration macro registers this OpDef subclass at static
 *     init time so op_build can discover it.
 *
 * Key configuration decisions explained inline:
 *   DynamicCompileStaticFlag(true): allows the kernel to be compiled once and
 *     reused for multiple static shapes (avoids per-shape recompilation).
 *   DynamicRankSupportFlag(true): the kernel handles 4D/5D tensors.
 *   DynamicShapeSupportFlag(true): the kernel handles varying dimension sizes.
 *   PrecisionReduceFlag(false): precision red line — the fp32 accumulator must
 *     never be demoted (e.g. fp32 -> fp16) by the graph compiler.
 *   NeedCheckSupportFlag(false): the L2 API handles support checks itself.
 *
 * Operator name variants:
 *   - PascalCase:   INTrainingUpdateGradGammaBeta
 *   - snake_case:   in_training_update_grad_gamma_beta
 *   - UPPER_SNAKE:  IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
 *   - camelCase:    inTrainingUpdateGradGammaBeta
 *
 * To create a new operator (e.g. FooBar), replace:
 *   INTrainingUpdateGradGammaBeta → FooBar
 *   in_training_update_grad_gamma_beta → foo_bar
 *   IN_TRAINING_UPDATE_GRAD_GAMMA_BETA → FOO_BAR
 *   Update the registration argument to the target operator type.
 *   optiling::TilingFunc → your own tiling function if renaming
 * =============================================================================
 */

// op_def_registry.h provides the OpDef base class and registration support.
#include "register/op_def_registry.h"

namespace ops {

// The registered IR name is the exact spelling `INTrainingUpdateGradGammaBeta`.
// Keep it identical in CMake OP_TYPE / package_name, graph prototype and every
// implementation registration because the framework resolves these bindings by
// exact op-type match. The Input/Output names, dtype × format combination
// columns, AICore flags and opFile.value below constitute the public interface
// contract of this operator (self-contained; no external document is
// authoritative over them).
class INTrainingUpdateGradGammaBeta : public OpDef {
public:
    explicit INTrainingUpdateGradGammaBeta(const char* name) : OpDef(name)
    {
        // —— Input 声明：ParamType + DataType（fp32 × 5 format 组合列展开）+ Format + UnknownShapeFormat，所有 IO 等长
        // —— 组合列 i 语义：(dtype=DT_FLOAT, format=Format[i])；同一次调用的两输入/两输出取同一列（同 format）。 列 0-3
        // = 四公有格式（公开契约，四公有格式 NCHW/NHWC/NCDHW/NDHWC）。 列 4 = FORMAT_ND：aclnn individual-executor
        // 通路补列（非新增公开契约语义）。根因：AscendC kernel 构建（ascendc_bin_param_build.py）对全部 IO 硬编码
        // format_match_mode=FormatAgnostic → 部署 binary_info_config.json formatMode=static_nd_agnostic → aclnn
        // 执行器把请求 format 归一化为 ND 做 参数校验/二进制匹配（实测 DFX: AddInput format=NCHW 而 dynamic
        // key/CheckSocVersionAndParam 为 ND）， OpDef 支持列表缺 ND 即 161002(EZ1009) 拒绝。生态同构证据：built-in
        // static_nd_agnostic 算子 （FusedMulApplyMomentum / SparseApplyAdagradV2 / ReduceSum）ops-info
        // 均在公有格式之外补声明 ND。 ND 列语义 = 稠密线性视图别名（本算子沿 dim0 归约、kernel 不区分
        // format，四公有格式稠密张量与 ND 布局逐元素一致）；框架侧公开契约仍为四公有格式，L2 负向套件的 format
        // 拒绝用例为 FRACTAL_NZ，不受影响。
        this->Input("res_gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND});
        this->Input("res_beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND});

        // —— Output 声明：同 Input 结构（dtype=fp32，format 逐列镜像输入；输出名以官方 IR REG_OP 为准） ——
        this->Output("pd_gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND});
        this->Output("pd_beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC, ge::FORMAT_ND});

        // —— Attr 声明：无属性（无 epsilon；axis=0 + keepdims 为算子内部固定语义，非可配置参数） ——

        // —— AICore 配置（ascend950-only；三动态标志对齐 上游权威 ini） ——
        OpAICoreConfig aicoreConfig;
        aicoreConfig
            .DynamicCompileStaticFlag(
                true) // 静态 shape 统一 kernel（ini dynamicCompileStatic.flag=true），避免 per-shape JIT
            .DynamicFormatFlag(false) // 不支持动态格式转换（固定四种公有格式，两输入须同 format）
            .DynamicRankSupportFlag(true)  // 支持 4D/5D 可变 rank（ini dynamicRankSupport.flag=true）
            .DynamicShapeSupportFlag(true) // 支持可变 shape（ini dynamicShapeSupport.flag=true）
            .NeedCheckSupportFlag(false)   // 跳过框架 support check（L2 aclnn 自检）
            .PrecisionReduceFlag(false) // 精度红线：累加器恒 fp32，禁止编译器降精度（fp32→fp16 累加）
            .ExtendCfgInfo("opFile.value", "in_training_update_grad_gamma_beta_apt"); // 指向 kernel 入口文件 *_apt.cpp
        this->AICore().AddConfig("ascend950", aicoreConfig);
        // 950-only（客户红线）：不 AddConfig 其它 SOC，不影响 A2/A3 行为
    }
};
OP_ADD(INTrainingUpdateGradGammaBeta);

} // namespace ops
