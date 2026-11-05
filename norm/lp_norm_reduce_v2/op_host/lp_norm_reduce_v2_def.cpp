/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lp_norm_reduce_v2_def.cpp
 * \brief LpNormReduceV2 define cpp file
 */
#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief LpNormReduceV2算子类定义
 *
 * 支持的数据类型: FLOAT16/FLOAT/BFLOAT16（输出与输入同 dtype，核内 fp32 累积）
 * 支持的格式: ND
 */
class LpNormReduceV2 : public OpDef {
public:
    explicit LpNormReduceV2(const char* name) : OpDef(name)
    {
        // 定义输入x的规格：任意 shape（含 0-dim），rank ∈ [0, 8]
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 定义输出y的规格：y.dtype = x.dtype；shape 由 axes+keepdim 推导
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // --- Attr: p（范数阶数，Float；+-inf 以 2147483647.0/-2147483648.0 编码下发）---
        this->Attr("p").AttrType(OPTIONAL).Float(2.0f);

        // --- Attr: axes（归约轴；空列表 = 全部维度参与归约，负轴按 +rank(x) 归一）---
        this->Attr("axes").AttrType(OPTIONAL).ListInt({});

        // --- Attr: keepdim（false 时被归约维删除，true 时以 size=1 保留）---
        this->Attr("keepdim").AttrType(OPTIONAL).Bool(false);

        // --- Attr: epsilon（数值稳定参数；Reduce 段不参与计算，家族签名对齐保留）---
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1.0e-12f);

        // AI Core编译配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig
            .DynamicCompileStaticFlag(true) // 静态 shape 统一 kernel，避免 per-shape 编译
            .DynamicFormatFlag(false)       // 固定 ND，无动态格式转换
            .DynamicRankSupportFlag(true)   // 支持 0D–8D 可变 rank
            .DynamicShapeSupportFlag(true)  // 支持可变 shape（信息库 [-2] ND 动态口径）
            .NeedCheckSupportFlag(false)    // host tiling 入口已全量校验 rank/dtype/shape/p/axes
            .PrecisionReduceFlag(false)     // 禁止降精度：fp16/bf16 输入须 fp32 累积
            // opFile.value 必须与 PyPTO kernel 文件名（op_kernel/lp_norm_reduce_v2.py）以及
            // enable_pypto_kernel(lp_norm_reduce_v2) 三者保持一致
            .ExtendCfgInfo("opFile.value", "lp_norm_reduce_v2")
            // 禁用 JIT 在线编译（static/dynamic 均走预编译二进制）：包内离线 fatbin
            // 覆盖全部 TilingKey 实例，GE 图模式经 binary 选择加载，不经在线编译链路
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        // 本仓仅注册 ascend950（PyPTO kernel，覆盖 Ascend950PR/950DT）；
        // Atlas A2/A3 等其他平台由 CANN 内置实现提供，本仓不注册
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(LpNormReduceV2); // 注册算子到算子信息库
} // namespace ops
