/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_def.cpp
 * \brief LRNGrad算子的定义（信息库）
 *
 * LRNGrad是LRN（局部响应归一化）的反向梯度算子，语义与TensorFlow LRNGrad对齐：
 *
 *   D_j = bias + alpha * sum_{k in W(j)} x_k^2，W(j) = [max(0, j-r), min(C-1, j+r)]
 *   z_j = grads_j * D_j^(-beta) - 2*alpha*beta * x_j * sum_{k in W(j)} y_k*grads_k/D_k
 *
 * 输入布局为NCHW，归一化窗口沿C维滑动；D从x重算（真值源），y仅参与交叉项。
 * 本算子kernel由PyPTO Pro DSL实现（op_kernel/lrn_grad.py），host侧tiling与
 * kernel共享PyPTO codegen生成的tiling/tilingkey头文件。
 */

#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief LRNGrad算子类定义
 *
 * 输入：grads（上游梯度）、x（LRN前向输入）、y（LRN前向输出），三者同形同型；
 * 输出：z（反向梯度），与grads同形同型。
 * 支持的数据类型: FLOAT16/FLOAT（三输入与输出一致）
 * 支持的格式: NCHW（窗口沿C维）
 */
class LRNGrad : public OpDef {
public:
    explicit LRNGrad(const char* name) : OpDef(name)
    {
        // 定义输入grads的规格：上游梯度 dL/dy
        this->Input("grads")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .AutoContiguous();
        // 定义输入x的规格：LRN前向输入，D的真值源
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .AutoContiguous();
        // 定义输入y的规格：LRN前向输出，仅参与 y*grads/D 交叉项
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .AutoContiguous();
        // 定义输出z的规格：反向梯度 dL/dx
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .AutoContiguous();

        // 属性与TensorFlow LRNGrad同名同默认值：depth_radius（窗口半径，窗口宽=2r+1）、
        // bias（k）、alpha（α，TF语义不除窗口宽）、beta（β）。取值约束由tiling校验。
        this->Attr("depth_radius").AttrType(OPTIONAL).Int(5);
        this->Attr("bias").AttrType(OPTIONAL).Float(1.0);
        this->Attr("alpha").AttrType(OPTIONAL).Float(1.0);
        this->Attr("beta").AttrType(OPTIONAL).Float(0.5);

        // AI Core编译配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            // opFile.value必须与PyPTO kernel文件名（op_kernel/lrn_grad.py）、
            // enable_pypto_kernel(lrn_grad)三者保持一致
            .ExtendCfgInfo("opFile.value", "lrn_grad");
        // 仅注册ascend950：PyPTO codegen arch由平台推导（dav-3510），当前仅支持该arch
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(LRNGrad); // 注册算子到算子信息库
} // namespace ops
