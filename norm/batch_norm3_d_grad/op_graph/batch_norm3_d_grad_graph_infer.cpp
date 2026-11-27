/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file batch_norm3_d_grad_graph_infer.cpp
 * \brief BatchNorm3DGrad graph infer registration.
 */

#include <string>
#include <vector>

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ge {
IMPLEMT_COMMON_INFERFUNC(BatchNorm3DGradLegacyV1InferShape)
{
    const TensorDesc dyDesc = op.GetInputDescByName("y_backprop");
    const TensorDesc xDesc = op.GetInputDescByName("x");
    const TensorDesc scaleDesc = op.GetInputDescByName("scale");
    const TensorDesc rs1Desc = op.GetInputDescByName("reserve_space_1");
    const TensorDesc rs2Desc = op.GetInputDescByName("reserve_space_2");

    // 与内置校验语义对齐（canndev nn_batch_norm_ops.cc BatchNorm3DGradVerify）：
    // dy/x 同 dtype；scale/reserve_space_1/reserve_space_2 同 dtype
    if (dyDesc.GetDataType() != xDesc.GetDataType()) {
        OP_LOGE("BatchNorm3DGrad", "dtype of y_backprop and x must be the same.");
        return GRAPH_FAILED;
    }
    if (scaleDesc.GetDataType() != rs1Desc.GetDataType() || scaleDesc.GetDataType() != rs2Desc.GetDataType()) {
        OP_LOGE("BatchNorm3DGrad", "dtype of scale/reserve_space_1/reserve_space_2 must be the same.");
        return GRAPH_FAILED;
    }
    // kernel 逐元素对应要求 dy/x 同布局
    if (dyDesc.GetFormat() != xDesc.GetFormat()) {
        OP_LOGE("BatchNorm3DGrad", "format of y_backprop and x must be the same.");
        return GRAPH_FAILED;
    }
    // data_format 与 rank 一致性：NCDHW/NDHWC 对应 5D，NCHW/NHWC 对应 4D
    std::string dataFormat;
    if (op.GetAttr("data_format", dataFormat) == GRAPH_SUCCESS) {
        size_t expectRank = 0;
        if (dataFormat == "NCDHW" || dataFormat == "NDHWC") {
            expectRank = 5;
        } else if (dataFormat == "NCHW" || dataFormat == "NHWC") {
            expectRank = 4;
        } else {
            OP_LOGE("BatchNorm3DGrad", "data_format %s not supported.", dataFormat.c_str());
            return GRAPH_FAILED;
        }
        if (dyDesc.GetShape().GetDimNum() != expectRank) {
            OP_LOGE("BatchNorm3DGrad", "shape rank %zu of y_backprop does not match data_format %s.",
                    dyDesc.GetShape().GetDimNum(), dataFormat.c_str());
            return GRAPH_FAILED;
        }
    }

    // x_backprop <- y_backprop（shape + dtype）
    TensorDesc dxDesc = op.GetOutputDescByName("x_backprop");
    dxDesc.SetShape(dyDesc.GetShape());
    dxDesc.SetDataType(dyDesc.GetDataType());
    if (op.UpdateOutputDesc("x_backprop", dxDesc) != GRAPH_SUCCESS) {
        OP_LOGE("BatchNorm3DGrad", "Update output desc x_backprop failed.");
        return GRAPH_FAILED;
    }

    // scale_backprop / offset_backprop <- scale（shape + dtype）
    for (const char* outName : {"scale_backprop", "offset_backprop"}) {
        TensorDesc outDesc = op.GetOutputDescByName(outName);
        outDesc.SetShape(scaleDesc.GetShape());
        outDesc.SetDataType(scaleDesc.GetDataType());
        if (op.UpdateOutputDesc(outName, outDesc) != GRAPH_SUCCESS) {
            OP_LOGE("BatchNorm3DGrad", "Update output desc %s failed.", outName);
            return GRAPH_FAILED;
        }
    }

    // reserve_space_4 / reserve_space_5 <- {0}
    for (const char* outName : {"reserve_space_4", "reserve_space_5"}) {
        TensorDesc outDesc = op.GetOutputDescByName(outName);
        outDesc.SetShape(Shape(std::vector<int64_t>{0}));
        outDesc.SetDataType(scaleDesc.GetDataType());
        if (op.UpdateOutputDesc(outName, outDesc) != GRAPH_SUCCESS) {
            OP_LOGE("BatchNorm3DGrad", "Update output desc %s failed.", outName);
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

// 静态 GEIR 图仍会走内置算子对应的 V1 注册表（nn_batch_norm_ops.cc 的
// BatchNorm3DGradInferShape 只接受 NDHWC/NCDHW，拒绝 tiling 实际支持的
// NCHW/NHWC 4D 用例）。本包先于 libopsproto.so 加载，因此在此注册与
// runtime2.0 语义一致的推导实现：形状照抄输入，占位输出固定为 {0}；
// 校验口径与内置 BatchNorm3DGradVerify 对齐（dtype/format/rank），
// 否则 dimval/constraint 类负向用例会被放行执行。
COMMON_INFER_FUNC_REG(BatchNorm3DGrad, BatchNorm3DGradLegacyV1InferShape);
} // namespace ge
