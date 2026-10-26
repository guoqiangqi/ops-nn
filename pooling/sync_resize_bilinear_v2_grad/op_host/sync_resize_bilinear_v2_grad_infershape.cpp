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
 * \file sync_resize_bilinear_v2_grad_infershape.cpp
 * \brief SyncResizeBilinearV2Grad算子的shape推理和数据类型推理实现
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {

static constexpr size_t GRADS_IDX = 0;
static constexpr size_t ORIGINAL_IMAGE_IDX = 1;
static constexpr size_t Y_IDX = 0;
static constexpr size_t DIM_LEN_4D = 4;
static constexpr size_t N_DIM_IDX = 0;
static constexpr size_t C_DIM_IDX_NCHW = 1;
static constexpr size_t C_DIM_IDX_NHWC = 3;

/*!
 * \brief 推理SyncResizeBilinearV2Grad算子的输出shape与dtype：
 *        梯度算子输出与正向输入同形是autograd语义的强制要求，
 *        输出shape/range完全等于original_image，dtype等于original_image的dtype。
 *        size/ori_image_size属性仅服务运行期tiling，不参与推导（动态shape场景编译期可为空）。
 */
static ge::graphStatus InferShape4SyncResizeBilinearV2Grad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4SyncResizeBilinearV2Grad");

    const gert::Shape* gradsShape = context->GetInputShape(GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsShape);
    const gert::Shape* originalImageShape = context->GetInputShape(ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, originalImageShape);
    gert::Shape* yShape = context->GetOutputShape(Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    OP_CHECK_IF(gradsShape->GetDimNum() != DIM_LEN_4D || originalImageShape->GetDimNum() != DIM_LEN_4D,
                OP_LOGE(context->GetNodeName(),
                        "Input rank must be 4, but grads rank is %zu, original_image rank "
                        "is %zu.",
                        gradsShape->GetDimNum(), originalImageShape->GetDimNum()),
                return GRAPH_FAILED);

    auto imageDesc = context->GetInputDesc(ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, imageDesc);
    ge::Format inputFormat = imageDesc->GetOriginFormat();
    OP_CHECK_IF(inputFormat != FORMAT_NCHW && inputFormat != FORMAT_NHWC,
                OP_LOGE(context->GetNodeName(), "Input format only support [NCHW, NHWC], but is %s",
                        Ops::Base::ToString(inputFormat).c_str()),
                return GRAPH_FAILED);

    const size_t cIdx = inputFormat == FORMAT_NHWC ? C_DIM_IDX_NHWC : C_DIM_IDX_NCHW;
    OP_CHECK_IF(gradsShape->GetDim(N_DIM_IDX) != originalImageShape->GetDim(N_DIM_IDX),
                OP_LOGE(context->GetNodeName(),
                        "The N dim of grads and original_image must be same, but is %ld "
                        "and %ld.",
                        gradsShape->GetDim(N_DIM_IDX), originalImageShape->GetDim(N_DIM_IDX)),
                return GRAPH_FAILED);
    OP_CHECK_IF(gradsShape->GetDim(cIdx) != originalImageShape->GetDim(cIdx),
                OP_LOGE(context->GetNodeName(),
                        "The C dim of grads and original_image must be same, but is %ld "
                        "and %ld.",
                        gradsShape->GetDim(cIdx), originalImageShape->GetDim(cIdx)),
                return GRAPH_FAILED);

    *yShape = *originalImageShape;
    OP_LOGD(context->GetNodeName(), "output y shape = %s", Ops::Base::ToString(*yShape).c_str());
    OP_LOGD(context->GetNodeName(), "Do InferShape4SyncResizeBilinearV2Grad success");

    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDtype4SyncResizeBilinearV2Grad(gert::InferDataTypeContext* context)
{
    auto originalImageDtype = context->GetInputDataType(ORIGINAL_IMAGE_IDX);
    context->SetOutputDataType(Y_IDX, originalImageDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncResizeBilinearV2Grad)
    .InferShape(InferShape4SyncResizeBilinearV2Grad)
    .InferDataType(InferDtype4SyncResizeBilinearV2Grad);
} // namespace ops
