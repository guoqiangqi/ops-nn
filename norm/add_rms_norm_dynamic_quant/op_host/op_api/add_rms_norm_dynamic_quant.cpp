/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_rms_norm_dynamic_quant.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "op_api/aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AddRmsNormDynamicQuant);
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int OUTPUT_MASK_LEN = 2;

const aclTensor* PrepareAddRmsNormDynamicQuantX(const aclTensor* input, aclOpExecutor* executor)
{
    // Contiguous resolves view strides; NZ also needs its physical tiles unpacked.
    if (Ops::NN::AclnnUtil::IsRegbase() && input->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
        auto nz = executor->CreateView(input, input->GetViewShape(), input->GetViewOffset());
        if (nz == nullptr) {
            return nullptr;
        }
        // ACL descriptors may carry NZ storage dimensions as their origin dimensions.
        // TransData needs both the logical ND dimensions and the tiled storage dimensions.
        nz->SetStorageShape(input->GetStorageShape());
        nz->SetOriginalFormat(Format::FORMAT_ND);
        nz->SetViewFormat(Format::FORMAT_ND);
        return l0op::TransData(nz, Format::FORMAT_ND, 1, executor);
    }
    return l0op::Contiguous(input, executor);
}

inline static const std::array<aclTensor*, ADD_RMS_NORM_DYNAMIC_QUANT_OUT_NUM> AddRmsNormDynamicQuantAiCore(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smoothScale1Optional,
    const aclTensor* smoothScale2Optional, const aclTensor* betaOptional, double epsilon,
    const aclBoolArray* outputMask, int dstType, const aclTensor* xOutRef, const aclTensor* scale1OutRef,
    const aclTensor* scale2OutRef, aclOpExecutor* executor)
{
    OP_LOGD("AddRmsNormDynamicQuant L0 Start.");
    L0_DFX(AddRmsNormDynamicQuantAiCore, x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, epsilon, outputMask,
           dstType, xOutRef, scale1OutRef, scale2OutRef);
    OP_LOGD("AddRmsNormDynamicQuant L0_DFX.");

    bool out1Flag = true;
    bool out2Flag = false;
    if (outputMask != nullptr && outputMask->Size() == OUTPUT_MASK_LEN) {
        out1Flag = (*outputMask)[IDX_0];
        out2Flag = (*outputMask)[IDX_1];
    } else {
        out2Flag = (nullptr != smoothScale1Optional) && (nullptr != smoothScale2Optional);
    }
    Shape dummyShape({1});

    auto xOut = executor->AllocTensor(xOutRef->GetViewShape(), xOutRef->GetDataType(), op::Format::FORMAT_ND);

    aclTensor* y1Out = nullptr;
    aclTensor* scale1Out = nullptr;
    if (out1Flag) {
        y1Out = executor->AllocTensor(x1->GetViewShape(), op::DataType(dstType), op::Format::FORMAT_ND);
        scale1Out = executor->AllocTensor(scale1OutRef->GetViewShape(), scale1OutRef->GetDataType(),
                                          op::Format::FORMAT_ND);
    } else {
        y1Out = executor->AllocTensor(dummyShape, op::DataType(dstType), op::Format::FORMAT_ND);
        scale1Out = executor->AllocTensor(dummyShape, scale1OutRef->GetDataType(), op::Format::FORMAT_ND);
    }

    aclTensor* y2Out = nullptr;
    aclTensor* scale2Out = nullptr;
    if (out2Flag) {
        y2Out = executor->AllocTensor(x1->GetViewShape(), op::DataType(dstType), op::Format::FORMAT_ND);
        scale2Out = executor->AllocTensor(scale2OutRef->GetViewShape(), scale2OutRef->GetDataType(),
                                          op::Format::FORMAT_ND);
    } else {
        y2Out = executor->AllocTensor(dummyShape, op::DataType(dstType), op::Format::FORMAT_ND);
        scale2Out = executor->AllocTensor(dummyShape, scale2OutRef->GetDataType(), op::Format::FORMAT_ND);
    }

    OP_LOGD("y1Out=[%s], y2Out=[%s], xOut=[%s].", op::ToString(y1Out->GetViewShape()).GetString(),
            op::ToString(y2Out->GetViewShape()).GetString(), op::ToString(xOut->GetViewShape()).GetString());

    ADD_TO_LAUNCHER_LIST_AICORE(
        AddRmsNormDynamicQuant, OP_INPUT(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, betaOptional),
        OP_OUTPUT(y1Out, y2Out, xOut, scale1Out, scale2Out), OP_ATTR(static_cast<float>(epsilon), outputMask, dstType));
    OP_LOGI("AddRmsNormDynamicQuant Launch finish.");

    return {y1Out, y2Out, xOut, scale1Out, scale2Out};
}

const std::array<aclTensor*, ADD_RMS_NORM_DYNAMIC_QUANT_OUT_NUM> AddRmsNormDynamicQuant(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smoothScale1Optional,
    const aclTensor* smoothScale2Optional, const aclTensor* betaOptional, double epsilon,
    const aclBoolArray* outputMask, int dstType, const aclTensor* xOut, const aclTensor* scale1Out,
    const aclTensor* scale2Out, aclOpExecutor* executor)
{
    return AddRmsNormDynamicQuantAiCore(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, betaOptional,
                                        epsilon, outputMask, dstType, xOut, scale1Out, scale2Out, executor);
}

aclnnStatus AddRmsNormDynamicQuantEmpty(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                        const aclTensor* smoothScale1Optional, const aclTensor* smoothScale2Optional,
                                        const aclTensor* betaOptional, double epsilon, const aclBoolArray* outputMask,
                                        aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut, aclTensor* scale1Out,
                                        aclTensor* scale2Out, aclOpExecutor* executor)
{
    if (y1Out->IsEmpty() && y2Out->IsEmpty() && xOut->IsEmpty() && scale1Out->IsEmpty() && scale2Out->IsEmpty()) {
        return ACLNN_SUCCESS;
    }
    // Empty inputs are never read. Present their logical shapes to tiling even
    // when the caller's empty view belongs to a nonempty storage allocation.
    auto inputView = [executor](const aclTensor* input) -> const aclTensor* {
        return input == nullptr ? nullptr : executor->CreateView(input, input->GetViewShape(), input->GetViewOffset());
    };
    const auto* x1View = inputView(x1);
    const auto* x2View = inputView(x2);
    const auto* gammaView = inputView(gamma);
    const auto* smooth1View = inputView(smoothScale1Optional);
    const auto* smooth2View = inputView(smoothScale2Optional);
    const auto* betaView = inputView(betaOptional);
    if (x1View == nullptr || x2View == nullptr || gammaView == nullptr ||
        (smoothScale1Optional != nullptr && smooth1View == nullptr) ||
        (smoothScale2Optional != nullptr && smooth2View == nullptr) ||
        (betaOptional != nullptr && betaView == nullptr)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    // Retain output strides without scheduling Contiguous or ViewCopy kernels.
    auto outputView = [executor](aclTensor* output) -> aclTensor* {
        const auto& shape = output->GetViewShape();
        auto view = executor->CreateView(output, shape, output->GetViewOffset());
        if (view != nullptr) {
            view->SetViewStrides(output->GetViewStrides());
            // The tiling context consumes TensorV2 metadata, independently of
            // the ACL view strides used to resolve the caller's data pointer.
            auto& stride = view->GetTensor()->MutableStride();
            stride.SetDimNum(shape.GetDimNum());
            for (size_t i = 0; i < shape.GetDimNum(); ++i) {
                stride.SetStride(i, output->GetViewStrides()[i]);
            }
        }
        return view;
    };
    y1Out = outputView(y1Out);
    y2Out = outputView(y2Out);
    xOut = outputView(xOut);
    scale1Out = outputView(scale1Out);
    scale2Out = outputView(scale2Out);
    if (y1Out == nullptr || y2Out == nullptr || xOut == nullptr || scale1Out == nullptr || scale2Out == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const bool useFirst = outputMask == nullptr || (*outputMask)[IDX_0];
    int dstType = (useFirst ? y1Out : y2Out)->GetDataType();
    if (dstType == DataType::DT_INT32) {
        // Reinterpret packed INT4 outputs without a Cast or a copy task.
        constexpr int64_t INT4_PER_INT32 = 8;
        auto packedView = [executor](aclTensor* output) -> aclTensor* {
            if (output->GetDataType() != DataType::DT_INT32) {
                return output;
            }
            auto shape = output->GetViewShape();
            if (shape.GetDimNum() == 0) {
                return nullptr;
            }
            shape[shape.GetDimNum() - 1] *= INT4_PER_INT32;
            auto view = executor->CreateView(output, shape, output->GetViewOffset() * INT4_PER_INT32);
            if (view != nullptr) {
                view->SetDataType(DataType::DT_INT4);
            }
            return view;
        };
        y1Out = packedView(y1Out);
        y2Out = packedView(y2Out);
        if (y1Out == nullptr || y2Out == nullptr) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
        dstType = DataType::DT_INT4;
    }
    return ADD_TO_LAUNCHER_LIST_AICORE(
        AddRmsNormDynamicQuant, OP_INPUT(x1View, x2View, gammaView, smooth1View, smooth2View, betaView),
        OP_OUTPUT(y1Out, y2Out, xOut, scale1Out, scale2Out), OP_ATTR(static_cast<float>(epsilon), outputMask, dstType));
}

} // namespace l0op
