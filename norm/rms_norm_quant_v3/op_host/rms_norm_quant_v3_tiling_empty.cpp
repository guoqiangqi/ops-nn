/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "norm/rms_norm_quant_v2/op_host/rms_norm_quant_v2_tiling.h"
#include "norm/rms_norm_quant_v2/op_host/rms_norm_quant_v2_empty_shape.h"

namespace optiling {
namespace {
constexpr uint64_t FLOATS_PER_BLOCK = 8;
constexpr uint64_t EMPTY_UB_BYTES = 1024 * sizeof(float);
constexpr uint64_t MAX_RSTD_RANK = 8;
constexpr uint64_t MAX_FLOAT_ELEMENTS = std::numeric_limits<int64_t>::max() / sizeof(float);

void ReportEmptyTilingError(const char* opName, const char* reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
}
} // namespace

class RmsNormQuantV3TilingEmpty : public RmsNormQuantV2RegbaseTilingBase {
public:
    explicit RmsNormQuantV3TilingEmpty(gert::TilingContext* context) : RmsNormQuantV2RegbaseTilingBase(context) {}

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override { return true; }
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override
    {
        return GET_TPL_TILING_KEY(static_cast<uint64_t>(COMPUTE_MODE_REDUCE_EMPTY));
    }

private:
    ge::graphStatus SetRstdStrides();
    RmsNormQuantV2RegbaseEmptyTilingData tilingData_{};
    uint32_t usedCoreNum_{1};
};

ge::graphStatus RmsNormQuantV3TilingEmpty::GetShapeAttrsInfo()
{
    const auto* x = context_->GetInputShape(X_INDEX);
    OP_CHECK_IF(
        x == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x", "required input shape is missing"),
        return ge::GRAPH_FAILED);
    if (!ops::rms_norm_quant::HasEmptyDim(x->GetStorageShape())) {
        return ge::GRAPH_PARAM_INVALID;
    }
    const auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                ReportEmptyTilingError(context_->GetNodeName(), "Empty tiling: attribute storage is missing"),
                return ge::GRAPH_FAILED);
    const auto* outputRstd = attrs->GetAttrNum() > OUTPUT_RSTD_ATTR_INDEX ? attrs->GetBool(OUTPUT_RSTD_ATTR_INDEX) :
                                                                            nullptr;
    // All-empty outputs belong to GE/ACLNN; only a nonempty requested rstd needs a kernel.
    OP_CHECK_IF(outputRstd == nullptr || !*outputRstd,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "output_rstd",
                    "empty-reduction tiling requires true; all-empty outputs must be handled by the framework"),
                return ge::GRAPH_FAILED);
    tilingData_ = {};
    tilingParams.rstdFlag = 1;
    OP_CHECK_IF(!CheckShapeNull() || !CheckOptionalInput() || !CheckInputShapeDim() || !CheckInputShapeValue() ||
                    !CheckInputDtype() || !CheckOutputDtype(),
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Invalid empty-reduction input/output parameters."),
                return ge::GRAPH_FAILED);

    auto expected = x->GetStorageShape();
    const auto& gamma = context_->GetInputShape(GAMMA_INDEX)->GetStorageShape();
    const size_t normRank = gamma.IsScalar() ? 1 : gamma.GetDimNum();
    for (size_t axis = expected.GetDimNum() - normRank; axis < expected.GetDimNum(); ++axis) {
        expected.SetDim(axis, 1);
    }
    const auto* rstd = context_->GetOutputShape(RSTD_INDEX);
    OP_CHECK_IF(
        rstd == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "rstd", "required output shape is missing"),
        return ge::GRAPH_FAILED);
    const auto& shape = rstd->GetOriginShape();
    const bool scalarRstd = expected.GetDimNum() == 1 && shape.IsScalar();
    OP_CHECK_IF(
        (!scalarRstd && shape != expected) || shape.GetDimNum() > MAX_RSTD_RANK,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "rstd", Ops::Base::ToString(shape).c_str(),
                                              "rstd must preserve batch axes and set reduction axes to 1"),
        return ge::GRAPH_FAILED);
    return SetRstdStrides();
}

ge::graphStatus RmsNormQuantV3TilingEmpty::SetRstdStrides()
{
    const auto& shape = context_->GetOutputShape(RSTD_INDEX)->GetOriginShape();
    const auto* strides = context_->GetOutputStride(RSTD_INDEX);
    if (strides != nullptr && strides->GetDimNum() == 0) {
        strides = nullptr;
    }
    OP_CHECK_IF(strides != nullptr && strides->GetDimNum() != shape.GetDimNum(),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "rstd.strides",
                                                         "stride rank must match the logical shape rank"),
                return ge::GRAPH_FAILED);
    tilingData_.rstdRank = shape.GetDimNum();
    uint64_t count = 1;
    uint64_t maxPhysicalIndex = 0;
    for (size_t axis = shape.GetDimNum(); axis > 0; --axis) {
        const size_t index = axis - 1;
        const int64_t dim = shape.GetDim(index);
        OP_CHECK_IF(
            dim <= 0 || static_cast<uint64_t>(dim) > MAX_FLOAT_ELEMENTS / count,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "rstd", Ops::Base::ToString(shape).c_str(),
                                                  "dimensions must be positive and storage bytes must fit int64"),
            return ge::GRAPH_FAILED);
        const int64_t stride = strides == nullptr ? static_cast<int64_t>(count) : strides->GetStride(index);
        OP_CHECK_IF(stride < 0 || (dim > 1 &&
                                   static_cast<uint64_t>(stride) > (MAX_FLOAT_ELEMENTS - maxPhysicalIndex) / (dim - 1)),
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        context_->GetNodeName(), "rstd.strides",
                        "strides must be nonnegative and the physical byte offset must fit int64"),
                    return ge::GRAPH_FAILED);
        tilingData_.rstdShape[index] = dim;
        tilingData_.rstdStrides[index] = stride;
        if (dim > 1 && static_cast<uint64_t>(stride) != count) {
            tilingData_.nonContiguous = 1;
        }
        maxPhysicalIndex += static_cast<uint64_t>(dim - 1) * stride;
        count *= dim;
    }
    const int64_t offset = context_->OutputIsView(RSTD_INDEX) ? context_->GetOutputOffset(RSTD_INDEX) : 0;
    OP_CHECK_IF(offset < 0 || static_cast<uint64_t>(offset) > MAX_FLOAT_ELEMENTS - maxPhysicalIndex,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "rstd.offset",
                    "view offset must be nonnegative and the physical byte offset must fit int64"),
                return ge::GRAPH_FAILED);
    tilingData_.rstdElements = count;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormQuantV3TilingEmpty::GetPlatformInfo()
{
    OP_CHECK_IF(context_->GetPlatformInfo() == nullptr,
                ReportEmptyTilingError(context_->GetNodeName(), "Empty tiling: platform info is missing"),
                return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    tilingParams.totalCoreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, tilingParams.maxUbSize);
    OP_CHECK_IF(
        tilingParams.totalCoreNum <= 0 || tilingParams.maxUbSize < EMPTY_UB_BYTES,
        ReportEmptyTilingError(
            context_->GetNodeName(),
            "Empty reduction requires a positive AIV count and at least 4 KiB UB; check the platform configuration"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormQuantV3TilingEmpty::DoOpTiling()
{
    const int64_t offset = context_->GetOutputOffset(RSTD_INDEX);
    const bool unaligned = context_->OutputIsView(RSTD_INDEX) && offset % FLOATS_PER_BLOCK != 0;
    usedCoreNum_ = 1;
    if (tilingData_.nonContiguous != 0 || unaligned) {
        // A single writer avoids sharing partial blocks between cores for arbitrary output views.
        tilingData_.perCoreElements = tilingData_.rstdElements;
    } else {
        const auto blocks = Ops::Base::CeilDiv(tilingData_.rstdElements, FLOATS_PER_BLOCK);
        tilingData_.perCoreElements = Ops::Base::CeilDiv(blocks, static_cast<uint64_t>(tilingParams.totalCoreNum)) *
                                      FLOATS_PER_BLOCK;
        usedCoreNum_ = Ops::Base::CeilDiv(tilingData_.rstdElements, tilingData_.perCoreElements);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormQuantV3TilingEmpty::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    auto* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspace == nullptr,
                ReportEmptyTilingError(context_->GetNodeName(), "Empty tiling: workspace metadata is missing"),
                return ge::GRAPH_FAILED);
    workspace[0] = 0;
    auto* raw = context_->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr || raw->GetData() == nullptr,
                ReportEmptyTilingError(context_->GetNodeName(), "Empty tiling: raw tiling buffer is missing"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(raw->GetCapacity() < sizeof(tilingData_) ||
                    memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != 0,
                ReportEmptyTilingError(context_->GetNodeName(),
                                       "Empty tiling: failed to write tiling data; check buffer capacity"),
                return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData_));
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormQuantV3, RmsNormQuantV3TilingEmpty, 50);
} // namespace optiling
