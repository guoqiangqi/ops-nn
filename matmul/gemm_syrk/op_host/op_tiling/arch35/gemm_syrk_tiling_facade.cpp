/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_tiling_facade.cpp
 * \brief GemmSyrk tiling facade implementation. Maps the syrk inputs
 * (a: [..., m, k], c: [..., m, m]) onto the matmul arg model with n == m and
 * B == A; the kernel reuses a's address as the transposed B operand.
 */
#include "gemm_syrk_tiling_facade.h"

#include <cstdint>

#include "error_util.h"
#include "matmul/common/op_host/log_format_util.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_compile_info_advanced.h"
#include "gemm_syrk_tiling_strategy.h"

namespace {
constexpr size_t A_IDX = 0;
constexpr size_t C_IDX = 1;
constexpr size_t ALPHA_ATTR_INDEX = 0;
constexpr size_t BETA_ATTR_INDEX = 1;
constexpr size_t MIN_SHAPE_DIM = 2;
constexpr size_t MAX_SHAPE_DIM = 3;
constexpr uint64_t NUM_TWO = 2UL;
} // namespace

namespace optiling {
namespace gemm_syrk {

ge::graphStatus GemmSyrkTiling::ValidateInputsNotNull()
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(A_IDX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(A_IDX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(C_IDX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(C_IDX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputDesc(0));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputShape(0));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs->GetAttrPointer<float>(ALPHA_ATTR_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs->GetAttrPointer<float>(BETA_ATTR_INDEX));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::DetectOptionalInputs()
{
    // GemmSyrk has no optional inputs.
    return ge::GRAPH_SUCCESS;
}

void GemmSyrkTiling::ExtractFormat()
{
    // The B operand is A itself, so bFormat mirrors aFormat. The in-place c
    // shares the output port's format (same-name input/output alias).
    ge::Format formatA =
        static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(A_IDX)->GetStorageFormat()));
    ge::Format formatOut = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetOutputDesc(0)->GetStorageFormat()));
    args_.aFormat = (formatA != ge::FORMAT_FRACTAL_NZ) ? ge::FORMAT_ND : formatA;
    args_.bFormat = args_.aFormat;
    args_.outFormat = (formatOut != ge::FORMAT_FRACTAL_NZ) ? ge::FORMAT_ND : formatOut;
}

ge::graphStatus GemmSyrkTiling::ValidateFormat()
{
    // The Blaze syrk path only supports ND tensors.
    if (args_.aFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            args_.opName, "a, c",
            Ops::NN::FormatString("%s, %s", (args_.aFormat == ge::FORMAT_ND) ? "ND" : "FRACTAL_NZ",
                                  (args_.outFormat == ge::FORMAT_ND) ? "ND" : "FRACTAL_NZ")
                .c_str(),
            Ops::NN::FormatString("The formats of %s must be %s", "a, c", "ND").c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void GemmSyrkTiling::ExtractDtype()
{
    // a and c share one dtype; B is A, so bType mirrors aType.
    args_.aType = context_->GetInputDesc(A_IDX)->GetDataType();
    args_.bType = args_.aType;
    args_.cType = context_->GetOutputDesc(0)->GetDataType();
    args_.x3Type = context_->GetInputDesc(C_IDX)->GetDataType();
    args_.aDtypeSize = ge::GetSizeByDataType(args_.aType);
    args_.bDtypeSize = args_.aDtypeSize;
}

ge::graphStatus GemmSyrkTiling::ExtractTranspose()
{
    // GemmSyrk fixes op(A) = A and op(B) = A^T inside the kernel layout.
    args_.isATrans = false;
    args_.isBTrans = false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ExtractMKN()
{
    const gert::Shape& aShape = context_->GetInputShape(A_IDX)->GetOriginShape();
    const gert::Shape& cShape = context_->GetInputShape(C_IDX)->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    const size_t cDimNum = cShape.GetDimNum();
    if (aDimNum < MIN_SHAPE_DIM || aDimNum > MAX_SHAPE_DIM || aDimNum != cDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            args_.opName, "a, c", Ops::NN::FormatString("%zu, %zu", aDimNum, cDimNum).c_str(),
            "the shape dims of a and c must be the same and within the range [2, 3]");
        return ge::GRAPH_FAILED;
    }
    args_.mValue = static_cast<uint64_t>(aShape[aDimNum - 2]);
    args_.kValue = static_cast<uint64_t>(aShape[aDimNum - 1]);
    // Syrk: N == M, read from the square c for consistency.
    args_.nValue = static_cast<uint64_t>(cShape[cDimNum - 1]);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ValidateShape()
{
    const gert::Shape& aShape = context_->GetInputShape(A_IDX)->GetOriginShape();
    const gert::Shape& cShape = context_->GetInputShape(C_IDX)->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    const size_t cDimNum = cShape.GetDimNum();
    // c must be square and consistent with a: a is [..., m, k], c is [..., m, m].
    if (static_cast<uint64_t>(cShape[cDimNum - 2]) != args_.mValue ||
        static_cast<uint64_t>(cShape[cDimNum - 1]) != args_.mValue || args_.nValue != args_.mValue) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "a, c",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(aShape).c_str(), Ops::Base::ToString(cShape).c_str())
                .c_str(),
            "a must be [..., m, k] and c must be the square matrix [..., m, m]");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i + 2 < aDimNum; ++i) {
        if (aShape[i] != cShape[i]) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                args_.opName, "a, c",
                Ops::NN::FormatString("%s, %s", Ops::Base::ToString(aShape).c_str(),
                                      Ops::Base::ToString(cShape).c_str())
                    .c_str(),
                "the batch-axis of a and c must be the same, in-place update does not support broadcast");
            return ge::GRAPH_FAILED;
        }
    }
    auto isValidDimValue = [](uint64_t dim) -> bool { return dim > 0UL && dim <= static_cast<uint64_t>(INT32_MAX); };
    if (!isValidDimValue(args_.mValue) || !isValidDimValue(args_.kValue) || !isValidDimValue(args_.nValue)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "a, c",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(aShape).c_str(), Ops::Base::ToString(cShape).c_str())
                .c_str(),
            Ops::NN::FormatString("%s of %s must be within the range %s", "m, k, n", "a, c", "(0, INT32_MAX]").c_str());
        return ge::GRAPH_FAILED;
    }
    // The Blaze syrk path accumulates over k; k == 0 is handled by aclnnGemmSyrk
    // with an elementwise beta * C scaling instead of this kernel.
    if (args_.kValue == 0UL) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            args_.opName, "a", Ops::Base::ToString(aShape).c_str(),
            "the k-axis of a must be a positive number for the GemmSyrk kernel");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ValidateBias()
{
    // GemmSyrk has no bias input.
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ValidateDtype()
{
    std::vector<ge::DataType> dtype = {args_.aType, args_.bType, args_.cType};
    auto supportList = GetDtypeSupportList();
    for (auto& supported : supportList) {
        if (std::equal(dtype.begin(), dtype.end(), supported.begin())) {
            return ge::GRAPH_SUCCESS;
        }
    }
    std::string incorrectDtypes = Ops::Base::ToString(args_.aType) + ", " + Ops::Base::ToString(args_.bType) + ", " +
                                  Ops::Base::ToString(args_.cType);
    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
        args_.opName, "a, c", incorrectDtypes.c_str(),
        Ops::NN::FormatString("a and c must use the same dtype, either FLOAT16 or BF16").c_str());
    return ge::GRAPH_FAILED;
}

ge::graphStatus GemmSyrkTiling::ValidateOpSpecific()
{
    auto compileInfo = reinterpret_cast<const MatmulV3CompileInfo*>(context_->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    if (compileInfo->aicNum == 0UL) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(args_.opName, "aicNum", "0",
                                               "compileInfo.aicNum must be a positive number");
        return ge::GRAPH_FAILED;
    }
    // The Blaze FmmWithScaleAdd path is MIX (1 AIC : 2 AIV) with splitM fixpipe.
    if (compileInfo->aivNum != (compileInfo->aicNum * NUM_TWO)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            args_.opName, "aivNum, aicNum",
            Ops::NN::FormatString("%lu, %lu", compileInfo->aivNum, compileInfo->aicNum).c_str(),
            "GemmSyrk requires aivNum == aicNum * 2");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ExtractMatrixBatchInfo()
{
    const gert::Shape& aShape = context_->GetInputShape(A_IDX)->GetOriginShape();
    const gert::Shape& cShape = context_->GetOutputShape(0)->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    const size_t cDimNum = cShape.GetDimNum();
    batchInfo_.batchA3 = aDimNum > 2 ? aShape.GetDim(aDimNum - 3) : 1UL;
    batchInfo_.batchA2 = 1UL;
    batchInfo_.batchA1 = 1UL;
    batchInfo_.batchA0 = 1UL;
    // The B operand is A itself.
    batchInfo_.batchB3 = batchInfo_.batchA3;
    batchInfo_.batchB2 = batchInfo_.batchA2;
    batchInfo_.batchB1 = batchInfo_.batchA1;
    batchInfo_.batchB0 = batchInfo_.batchA0;
    batchInfo_.batchC3 = cDimNum > 2 ? cShape.GetDim(cDimNum - 3) : 1UL;
    batchInfo_.batchC2 = 1UL;
    batchInfo_.batchC1 = 1UL;
    batchInfo_.batchC0 = 1UL;
    batchInfo_.batchA = batchInfo_.batchA0 * batchInfo_.batchA1 * batchInfo_.batchA2 * batchInfo_.batchA3;
    batchInfo_.batchB = batchInfo_.batchA;
    batchInfo_.batchC = batchInfo_.batchC0 * batchInfo_.batchC1 * batchInfo_.batchC2 * batchInfo_.batchC3;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ValidateMatrixBatchInfo()
{
    // No MergeBatchAndMAxis here: folding the batch axis into M would compute
    // cross-batch blocks and corrupt the in-place [batch, m, m] output layout.
    if (batchInfo_.batchA == 0UL || batchInfo_.batchC == 0UL) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "a, c",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(context_->GetInputShape(A_IDX)->GetOriginShape()).c_str(),
                                  Ops::Base::ToString(context_->GetOutputShape(0)->GetOriginShape()).c_str())
                .c_str(),
            "the batch-axis of a and c must be a positive number");
        return ge::GRAPH_FAILED;
    }
    if (batchInfo_.batchA != batchInfo_.batchC) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "a, c",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(context_->GetInputShape(A_IDX)->GetOriginShape()).c_str(),
                                  Ops::Base::ToString(context_->GetOutputShape(0)->GetOriginShape()).c_str())
                .c_str(),
            "the batch-axis of a and c must be the same, in-place update does not support broadcast");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ExtractOptionalBatchInfo()
{
    batchInfo_.batchBias = 1UL;
    args_.batchInfo = &batchInfo_;
    // c is the in-place addend, it always carries the full batch.
    args_.batchX3 = batchInfo_.batchC;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkTiling::ValidateOptionalBatchInfo()
{
    // GemmSyrk has no bias input.
    return ge::GRAPH_SUCCESS;
}

const char* GemmSyrkTiling::GetRegistryOpType() const
{
    return "GemmSyrk";
}

std::vector<int32_t> GemmSyrkTiling::GetRegistryPriorities(NpuArch npuArch) const
{
    return strategy::GetGemmSyrkPriorities(npuArch);
}

std::vector<std::vector<ge::DataType>> GemmSyrkTiling::GetDtypeSupportList() const
{
    // a, b(=a), c
    return {{ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16}, {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16}};
}
} // namespace gemm_syrk
} // namespace optiling
