/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <climits>
#include <string>
#include "error_util.h"
#include "common/op_host/op_tiling/tiling_type.h"
#include "error_util.h"
#include "log/log.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_infos_def.h"
#include "quant_batch_matmul_inplace_add_tiling.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../../../quant_batch_matmul_v3/op_host/op_tiling/platform_util.h"
#include "../../../quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_compile_info.h"

using namespace Ops::NN;
using namespace QuantBatchMatmulInplaceAddTilingConstant;
using namespace QMMIA;
using namespace QuantBatchMatmulInplaceAddArch35TilingKey;
using Ops::NN::GenTiling;
using Ops::NN::TilingPrepareForOpCache;
using Ops::Base::CeilDiv;
using Ops::NN::Optiling::TilingRegistry;

namespace optiling{
namespace {
constexpr const char* QBMMIA_OP_NAME = "QuantBatchMatmulInplaceAdd";

const char* GetQbmmiaOpName(const char* opName)
{
    return (opName == nullptr || opName[0] == '\0') ? QBMMIA_OP_NAME : opName;
}

const char* GetQbmmiaOpName(const gert::TilingContext* context)
{
    return context == nullptr ? QBMMIA_OP_NAME : GetQbmmiaOpName(context->GetNodeName());
}

std::string ShapeToString(const gert::Shape& shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i > 0) {
            result += ", ";
        }
        result += std::to_string(shape.GetDim(i));
    }
    result += "]";
    return result;
}
} // namespace

bool QuantBatchMatmulInplaceAddTiling::InitMatmulSize(const gert::Shape &x1Shape, const gert::Shape &x2Shape)
{
    auto x1ShapeLen = x1Shape.GetDimNum();
    auto x2ShapeLen = x2Shape.GetDimNum();
    if (x1ShapeLen < X1_MINIMUM_DIMENSION_LENGTH || x2ShapeLen < X2_MINIMUM_DIMENSION_LENGTH) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            GetQbmmiaOpName(context_), "x1, x2",
            (std::string("x1=") + std::to_string(x1ShapeLen) + ", x2=" + std::to_string(x2ShapeLen)).c_str(),
            "x1 and x2 shape ranks must be greater than or equal to 2.");
        return false;
    }

    auto x1Inner = x1Shape.GetDim(x1ShapeLen - LAST_FIRST_DIM_INDEX);
    auto x1Outer = x1Shape.GetDim(x1ShapeLen - LAST_SECOND_DIM_INDEX);
    auto x2Inner = x2Shape.GetDim(x2ShapeLen - LAST_FIRST_DIM_INDEX);
    auto x2Outer = x2Shape.GetDim(x2ShapeLen - LAST_SECOND_DIM_INDEX);
    inputParams_.mSize = static_cast<uint64_t>(inputParams_.transA ? x1Inner : x1Outer);
    inputParams_.kSize = static_cast<uint64_t>(inputParams_.transA ? x1Outer : x1Inner);
    inputParams_.nSize = static_cast<uint64_t>(inputParams_.transB ? x2Outer : x2Inner);
    return true;
}

bool QuantBatchMatmulInplaceAddTiling::ValidateQuantParams(
    const gert::Shape &x1ScaleShape, const gert::Shape &scaleShape)
{
    if (inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0) {
        return CheckParamsForMxQuant(x1ScaleShape, scaleShape);
    }
    return CheckParamsForPerTensorQuant(x1ScaleShape, scaleShape);
}

QuantBatchMatmulInplaceAddTiling::QuantBatchMatmulInplaceAddTiling(gert::TilingContext* context)
    : AdaptiveSlidingWindowBasicAPITiling(context), tilingData_(tilingDataSelf_)
{
    Reset();
}

QuantBatchMatmulInplaceAddTiling::QuantBatchMatmulInplaceAddTiling(
    gert::TilingContext* context, QMMIA::QuantBatchMatmulInplaceAddTilingData* out)
    : AdaptiveSlidingWindowBasicAPITiling(context, nullptr), tilingData_(*out)
{
    Reset();
    InitCompileInfo();
    inputParams_.Reset();
}

void QuantBatchMatmulInplaceAddTiling::Reset()
{
    if (!isTilingOut_) {
        tilingData_ = QMMIA::QuantBatchMatmulInplaceAddTilingData();
        OP_TILING_CHECK(memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                                 0, context_->GetRawTilingData()->GetCapacity()) != EOK,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Fail to clear tiling data"), return);
    }
}

bool QuantBatchMatmulInplaceAddTiling::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(inputParams_.opName, "Attrs is nullptr."), return false);
    OP_CHECK_IF(
        attrs->GetAttrNum() < ATTR_INDEX_NUMBERS,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            GetQbmmiaOpName(context_), "attrs", std::to_string(attrs->GetAttrNum()).c_str(),
            (std::string("The number of attrs must be greater than or equal to ") +
             std::to_string(ATTR_INDEX_NUMBERS) + ".").c_str()),
        return false);
    const bool* transposeXPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANSPOSE_X1);
    OP_CHECK_IF(transposeXPtr == nullptr, OP_LOGE(context_->GetNodeName(), "Attr transopseX is nullptr"), return false);
    const bool* transposeWeightPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANSPOSE_X2);
    OP_CHECK_IF(transposeWeightPtr == nullptr, OP_LOGE(context_->GetNodeName(), "Attr transposeWeight is nullptr"),
                return false);
    const int64_t* groupSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_GROUP_SIZE);
    OP_CHECK_IF(groupSizePtr == nullptr, OP_LOGE(context_->GetNodeName(), "Attr groupSize is nullptr"), return false);
    inputParams_.groupSize = *groupSizePtr;
    inputParams_.transA = *transposeXPtr;
    inputParams_.transB = *transposeWeightPtr;
    if (inputParams_.groupSize != 0ULL) {
        inputParams_.groupSizeK = inputParams_.groupSize & GROUP_MKN_BIT_SIZE;
        inputParams_.groupSizeN = (inputParams_.groupSize >> 16U) & GROUP_MKN_BIT_SIZE; // 16 is the bit size of MKN group size
        inputParams_.groupSizeM = (inputParams_.groupSize >> 32U) & GROUP_MKN_BIT_SIZE; // groupSizeM start at 32 bit of groupSize
    }

    return true;
}

bool QuantBatchMatmulInplaceAddTiling::AnalyzeDtype()
{
    auto xDesc = context_->GetInputDesc(X1_INDEX);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE(context_->GetNodeName(), "Input xDesc is nullptr."), return false);
    inputParams_.aDtype = xDesc->GetDataType();
    auto wDesc = context_->GetInputDesc(X2_INDEX);
    OP_CHECK_IF(wDesc == nullptr, OP_LOGE(context_->GetNodeName(), "Input wDesc is nullptr."), return false);
    inputParams_.bDtype = wDesc->GetDataType();
    auto scaleDesc = context_->GetInputDesc(X2_SCALE_INDEX);
    inputParams_.scaleDtype = scaleDesc != nullptr ? scaleDesc->GetDataType() : inputParams_.scaleDtype;
    auto pertokenScaleDesc = context_->GetOptionalInputDesc(X1_SCALE_INDEX);
    inputParams_.perTokenScaleDtype =
        pertokenScaleDesc != nullptr ? pertokenScaleDesc->GetDataType() : inputParams_.perTokenScaleDtype;
    auto outDesc = context_->GetOutputDesc(Y_OUTPUT_INDEX);
    OP_CHECK_IF(outDesc == nullptr, OP_LOGE(context_->GetNodeName(), "Output outDesc is nullptr."), return false);
    inputParams_.cDtype = outDesc->GetDataType();

    return CheckDtype();
}

bool QuantBatchMatmulInplaceAddTiling::IsFp8Dtype(const ge::DataType dtype) const
{
    return (dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2);
}

bool QuantBatchMatmulInplaceAddTiling::IsHiFloat8Dtype(const ge::DataType dtype) const
{
    return dtype == ge::DT_HIFLOAT8;
}

bool QuantBatchMatmulInplaceAddTiling::CheckDtype()
{
    OP_CHECK_IF(inputParams_.cDtype != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                GetQbmmiaOpName(context_), "yRef",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                "With DT_FLOAT8_E4M3FN/DT_FLOAT8_E5M2 inputs, yRef dtype must be DT_FLOAT."),
            return false);
    OP_CHECK_IF(
        inputParams_.transA != true || inputParams_.transB != false,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            GetQbmmiaOpName(context_), "transposeX1, transposeX2",
            (std::string("transposeX1=") + (inputParams_.transA ? "true" : "false") +
             ", transposeX2=" + (inputParams_.transB ? "true" : "false")).c_str(),
            "Only transposeX1=true and transposeX2=false are supported."),
        return false);
    bool isFp8 = IsFp8Dtype(inputParams_.aDtype) && IsFp8Dtype(inputParams_.bDtype);
    bool isHiFloat8 = IsHiFloat8Dtype(inputParams_.aDtype) && IsHiFloat8Dtype(inputParams_.bDtype);
    if (isFp8) {
        OP_CHECK_IF(
            inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0 || inputParams_.perTokenScaleDtype != ge::DT_FLOAT8_E8M0,
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                GetQbmmiaOpName(context_), "x1Scale, x2Scale",
                (std::string("x1Scale=") +
                 ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype) + ", x2Scale=" +
                 ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype)).c_str(),
                "With DT_FLOAT8_E4M3FN/DT_FLOAT8_E5M2 inputs, x1Scale and x2Scale dtypes must be DT_FLOAT8_E8M0."),
            return false);
    } else if (isHiFloat8) {
        OP_CHECK_IF(
            inputParams_.scaleDtype != ge::DT_FLOAT || inputParams_.perTokenScaleDtype != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                GetQbmmiaOpName(context_), "x1Scale, x2Scale",
                (std::string("x1Scale=") +
                 ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype) + ", x2Scale=" +
                 ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype)).c_str(),
                "With DT_HIFLOAT8 inputs, x1Scale and x2Scale dtypes must be DT_FLOAT."),
            return false);
    } else {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            GetQbmmiaOpName(context_), "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "x1 and x2 dtypes must both be DT_FLOAT8_E4M3FN/DT_FLOAT8_E5M2 or both be DT_HIFLOAT8.");
        return false;
    }
    return true;
}

bool QuantBatchMatmulInplaceAddTiling::CheckShapeVaild(const gert::Shape &x1Shape, const gert::Shape &x2Shape) const
{
    auto x1ShapeLength = x1Shape.GetDimNum();
    auto x2ShapeLength = x2Shape.GetDimNum();
    OP_CHECK_IF(x1ShapeLength != X1_MINIMUM_DIMENSION_LENGTH || x2ShapeLength != X2_MINIMUM_DIMENSION_LENGTH,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    GetQbmmiaOpName(context_), "x1, x2",
                    (std::string("x1=") + std::to_string(x1ShapeLength) + ", x2=" +
                     std::to_string(x2ShapeLength)).c_str(),
                    "x1 and x2 shape ranks must both be 2."),
                return false);
    auto x2KDimValue =
        static_cast<uint64_t>(inputParams_.transB ? x2Shape.GetDim(1) : // 1 is index for the second dim
                                                    x2Shape.GetDim(0));
    auto x1KDimValue =
        static_cast<uint64_t>(inputParams_.transA ? x1Shape.GetDim(0) :
                                                    x1Shape.GetDim(1));
    OP_CHECK_IF(x1KDimValue != x2KDimValue,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    GetQbmmiaOpName(context_), "x1, x2",
                    (std::string("x1=") + ShapeToString(x1Shape) + ", x2=" + ShapeToString(x2Shape)).c_str(),
                    "The k dimension of x1 and x2 must be equal."),
                return false);
    return true;
}

bool QuantBatchMatmulInplaceAddTiling::CheckParamsForMxQuant(const gert::Shape &x1ScaleShape, const gert::Shape &x2ScaleShape) const
{
    auto x1ScaleDimNum = x1ScaleShape.GetDimNum();
    auto x2ScaleDimNum = x2ScaleShape.GetDimNum();
    OP_CHECK_IF(x1ScaleDimNum != MX_X1_SCALE_DIM,
               OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                   GetQbmmiaOpName(inputParams_.opName), "x1Scale", std::to_string(x1ScaleDimNum).c_str(),
                   "In mx quant mode, x1Scale rank must be 3."), return false);
    OP_CHECK_IF(x2ScaleDimNum != MX_X2_SCALE_DIM,
               OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                   GetQbmmiaOpName(inputParams_.opName), "x2Scale", std::to_string(x2ScaleDimNum).c_str(),
                   "In mx quant mode, x2Scale rank must be 3."), return false);
    auto x2ScaleNDim =
        static_cast<uint64_t>(inputParams_.transB ? x2ScaleShape.GetDim(0) :
                                                    x2ScaleShape.GetDim(1)); // 1 is index for the second dim
    auto x2ScaleKDim =
        static_cast<uint64_t>(inputParams_.transB ? x2ScaleShape.GetDim(1) : // 1 is index for the second dim
                                                    x2ScaleShape.GetDim(0));
    auto x1ScaleMDim =
        static_cast<uint64_t>(inputParams_.transA ? x1ScaleShape.GetDim(1) :
                                                    x1ScaleShape.GetDim(0));
    auto x1ScaleKDim =
        static_cast<uint64_t>(inputParams_.transA ? x1ScaleShape.GetDim(0) :
                                                    x1ScaleShape.GetDim(1));
    auto x1ScaleLastDim = static_cast<uint64_t>(x1ScaleShape.GetDim(MX_X1_SCALE_DIM - 1));
    auto x2ScaleLastDim = static_cast<uint64_t>(x2ScaleShape.GetDim(MX_X2_SCALE_DIM - 1));
    auto expectedKDimValue = CeilDiv(inputParams_.kSize, MXFP_BASEK_FACTOR);
    OP_CHECK_IF(x2ScaleKDim != expectedKDimValue || x2ScaleNDim != inputParams_.nSize || x2ScaleLastDim != MXFP_MULTI_BASE_SIZE,
               OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                   GetQbmmiaOpName(inputParams_.opName), "x2Scale", ShapeToString(x2ScaleShape).c_str(),
                   (std::string("In mx quant mode, x2Scale transformed shape must be (ceil(kSize / 64), nSize, 2), "
                                "expected (") +
                    std::to_string(expectedKDimValue) + ", " + std::to_string(inputParams_.nSize) + ", " +
                    std::to_string(MXFP_MULTI_BASE_SIZE) + ").").c_str()), return false);
    OP_CHECK_IF(x1ScaleMDim != inputParams_.mSize || x1ScaleKDim != expectedKDimValue ||
                   x1ScaleLastDim != MXFP_MULTI_BASE_SIZE,
               OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                   GetQbmmiaOpName(inputParams_.opName), "x1Scale", ShapeToString(x1ScaleShape).c_str(),
                   (std::string("In mx quant mode, x1Scale transformed shape must be (ceil(kSize / 64), mSize, 2), "
                                "expected (") +
                    std::to_string(expectedKDimValue) + ", " + std::to_string(inputParams_.mSize) + ", " +
                    std::to_string(MXFP_MULTI_BASE_SIZE) + ").").c_str()), return false);
    return true;
}

bool QuantBatchMatmulInplaceAddTiling::CheckParamsForPerTensorQuant(
    const gert::Shape &x1ScaleShape, const gert::Shape &x2ScaleShape) const
{
    OP_CHECK_IF(
        x1ScaleShape.GetDimNum() != 1 || x2ScaleShape.GetDimNum() != 1,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            GetQbmmiaOpName(inputParams_.opName), "x1Scale, x2Scale",
            (std::string("x1Scale=") + std::to_string(x1ScaleShape.GetDimNum()) + ", x2Scale=" +
             std::to_string(x2ScaleShape.GetDimNum())).c_str(),
            "In per-tensor quant mode, x1Scale and x2Scale ranks must both be 1."),
        return false);
    OP_CHECK_IF(
        x1ScaleShape.GetDim(0) != 1 || x2ScaleShape.GetDim(0) != 1,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            GetQbmmiaOpName(inputParams_.opName), "x1Scale, x2Scale",
            (std::string("x1Scale=") + ShapeToString(x1ScaleShape) + ", x2Scale=" +
             ShapeToString(x2ScaleShape)).c_str(),
            "In per-tensor quant mode, x1Scale and x2Scale shapes must both be [1]."),
        return false);
    return true;
}

bool QuantBatchMatmulInplaceAddTiling::AnalyzeInputs()
{
    auto x1Shape = GetX1Shape(X1_INDEX);
    auto x2Shape = GetX2Shape(X2_INDEX);
    auto scaleShape = GetScaleShape(X2_SCALE_INDEX);
    auto pertokenShape = GetPertokenShape(X1_SCALE_INDEX);
    OP_CHECK_IF(pertokenShape == nullptr, OP_LOGE(inputParams_.opName, "pertokenShape is nullptr."), return false);
    auto& x1ScaleShape = pertokenShape->GetStorageShape();
    inputParams_.isPertoken = pertokenShape != nullptr;

    inputParams_.hasBias = 0;   // qbmmia has no bias
    inputParams_.batchBias = 1; // qbmmia has no bias
    if (!InitMatmulSize(x1Shape, x2Shape)) {
        return false;
    }
    if (!AnalyzeGroupInfo(scaleShape, pertokenShape)) {
        return false;
    }
    inputParams_.batchA = GetBatchSize(x1Shape);
    inputParams_.batchB = GetBatchSize(x2Shape);
    AnalyzeBatchInfo(context_->GetInputShape(0)->GetOriginShape(), context_->GetInputShape(1)->GetOriginShape());
    OP_TILING_CHECK(!InferOutBatchDim(x1Shape, x2Shape),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        GetQbmmiaOpName(inputParams_.opName), "x1, x2",
                        (std::string("x1=") + ShapeToString(x1Shape) + ", x2=" + ShapeToString(x2Shape)).c_str(),
                        "Batch dimensions of x1 and x2 must be broadcastable."), return false);
    if (!SetQuantMode(scaleShape, pertokenShape) ||
        !ValidateQuantParams(x1ScaleShape, scaleShape) ||
        !CheckShapeVaild(x1Shape, x2Shape)) {
        return false;
    }
    OP_LOGD(
        inputParams_.opName, "batchA: %lu, batchB: %lu, batchC: %lu, isPerTensor: %s, isPertoken: %s",
        inputParams_.batchA, inputParams_.batchB, inputParams_.batchC,
        inputParams_.isPerTensor ? "true" : "false", inputParams_.isPertoken ? "true" : "false");
    return true;
}

uint64_t QuantBatchMatmulInplaceAddTiling::GetKernelType() const
{
    bool isHiFloat8TT = IsHiFloat8Dtype(inputParams_.aDtype) && IsHiFloat8Dtype(inputParams_.bDtype) &&
                        inputParams_.scaleDtype == ge::DT_FLOAT;
    if (isHiFloat8TT) {
        if (isAFullLoad_) {
            return TPL_CUBE_FIXPIPE_A_FULL_LOAD_WITH_MMAPI;
        }
        return TPL_CUBE_FIXPIPE_DEFAULT_LOAD_WITH_MMAPI;
    }
    return AdaptiveSlidingWindowTiling::GetKernelType();
}

ge::graphStatus QuantBatchMatmulInplaceAddTiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    tilingDataSize_ = sizeof(QMMIA::QuantBatchMatmulInplaceAddTilingData);
    return QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
}

uint64_t QuantBatchMatmulInplaceAddTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(
        static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB), GetKernelType());
}

REGISTER_TILING_TEMPLATE("QuantBatchMatmulInplaceAdd", QuantBatchMatmulInplaceAddTiling, 0);

static ge::graphStatus QuantBatchMatmulInplaceAddTilingFunc(gert::TilingContext* context)
{
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, "QuantBatchMatmulInplaceAdd", "TilingContext is null!");

    auto compileInfoPtr = context->GetCompileInfo<QuantBatchMatmulV3CompileInfo>();
    if (compileInfoPtr->supportL12BtBf16) {
        std::vector<int32_t> registerList = {0};
        OP_LOGD("QuantBatchMatmulInplaceAddTilingFunc", "Using the tiling strategy in the mx quant.");
        return TilingRegistry::GetInstance().DoTilingImpl(context, registerList);
    } else {
        OP_LOGD("QuantBatchMatmulInplaceAddTilingFunc",
                "Do op tiling failed, only supports on Ascend 950PR/Ascend 950DT for now.");
        return ge::GRAPH_FAILED;
    }
}

static ge::graphStatus TilingPrepareForQuantBatchMatmulInplaceAdd(gert::TilingParseContext* context)
{
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, "QuantBatchMatmulInplaceAdd", "TilingParseContext is null!");
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_LOGE_IF(platformInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "The platformInfoPtr is null!");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<QuantBatchMatmulV3CompileInfo>();
    OP_LOGE_IF(compileInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "The compileInfoPtr is null!");

    PlatformUtil::ParseRuntimePlatformInfo(*compileInfoPtr, context->GetNodeName(), *platformInfoPtr);

    compileInfoPtr->workspaceNum = ascendcPlatform.GetLibApiWorkSpaceSize();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();

    std::string platformRes;
    platformInfoPtr->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_fix_pipe_l0c2out", platformRes);
    compileInfoPtr->supportL0c2Out = !platformRes.empty();
    platformInfoPtr->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_data_move_l12bt", platformRes);
    compileInfoPtr->supportL12BtBf16 = (platformRes.find("bf16") != std::string::npos);
    platformInfoPtr->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_mmad", platformRes);
    compileInfoPtr->supportMmadS8S4 = (platformRes.find("s8s4") != std::string::npos);
    platformInfoPtr->GetPlatformRes("version", "SoC_version", compileInfoPtr->socVersionStr);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(QuantBatchMatmulInplaceAdd)
    .Tiling(QuantBatchMatmulInplaceAddTilingFunc)
    .TilingParse<QuantBatchMatmulV3CompileInfo>(TilingPrepareForQuantBatchMatmulInplaceAdd);
} // namespace optiling
