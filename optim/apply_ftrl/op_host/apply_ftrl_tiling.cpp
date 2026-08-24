/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_ftrl_tiling.cpp
 * \brief
 */
#include "apply_ftrl_tiling.h"

#include <graph/utils/type_utils.h>

#include <iostream>

#include "error_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_host/tiling_templates_registry.h"

using namespace ge;
using namespace ApplyFtrlOpTiling;

namespace optiling {
const size_t SYS_WORKSPACE = 16777216; // 16M
constexpr static int32_t SCALAR_INPUT_LR_INDEX = 4;
constexpr static int32_t INPUT_NUM = 8;
const static std::map<int32_t, string> TENSOR_INDEX_LIST = {{1, "accum"}, {2, "linear"}, {3, "grad"}};
const static std::map<int32_t, string> SCALAR_INDEX_LIST = {{4, "lr"}, {5, "l1"}, {6, "l2"}, {7, "lr_power"}};

ge::graphStatus ApplyFtrlRegbaseTiling::CheckScalarShape(int32_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    std::string paramName = SCALAR_INDEX_LIST.at(inputIdx);
    OP_CHECK_IF((!storageShape.IsScalar() && storageShape.GetShapeSize() != 1),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), paramName.c_str(),
                                                      Ops::Base::ToString(storageShape).c_str(),
                                                      "The param must be a scalar(0D) or have shape size 1"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype)
{
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::CheckShapeAndType()
{
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputVarDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputVarDesc);
    auto inputDtype = inputVarDesc->GetDataType();
    // check scalar input
    for (const auto& pair : SCALAR_INDEX_LIST) {
        OP_CHECK_IF(
            CheckScalarShape(pair.first) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_SHAPEDIM(
                tilingContext_->GetNodeName(), pair.second.c_str(),
                std::to_string(tilingContext_->GetInputShape(pair.first)->GetStorageShape().GetDimNum()).c_str(), "0D"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(tilingContext_->GetInputDesc(pair.first)->GetDataType()))
                            .c_str(),
                        (string("The dtypes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    // check tensor input
    for (const auto& pair : TENSOR_INDEX_LIST) {
        OP_CHECK_IF(CheckSameShape(pair.first, inputStorageShape) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                        (Ops::Base::ToString(inputStorageShape) + " and " +
                         Ops::Base::ToString(tilingContext_->GetInputShape(pair.first)->GetStorageShape()))
                            .c_str(),
                        (string("The shapes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(tilingContext_->GetInputDesc(pair.first)->GetDataType()))
                            .c_str(),
                        (string("The dtypes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Self-written elementwise core-split (replaces atvoss ElewiseBaseTiling::DoTiling).
//
// WHY self-written instead of atvoss: the deployed graph kernel is the hand-written RegBase
// kernel (op_kernel/arch35/apply_ftrl_regbase.h), which does NOT execute the atvoss DAG.
// Since ubFormer is fully determined by the kernel's own per-dtype UB footprint, we compute
// the split directly and drop atvoss entirely.
//
// UB footprint: 7 payload tiles x depth-2 ping-pong + 7 single-buffered fp32 cross-stage
// carriers (accumNew + accum for Power base ; powNew + pow for Power result ; quad + linearNew
// for VF2->VF3 ; negLrPow for tensor-tensor Power) => fp32 84 B/elem, fp16/bf16 56 B/elem.
ge::graphStatus ApplyFtrlRegbaseTiling::DoElewiseTiling()
{
    int32_t FP32_VL = static_cast<int32_t>(Ops::Base::GetVRegSize(tilingContext_) / sizeof(float));
    // Kernel per-element UB demand (op_kernel/arch35/apply_ftrl_regbase.h):
    //   7 payload tiles, depth-2 double-buffered  => NUM_DB_TILES * DB_DEPTH * sizeof(dtype)
    //   + 6 single-buffered fp32 cross-stage carriers => NUM_FP32_CARRIERS * sizeof(fp32)
    // => fp32 = 7*2*4 + 6*4 = 80 B/elem ; fp16/bf16 = 7*2*2 + 6*4 = 52 B/elem.
    constexpr int32_t NUM_DB_TILES = 7;      // payload tiles that are double-buffered
    constexpr int32_t DB_DEPTH = 2;          // ping-pong depth
    constexpr int32_t NUM_FP32_CARRIERS = 7; // single-buffered fp32 cross-stage carriers
    constexpr int32_t FP32_BYTES = 4;

    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varDesc);
    ge::DataType varDType = varDesc->GetDataType();
    OP_CHECK_IF(
        varDType != ge::DT_FLOAT && varDType != ge::DT_FLOAT16 && varDType != ge::DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var",
                                  ge::TypeUtils::DataTypeToSerialString(varDType).c_str(), "fp32, fp16 or bf16"),
        return ge::GRAPH_FAILED);

    auto platformInfo = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int32_t coreNum = static_cast<int32_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(tilingContext_, "Get aiv core num failed"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(tilingContext_, "Get UB size failed"), return ge::GRAPH_FAILED);

    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    int64_t elemNum = 1;
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        int64_t dim = storageShape.GetDim(i);
        OP_CHECK_IF(dim <= 0, OP_LOGE(tilingContext_, "var dim %zu must be > 0, got %ld", i, dim),
                    return ge::GRAPH_FAILED);
        elemNum *= dim;
    }

    int32_t dtypeSize = (varDType == ge::DT_FLOAT) ? FP32_BYTES : 2;
    int32_t bytesPerElem = NUM_DB_TILES * DB_DEPTH * dtypeSize + NUM_FP32_CARRIERS * FP32_BYTES;
    int32_t ubFormer = static_cast<int32_t>(ubSize / static_cast<uint64_t>(bytesPerElem));
    ubFormer = (ubFormer / FP32_VL) * FP32_VL;
    if (ubFormer <= 0) {
        ubFormer = FP32_VL;
    }

    auto ceilDiv = [](int64_t a, int64_t b) -> int64_t { return (a + b - 1) / b; };

    int64_t blockFormer = ((ceilDiv(elemNum, coreNum) + FP32_VL - 1) / FP32_VL) * FP32_VL;
    if (blockFormer < FP32_VL) {
        blockFormer = FP32_VL;
    }
    int64_t blockNum = ceilDiv(elemNum, blockFormer);
    int64_t blockTail = elemNum - (blockNum - 1) * blockFormer;

    int64_t ubLoopOfFormerBlock = ceilDiv(blockFormer, ubFormer);
    int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * static_cast<int64_t>(ubFormer);
    int64_t ubLoopOfTailBlock = ceilDiv(blockTail, ubFormer);
    int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * static_cast<int64_t>(ubFormer);

    auto& t = tiling_->elewiseTiling;
    t.dim0 = elemNum;
    t.coreNum = coreNum;
    t.ubFormer = ubFormer;
    t.blockFormer = blockFormer;
    t.blockNum = blockNum;
    t.ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    t.ubLoopOfTailBlock = ubLoopOfTailBlock;
    t.ubTailOfFormerBlock = ubTailOfFormerBlock;
    t.ubTailOfTailBlock = ubTailOfTailBlock;
    t.elemNum = elemNum;
    t.scheMode = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = SYS_WORKSPACE;
    tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    tilingContext_->SetTilingKey(tilingKey);
    uint32_t numBlocks = static_cast<uint32_t>(tiling_->elewiseTiling.blockNum);
    OP_CHECK_IF(numBlocks <= 0, OP_LOGE(tilingContext_, "Get numBlocks failed"), return ge::GRAPH_FAILED);
    tilingContext_->SetBlockDim(numBlocks);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::RunTiling()
{
    if (tilingContext_ == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_, "Shape and dtype check failed."),
                return ge::GRAPH_FAILED);

    tiling_ = tilingContext_->GetTilingData<ApplyFtrlRegbaseTilingData>();
    OP_CHECK_IF((tiling_ == nullptr), OP_LOGE(tilingContext_, "Get ApplyFtrlRegbaseTiling from GE context failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(DoElewiseTiling() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_, "elewiseBaseTiling failed"),
                return ge::GRAPH_FAILED);
    return SetTilingData();
}

ge::graphStatus Tiling4ApplyFtrl(gert::TilingContext* context)
{
    auto nodeName = context;
    OP_LOGD(nodeName, "Tiling4ApplyFtrl running begin");
    ApplyFtrlRegbaseTiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForApplyFtrl(gert::TilingParseContext* context)
{
    auto nodeName = context;
    OP_LOGD(nodeName, "TilingPrepareForApplyFtrl running begin");
    return ge::GRAPH_SUCCESS;
}

struct ApplyFtrlCompileInfo {};

IMPL_OP_OPTILING(ApplyFtrl).Tiling(Tiling4ApplyFtrl).TilingParse<ApplyFtrlCompileInfo>(TilingPrepareForApplyFtrl);

} // namespace optiling
