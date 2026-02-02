/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_sigmoid_tiling_arch35.cpp
 * \brief
 */
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"
#include "register/tilingdata_base.h"
#include "activation/log_sigmoid/op_kernel/arch35/log_sigmoid_dag.h"
#include "activation/log_sigmoid/op_kernel/arch35/log_sigmoid_struct.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "log_sigmoid_tiling_arch35.h"

#include <iostream>

using namespace ge;
using namespace LogSigmoidOp;

namespace optiling {
const size_t LOG_SIGMOID_SYS_WORKSPACE = 16777216; // 16M

ge::graphStatus LogSigmoidTiling::CheckDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OPS_LOG_E_IF_NULL(tilingContext, inputDesc, return ge::GRAPH_FAILED);
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OPS_LOG_E_IF_NULL(tilingContext, outputDesc, return ge::GRAPH_FAILED);

    auto inputDtype = inputDesc->GetDataType();
    this->outputDtype = outputDesc->GetDataType();

    OPS_ERR_IF(
        inputDtype != this->outputDtype,
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "dtype of input and output are not same"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSigmoidTiling::CheckShape()
{
    auto inputStorageShape = tilingContext->GetInputShape(0);
    OPS_LOG_E_IF_NULL(tilingContext, inputStorageShape, return ge::GRAPH_FAILED);
    auto outputStorageShape = tilingContext->GetOutputShape(0);
    OPS_LOG_E_IF_NULL(tilingContext, outputStorageShape, return ge::GRAPH_FAILED);
    const gert::Shape& inputShape = ops::EnsureNotScalar(inputStorageShape->GetStorageShape());
    const gert::Shape& outputShape = ops::EnsureNotScalar(outputStorageShape->GetStorageShape());

    OPS_ERR_IF(
        inputShape != outputShape,
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "shape of input and output are not same"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSigmoidTiling::RunTiling()
{
    OP_TILING_CHECK(
        tilingContext == nullptr, VECTOR_INNER_ERR_REPORT_TILIING("CheckContextValid", "tilingContext is nullptr!"),
        return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext->GetNodeName(), "LogSigmoidTiling RunTiling enter.");

    // check type and shape
    ElewiseBaseTiling eleBaseTiling(tilingContext);
    OPS_ERR_IF(
        CheckDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "check dtype failed"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        CheckShape() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "check shape failed"),
        return ge::GRAPH_FAILED);

    auto tiling = tilingContext->GetTilingData<EleBaseTilingDataV2>();
    OP_TILING_CHECK(
        (tiling == nullptr),
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "Get LogSigmoidTiling from GE context failed"),
        return ge::GRAPH_FAILED);

    // do tiling
    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (this->outputDtype == ge::DT_FLOAT16) {
        dType = TPL_FP16;
        baseTilingResult = eleBaseTiling.DoTiling<LogSigmoidDag::LogSigmoidNeedCast<half>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_BF16) {
        dType = TPL_BF16;
        baseTilingResult = eleBaseTiling.DoTiling<LogSigmoidDag::LogSigmoidNeedCast<bfloat16_t>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_FLOAT) {
        dType = TPL_FP32;
        baseTilingResult = eleBaseTiling.DoTiling<LogSigmoidDag::LogSigmoidNoCast<float>::OpDag>(*tiling);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "output dtype is not support.");
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(
        baseTilingResult != ge::GRAPH_SUCCESS, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "elewiseBaseTiling failed"),
        return ge::GRAPH_FAILED);

    // set workspace, tilingkey and blocknum
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = LOG_SIGMOID_SYS_WORKSPACE;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(tiling->scheMode), dType);
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(tiling->blockNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4LogSigmoid(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const ElewiseCompileInfo*>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    if (compileInfo->isAscendC) {
        LogSigmoidTiling LogSigmoidTiling(context);
        return LogSigmoidTiling.RunTiling();
    }
    return ElewiseDSLTiling(context, compileInfo);
}

IMPL_OP_OPTILING(LogSigmoid).Tiling(Tiling4LogSigmoid)
                            .TilingParse<ElewiseCompileInfo>(TilingPrepareForElewise);
} // namespace optiling