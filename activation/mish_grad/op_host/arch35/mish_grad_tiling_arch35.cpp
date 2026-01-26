/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file mish_grad_tiling.cc
 * \brief
 */
#include "mish_grad_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "error/ops_error.h"
#include "register/tilingdata_base.h"
#include "activation/mish_grad/op_kernel/arch35/mish_grad_dag.h"
#include "activation/mish_grad/op_kernel/arch35/mish_grad_struct.h"
#include <iostream>

using namespace ge;

namespace optiling {
constexpr int64_t ASCEND_WORKSPACE = 16 * 1024 * 1024;
constexpr int64_t THIRD = 2; // 第三个输入

ge::graphStatus MishGradTiling::SetTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "MishGradTiling SetTilingData enter.");
    OPS_ERR_IF(
        tiling.GetDataSize() > tilingContext->GetRawTilingData()->GetCapacity(),

        OPS_REPORT_VECTOR_INNER_ERR(
            tilingContext, "tiling datasize: %zu is bigger than %zu", tiling.GetDataSize(),
            tilingContext->GetRawTilingData()->GetCapacity()),
        return ge::GRAPH_FAILED);

    tiling.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = ASCEND_WORKSPACE;
    const uint64_t tilingKey = GET_TPL_TILING_KEY((uint64_t)tiling.baseTiling.get_scheMode(), dType);

    OP_LOGD(tilingContext->GetNodeName(), "[TilingData] : tilingKey=%lu", tilingKey);
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(tiling.baseTiling.get_blockNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MishGradTiling::CalcInputDtype()
{
    OP_LOGD(tilingContext->GetNodeName(), "MishGradTiling CalcInputDtype enter.");
    auto inputDesc = tilingContext->GetInputDesc(0);
    OPS_LOG_E_IF_NULL(tilingContext, inputDesc, return ge::GRAPH_FAILED);
    this->inputDtype = inputDesc->GetDataType();
    OPS_ERR_IF(
        this->inputDtype != ge::DT_FLOAT16 && this->inputDtype != ge::DT_BF16 && this->inputDtype != ge::DT_FLOAT,
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(),
            "input grad dtype [%s] not support, only support [DT_BFLOAT16, DT_FLOAT16, DT_FLOAT32]",
            ge::TypeUtils::DataTypeToSerialString(this->inputDtype).c_str()),
        return ge::GRAPH_FAILED);
    auto inputDesc1 = tilingContext->GetInputDesc(1);

    OPS_LOG_E_IF_NULL(tilingContext, inputDesc1, return ge::GRAPH_FAILED);
    this->inputDtype1 = inputDesc1->GetDataType();
    OPS_ERR_IF(
        this->inputDtype1 != this->inputDtype,
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(),
            "input x dtype [%s] not support, only support [DT_BFLOAT16, DT_FLOAT16, DT_FLOAT32]",
            ge::TypeUtils::DataTypeToSerialString(this->inputDtype1).c_str()),
        return ge::GRAPH_FAILED);
    if (!unfullCompute) {
        auto inputDesc2 = tilingContext->GetInputDesc(THIRD);
        OPS_LOG_E_IF_NULL(tilingContext, inputDesc2, return ge::GRAPH_FAILED);
        this->inputDtype2 = inputDesc2->GetDataType();
        OPS_ERR_IF(
            this->inputDtype2 != this->inputDtype,
            VECTOR_INNER_ERR_REPORT_TILIING(
                tilingContext->GetNodeName(),
                "input tanh dtype [%s] not support, only support [DT_BFLOAT16, DT_FLOAT16, DT_FLOAT32]",
                ge::TypeUtils::DataTypeToSerialString(this->inputDtype2).c_str()),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MishGradTiling::CheckShape()
{
    OP_LOGD(tilingContext->GetNodeName(), "MishGradTiling CheckShape enter.");
    auto inputStorageShape = tilingContext->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputStorageShape);
    const gert::Shape& inputYShape = ops::EnsureNotScalar(inputStorageShape->GetStorageShape());

    auto outputStorageShape = tilingContext->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputStorageShape);
    const gert::Shape& outputZShape = ops::EnsureNotScalar(outputStorageShape->GetStorageShape());

    OPS_ERR_IF(
        inputYShape != outputZShape,
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "input x and output y shape not same"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MishGradTiling::CalcOutputDtype()
{
    OP_LOGD(tilingContext->GetNodeName(), "MishGradTiling CalcOutputDtype enter.");
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OPS_LOG_E_IF_NULL(tilingContext, outputDesc, return ge::GRAPH_FAILED);
    this->outputDtype = outputDesc->GetDataType();
    OPS_ERR_IF(
        this->outputDtype != this->inputDtype,
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(),
            "output y dtype [%s] not support, only support [DT_BFLOAT16, DT_FLOAT16, DT_FLOAT32]",
            ge::TypeUtils::DataTypeToSerialString(this->outputDtype).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MishGradTiling::RunTiling()
{
    auto tiling = tilingContext->GetTilingData<EleBaseTilingData16B>();
    OP_LOGD(tilingContext->GetNodeName(), "MishGradTiling RunTiling enter.");
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    
    if (tilingContext->GetInputDesc(THIRD) != nullptr) {
        unfullCompute = false;

    }
    OPS_ERR_IF(
        CalcInputDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "get input dtype failed"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        CalcOutputDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "get output dtype failed"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        CheckShape() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "check shape failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    tiling = tilingContext->GetTilingData<MishGradTilingData>();
    if (this->outputDtype == ge::DT_FLOAT16 && unfullCompute) {
        dType = TPL_FP16;
        baseTilingResult = elewiseBaseTiling.DoTiling<MishGradDAG<half>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_BF16 && unfullCompute) {
        dType = TPL_BF16;
        baseTilingResult = elewiseBaseTiling.DoTiling<MishGradDAG<bfloat16_t>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_FLOAT && unfullCompute) {
        dType = TPL_FP32;
        baseTilingResult = elewiseBaseTiling.DoTiling<MishGradDAG<float>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_FLOAT16 && !unfullCompute) {
        dType = TPL_FP16_FULL;

        baseTilingResult = elewiseBaseTiling.DoTiling<MishGradFullDAG<half>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_BF16 && !unfullCompute) {
        dType = TPL_BF16_FULL;
        baseTilingResult = elewiseBaseTiling.DoTiling<MishGradFullDAG<bfloat16_t>::OpDag>(*tiling);
    } else if (this->outputDtype == ge::DT_FLOAT && !unfullCompute) {
        dType = TPL_FP32_FULL;
        baseTilingResult = elewiseBaseTiling.DoTiling<MishGradFullDAG<float>::OpDag>(*tiling);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "output dtype not support");
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(
        baseTilingResult == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "MishGradTiling failed"),
        return ge::GRAPH_FAILED);

    return SetTilingData();
}

static ge::graphStatus Tiling4MishGrad(gert::TilingContext *context)
{
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4MishGrad rt2.0 is running.");
    auto compileInfo = reinterpret_cast<const MishGradCompileInfo*>(tilingContextGen->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContextGen, compileInfo);

    OP_LOGD("MishGradTiling", "Enter new MishGradTiling");
    MishGradTiling baseOpTiling(tilingContextGen);
    return baseOpTiling.RunTiling();
}


ge::graphStatus TilingPrepareForMishGrad(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<MishGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}


IMPL_OP_OPTILING(MishGrad).Tiling(Tiling4MishGrad).TilingParse<MishGradCompileInfo>(TilingPrepareForMishGrad);

} // namespace optiling