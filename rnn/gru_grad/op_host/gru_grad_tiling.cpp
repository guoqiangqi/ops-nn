/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_tiling.cpp
 * \brief
 */

#include "gru_grad_tiling.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "util/math_util.h"
#include "tiling/tiling_api.h"
#include "error_util.h"
#include "platform/platform_infos_def.h"

namespace optiling {
const int64_t AIV_DOUBLE = 2;
const int64_t DEFAULT_UB_RESERVE_SIZE = 1024;
const int64_t DEFAULT_ALIGNED_FP16 = 16;
const int64_t DEFAULT_ALIGNED_FP32 = 8;
const int64_t UB_SPLIT = 5;
const int64_t FP32_BYTES = 4;

ge::graphStatus GruGradTiling::GetMMTilingDataSplit()
{
    matmul_tiling::MultiCoreMatmulTiling rnnMatmul1;
    gruParams_.usedCoreNum = context_->GetPlatformInfo()->GetCoreNum() * AIV_DOUBLE;
    auto ret = rnnMatmul1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                   matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, 
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetCType fail."),
                    return ge::GRAPH_FAILED);

    ret = rnnMatmul1.SetDim(gruParams_.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul1.SetOrgShape(gruParams_.batch, gruParams_.inputSize + gruParams_.hiddenSize,
                                 gruParams_.hiddenSize * GATES_NUM);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul1.SetShape(gruParams_.batch, gruParams_.inputSize + gruParams_.hiddenSize,
                              gruParams_.hiddenSize * GATES_NUM);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul1.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);

    ret = rnnMatmul1.GetTiling(tilingData_.dgateMMParam);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    matmul_tiling::MultiCoreMatmulTiling rnnMatmul2;
    ret = rnnMatmul2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT, true);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetCType fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul2.SetDim(gruParams_.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul2.SetOrgShape(gruParams_.hiddenSize * GATES_NUM, gruParams_.hiddenSize + gruParams_.inputSize,
                                 gruParams_.batch * gruParams_.timeStep);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul2.SetShape(gruParams_.hiddenSize * GATES_NUM, gruParams_.hiddenSize + gruParams_.inputSize,
                              gruParams_.batch * gruParams_.timeStep);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = rnnMatmul2.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);

    ret = rnnMatmul2.GetTiling(tilingData_.dwMMParam);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruGradTiling::GetMMTilingData()
{
  auto dataType = context_->GetInputDesc(INPUT_X_INDEX)->GetDataType();
  inputDSize_ = dataType == ge::DT_FLOAT ? FP32_BYTES : FP32_BYTES / AIV_DOUBLE;
  alignedPara_ = dataType == ge::DT_FLOAT ? DEFAULT_ALIGNED_FP32 : DEFAULT_ALIGNED_FP16;
  auto ret = GetMMTilingDataSplit();

  return ret;
}

void GruGradTiling::VectorBlockCalculate()
{
    int64_t sizeLimit = (gruParams_.ubSize - DEFAULT_UB_RESERVE_SIZE) / UB_SPLIT / FP32_BYTES / alignedPara_ *
        alignedPara_;
    //cut M
    gruParams_.singleCoreM = Ops::Base::CeilDiv(gruParams_.batch, gruParams_.sysAivCoreNum);
    gruParams_.mCnt = Ops::Base::CeilDiv(gruParams_.batch, gruParams_.singleCoreM);
    gruParams_.singleCoreMTail = gruParams_.batch - (gruParams_.mCnt - 1)  * gruParams_.singleCoreM;
    gruParams_.nCnt = gruParams_.batch < gruParams_.sysAivCoreNum ?
        Ops::Base::CeilDiv(gruParams_.sysAivCoreNum, gruParams_.mCnt) : 1;
    //cut N
    gruParams_.singleCoreN = Ops::Base::CeilDiv(gruParams_.hiddenSize, gruParams_.nCnt);
    gruParams_.singleCoreN = gruParams_.singleCoreN < (BLOCK_BYTES / inputDSize_) ? BLOCK_BYTES / inputDSize_ :
                             gruParams_.singleCoreN;
    gruParams_.nCnt = Ops::Base::CeilDiv(gruParams_.hiddenSize, gruParams_.singleCoreN);
    gruParams_.singleCoreNTail = gruParams_.hiddenSize - (gruParams_.nCnt - 1) * gruParams_.singleCoreN;
    gruParams_.baseN = gruParams_.singleCoreN < sizeLimit ? Ops::Base::CeilDiv(gruParams_.singleCoreN, alignedPara_) *
                       alignedPara_ : sizeLimit;
    gruParams_.baseM = sizeLimit / gruParams_.baseN;
}

ge::graphStatus GruGradTiling::Init()
{
    nodeName_ = context_->GetNodeName();
    OP_LOGD(nodeName_, "GruGrad tiling starts running");
    context_->SetScheduleMode(1);
    auto platformInfo = context_->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aicCoreNum = ascendcPlatform.GetCoreNumAic();
    OP_TILING_CHECK((aicCoreNum <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "Failed to get core num."),
                    return ge::GRAPH_FAILED);
    uint32_t aivCoreNum = aicCoreNum * AIV_DOUBLE;
    OP_TILING_CHECK((aivCoreNum <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "Failed to get core num."),
                    return ge::GRAPH_FAILED);
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    OP_TILING_CHECK(!CheckParamsShape(),
                    VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "check shape fail."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckParamsDtype(),
                    VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "check dtype fail."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckAttr(),
                    VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "check attr fail."),
                    return ge::GRAPH_FAILED);
    
    // get UB L1 size
    gruParams_.sysAicCoreNum = static_cast<int64_t>(aicCoreNum);
    gruParams_.sysAivCoreNum = static_cast<int64_t>(aivCoreNum);
    gruParams_.ubSize = ubSizePlatForm;
    // get matmul tiling data
    OP_TILING_CHECK(
        GetMMTilingData() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "get matmul tiling data fail."),
        return ge::GRAPH_FAILED);

    VectorBlockCalculate();

    SetTilingData();
    context_->SetBlockDim(gruParams_.sysAicCoreNum);
    // int64_t mmGateKeyFlag = gruParams_.hiddenSize * GATES_NUM > GM2L1_CHECK ? 1 : 0;
    // int64_t mmWeightKeyFlag = gruParams_.timeStep * gruParams_.batch > GM2L1_CHECK ? MM_WEIGHT_KEY_FACTOR : 0;
    // tilingKey_ = tilingKey_ + mmGateKeyFlag + mmWeightKeyFlag;
    // context_->SetTilingKey(tilingKey_);
    size_t *currentWorkspace = context_->GetWorkspaceSizes(1);
    // wFp32 + dwFp32 + dhPrevFp32 + dcPrevFp32
    int64_t workspaceFp32 = GATES_NUM * gruParams_.hiddenSize * (gruParams_.hiddenSize + gruParams_.inputSize) *
        FP32_BYTES * WORKSPACE_FP32_MULTIPLIER + gruParams_.batch * gruParams_.hiddenSize * FP32_BYTES *
        WORKSPACE_FP32_MULTIPLIER;

    // dgate + xh + dxh + sys
    currentWorkspace[0] = gruParams_.timeStep * gruParams_.batch * GATES_NUM * gruParams_.hiddenSize * FP32_BYTES +
        gruParams_.timeStep * gruParams_.batch * (gruParams_.hiddenSize + gruParams_.inputSize) * FP32_BYTES +
        gruParams_.batch * (gruParams_.hiddenSize + gruParams_.inputSize) * FP32_BYTES + sysWorkspaceSize;
    currentWorkspace[0] = inputDSize_ == FP32_BYTES ? currentWorkspace[0] : currentWorkspace[0] + workspaceFp32;
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc4GruGrad(gert::TilingContext* context)
{
    GruGradTiling tilingObject(context);
    if (tilingObject.Init()!=ge::GRAPH_SUCCESS){
        OP_LOGE(context->GetNodeName(),  "Tiling Init failed!");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForGruGrad([[maybe_unused]] gert::TilingParseContext *context)
{
  return ge::GRAPH_SUCCESS;
}


IMPL_OP_OPTILING(GruGrad)
    .Tiling(TilingFunc4GruGrad)
    .TilingParse<GruGradCompileInfo>(TilingPrepareForGruGrad);
}