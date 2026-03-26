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
const int32_t GATES_NUM = 3;
const int64_t AIV_DOUBLE = 2;
const int64_t DEFAULT_UB_RESERVE_SIZE = 1024;
const int64_t DEFAULT_ALIGNED_FP16 = 16;
const int64_t DEFAULT_ALIGNED_FP32 = 8;
const int64_t UB_SPLIT = 5;
const int64_t FP32_BYTES = 4;
const int64_t INPUT_DIM_NUM = 3;
const int64_t INPUT_NUM = 12;
const int64_t OUTPUT_NUM = 6;
const int64_t INPUT_X_INDEX = 0;
const int64_t INPUT_W_INPUT_INDEX = 1;
const int64_t INPUT_W_HIDDEN_INDEX = 2;
const int64_t INPUT_INIT_H_INDEX = 3;
const int64_t INPUT_OUTPUT_H_INDEX = 4;
const int64_t INPUT_RESET_GATE_INDEX = 5;
const int64_t INPUT_UPDATE_GATE_INDEX = 6;
const int64_t INPUT_NEW_GATE_INDEX = 7;
const int64_t INPUT_H_N_INDEX = 8;
const int64_t INPUT_DY_INDEX = 9;
const int64_t INPUT_DH_INDEX = 10;
const int64_t INPUT_BATCH_SIZE_INDEX = 11;
const int64_t OUTPUT_DX_INDEX = 0;
const int64_t OUTPUT_DH_PREV_INDEX = 1;
const int64_t OUTPUT_DW_INPUT_INDEX = 2;
const int64_t OUTPUT_DW_HIDDEN_INDEX = 3;
const int64_t OUTPUT_DB_INPUT_INDEX = 4;
const int64_t OUTPUT_DB_HIDDEN_INDEX = 5;
const int64_t T_INDEX = 0;
const int64_t B_INDEX = 1;
const int64_t SIZE_INDEX = 2;


bool GruGradTiling::CheckParamsShape()
{
    // get input shape
    auto xInput = context_->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_IF(xInput == nullptr,
              OP_LOGE(nodeName_, "input x is nullptr"),
              return false);
    auto xShape = xInput->GetStorageShape();
    if (xShape.GetDimNum() != INPUT_DIM_NUM) {
        OP_LOGE(nodeName_, "Input x must be 3D tensor");
        return false;
    }
    // get h shape
    auto initHInput = context_->GetInputShape(INPUT_INIT_H_INDEX);
    OP_CHECK_IF(initHInput == nullptr,
              OP_LOGE(nodeName_, "input init_h is nullptr"),
              return false);
    auto initHShape = initHInput->GetStorageShape();
    if (initHShape.GetDimNum() != INPUT_DIM_NUM) {
        OP_LOGE(nodeName_, "Input initH must be 3D tensor");
        return false;
    }

    gruParams_.timeStep = xShape.GetDim(T_INDEX);
    gruParams_.batch = xShape.GetDim(B_INDEX);
    gruParams_.inputSize = xShape.GetDim(SIZE_INDEX);
    gruParams_.hiddenSize = initHShape.GetDim(SIZE_INDEX);
    OP_TILING_CHECK(
        gruParams_.inputSize <= 0 || gruParams_.hiddenSize <= 0 || gruParams_.timeStep <= 0 || gruParams_.batch <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(nodeName_,
        "SingleLayerLstmGrad tensor shape not support 0 or negtive, please check."), return false);

    // get optional input
    // auto biasShape = context_->GetOptionalInputShape(INPUT_BIAS_INDEX);
    // auto biasDesc = context_->GetOptionalInputDesc(INPUT_BIAS_INDEX);
    auto batchSizeShape = context_->GetOptionalInputShape(INPUT_BATCH_SIZE_INDEX);
    auto batchSizeDesc = context_->GetOptionalInputDesc(INPUT_BATCH_SIZE_INDEX);
    auto yShape = context_->GetOptionalInputShape(INPUT_OUTPUT_H_INDEX);
    auto yDesc = context_->GetOptionalInputDesc(INPUT_OUTPUT_H_INDEX);
    // gruParams_.isBias =
    //     (biasDesc != nullptr && biasShape != nullptr &&
    //     biasShape->GetStorageShape().GetDimNum() != ZERO_DIM_TENSOR_FLAG) ? 1 : 0;
    gruParams_.isSeqLength = (seqDesc != nullptr && seqShape != nullptr &&
        seqShape->GetStorageShape().GetDimNum() != ZERO_DIM_TENSOR_FLAG) ? 1 : 0;
    bool isY = (yDesc != nullptr && yShape != nullptr &&
        yShape->GetStorageShape().GetDimNum() != ZERO_DIM_TENSOR_FLAG) ? true : false;

    std::vector<int64_t> biasDim = {GATES_NUM * gruParams_.hiddenSize};
    std::vector<int64_t> initDim = {1, gruParams_.batch, gruParams_.hiddenSize};
    std::vector<int64_t> hiddenDim = {gruParams_.timeStep, gruParams_.batch, gruParams_.hiddenSize};
    std::vector<int64_t> weightDim = {GATES_NUM * gruParams_.hiddenSize, gruParams_.inputSize + gruParams_.hiddenSize};
    std::vector<int64_t> inputDim = {gruParams_.timeStep, gruParams_.batch, gruParams_.inputSize};
    std::vector<int64_t> seqDim = {gruParams_.timeStep, gruParams_.batch, gruParams_.hiddenSize};
    bool ret =
      ValidateInputShape(INPUT_W_INPUT_INDEX, weightDim) &&
      ValidateInputShape(INPUT_W_HIDDEN_INDEX, weightDim) &&
      ValidateInputShape(INPUT_INIT_H_INDEX, initDim) &&
      ValidateInputShape(INPUT_OUTPUT_H_INDEX, hiddenDim) &&
      ValidateInputShape(INPUT_RESET_GATE_INDEX, hiddenDim) &&
      ValidateInputShape(INPUT_UPDATE_GATE_INDEX, hiddenDim) &&
      ValidateInputShape(INPUT_NEW_GATE_INDEX, hiddenDim) &&
      ValidateInputShape(INPUT_DY_INDEX, hiddenDim) &&
      ValidateInputShape(INPUT_DH_INDEX, initDim) &&
      ValidateInputShape(INPUT_H_N_INDEX, hiddenDim) &&
      ValidateOutputShape(OUTPUT_DX_INDEX, inputDim) &&
      ValidateOutputShape(OUTPUT_DH_PREV_INDEX, initDim) &&
      ValidateOutputShape(OUTPUT_DW_INPUT_INDEX, weightDim) &&
      ValidateOutputShape(OUTPUT_DW_HIDDEN_INDEX, weightDim) &&
      ValidateOutputShape(OUTPUT_DB_INPUT_INDEX, biasDim) &&
      ValidateOutputShape(OUTPUT_DB_HIDDEN_INDEX, biasDim);
    ret = gruParams_.isBias ? ret && ValidateInputShape(INPUT_BIAS_INDEX, biasDim) &&
        ValidateOutputShape(OUTPUT_DB_INDEX, biasDim) : ret;
    ret = gruParams_.isSeqLength ? ret && ValidateInputShape(INPUT_SEQ_LENGTH_INDEX, seqDim) : ret;
    ret = isY ? ret && ValidateInputShape(INPUT_Y_INDEX, hiddenDim) : ret;
    return ret;
}

bool GruGradTiling::CheckParamsDtype()
{
    // dtype support list
    std::vector<ge::DataType> supportDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    ge::DataType baseDtype = context_->GetInputDesc(INPUT_X_INDEX)->GetDataType();

    // input check
    for (int64_t inputIdx = 0; inputIdx < INPUT_NUM; inputIdx++) {
        bool optionalInputNull = (inputIdx == OPT_INPUT_B && !gruParams_.isBias) || inputIdx == OPT_INPUT_Y ||
                                 (inputIdx == OPT_INPUT_SEQ && !gruParams_.isSeqLength);
        if (optionalInputNull) {
            continue;
        }
        auto dtype = context_->GetInputDesc(inputIdx)->GetDataType();
        if (std::find(supportDtype.begin(), supportDtype.end(), dtype) == supportDtype.end()) {
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_,
                "Input dtype not supported at index %ld.", inputIdx);
            return false;
        }
        if (dtype != baseDtype) {
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_,
                "Input dtype inconsistent at index %ld.", inputIdx);
            return false;
        }
    }
    
    // output check
    for (int64_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        bool optionalOutputNull = (outputIdx == OUTPUT_DB_INDEX && !gruParams_.isBias);
        if (optionalOutputNull) {
            continue;
        }
        auto dtype = context_->GetOutputDesc(outputIdx)->GetDataType();
        if (std::find(supportDtype.begin(), supportDtype.end(), dtype) == supportDtype.end()) {
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_,
                "Output dtype not supported at index %ld.", outputIdx);
            return false;
        }
        if (dtype != baseDtype) {
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_,
                "Output dtype inconsistent at index %ld \n", outputIdx);
            return false;
        }
    }
    
    return true;
}

bool GruGradTiling::CheckAttr()
{
    // get attr
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* direction = attrs->GetAttrPointer<char>(ATTR_DIRECTION_INDEX);
    OP_CHECK_IF(std::find(SUPPORT_DIRECTION.begin(), SUPPORT_DIRECTION.end(), direction) == SUPPORT_DIRECTION.end(),
                    OP_LOGE(nodeName_,
                    "GruGrad attr direction is not support, please check."), return ge::GRAPH_FAILED);
    gruParams_.direction = strcmp(direction, "UNIDIRECTIONAL") == 0 ? 0 : 1;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruGradTiling::GetMMTilingDataSplit()
{
    matmul_tiling::MultiCoreMatmulTiling gruMatmul1;
    gruParams_.usedCoreNum = context_->GetPlatformInfo()->GetCoreNum() * AIV_DOUBLE;
    auto ret = gruMatmul1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                   matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, 
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetCType fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul1.SetDim(gruParams_.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetOrgShape(gruParams_.batch, gruParams_.inputSize + gruParams_.hiddenSize,
                                 gruParams_.hiddenSize * GATES_NUM);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetShape(gruParams_.batch, gruParams_.inputSize + gruParams_.hiddenSize,
                              gruParams_.hiddenSize * GATES_NUM);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul1.GetTiling(tilingData_.dgateMMParam);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm1 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    matmul_tiling::MultiCoreMatmulTiling gruMatmul2;
    ret = gruMatmul2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT, true);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetCType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetDim(gruParams_.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetOrgShape(gruParams_.hiddenSize * GATES_NUM, gruParams_.hiddenSize + gruParams_.inputSize,
                                 gruParams_.batch * gruParams_.timeStep);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetShape(gruParams_.hiddenSize * GATES_NUM, gruParams_.hiddenSize + gruParams_.inputSize,
                              gruParams_.batch * gruParams_.timeStep);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "mm2 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul2.GetTiling(tilingData_.dwMMParam);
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

void GruGradTiling::SetTilingData()
{   
    tilingData_.set_ubSize(gruParams_.ubSize);
    tilingData_.set_timeStep(gruParams_.timeStep);
    tilingData_.set_batch(gruParams_.batch);
    tilingData_.set_inputSize(gruParams_.inputSize);
    tilingData_.set_hiddenSize(gruParams_.hiddenSize);
    tilingData_.set_isBias(gruParams_.isBias);
    tilingData_.set_isSeqLength(gruParams_.isSeqLength);
    // vector data
    tilingData_.set_singleCoreM(gruParams_.singleCoreM);
    tilingData_.set_singleCoreMTail(gruParams_.singleCoreMTail);
    tilingData_.set_singleCoreN(gruParams_.singleCoreN);
    tilingData_.set_singleCoreNTail(gruParams_.singleCoreNTail);
    tilingData_.set_mCnt(gruParams_.mCnt);
    tilingData_.set_nCnt(gruParams_.nCnt);
    tilingData_.set_baseM(gruParams_.baseM);
    tilingData_.set_baseN(gruParams_.baseN);
    // reduce data
    tilingData_.set_singleCoreReduceN(gruParams_.singleCoreReduceN);
    tilingData_.set_singleCoreReduceNTail(gruParams_.singleCoreReduceNTail);
    tilingData_.set_baseReduceN(gruParams_.baseReduceN);
    tilingData_.set_nReduceCnt(gruParams_.nReduceCnt);
    tilingData_.set_maxReduceNumOnce(gruParams_.maxReduceNumOnce);
    tilingData_.set_reduceBlockSize(gruParams_.reduceBlockSize);
    tilingData_.set_gateOrder(gruParams_.gateOrder);
    tilingData_.set_direction(gruParams_.direction);
    tilingData_.set_cellClip(gruParams_.cellClip);
    tilingData_.set_forgetBias(gruParams_.forgetBias);

    tilingData_.set_inputSizeAligned(gruParams_.inputSizeAligned);
    tilingData_.set_hiddenSizeAligned(gruParams_.hiddenSizeAligned);
    tilingData_.set_oneLineAligned(gruParams_.oneLineAligned);
    tilingData_.dxhInputTiling.set_taskNum(dxhInputParam_.taskNum);
    tilingData_.dxhInputTiling.set_copyMLines(dxhInputParam_.copyMLines);
    tilingData_.dxhInputTiling.set_copyMLinesTail(dxhInputParam_.copyMLinesTail);
    tilingData_.dxhInputTiling.set_nLoop(dxhInputParam_.nLoop);
    tilingData_.dxhInputTiling.set_copyNLength(dxhInputParam_.copyNLength);
    tilingData_.dxhInputTiling.set_copyNLengthTail(dxhInputParam_.copyNLengthTail);
    tilingData_.dxhInputTiling.set_splitTaskPerCore(dxhInputParam_.splitTaskPerCore);
    tilingData_.dxhInputTiling.set_splitPreCore(dxhInputParam_.splitPreCore);

    tilingData_.dxhHiddenTiling.set_taskNum(dxhHiddenParam_.taskNum);
    tilingData_.dxhHiddenTiling.set_copyMLines(dxhHiddenParam_.copyMLines);
    tilingData_.dxhHiddenTiling.set_copyMLinesTail(dxhHiddenParam_.copyMLinesTail);
    tilingData_.dxhHiddenTiling.set_nLoop(dxhHiddenParam_.nLoop);
    tilingData_.dxhHiddenTiling.set_copyNLength(dxhHiddenParam_.copyNLength);
    tilingData_.dxhHiddenTiling.set_copyNLengthTail(dxhHiddenParam_.copyNLengthTail);
    tilingData_.dxhHiddenTiling.set_splitTaskPerCore(dxhHiddenParam_.splitTaskPerCore);
    tilingData_.dxhHiddenTiling.set_splitPreCore(dxhHiddenParam_.splitPreCore);

    tilingData_.xhInputTiling.set_taskNum(xhInputParam_.taskNum);
    tilingData_.xhInputTiling.set_copyMLines(xhInputParam_.copyMLines);
    tilingData_.xhInputTiling.set_copyMLinesTail(xhInputParam_.copyMLinesTail);
    tilingData_.xhInputTiling.set_nLoop(xhInputParam_.nLoop);
    tilingData_.xhInputTiling.set_copyNLength(xhInputParam_.copyNLength);
    tilingData_.xhInputTiling.set_copyNLengthTail(xhInputParam_.copyNLengthTail);
    tilingData_.xhInputTiling.set_splitTaskPerCore(xhInputParam_.splitTaskPerCore);
    tilingData_.xhInputTiling.set_splitPreCore(xhInputParam_.splitPreCore);

    tilingData_.xhHiddenTiling.set_taskNum(xhHiddenParam_.taskNum);
    tilingData_.xhHiddenTiling.set_copyMLines(xhHiddenParam_.copyMLines);
    tilingData_.xhHiddenTiling.set_copyMLinesTail(xhHiddenParam_.copyMLinesTail);
    tilingData_.xhHiddenTiling.set_nLoop(xhHiddenParam_.nLoop);
    tilingData_.xhHiddenTiling.set_copyNLength(xhHiddenParam_.copyNLength);
    tilingData_.xhHiddenTiling.set_copyNLengthTail(xhHiddenParam_.copyNLengthTail);
    tilingData_.xhHiddenTiling.set_splitTaskPerCore(xhHiddenParam_.splitTaskPerCore);
    tilingData_.xhHiddenTiling.set_splitPreCore(xhHiddenParam_.splitPreCore);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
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