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
 * \file gru_tiling.cpp
 * \brief
 */
#include "gru_tiling.h"

using namespace AscendC;
namespace optiling {

ge::graphStatus GetOpInfo(const gert::TilingContext* context, GruTiling& gruParams) {
    OP_CHECK_IF(context->GetComputeNodeInputNum() < DEFAULT_PARAS_INPUT_SIZE,
                    OP_LOGE(context->GetNodeName(), "input shape error."),
                    return ge::GRAPH_FAILED);

    // get x shape
    auto xTensor = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xTensor);
    auto xShape = xTensor->GetStorageShape();

    int32_t xDimNum = xShape.GetDimNum();

    // get bi shape
    auto biasTensor = context->GetOptionalInputShape(3);
    auto biasHiddenTensor = context->GetOptionalInputShape(4);
    gruParams.isBias =  (biasTensor != nullptr && biasHiddenTensor != nullptr) ? 1 : 0;

    auto whTensor = context->GetInputShape(2);
    OPS_CHECK_NULL_WITH_CONTEXT(context, whTensor);
    auto whShape = whTensor->GetStorageShape();
    gruParams.hiddenSize = static_cast<int64_t>(whShape.GetDim(1)) / 3;

    // get seq_length, init_h
    auto inithShape = context->GetOptionalInputShape(6);
    gruParams.isInith = (inithShape != nullptr) ? 1 : 0;

    if (xDimNum == 3) {
        //  定长: (T, B, I)
        gruParams.isSeqLength = 0;
        gruParams.timeStep = static_cast<int64_t>(xShape.GetDim(0));
        gruParams.batch = static_cast<int64_t>(xShape.GetDim(1));
        gruParams.inputSize = static_cast<int64_t>(xShape.GetDim(2));
        gruParams.totalSteps = gruParams.timeStep * gruParams.batch;    // T*B
    } else if (xDimNum == 2) {
        //  不定长：(total_step, I)
        gruParams.isSeqLength = 1;
        gruParams.inputSize = static_cast<int64_t>(xShape.GetDim(1));
        //  读取batch_size
        gruParams.totalSteps = static_cast<int64_t>(xShape.GetDim(0));  // sum(batch_size)
        auto batchSizeShape = context->GetOptionalInputShape(5)->GetStorageShape();
        gruParams.timeStep = batchSizeShape.GetDim(0);
        
        auto outputHShape = context->GetOutputShape(1)->GetStorageShape();   //  [T*B,H]
        gruParams.batch = outputHShape.GetDim(0) / gruParams.timeStep;
        
    } else {
        OP_LOGE(context->GetNodeName(), "input_x only support 2D or 3D.");
        return ge::GRAPH_FAILED;
    }


    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetAttr(gert::TilingContext* context, GruTiling& gruParams) {
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);

    //  get direction
    const char* direction = attrs->GetAttrPointer<char>(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, direction);
    if (strcmp(direction, "UNIDIRECTIONAL") == 0) {
        gruParams.direction = 0;
    } else {
        gruParams.direction = 1;
    }

    //  get is_training
    const bool* isTraining = attrs->GetAttrPointer<bool>(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, isTraining);
    gruParams.isTraining = *isTraining;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetVectorTiling(GruTiling& gruParams) {
    auto usedCore = (gruParams.usedCoreNum + DEFAULT_INDEX_TWO - 1) / DEFAULT_INDEX_TWO;

    //  不定长 
    int64_t realBatch = gruParams.batch;

    // cut M
    gruParams.singleCoreM = Ops::Base::CeilDiv(realBatch, usedCore);
    gruParams.mCnt = Ops::Base::CeilDiv(realBatch, gruParams.singleCoreM);
    gruParams.singleCoreMTail = realBatch - (gruParams.mCnt - 1) * gruParams.singleCoreM;
    gruParams.nCnt = realBatch < gruParams.usedCoreNum ? Ops::Base::CeilDiv(gruParams.usedCoreNum, gruParams.mCnt) : 1;
    // cut N
    gruParams.singleCoreN = Ops::Base::CeilDiv(gruParams.hiddenSize, gruParams.nCnt);
    gruParams.nCnt = Ops::Base::CeilDiv(gruParams.hiddenSize, gruParams.singleCoreN);
    gruParams.singleCoreNTail = gruParams.hiddenSize - (gruParams.nCnt - 1) * gruParams.singleCoreN;

    // 激活函数UB预留
    uint32_t sigmoidMinSize = 0;
    uint32_t tanhMinSize = 0;
    std::vector<int64_t> dims = {MIN_BASE_SHAPE};
    GetSigmoidMaxMinTmpSize(ge::Shape(dims), 2, false, sigmoidMinSize, sigmoidMinSize);
    GetTanhMaxMinTmpSize(ge::Shape(dims), 2, false, tanhMinSize, tanhMinSize);

    uint32_t act_need = std::max(sigmoidMinSize, tanhMinSize);
    uint32_t multiple = (act_need + MIN_BASE_BUFFER - 1) / MIN_BASE_BUFFER;

    auto ubSplit = (gruParams.dataType == 2 ? 6 : 5) + multiple;
    auto BLOCK_SIZE = 32;
    auto partUb = ((gruParams.ubSize / ubSplit) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE / 4;
    gruParams.baseN = gruParams.singleCoreN < partUb ? gruParams.singleCoreN : partUb;
    gruParams.baseM = partUb / gruParams.baseN < gruParams.singleCoreM ? partUb / gruParams.baseN : gruParams.singleCoreM;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetMMTiling(const gert::TilingContext* context, GruTilingData& tilingData, GruTiling& gruParams, matmul_tiling::DataType dataType) {
    int32_t hiddenBlock = 3;
    int64_t aivDouble = 2;
    matmul_tiling::MultiCoreMatmulTiling gruMatmul1;
    gruParams.usedCoreNum = context->GetPlatformInfo()->GetCoreNumByType("AiCore") * aivDouble;
    auto ret = gruMatmul1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetBType fail."),
                    return ge::GRAPH_FAILED);         
    ret = gruMatmul1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, 
                                matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetCType fail."),
                    return ge::GRAPH_FAILED);  

    if (gruParams.isBias) {
        gruMatmul1.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
        ret = gruMatmul1.SetBias(true);
        OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetBias fail."),
                    return ge::GRAPH_FAILED);    
    }

    ret = gruMatmul1.SetDim(gruParams.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetDim fail."),
                    return ge::GRAPH_FAILED);   
    ret = gruMatmul1.SetOrgShape(gruParams.totalSteps,
                                    gruParams.hiddenSize * hiddenBlock, gruParams.inputSize);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetShape(gruParams.totalSteps,
                                    gruParams.hiddenSize * hiddenBlock, gruParams.inputSize);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 Set single shape fail."),
                    return ge::GRAPH_FAILED); 
    ret = gruMatmul1.SetBufferSpace(-1, -1, -1);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 SetBufferShape fail."),
                    return ge::GRAPH_FAILED);  

    ret = gruMatmul1.GetTiling(tilingData.inputMMParam);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm1 GetTiling fail."),
                    return ge::GRAPH_FAILED);    

    matmul_tiling::MultiCoreMatmulTiling gruMatmul2;
    ret = gruMatmul2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetBType fail."),
                    return ge::GRAPH_FAILED); 
    ret = gruMatmul2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetCType fail."),
                    return ge::GRAPH_FAILED); 

    if (gruParams.isBias) {
        gruMatmul2.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
        ret = gruMatmul2.SetBias(true);
        OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetBias fail."),
                    return ge::GRAPH_FAILED);    
    }

    ret = gruMatmul2.SetDim(gruParams.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetOrgShape(gruParams.batch, gruParams.hiddenSize * hiddenBlock, gruParams.hiddenSize);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetShape(gruParams.batch, gruParams.hiddenSize * hiddenBlock, gruParams.hiddenSize);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBufferSpace(-1, -1, -1);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);  

    ret = gruMatmul2.GetTiling(tilingData.hiddenMMParam);
    OP_TILING_CHECK(ret == -1, VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "mm2 GetTiling fail."),
                    return ge::GRAPH_FAILED); 

    return ge::GRAPH_SUCCESS;   
}

ge::graphStatus CalcTilingKey(GruTiling& gruParams) {
    //  判断是否需要切分L0c输出，分次搬入UB
    int64_t tilingKey = 0;
    if (gruParams.dataType == 2) {
        tilingKey = static_cast<int64_t>(GruTilingKey::MM_FP16_SPLIT);
    } else if (gruParams.dataType == 4) {
        tilingKey = static_cast<int64_t>(GruTilingKey::MM_FP32_SPLIT);
    }
    gruParams.tilingKey = tilingKey;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetTilingData(gert::TilingContext* context, GruTilingData& tilingData, GruTiling& gruParams) {
    tilingData.set_tilingKey(gruParams.tilingKey);
    tilingData.set_usedCoreNum(gruParams.usedCoreNum);
    tilingData.set_timeStep(gruParams.timeStep);
    tilingData.set_batch(gruParams.batch);
    tilingData.set_inputSize(gruParams.inputSize);
    tilingData.set_hiddenSize(gruParams.hiddenSize);
    tilingData.set_isBias(gruParams.isBias);
    tilingData.set_isInith(gruParams.isInith);
    tilingData.set_isSeqLength(gruParams.isSeqLength);
    tilingData.set_direction(gruParams.direction);
    tilingData.set_isTraining(gruParams.isTraining);
    tilingData.set_totalSteps(gruParams.totalSteps);

    //  vector data
    tilingData.set_singleCoreM(gruParams.singleCoreM);
    tilingData.set_singleCoreMTail(gruParams.singleCoreMTail);
    tilingData.set_singleCoreN(gruParams.singleCoreN);
    tilingData.set_singleCoreNTail(gruParams.singleCoreNTail);
    tilingData.set_mCnt(gruParams.mCnt);
    tilingData.set_nCnt(gruParams.nCnt);
    tilingData.set_baseM(gruParams.baseM);
    tilingData.set_baseN(gruParams.baseN);

    gert::TilingData* gruRawTilingData = context->GetRawTilingData();
    OP_LOGE_IF(gruRawTilingData == nullptr, ge::GRAPH_FAILED, context->GetNodeType(), "GetRawTilingData failed.");
    OP_TILING_CHECK(tilingData.GetDataSize() > gruRawTilingData->GetCapacity(),
                    VECTOR_INNER_ERR_REPORT_TILIING(context, "actual tiling data size %zu > context tiling data size %zu",
                                                    tilingData.GetDataSize(), gruRawTilingData->GetCapacity()),
                                                return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(gruRawTilingData->GetData(), gruRawTilingData->GetCapacity());
    gruRawTilingData->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

void PrintTilingData(gert::TilingContext* context, GruTiling& gruParams) {
    OP_LOGD(context->GetNodeName(), "Start PrintTilingData");
    OP_LOGD(context->GetNodeName(), "tilingKey is %ld.", gruParams.tilingKey);
    OP_LOGD(context->GetNodeName(), "ubSize is %ld.", gruParams.ubSize);
    OP_LOGD(context->GetNodeName(), "timeStep is %ld.", gruParams.timeStep);
    OP_LOGD(context->GetNodeName(), "batch is %ld.", gruParams.batch);
    OP_LOGD(context->GetNodeName(), "usedCoreNum is %ld.", gruParams.usedCoreNum);
    OP_LOGD(context->GetNodeName(), "inputSize is %ld.", gruParams.inputSize);
    OP_LOGD(context->GetNodeName(), "hiddenSize is %ld.", gruParams.hiddenSize);
    OP_LOGD(context->GetNodeName(), "isBias is %ld.", gruParams.isBias);
    OP_LOGD(context->GetNodeName(), "isInith is %ld.", gruParams.isInith);
    OP_LOGD(context->GetNodeName(), "direction is %ld.", gruParams.direction);
    OP_LOGD(context->GetNodeName(), "isTraining is %ld.", gruParams.isTraining ? 1 : 0);
    OP_LOGD(context->GetNodeName(), "isSeqLength is %ld.", gruParams.isSeqLength ? 1 : 0);
    OP_LOGD(context->GetNodeName(), "singleCoreM is %ld.", gruParams.singleCoreM);
    OP_LOGD(context->GetNodeName(), "singleCoreMTail is %ld.", gruParams.singleCoreMTail);
    OP_LOGD(context->GetNodeName(), "singleCoreN is %ld.", gruParams.singleCoreN);
    OP_LOGD(context->GetNodeName(), "singleCoreNTail is %ld.", gruParams.singleCoreNTail);
    OP_LOGD(context->GetNodeName(), "baseN is %ld.", gruParams.baseN);
    OP_LOGD(context->GetNodeName(), "baseM is %ld.", gruParams.baseM);
    OP_LOGD(context->GetNodeName(), "mCnt is %ld.", gruParams.mCnt);
    OP_LOGD(context->GetNodeName(), "nCnt is %ld.", gruParams.nCnt);
    OP_LOGD(context->GetNodeName(), "totalSteps is %ld.", gruParams.totalSteps);
    OP_LOGD(context->GetNodeName(), "End PrintTilingData.");
}

ge::graphStatus TilingForGru(gert::TilingContext* context) {
    GruTilingData tilingData;
    GruTiling gruParams;
    // set sync op batchmode
    context->SetScheduleMode(SCHEDULE_MODE);
    // 910B/C AscendC

    auto dataType = context->GetInputDesc(0)->GetDataType();
    gruParams.dataType = dataType == ge::DT_FLOAT ? 4 : 2;

    // get op info
    GetOpInfo(context, gruParams);

    // get attr
    GetAttr(context, gruParams);

    // get UB L1 size
    auto platformInfo = context->GetPlatformInfo();

    int32_t doubleNum = 2;
    gruParams.sysAicCoreNum = context->GetPlatformInfo()->GetCoreNumByType("AiCore");
    gruParams.sysAivCoreNum = gruParams.sysAicCoreNum * doubleNum;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, gruParams.ubSize);
    platformInfo->GetLocalMemSize(fe::LocalMemType::L1, gruParams.l1Size);

    GetMMTiling(context, tilingData, gruParams, static_cast<matmul_tiling::DataType>(dataType));

    GetVectorTiling(gruParams);

    CalcTilingKey(gruParams);

    SetTilingData(context, tilingData, gruParams);

    //  存疑
    auto launchCore = (gruParams.usedCoreNum + DEFAULT_INDEX_TWO - 1) / DEFAULT_INDEX_TWO;
    context->SetBlockDim(launchCore);
    context->SetTilingKey(gruParams.tilingKey);
    // tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    // context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t sysWorkspaceByteSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    //  存疑 两块MM的GM空间
    int64_t inputMMWorkspaceSize = gruParams.totalSteps * 3 * gruParams.hiddenSize * 4;
    int64_t hiddenMMWorkspaceSize = gruParams.timeStep * gruParams.batch * 3 * gruParams.hiddenSize * 4;   //  3是门数量 4是float字节
    int64_t workspaceSize = inputMMWorkspaceSize + hiddenMMWorkspaceSize;

    size_t* workspace_size = context->GetWorkspaceSizes(1);
    *workspace_size = workspaceSize + sysWorkspaceByteSize;

    PrintTilingData(context, gruParams);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForGru(gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gru)
    // .TilingInputsDataDependency({5})
    .Tiling(TilingForGru)
    .TilingParse<GruCompileInfo>(TilingPrepareForGru);
}   // namespace optiling