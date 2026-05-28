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
 * \file aclnn_gru.cpp
 * \brief
 */

#include "aclnn_gru.h"
#include "gru.h"
#include "level0/zero_op.h"
#include "level0/add.h"
#include "level0/arange.h"
#include "level0/broadcast_to.h"
#include "level0/concat.h"
#include "level0/greater.h"
#include "level0/squeeze.h"
#include "level0/unsqueeze.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/slice.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "opdev/framework_op.h"

using namespace op;
namespace {
//  =========PackedSequence模式的数据结构
struct GruDataParamsIn {
    const aclTensor *input;
    const aclTensorList *params;
    const aclTensor *hx;
    const aclTensor *batchSizes;
    int64_t numLayers;
    bool hasBias;
    bool train;
    bool bidirection;
};

struct GruDataParamsOut {
    aclTensor *output;
    aclTensor *hy;
    aclTensorList *rOut;
    aclTensorList *zOut;
    aclTensorList *nOut;
    aclTensorList *hnOut;
    aclTensorList *hOut;
};

struct GruDataInfo {
    int64_t T;              //  时间步数
    int64_t B;              //  最大batch数
    int64_t I;              //  输入特征维度 inputSize    
    int64_t H;              //  隐层维度 hiddenSize
    int64_t L;              //  层数 numLayers
    int64_t D;              //  方向 1=单向  2=双向
    int64_t groupLen;       //  每组参数个数 有偏置=4(w_ih, w_hh, b_ih, b_hh) 无偏置=2
    int64_t LD;             //  L * D
    ge::DataType dtype;     //  数据类型
    int64_t outputDimNum;
};
}

#ifdef __cplusplus
extern "C" {
#endif

static const int64_t INPUT_DIM = 3;         //  输入tensor维度数
static const int64_t WEIGHT_DIM = 2;        //  权重tensor维度数
static const int64_t BIAS_DIM = 1;          //  偏置tensor维度数
static const int64_t INIT_DIM = 3;          //  初始隐状态维度数
static const int64_t OUTPUT_DIM = 3;        //  输出tensor维度数
static const int64_t INDEX_0 = 0;
static const int64_t INDEX_1 = 1;
static const int64_t INDEX_2 = 2;
static const int64_t INDEX_3 = 3;
static const int64_t INDEX_4 = 4;
static const int64_t GRU_GATE_NUM = 3;
static const size_t CONCAT_MAX_NUM = 32; 

//  L0失败返回
auto gruNullptrInner = std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*>(
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

//  标准模式参数校验函数 todo
static aclnnStatus CheckParams(const aclTensor *input, const aclTensorList *params, const aclTensor *hx,
                            bool hasBias, int64_t numLayers, bool train, bool bidirection, bool batchFirst,
                            aclTensor *output, aclTensor *hy, aclTensorList *rOut, aclTensorList *zOut,
                            aclTensorList *nOut, aclTensorList *hnOut, aclTensorList *hOut) {
                            
}

//  通用工具函数
aclTensorList *ProcessInputContiguous(const aclTensorList *inputParam, aclOpExecutor *executor) {
    std::vector<const aclTensor *> inputVec;
    for (size_t i = 0; i < inputParam->Size(); ++i) {
        auto secondContiguous = l0op::Contiguous((*inputParam)[i], executor);
        inputVec.push_back(secondContiguous);
    }
    auto inputContiguous = executor->AllocTensorList(inputVec.data(), inputVec.size());
    return inputContiguous;
}

//  拼接tensor
static const aclTensor* SplitToConcat(std::vector<const aclTensor*> tensorListA, int64_t dim, aclOpExecutor *executor) {
    if (tensorListA.size() == 1) {
        return tensorListA[0];
    }

    //  多轮归并
    while (tensorListA.size() > 1) {
        std::vector<const aclTensor*> tensorListOnce;
        std::vector<const aclTensor*> tensorListB;
        for (auto tensor : tensorListA) {
            tensorListOnce.emplace_back(tensor);
            if (tensorListOnce.size() == CONCAT_MAX_NUM) {
                auto tensorList = executor->AllocTensorList(tensorListOnce.data(), tensorListOnce.size());
                auto concatTensor = l0op::ConcatD(tensorList, dim, executor);
                CHECK_RET(concatTensor != nullptr, nullptr);
                tensorListB.emplace_back(concatTensor);
                tensorListOnce.clear();
            }
        }
        if (!tensorListOnce.empty()) {
            if (tensorListOnce.size() == 1) {
                tensorListB.emplace_back(tensorListOnce.front());
            } else {
                auto aclTensorListTail = executor->AllocTensorList(tensorListOnce.data(), tensorListOnce.size());
                auto concatTensorTail = l0op::ConcatD(aclTensorListTail, dim, executor);
                CHECK_RET(concatTensorTail != nullptr, nullptr); 
                tensorListB.emplace_back(concatTensorTail);
            }
            tensorListOnce.clear();
        }
        tensorListA = tensorListB;
    }
    CHECK_RET(!tensorListA.empty(), nullptr);
    return tensorListA.front();
}

//  收集各层各方向最终隐状态
//  L*D个(1,B,H) -> (L*D,B,H) hy
static aclnnStatus ProcessViewCopyOutputH(std::vector<const aclTensor*>& hOut, aclTensor *hy, aclOpExecutor *executor) {
    auto outputHConcat = SplitToConcat(hOut, 0, executor);
    auto viewCopyResultOutputH = l0op::ViewCopy(outputHConcat, hy, executor);
    CHECK_RET(viewCopyResultOutputH != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

//  PackedSequence模式入库函数 todo
static aclnnStatus GruDataGetWorkspaceSize(GruDataParamsIn& inputs, GruDataParamsOut& outputs, uint64_t *workspaceSize, aclOpExecutor **executor) {
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    aclnnStatus ret;
    GruDataInfo info;
}

//  门输出
//  输出tensorList先层后方向排布 [L0-F, L0-B, L1-F, L1-B,...]
static aclnnStatus ProcessViewCopy(
    std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*> layerResult,
    const aclTensorList *rOut, const aclTensorList *zOut, const aclTensorList *nOut, const aclTensorList *hnOut, const aclTensorList *hOut,
    int64_t numLayers, bool bidirection, const char *direction, aclOpExecutor *executor) {
    auto paramsNumSingleLayer = bidirection ? 2 : 1;
    auto directionStart = strcmp(direction, "UNIDIRECTIONAL") == 0 ? 0 : 1;
    auto idx = paramsNumSingleLayer * numLayers + directionStart;

    auto viewCopyResultR = l0op::ViewCopy(std::get<2>(layerResult), (*rOut)[idx], executor);
    CHECK_RET(viewCopyResultR != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultZ = l0op::ViewCopy(std::get<3>(layerResult), (*zOut)[idx], executor);
    CHECK_RET(viewCopyResultZ != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultN = l0op::ViewCopy(std::get<4>(layerResult), (*nOut)[idx], executor);
    CHECK_RET(viewCopyResultN != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultNH = l0op::ViewCopy(std::get<5>(layerResult), (*hnOut)[idx], executor);
    CHECK_RET(viewCopyResultNH != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultH = l0op::ViewCopy(std::get<1>(layerResult), (*hOut)[idx], executor);
    CHECK_RET(viewCopyResultH != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

//  从outputHOut中提取最后时刻的隐状态
//  outputHOut (T, B, H) -> (1, B, H)
static aclnnStatus ProcessOutputH(
    std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*> layerResult,
    std::vector<const aclTensor*>& hyVector, const char *direction, aclOpExecutor *executor) {
    int64_t numStep = std::get<0>(layerResult)->GetViewShape().GetDim(0);
    int64_t batch = std::get<0>(layerResult)->GetViewShape().GetDim(1);
    int64_t hidden = std::get<0>(layerResult)->GetViewShape().GetDim(2);

    int64_t copyStep = strcmp(direction, "UNIDIRECTIONAL") == 0 ? numStep - 1 : 0;

    const int64_t offsetData[] = {copyStep, 0, 0};
    aclIntArray* offsets = executor->AllocIntArray(offsetData, 3);
    const int64_t sizeData[] = {1, batch, hidden};
    aclIntArray* size = executor->AllocIntArray(sizeData, 3);

    auto thOutput = l0op::Slice(std::get<1>(layerResult), offsets, size, executor);
    hyVector.emplace_back(thOutput);

    return ACLNN_SUCCESS;
}

//  单层单向GRU
std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*> GruSingleLayerDirec(
    const aclTensor *input, const aclTensorList *params, const aclTensor *hx,
    aclTensor *yOutDirec, aclTensor *outputHOutDirec, aclTensor *rOutDirec, 
    aclTensor *zOutDirec, aclTensor *nOutDirec, aclTensor *nHOutDirec,
    const char *direction, bool bidirection, bool train, int64_t num_layers, bool hasBias,aclOpExecutor *executor) {
    //  计算当前层单向的参数个数
    auto oneLayerParams = bidirection ? 4 : 2;
    oneLayerParams = hasBias ? oneLayerParams * 2 : oneLayerParams;
    //  正向从0开始，反向从半组开始
    auto weightStart = strcmp(direction, "UNIDIRECTIONAL") == 0 ? 0 : oneLayerParams / 2;
    auto paramsOffsets = oneLayerParams * num_layers + weightStart;

    //  取当前层/方向的权重
    const aclTensor *weightInput = (*params)[paramsOffsets];
    const aclTensor *weightHidden = (*params)[paramsOffsets + 1];

    const aclTensor *biasInput = nullptr;
    const aclTensor *biasHidden = nullptr;
    if (hasBias) {
        biasInput = (*params)[paramsOffsets + 2];
        biasHidden = (*params)[paramsOffsets + 3];
    }

    //  从hx中Slice出当前层/方向的初始隐状态h0
    //  hx(L*D, B, H) -> (1, B, H)
    const aclTensor *initH = nullptr;
    if (hx != nullptr) {
        auto batch = hx->GetViewShape().GetDim(1);
        auto hidden = hx->GetViewShape().GetDim(2);
        auto oneLayerInit = bidirection ? 2 : 1;
        auto initStart = strcmp(direction, "UNIDIRECTIONAL") == 0 ? 0 : 1;

        const int64_t offsetData[] = {oneLayerInit * num_layers + initStart, 0, 0};
        aclIntArray *offsets = executor->AllocIntArray(offsetData, 3);
        OP_CHECK_NULL(offsets, return gruNullptrInner);
        const int64_t sizeData[] = {1, batch, hidden};
        aclIntArray *size = executor->AllocIntArray(sizeData, 3);
        OP_CHECK_NULL(size, return gruNullptrInner);
        initH = l0op::Slice(hx, offsets, size, executor);
        OP_CHECK_NULL(initH, return gruNullptrInner); 
    } 

    //  无batch_size
    auto layerResult = l0op::Gru(input, weightInput, weightHidden, biasInput, biasHidden,
        nullptr, initH, direction, train, 
        yOutDirec, outputHOutDirec, rOutDirec, zOutDirec, nOutDirec, nHOutDirec, executor); 
    
    OP_CHECK_NULL(std::get<0>(layerResult), return gruNullptrInner);
    OP_CHECK_NULL(std::get<1>(layerResult), return gruNullptrInner);
    OP_CHECK_NULL(std::get<2>(layerResult), return gruNullptrInner);
    OP_CHECK_NULL(std::get<3>(layerResult), return gruNullptrInner);
    OP_CHECK_NULL(std::get<4>(layerResult), return gruNullptrInner);
    OP_CHECK_NULL(std::get<5>(layerResult), return gruNullptrInner);

    return layerResult;
}

aclnnStatus aclnnGRUGetWorkspaceSize(
    const aclTensor *input,
    const aclTensorList *params,
    const aclTensor *hx,
    const aclTensor *batchSizes,
    bool hasBias,
    int64_t numLayers,
    double dropout,
    bool train,
    bool bidirection,
    bool batchFirst,
    aclTensor *output,
    aclTensor *hy,
    aclTensorList *rOut,
    aclTensorList *zOut,
    aclTensorList *nOut,
    aclTensorList *hnOut,
    aclTensorList *hOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor) {
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnGRU, DFX_IN(input, params, hx, batchSizes, hasBias, numLayers, dropout, train, bidirection, batchFirst), 
    DFX_OUT(output, hy, rOut, zOut, nOut, hnOut, hOut));

    //  判断是否进入PackedSequence模式
    if (batchSizes != nullptr) {
        GruDataParamsIn inputs = {input, params, hx, batchSizes, numLayers, hasBias, train, bidirection};
        GruDataParamsOut outputs = {output, hy, rOut, zOut, nOut, hnOut, hOut};
        return GruDataGetWorkspaceSize(inputs, outputs, workspaceSize, executor);
    }

    //  定长模式
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 空tensor处理
    if (input->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，参数检查
    auto ret = CheckParams(input, params, hx, hasBias, numLayers, train, bidirection, batchFirst,
         output, hy, rOut, zOut, nOut, hnOut, hOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 转连续内存布局
    // input
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    // params
    auto paramsContiguous = ProcessInputContiguous(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // hx
    auto hxContiguous = hx;
    if (hx != nullptr) { 
        hxContiguous = l0op::Contiguous(hx, uniqueExecutor.get());
        CHECK_RET(hxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // batchFirst转置：(B, T, I) -> (T, B, I)
    auto curInput = inputContiguous;
    if (batchFirst) {
        std::vector<int64_t> perm = {1, 0, 2};
        auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), 3);
        curInput = l0op::Transpose(inputContiguous, valuePerm, uniqueExecutor.get());
    }

    // 计算单方向输出的hiddenSize和shape
    int64_t hiddenSize = output->GetViewShape().GetDim(2);
    hiddenSize = bidirection ? hiddenSize / 2 : hiddenSize;
    op::Shape outShape = {curInput->GetViewShape().GetDim(0), curInput->GetViewShape().GetDim(1), hiddenSize};

    std::vector<const aclTensor*> hyVector = {};

    //  训练模式分支 
    if (train) {
        for (uint64_t i = 0U; i < uint64_t(numLayers); ++i) {
            auto yOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(yOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto outputHOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(outputHOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto rOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(rOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto zOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(zOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto nOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(nOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto nHOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(nHOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);

            auto layerResultForward = GruSingleLayerDirec(curInput, paramsContiguous, hxContiguous,
                yOutForward, outputHOutForward, rOutForward, zOutForward, nOutForward, nHOutForward,
                "UNIDIRECTIONAL", bidirection, train, i, hasBias, uniqueExecutor.get());
            
            ProcessViewCopy(layerResultForward, rOut, zOut, nOut, hnOut, hOut, i, bidirection, "UNIDIRECTIONAL", uniqueExecutor.get());
            ProcessOutputH(layerResultForward, hyVector, "UNIDIRECTIONAL", uniqueExecutor.get());

            if (bidirection) {
                auto yOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(yOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto outputHOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(outputHOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto rOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(rOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto zOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(zOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto nOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(nOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto nHOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(nHOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);

                auto layerResultBackward = GruSingleLayerDirec(curInput, paramsContiguous, hxContiguous,
                    yOutForward, outputHOutForward, rOutForward, zOutForward, nOutForward, nHOutForward,
                    "REDIRECTIONAL", bidirection, train, i, hasBias, uniqueExecutor.get());
                
                op::FVector<const aclTensor*> inputConcat;
                inputConcat.emplace_back(std::get<0>(layerResultForward));
                inputConcat.emplace_back(std::get<0>(layerResultBackward));
                auto tensorListInput = uniqueExecutor.get()->AllocTensorList(inputConcat.data(), inputConcat.size());
                curInput = l0op::ConcatD(tensorListInput, 2, uniqueExecutor.get());
                ProcessViewCopy(layerResultBackward, rOut, zOut, nOut, hnOut, hOut, i, bidirection, "REDIRECTIONAL", uniqueExecutor.get());
                // 从outputHout切出最后时刻的h -> hyVector
                ProcessOutputH(layerResultBackward, hyVector, "REDIRECTIONAL", uniqueExecutor.get());
            } else {
                curInput = std::get<0>(layerResultForward);
            }
        }

        auto outputY = curInput;
        if (batchFirst) {
            std::vector<int64_t> perm = {1, 0, 2};
            auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), 3);
            outputY = l0op::Transpose(curInput, valuePerm, uniqueExecutor.get());
        }
        auto viewCopyResultInput = l0op::ViewCopy(outputY, output, uniqueExecutor.get());
        CHECK_RET(viewCopyResultInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
        ProcessViewCopyOutputH(hyVector, hy, uniqueExecutor.get());
    //  推理模式分支
    //  门输出tensor在循环外分配，所有层复用同一块
    } else {
        auto rOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(rOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto zOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(zOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto nOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(nOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto nHOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(nHOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);

        aclTensor *rOutBackward = nullptr;
        aclTensor *zOutBackward = nullptr;
        aclTensor *nOutBackward = nullptr;
        aclTensor *nHOutBackward = nullptr;

        if (bidirection) {
            rOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(rOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            zOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(zOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            nOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(nOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            nHOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(nHOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        // 多层
        for (uint64_t i = 0U; i < uint64_t(numLayers); ++i) {
            auto yOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(yOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto outputHOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(outputHOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);

            //  单层单向 正向
            auto layerResultForward = GruSingleLayerDirec(curInput, paramsContiguous, hxContiguous,
                yOutForward, outputHOutForward, rOutForward, zOutForward, nOutForward, nHOutForward,
                "UNIDIRECTIONAL", bidirection, train, i, hasBias, uniqueExecutor.get());
            // 从outputHout切出最后时刻的h -> hyVector
            ProcessOutputH(layerResultForward, hyVector, "UNIDIRECTIONAL", uniqueExecutor.get());

            if (bidirection) {
                auto yOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(yOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto outputHOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(outputHOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);

                //  单层单向 反向
                auto layerResultBackward = GruSingleLayerDirec(curInput, paramsContiguous, hxContiguous,
                    yOutBackward, outputHOutBackward, rOutBackward, zOutBackward, nOutBackward, nHOutBackward,
                    "REDIRECTIONAL", bidirection, train, i, hasBias, uniqueExecutor.get());
                
                op::FVector<const aclTensor*> inputConcat;
                inputConcat.emplace_back(std::get<0>(layerResultForward));
                inputConcat.emplace_back(std::get<0>(layerResultBackward));
                auto tensorListInput = uniqueExecutor.get()->AllocTensorList(inputConcat.data(), inputConcat.size());
                curInput = l0op::ConcatD(tensorListInput, 2, uniqueExecutor.get());
                // 从outputHout切出最后时刻的h -> hyVector
                ProcessOutputH(layerResultBackward, hyVector, "REDIRECTIONAL", uniqueExecutor.get());
            } else {
                curInput = std::get<0>(layerResultForward);
            }
        }
        auto outputY = curInput;
        if (batchFirst) {
            std::vector<int64_t> perm = {1, 0, 2};
            auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), 3);
            outputY = l0op::Transpose(curInput, valuePerm, uniqueExecutor.get());
        }
        auto viewCopyResultInput = l0op::ViewCopy(outputY, output, uniqueExecutor.get());
        CHECK_RET(viewCopyResultInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
        ProcessViewCopyOutputH(hyVector, hy, uniqueExecutor.get());
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

/**
* @brief aclnnGRU的第二段接口，用于执行计算。
*/
aclnnStatus aclnnGRU(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnGRU);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif 