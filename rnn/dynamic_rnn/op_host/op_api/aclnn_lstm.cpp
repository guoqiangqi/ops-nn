/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_lstm.h"
#include "dynamic_rnn.h"
#include "level0/zero_op.h"
#include "level0/add.h"
#include "level0/concat.h"
#include "level0/squeeze.h"
#include "level0/unsqueeze.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/slice.h"
#include "aclnn_kernels/contiguous.h"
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
#ifdef __cplusplus
extern "C" {
#endif

static const int64_t INPUT_DIMS = 3;
static const int64_t WEIGHT_DIMS = 2;
static const int64_t BIAS_DIMS = 1;
static const int64_t INIT_DIMS = 3;
static const int64_t OUTPUT_DIMS = 3;
static const int64_t OUTPUT_DIMS_INFER = 2;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16};

auto nullptrInner = std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

std::tuple<const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *> LstmSingleLayerDirec(
    const aclTensor * input, const aclTensorList * params, const aclTensorList * hx, aclTensor *yOutDirec, aclTensor *iOutDirec, aclTensor *jOutDirec, aclTensor *fOutDirec, aclTensor *oOutDirec, aclTensor *hOutDirec, aclTensor *cOutDirec, aclTensor *tanhCOutDirec, 
    char *direction,  bool bidirectional, bool train, int64_t num_layers, bool has_biases, aclOpExecutor* executor)
{
    auto oneLayerParams = bidirectional == true ? 4 : 2;
    oneLayerParams = has_biases == true ? oneLayerParams * 2 : oneLayerParams;
    auto weightStart = direction == "UNIDIRECTIONAL" ? 0 : oneLayerParams / 2;
    auto paramsOffsets = oneLayerParams * num_layers + weightStart;
    op::FVector<const aclTensor*> weightConcatList;
    weightConcatList.emplace_back((*params)[paramsOffsets]);
    weightConcatList.emplace_back((*params)[paramsOffsets + 1]);
    auto weightListInput = executor->AllocTensorList(weightConcatList.data(), weightConcatList.size());
    OP_CHECK_NULL(weightListInput, return nullptrInner);
    auto weightConcat = l0op::ConcatD(weightListInput, 1, executor);
    OP_CHECK_NULL(weightConcat, return nullptrInner);
    
    std::vector<int64_t> perm={1, 0};
    auto valuePerm = executor->AllocIntArray(perm.data(), 2);
    OP_CHECK_NULL(valuePerm, return nullptrInner);
    auto weightTrans = l0op::Transpose(weightConcat, valuePerm, executor);
    OP_CHECK_NULL(weightTrans, return nullptrInner);

    const aclTensor * bias = nullptr;
    if (has_biases) {
        bias = l0op::Add((*params)[paramsOffsets + 2], (*params)[paramsOffsets + 3], executor);
        OP_CHECK_NULL(bias, return nullptrInner);
    } else {
        op::Shape biasShape = {weightTrans->GetViewShape().GetDim(1)};
        auto biasTmp = executor->AllocTensor(biasShape, weightTrans->GetDataType(), op::Format::FORMAT_ND);
        OP_CHECK_NULL(biasTmp, return nullptrInner);
        bias = l0op::ZerosLike(biasTmp, executor);
        OP_CHECK_NULL(bias, return nullptrInner);
    }

    const aclTensor * initH = nullptr;
    const aclTensor * initC = nullptr;
    if (hx != nullptr && hx->Size() != 0) {
        auto batch = (*hx)[0]->GetViewShape().GetDim(1);
        auto hidden = (*hx)[0]->GetViewShape().GetDim(2);
        auto oneLayerInit = bidirectional == true ? 2 : 1;
        auto initStart = direction == "UNIDIRECTIONAL" ? 0 : 1;
        
        const int64_t offsetData[] = {oneLayerInit * num_layers + initStart, 0, 0};
        aclIntArray* offsets = executor->AllocIntArray(offsetData, 3);
        OP_CHECK_NULL(offsets, return nullptrInner);
        const int64_t sizeData[] = {1, batch, hidden};
        aclIntArray* size = executor->AllocIntArray(sizeData, 3);
        OP_CHECK_NULL(size, return nullptrInner);
        initH = l0op::Slice((*hx)[0], offsets, size, executor);
        OP_CHECK_NULL(initH, return nullptrInner);
        initC = l0op::Slice((*hx)[1], offsets, size, executor);
        OP_CHECK_NULL(initC, return nullptrInner);
    }
    auto layerResult = l0op::DynamicRNN(input, weightTrans, bias, initH, initC, nullptr, direction, train, yOutDirec, iOutDirec, jOutDirec, fOutDirec, oOutDirec, hOutDirec, cOutDirec, tanhCOutDirec, executor); 

    OP_CHECK_NULL(std::get<0>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<1>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<2>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<3>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<4>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<5>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<6>(layerResult), return nullptrInner);
    OP_CHECK_NULL(std::get<7>(layerResult), return nullptrInner);
    
    return layerResult;
}

static aclnnStatus ProcessViewCopy(std::tuple<const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *> layerResult, const aclTensorList *iOut, const aclTensorList *jOut, const aclTensorList *fOut,
    const aclTensorList *oOut, const aclTensorList *hOut, const aclTensorList *cOut, const aclTensorList *tanhCOut, 
    int64_t numLayers,  bool bidirectional, char *direction, aclOpExecutor* executor) {
    auto paramsNumSingleLayer = bidirectional == true ? 2 : 1;
    auto directionStart = direction == "UNIDIRECTIONAL" ? 0 : 1;
    auto viewCopyResultI = l0op::ViewCopy(std::get<1>(layerResult), (*iOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultI != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultJ = l0op::ViewCopy(std::get<2>(layerResult), (*jOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultJ != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultF = l0op::ViewCopy(std::get<3>(layerResult), (*fOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultF != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultO = l0op::ViewCopy(std::get<4>(layerResult), (*oOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultO != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultH = l0op::ViewCopy(std::get<5>(layerResult), (*hOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultH != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultC = l0op::ViewCopy(std::get<6>(layerResult), (*cOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultC != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResultTanhc = l0op::ViewCopy(std::get<7>(layerResult), (*tanhCOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultTanhc != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    return ACLNN_SUCCESS;
}

static aclnnStatus ProcessViewCopyWithInfer(std::tuple<const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *> layerResult, const aclTensorList *hOut, const aclTensorList *cOut, 
    int64_t numLayers,  bool bidirectional, char *direction, aclOpExecutor* executor) {
    auto paramsNumSingleLayer = bidirectional == true ? 2 : 1;
    auto directionStart = direction == "UNIDIRECTIONAL" ? 0 : 1;
    
    int64_t numStep = std::get<0>(layerResult)->GetViewShape().GetDim(0);
    int64_t batch = std::get<0>(layerResult)->GetViewShape().GetDim(1);
    int64_t hidden = std::get<0>(layerResult)->GetViewShape().GetDim(2);
    int64_t copyStep = direction == "UNIDIRECTIONAL" ? numStep - 1: 0;

    const int64_t offsetData[] = {copyStep, 0, 0};
    aclIntArray* offsets = executor->AllocIntArray(offsetData, 3);
    const int64_t sizeData[] = {1, batch, hidden};
    aclIntArray* size = executor->AllocIntArray(sizeData, 3);
    
    auto thOutput = l0op::Slice(std::get<5>(layerResult), offsets, size, executor);
    auto thOutputSq = l0op::SqueezeNd(thOutput, (int64_t)0, executor);
    auto viewCopyResultH = l0op::ViewCopy(thOutputSq, (*hOut)[paramsNumSingleLayer * numLayers + directionStart], executor); 
    CHECK_RET(viewCopyResultH != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto tcOutput = l0op::Slice(std::get<6>(layerResult), offsets, size, executor);
    auto tcOutputSq = l0op::SqueezeNd(tcOutput, (int64_t)0, executor);
    auto viewCopyResultC = l0op::ViewCopy(tcOutputSq, (*cOut)[paramsNumSingleLayer * numLayers + directionStart], executor);
    CHECK_RET(viewCopyResultC != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

static inline bool CheckNotNull(const aclTensor *input,  const aclTensorList *params, const aclTensorList *hx,  bool train, 
    aclTensor *output, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut,  aclTensorList *oOut, 
    aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut) {
    OP_CHECK_NULL(input, return false);
    OP_CHECK_NULL(params, return false);
    OP_CHECK_NULL(output, return false);
    OP_CHECK_NULL(hOut, return false);
    OP_CHECK_NULL(cOut, return false);
    if (train) {
        OP_CHECK_NULL(iOut, return false);
        OP_CHECK_NULL(jOut, return false);
        OP_CHECK_NULL(fOut, return false);
        OP_CHECK_NULL(oOut, return false);
        OP_CHECK_NULL(tanhCOut, return false);
    }
    return true;
}

static inline bool CheckDtypeValid(const aclTensor *input,  const aclTensorList *params, const aclTensorList *hx, bool train,  
    aclTensor *output, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut,  aclTensorList *oOut, 
    aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut) {
    OP_CHECK_DTYPE_NOT_SUPPORT(input, DTYPE_SUPPORT_LIST, return false);
    auto data_type = input->GetDataType();

    for (uint64_t i = 0; i < params->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*params)[i], data_type, return false);
	}

    if (hx != nullptr) {
        for (uint64_t i = 0; i < hx->Size(); i++) {
            OP_CHECK_DTYPE_NOT_MATCH((*hx)[i], data_type, return false);
        }
    }

    OP_CHECK_DTYPE_NOT_MATCH(output, data_type, return false);

    for (uint64_t i = 0; i < hOut->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*hOut)[i], data_type, return false);
	}

    for (uint64_t i = 0; i < cOut->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*cOut)[i], data_type, return false);
	}

    if (train) {
        for (uint64_t i = 0; i < iOut->Size(); i++) {
            OP_CHECK_DTYPE_NOT_MATCH((*iOut)[i], data_type, return false);
        }

        for (uint64_t i = 0; i < jOut->Size(); i++) {
            OP_CHECK_DTYPE_NOT_MATCH((*jOut)[i], data_type, return false);
        }

        for (uint64_t i = 0; i < fOut->Size(); i++) {
            OP_CHECK_DTYPE_NOT_MATCH((*fOut)[i], data_type, return false);
        }

        for (uint64_t i = 0; i < oOut->Size(); i++) {
            OP_CHECK_DTYPE_NOT_MATCH((*oOut)[i], data_type, return false);
        }
        
        for (uint64_t i = 0; i < tanhCOut->Size(); i++) {
            OP_CHECK_DTYPE_NOT_MATCH((*tanhCOut)[i], data_type, return false);
        }
    }

    return true;
}

static bool CheckDimsSize(const aclTensorList *params, const aclTensorList *hx, bool has_biases, int64_t numLayers, bool train, bool bidirectional, 
    aclTensor *output, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut,  aclTensorList *oOut, 
    aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut) {
    uint64_t dScale = bidirectional == true ? 2 : 1;
    uint64_t bScale = has_biases == true ? 2 : 1;
    uint64_t output_nums = dScale * numLayers;
    uint64_t param_nums = 2 * bScale * dScale * numLayers;

    if (params->Size() != param_nums) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the params lists should be %lu, but %lu was obtained.", param_nums, params->Size());
        return false;
    }
    if (hx != nullptr && hx->Size() != 2 &&  hx->Size() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the hx lists should be 2 or 0, but %lu was obtained.", hx->Size());
        return false;
    }
    if (iOut != nullptr && iOut->Size() != output_nums && iOut->Size() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_i lists should be %lu, but %lu was obtained.", output_nums, iOut->Size());
        return false;
    }
    if (jOut != nullptr && jOut->Size() != output_nums && jOut->Size() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_j lists should be %lu, but %lu was obtained.", output_nums, jOut->Size());
        return false;
    }
    if (fOut != nullptr && fOut->Size() != output_nums && fOut->Size() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_f lists should be %lu, but %lu was obtained.", output_nums, fOut->Size());
        return false;
    }
    if (oOut != nullptr && oOut->Size() != output_nums && oOut->Size() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_o lists should be %lu, but %lu was obtained.", output_nums, oOut->Size());
        return false;
    }
    if ( hOut->Size() != output_nums) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_h lists should be %lu, but %lu was obtained.", output_nums, hOut->Size());
        return false;
    }
    if ( cOut->Size() != output_nums) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_c lists should be %lu, but %lu was obtained.", output_nums, cOut->Size());
        return false;
    }
    if (tanhCOut != nullptr && tanhCOut->Size() != output_nums && tanhCOut->Size() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The number of tensors required for the output_tanhc lists should be %lu, but %lu was obtained.", output_nums, tanhCOut->Size());
        return false;
    }
    return true;
}

static bool CheckDims(const aclTensor *input,  const aclTensorList *params, const aclTensorList *hx, bool has_biases, int64_t numLayers, bool train, bool bidirectional, 
    aclTensor *output, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut,  aclTensorList *oOut, 
    aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut) {
    OP_CHECK_WRONG_DIMENSION(input, INPUT_DIMS, return false);
    uint64_t bScale = has_biases == true ? 2 : 1;
    uint64_t dScale = bidirectional == true ? 2 : 1;
    uint64_t oneLayerParams = 2 * bScale * dScale;
    for (uint64_t i = 0; i < numLayers; i++) {
        for (uint64_t j = 0; j < dScale; j++) {
            uint64_t offsets = i * oneLayerParams + j * oneLayerParams / 2;
            OP_CHECK_WRONG_DIMENSION((*params)[offsets], WEIGHT_DIMS, return false);
            OP_CHECK_WRONG_DIMENSION((*params)[offsets + 1], WEIGHT_DIMS, return false);
            if (has_biases) {
                OP_CHECK_WRONG_DIMENSION((*params)[offsets + 2], BIAS_DIMS, return false);
                OP_CHECK_WRONG_DIMENSION((*params)[offsets + 3], BIAS_DIMS, return false);
            }
        }
    }

    if (hx != nullptr) {
        for (uint64_t i = 0; i < hx->Size(); i++) {
            OP_CHECK_WRONG_DIMENSION((*hx)[i], INIT_DIMS, return false);
        }
    }

    OP_CHECK_WRONG_DIMENSION(output, OUTPUT_DIMS, return false);

    if (iOut != nullptr) {
        for (uint64_t i = 0; i < iOut->Size(); i++) {
            OP_CHECK_WRONG_DIMENSION((*iOut)[i], OUTPUT_DIMS, return false);
        }
    }

    if (jOut != nullptr) {
        for (uint64_t i = 0; i < jOut->Size(); i++) {
            OP_CHECK_WRONG_DIMENSION((*jOut)[i], OUTPUT_DIMS, return false);
        }
    }

    if (fOut != nullptr) {
        for (uint64_t i = 0; i < fOut->Size(); i++) {
            OP_CHECK_WRONG_DIMENSION((*fOut)[i], OUTPUT_DIMS, return false);
        }
    }

    if (oOut != nullptr) {
        for (uint64_t i = 0; i < oOut->Size(); i++) {
            OP_CHECK_WRONG_DIMENSION((*oOut)[i], OUTPUT_DIMS, return false);
        }
    }

    if (tanhCOut != nullptr) {
        for (uint64_t i = 0; i < tanhCOut->Size(); i++) {
            OP_CHECK_WRONG_DIMENSION((*tanhCOut)[i], OUTPUT_DIMS, return false);
        }
    }

    auto output_dims = train ? OUTPUT_DIMS : OUTPUT_DIMS_INFER;
    for (uint64_t i = 0; i < hOut->Size(); i++) {
        OP_CHECK_WRONG_DIMENSION((*hOut)[i], output_dims, return false);
	}

    for (uint64_t i = 0; i < cOut->Size(); i++) {
        OP_CHECK_WRONG_DIMENSION((*cOut)[i], output_dims, return false);
	}

    return true;
}

static bool CheckShape(const aclTensor *input,  const aclTensorList *params, const aclTensorList *hx, bool has_biases, int64_t numLayers, bool train, bool bidirectional, bool batch_first,
    aclTensor *output, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut,  aclTensorList *oOut, 
    aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut) {
    auto timeStep = batch_first == true ? input->GetViewShape().GetDim(1) : input->GetViewShape().GetDim(0);
    auto batchSize = batch_first == true ? input->GetViewShape().GetDim(0) : input->GetViewShape().GetDim(1);
    auto inputSize = input->GetViewShape().GetDim(2);
    auto hiddenSize = (*params)[0]->GetViewShape().GetDim(0) / 4;
    auto curLayerInputSize = inputSize;
    auto dScale = bidirectional == true ? 2 : 1;
    auto bScale = has_biases == true ? 2 : 1;
    uint64_t oneLayerParams = 2 * bScale * dScale;

    for (uint64_t i = 0; i < numLayers; i++) {
        op::Shape expWiShape = {4 * hiddenSize, curLayerInputSize};
        op::Shape expWhShape = {4 * hiddenSize, hiddenSize};
        op::Shape expBShape = {4 * hiddenSize};
        for (uint64_t j = 0; j < dScale; j++) {
            uint64_t offsets = i * oneLayerParams + j * oneLayerParams / 2;
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*params)[offsets], expWiShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*params)[offsets + 1], expWhShape, return false);
            if (has_biases) {
                OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*params)[offsets + 2], expBShape, return false);
                OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*params)[offsets + 3], expBShape, return false);
            }
        }
        curLayerInputSize = dScale * hiddenSize;
    }

    if (hx != nullptr) {
        for (uint64_t i = 0; i < hx->Size(); i++) {
            op::Shape expShape = {numLayers * dScale, batchSize, hiddenSize};
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*hx)[i], expShape, return false);
        }
    }

    op::Shape expOutputShape = {timeStep, batchSize, dScale * hiddenSize};
    if (batch_first) {
        expOutputShape = {batchSize, timeStep, dScale * hiddenSize};
    }
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(output, expOutputShape, return false);

    if (train) {
        for (uint64_t i = 0; i < iOut->Size(); i++) {
            op::Shape expShape = {timeStep, batchSize, hiddenSize};
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*iOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*jOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*fOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*oOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*tanhCOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*hOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*cOut)[i], expShape, return false);
        }
    } else {
        for (uint64_t i = 0; i < hOut->Size(); i++) {
            op::Shape expShape = {batchSize, hiddenSize};
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*hOut)[i], expShape, return false);
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE((*cOut)[i], expShape, return false);
        }
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor *input,  const aclTensorList *params, const aclTensorList *hx, bool has_biases, int64_t numLayers, bool train, bool bidirectional, 
    bool batch_first, aclTensor *output, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut,  aclTensorList *oOut, 
    aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(input, params, hx, train, output, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(
        CheckDtypeValid(input, params, hx, train, output, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut),
        ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入的tensor list长度是否满足
    CHECK_RET(
        CheckDimsSize(params, hx, has_biases, numLayers, train, bidirectional, output, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut),
        ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入的dim 是否满足
    CHECK_RET(
        CheckDims(input, params, hx, has_biases, numLayers, train, bidirectional, output, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut),
        ACLNN_ERR_PARAM_INVALID);

    // 5. 检查输入形状是否满足
    CHECK_RET(
        CheckShape(input, params, hx, has_biases, numLayers, train, bidirectional, batch_first, output, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut),
        ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclTensorList *ProcessInputContiguous(const aclTensorList *inputParam, aclOpExecutor* executor) {
    std::vector<const aclTensor *> inputVec;
    for (size_t i = 0; i < inputParam->Size(); ++i) {
        auto secondContiguous = l0op::Contiguous((*inputParam)[i], executor);
        // CHECK_RET(secondContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        inputVec.push_back(secondContiguous);
    }
    auto inputContiguous = executor->AllocTensorList(inputVec.data(), inputVec.size());
    return inputContiguous;
}

aclnnStatus aclnnLSTMGetWorkspaceSize(
    const aclTensor *input,
    const aclTensorList *params,
    const aclTensorList *hx,
    const aclTensor *batchSizes,
    bool has_biases,
    int64_t numLayers,
    double droupout,
    bool train,
    bool bidirectional,        
    bool batch_first,
    aclTensor *output,
    aclTensorList *iOut,  
    aclTensorList *jOut, 
    aclTensorList *fOut,
    aclTensorList *oOut,
    aclTensorList *hOut,
    aclTensorList *cOut,
    aclTensorList *tanhCOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor){
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnLSTM, DFX_IN(input, params, hx, batchSizes, has_biases, numLayers, droupout, train, bidirectional, batch_first), 
    DFX_OUT(output, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(input, params, hx, has_biases, numLayers, train, bidirectional, batch_first, output, 
            iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 先将tensor转为连续性, 
    //input
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());

    //params
    auto paramsContiguous = ProcessInputContiguous(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    //init_hc
    auto hxContiguous = hx;
    if (hx != nullptr) {
        hxContiguous = ProcessInputContiguous(hxContiguous, uniqueExecutor.get());
        CHECK_RET(hxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 输入batchFirst转换
    auto curInput = inputContiguous;
    if (batch_first == true) {
        std::vector<int64_t> perm={1, 0, 2};
        auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), 3);
        curInput = l0op::Transpose(inputContiguous, valuePerm, uniqueExecutor.get());
    } 
    
    int64_t hiddenSize = output->GetViewShape().GetDim(2);
    hiddenSize = bidirectional == true ? hiddenSize / 2: hiddenSize;
    op::Shape outShape = {curInput->GetViewShape().GetDim(0), curInput->GetViewShape().GetDim(1), hiddenSize};
    
    //isTraing = True
    if (train == true) {
        for (uint64_t i = 0U; i < numLayers; ++i) {
            auto yOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(yOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto iOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(iOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto jOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(jOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto fOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(fOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto oOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(oOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto hOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(hOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto cOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(cOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto tanhCOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(tanhCOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);

            auto layerResultForward = LstmSingleLayerDirec(curInput, paramsContiguous, hxContiguous, yOutForward, iOutForward, jOutForward, fOutForward, oOutForward, hOutForward, cOutForward, tanhCOutForward, 
                                    "UNIDIRECTIONAL", bidirectional, train, i, has_biases, uniqueExecutor.get());
    
            ProcessViewCopy(layerResultForward, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut, i, bidirectional, "UNIDIRECTIONAL", uniqueExecutor.get());
            
            if (bidirectional == true) {
                auto yOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(yOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto iOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(iOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto jOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(jOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto fOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(fOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto oOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(oOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto hOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(hOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto cOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(cOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto tanhCOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(tanhCOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);

                auto layerResultBackward = LstmSingleLayerDirec(curInput, paramsContiguous, hxContiguous, yOutBackward, iOutBackward, jOutBackward, fOutBackward, oOutBackward, hOutBackward, cOutBackward, tanhCOutBackward, 
                                            "REDIRECTIONAL", bidirectional, train, i, has_biases, uniqueExecutor.get());
                // ConcatInput
                op::FVector<const aclTensor*> inputConcat;
                inputConcat.emplace_back(std::get<0>(layerResultForward));
                inputConcat.emplace_back(std::get<0>(layerResultBackward));
                auto tensorListInput = uniqueExecutor.get()->AllocTensorList(inputConcat.data(), inputConcat.size());
                curInput = l0op::ConcatD(tensorListInput, 2, uniqueExecutor.get());
                ProcessViewCopy(layerResultBackward, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut, i, bidirectional, "REDIRECTIONAL", uniqueExecutor.get());
            } else {
                curInput = std::get<0>(layerResultForward);
            }
        }

        auto outputY = curInput;
        if (batch_first) {
             std::vector<int64_t> perm={1, 0, 2};
            auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), 3);
            outputY = l0op::Transpose(curInput, valuePerm, uniqueExecutor.get());
        }
        auto viewCopyResultInput = l0op::ViewCopy(outputY, output, uniqueExecutor.get()); 
        CHECK_RET(viewCopyResultInput != nullptr, ACLNN_ERR_INNER_NULLPTR);  
    } else {
        auto iOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(iOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto jOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(jOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto fOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(fOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto oOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(oOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto tanhCOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(tanhCOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        
        aclTensor *iOutBackward = nullptr;
        aclTensor *jOutBackward = nullptr;
        aclTensor *fOutBackward = nullptr;
        aclTensor *oOutBackward = nullptr;
        aclTensor *tanhCOutBackward = nullptr;

        if (bidirectional == true) {
            iOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(iOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            jOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(jOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            fOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(fOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            oOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(oOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            tanhCOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(tanhCOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        for (uint64_t i = 0U; i < numLayers; ++i) {
            auto yOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(yOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto hOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(hOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto cOutForward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(cOutForward != nullptr, ACLNN_ERR_INNER_NULLPTR);

            auto layerResultForward = LstmSingleLayerDirec(curInput, paramsContiguous, hxContiguous, yOutForward, iOutForward, jOutForward, fOutForward, oOutForward, hOutForward, cOutForward, tanhCOutForward, 
                                        "UNIDIRECTIONAL", bidirectional, train, i, has_biases, uniqueExecutor.get());
    
            ProcessViewCopyWithInfer(layerResultForward, hOut, cOut, i, bidirectional, "UNIDIRECTIONAL", uniqueExecutor.get());
            
            if (bidirectional == true) {
                auto hOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(hOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto cOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(cOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto yOutBackward = uniqueExecutor.get()->AllocTensor(outShape, input->GetDataType(), op::Format::FORMAT_ND);
                CHECK_RET(yOutBackward != nullptr, ACLNN_ERR_INNER_NULLPTR);

                auto layerResultBackward = LstmSingleLayerDirec(curInput, paramsContiguous, hxContiguous, yOutBackward, iOutBackward, jOutBackward, fOutBackward, oOutBackward, hOutBackward, cOutBackward, tanhCOutBackward, 
                                            "REDIRECTIONAL", bidirectional, train, i, has_biases, uniqueExecutor.get());
                // ConcatInput
                op::FVector<const aclTensor*> inputConcat;
                inputConcat.emplace_back(std::get<0>(layerResultForward));
                inputConcat.emplace_back(std::get<0>(layerResultBackward));
                auto tensorListInput = uniqueExecutor.get()->AllocTensorList(inputConcat.data(), inputConcat.size());
                curInput = l0op::ConcatD(tensorListInput, 2, uniqueExecutor.get());
                ProcessViewCopyWithInfer(layerResultBackward, hOut, cOut, i, bidirectional, "REDIRECTIONAL", uniqueExecutor.get());
            } else {
                curInput = std::get<0>(layerResultForward);
            }
        }
        auto outputY = curInput;
        if (batch_first) {
            std::vector<int64_t> perm={1, 0, 2};
            auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), 3);
            outputY = l0op::Transpose(curInput, valuePerm, uniqueExecutor.get());
        }
        auto viewCopyResultInput = l0op::ViewCopy(outputY, output, uniqueExecutor.get()); 
        CHECK_RET(viewCopyResultInput != nullptr, ACLNN_ERR_INNER_NULLPTR);  
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLSTM(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnLSTM);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif