/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CROSS_ENTROPY_TILING_ST_
#define _MLP_CROSS_ENTROPY_TILING_ST_

#include <cmath>

#include "mlp_cross_entropy_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <type_traits>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace optiling {

template <typename T, typename U = T>
inline auto ceil_div(T a, U b) ->
    typename std::enable_if<std::is_integral<T>::value && std::is_integral<U>::value, decltype(a + b)>::type
{
    return (a + b - 1) / b;
}

template <typename T, typename U = T>
inline auto round_up(T a, U b) ->
    typename std::enable_if<std::is_integral<T>::value && std::is_integral<U>::value, decltype((a + b) * b)>::type
{
    return ceil_div(a, b) * b;
}

struct MlpConstValueInfo {
    static constexpr uint32_t UB_BYTE_SIZE = 184 * 1024;
    static constexpr uint32_t DATABLOCK_BYTE_SIZE = 32;
    static constexpr uint32_t DATABLOCK_NUM_USE_BY_VECTOR = 8;
    static constexpr uint32_t DATA_BYTESIZE_PER_VECTOR = DATABLOCK_BYTE_SIZE * DATABLOCK_NUM_USE_BY_VECTOR;
    static constexpr uint32_t MAX_REPEAT_TIMES = 255;
};

class MlpCrossEntropyTiling {
public:
    using Status = ge::graphStatus;
    using Context = gert::TilingContext;

    enum TilingKey { BF16_NORM = 0, FP32_NORM, BF16_ONLINE, FP32_ONLINE, FP32_NORM_BF16OUT };

    explicit MlpCrossEntropyTiling(Context* ctx) : ctx(ctx), platform(ctx->GetPlatformInfo()) {}

    Status SetTiling()
    {
        uint32_t coreNum = platform.GetCoreNumAiv();
        const gert::RuntimeAttrs* attrs = ctx->GetAttrs();
        auto splitNum = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(0));
        auto bsSize = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(1)); // batch_size * seq_len
        auto vocabSplitSize = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(2));
        auto use_online_softmax = static_cast<bool>(*attrs->GetAttrPointer<bool>(3));

        if (coreNum == 0) {
            OP_LOGE(ctx->GetNodeName(), "Get number of vector core invalid");
            return ge::GRAPH_FAILED;
        }

        const ge::DataType logits_dtype = ctx->GetInputDesc(0)->GetDataType();
        uint32_t logits_dtype_byte = (((logits_dtype) == ge::DT_BF16 || (logits_dtype) == ge::DT_FLOAT16) ? 2 : 4);
        // grad output dtype: grad is Output index 1. Carries its own dtype (no extra Attr).
        const ge::DataType grad_dtype = ctx->GetOutputDesc(1)->GetDataType();

        uint32_t redCountPerLoop = vocabSplitSize;
        uint32_t softmaxWorkspaceSize = 0; // Temporary buffer for simpleSoftmax
        uint32_t reduceTmpSize = 0;        // Temporary buffer for reduceMax and reduceSum, worklocalSize
        Status status = calAndUpdateTmpSize(redCountPerLoop, reduceTmpSize, softmaxWorkspaceSize, logits_dtype_byte,
                                            vocabSplitSize, splitNum, use_online_softmax);
        if (status != ge::GRAPH_SUCCESS)
            return ge::GRAPH_FAILED;

        std::vector<int64_t> shapeVec{1, redCountPerLoop};
        ge::Shape baseShape(shapeVec);
        AscendC::SoftMaxTilingFunc(baseShape, sizeof(float), softmaxWorkspaceSize, tiling_.softmaxTilingData);
        coreNum = std::min(bsSize, coreNum);
        ctx->SetBlockDim(coreNum);

        uint32_t innerLoop = ceil_div(vocabSplitSize, redCountPerLoop); // Loop on vocab_split_size dimension
        uint32_t outerLoop = splitNum;
        uint32_t redCountTailLoop = vocabSplitSize % redCountPerLoop;
        redCountTailLoop = redCountTailLoop == 0 ? redCountPerLoop : redCountTailLoop;

        tiling_.set_bsSize(bsSize);
        tiling_.set_vocabSplitSize(vocabSplitSize);
        tiling_.set_redCountPerLoop(redCountPerLoop);
        tiling_.set_redCountTailLoop(redCountTailLoop);
        tiling_.set_redTmpSize(reduceTmpSize);
        tiling_.set_softmaxWorkspaceSize(softmaxWorkspaceSize);
        tiling_.set_innerLoop(innerLoop);
        tiling_.set_outerLoop(outerLoop);

        if (use_online_softmax) {
            if (logits_dtype == ge::DT_BF16) {
                ctx->SetTilingKey(TilingKey::BF16_ONLINE);
            } else if (logits_dtype == ge::DT_FLOAT) {
                ctx->SetTilingKey(TilingKey::FP32_ONLINE);
            }
        } else {
            if (logits_dtype == ge::DT_BF16) {
                ctx->SetTilingKey(TilingKey::BF16_NORM);
            } else if (logits_dtype == ge::DT_FLOAT) {
                // FP32 in with BF16 grad out uses a dedicated 3-pass key.
                if (grad_dtype == ge::DT_BF16) {
                    ctx->SetTilingKey(TilingKey::FP32_NORM_BF16OUT);
                } else {
                    ctx->SetTilingKey(TilingKey::FP32_NORM);
                }
            }
        }

        // Alloc gm workspace for loss
        uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
        size_t* currenWorkspace = ctx->GetWorkspaceSizes(1);
        currenWorkspace[0] = sysWorkspaceSize;

        tiling_.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
        ctx->GetRawTilingData()->SetDataSize(tiling_.GetDataSize());

        return ge::GRAPH_SUCCESS;
    }

private:
    Context* ctx;
    platform_ascendc::PlatformAscendC platform;
    MlpCrossEntropyTilingData tiling_;

    uint32_t calReduceOpWorkLocalSize(uint32_t baseN, uint32_t dataTypeSize)
    {
        uint32_t mask = MlpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize;
        uint32_t repeatTimes = ceil_div(baseN, mask);
        // space size for value and indices, first reduce iteration must have two space size
        uint32_t iterCount = repeatTimes * 2;
        uint32_t elementPerBlk = MlpConstValueInfo::DATABLOCK_BYTE_SIZE / dataTypeSize;
        uint32_t iterAligned = round_up(iterCount, elementPerBlk);
        return iterAligned;
    }

    uint32_t calOnlineTmpSize(uint32_t& baseN, uint32_t& reduceTmpSize, uint32_t& softmaxSimpleTmpSize,
                              uint32_t dataTypeSize, uint32_t totalN, uint32_t outerLoop)
    {
        baseN = round_up(baseN, MlpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize);
        uint32_t reduceElem = calReduceOpWorkLocalSize(baseN, sizeof(float));
        // reduceSum and reduceMax use float dtype
        reduceTmpSize = reduceElem * sizeof(float);
        // uint32_t castTmpSize = sizeof(float) == dataTypeSize ? 0 : baseN * sizeof(float);
        uint32_t castTmpSize = baseN * sizeof(float);
        uint32_t logexpSize = baseN * sizeof(float);
        std::vector<int64_t> shapeVec{1, baseN};
        ge::Shape baseShape(shapeVec);
        // isReuseSource always false
        softmaxSimpleTmpSize = AscendC::GetSoftMaxMinTmpSize(baseShape, sizeof(float), /*isReuseSource=*/false);
        uint32_t logitsUbSize = baseN * dataTypeSize;
        uint32_t total_size = logitsUbSize * 2 + reduceTmpSize + softmaxSimpleTmpSize + castTmpSize + logexpSize +
                              4 * 32;
        return round_up(total_size, 32U);
    }

    uint32_t calTmpSize(uint32_t& baseN, uint32_t& reduceTmpSize, uint32_t& softmaxSimpleTmpSize, uint32_t dataTypeSize,
                        uint32_t totalN, uint32_t outerLoop)
    {
        baseN = round_up(baseN, MlpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize);
        uint32_t totalLoop = ceil_div(totalN, baseN) * outerLoop;
        uint32_t sumExpRedSize = totalLoop * sizeof(float);
        uint32_t reduceElem = calReduceOpWorkLocalSize(std::max(baseN, totalLoop), sizeof(float));
        // reduceSum and reduceMax use float dtype
        reduceTmpSize = reduceElem * sizeof(float);
        // uint32_t castTmpSize = sizeof(float) == dataTypeSize ? 0 : baseN * sizeof(float);
        uint32_t castTmpSize = baseN * sizeof(float);
        uint32_t logexpSize = baseN * sizeof(float);
        std::vector<int64_t> shapeVec{1, baseN};
        ge::Shape baseShape(shapeVec);
        // isReuseSource always false
        softmaxSimpleTmpSize = AscendC::GetSoftMaxMinTmpSize(baseShape, sizeof(float), /*isReuseSource=*/false);
        uint32_t logitsUbSize = baseN * dataTypeSize;
        uint32_t total_size = logitsUbSize * 2 + reduceTmpSize + softmaxSimpleTmpSize + castTmpSize + logexpSize +
                              4 * 32 + sumExpRedSize;
        return round_up(total_size, 32U);
    }

    uint32_t calUbSize(uint32_t& baseN, uint32_t& reduceTmpSize, uint32_t& softmaxSimpleTmpSize, uint32_t dataTypeSize,
                       uint32_t totalN, uint32_t outerLoop, bool online)
    {
        uint32_t ubSize = 0;
        if (online) {
            ubSize = calOnlineTmpSize(baseN, reduceTmpSize, softmaxSimpleTmpSize, dataTypeSize, totalN, outerLoop);
        } else {
            ubSize = calTmpSize(baseN, reduceTmpSize, softmaxSimpleTmpSize, dataTypeSize, totalN, outerLoop);
        }
        return ubSize;
    }

    Status calAndUpdateTmpSize(uint32_t& baseN, uint32_t& reduceTmpSize, uint32_t& softmaxSimpleTmpSize,
                               uint32_t dataTypeSize, uint32_t totalN, uint32_t outerLoop, bool online)
    {
        uint32_t totalSize = calUbSize(baseN, reduceTmpSize, softmaxSimpleTmpSize, dataTypeSize, totalN, outerLoop,
                                       online);
        while (totalSize > MlpConstValueInfo::UB_BYTE_SIZE) {
            baseN /= 2;
            if (baseN < MlpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize) {
                OP_LOGE(ctx->GetNodeName(), "BaseN less than %d.",
                        MlpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize);
                return ge::GRAPH_FAILED;
            }
            totalSize = calUbSize(baseN, reduceTmpSize, softmaxSimpleTmpSize, dataTypeSize, totalN, outerLoop, online);
        }
        return ge::GRAPH_SUCCESS;
    }
};

} // namespace optiling

#endif //_MLP_CROSS_ENTROPY_TILING_ST_
