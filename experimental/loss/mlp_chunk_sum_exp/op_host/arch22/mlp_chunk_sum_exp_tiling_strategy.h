/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_SUM_EXP_TILING_ST_
#define _MLP_CHUNK_SUM_EXP_TILING_ST_

#include <cmath>

#include "mlp_chunk_sum_exp_tiling.h"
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

struct LocalSumExpConstValueInfo {
    static constexpr uint32_t UB_BYTE_SIZE = 184 * 1024;
    static constexpr uint32_t DATABLOCK_BYTE_SIZE = 32;
    static constexpr uint32_t DATABLOCK_NUM_USE_BY_VECTOR = 8;
    static constexpr uint32_t DATA_BYTESIZE_PER_VECTOR = DATABLOCK_BYTE_SIZE * DATABLOCK_NUM_USE_BY_VECTOR;
    static constexpr uint32_t MAX_REPEAT_TIMES = 255;
};

class MlpChunkSumExpTiling {
public:
    using Status = ge::graphStatus;
    using Context = gert::TilingContext;

    enum TilingKey { BF16_TYPE = 0, FP32_TYPE };

    explicit MlpChunkSumExpTiling(Context* ctx) : ctx(ctx), platform(ctx->GetPlatformInfo()) {}

    Status SetTiling()
    {
        uint32_t coreNum = platform.GetCoreNumAiv();
        const gert::RuntimeAttrs* attrs = ctx->GetAttrs();

        // batchSeqLen, vocabSize, chunkNum
        auto batchSeqLen = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(0)); // batch * seq_len
        auto vocabSize = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(1));   // 完整vocab大小
        auto chunkNum = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(2));    // chunk数量

        if (coreNum == 0) {
            OP_LOGE(ctx->GetNodeName(), "Get number of vector core invalid");
            return ge::GRAPH_FAILED;
        }

        // 检查vocab能否被chunk整除
        if (vocabSize % chunkNum != 0) {
            OP_LOGE(ctx->GetNodeName(), "vocab_size (%d) must be divisible by chunk_num (%d)", vocabSize, chunkNum);
            return ge::GRAPH_FAILED;
        }

        uint32_t vocabPerChunk = vocabSize / chunkNum; // 每个chunk的vocab大小

        const ge::DataType logits_dtype = ctx->GetInputDesc(0)->GetDataType();
        uint32_t logits_dtype_byte = (((logits_dtype) == ge::DT_BF16 || (logits_dtype) == ge::DT_FLOAT16) ? 2 : 4);

        uint32_t redCountPerLoop = vocabPerChunk; // 初始设为每个chunk的vocab大小
        uint32_t reduceTmpSize = 0;               // Temporary buffer for reduceSum

        Status status = calAndUpdateTmpSize(redCountPerLoop, reduceTmpSize, logits_dtype_byte, vocabPerChunk, chunkNum);
        if (status != ge::GRAPH_SUCCESS)
            return ge::GRAPH_FAILED;

        // set core，每个core处理不同的batch*seq_len
        coreNum = std::min(batchSeqLen, coreNum);
        ctx->SetBlockDim(coreNum);

        uint32_t innerLoop = ceil_div(vocabPerChunk, redCountPerLoop); // 每个chunk内的循环次数
        uint32_t outerLoop = chunkNum;                                 // chunk数量
        uint32_t redCountTailLoop = vocabPerChunk % redCountPerLoop;
        redCountTailLoop = redCountTailLoop == 0 ? redCountPerLoop : redCountTailLoop;

        // 设置tiling参数 - 注意字段含义的变化
        tiling_.set_batchSeqLen(batchSeqLen);
        tiling_.set_chunkNum(chunkNum);           // chunk数量
        tiling_.set_vocabSplitNum(vocabPerChunk); // 每个chunk的vocab大小
        tiling_.set_redCountPerLoop(redCountPerLoop);
        tiling_.set_redCountTailLoop(redCountTailLoop);
        tiling_.set_redTmpSize(reduceTmpSize);
        tiling_.set_innerLoop(innerLoop); // 每个chunk内的循环次数
        tiling_.set_outerLoop(outerLoop); // chunk数量
        tiling_.set_vocabSize(vocabSize); // 完整vocab大小

        // TilingKey
        if (logits_dtype == ge::DT_BF16) {
            ctx->SetTilingKey(TilingKey::BF16_TYPE);
        } else if (logits_dtype == ge::DT_FLOAT) {
            ctx->SetTilingKey(TilingKey::FP32_TYPE);
        }

        uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
        size_t* currentWorkspace = ctx->GetWorkspaceSizes(1);
        currentWorkspace[0] = sysWorkspaceSize;

        tiling_.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
        ctx->GetRawTilingData()->SetDataSize(tiling_.GetDataSize());

        return ge::GRAPH_SUCCESS;
    }

private:
    Context* ctx;
    platform_ascendc::PlatformAscendC platform;
    MlpChunkSumExpTilingData tiling_;

    uint32_t calReduceOpWorkLocalSize(uint32_t baseN, uint32_t dataTypeSize)
    {
        uint32_t mask = LocalSumExpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize;
        uint32_t repeatTimes = ceil_div(baseN, mask);
        uint32_t iterCount = repeatTimes * 2;
        uint32_t elementPerBlk = LocalSumExpConstValueInfo::DATABLOCK_BYTE_SIZE / dataTypeSize;
        uint32_t iterAligned = round_up(iterCount, elementPerBlk);
        return iterAligned;
    }

    uint32_t calLocalSumExpTmpSize(uint32_t& baseN, uint32_t& reduceTmpSize, uint32_t dataTypeSize,
                                   uint32_t vocabPerChunk, uint32_t chunkNum)
    {
        // 对齐到向量计算单元
        baseN = round_up(baseN, LocalSumExpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize);

        // 总的vocab循环次数：每个chunk内的循环次数 * chunk数量
        uint32_t innerLoopPerChunk = ceil_div(vocabPerChunk, baseN);
        uint32_t totalVocabLoop = innerLoopPerChunk * chunkNum;
        uint32_t reduceElem = calReduceOpWorkLocalSize(std::max(baseN, totalVocabLoop), sizeof(float));

        // reduceSum使用float类型
        reduceTmpSize = reduceElem * sizeof(float);

        //
        uint32_t logitsUbSize = baseN * dataTypeSize;                        // logits buffer
        uint32_t castTmpSize = baseN * sizeof(float);                        // cast buffer (bf16->fp32)
        uint32_t redBufSize = round_up(totalVocabLoop * sizeof(float), 32U); // reduce buf
        uint32_t scalarBufSize = 4 * 32;                                     // scalar buffers (globalMax, sum..)

        uint32_t submaxOutSize = baseN * dataTypeSize; // submax out buffer
        uint32_t expOutSize = baseN * dataTypeSize;    // exp out buffer

        uint32_t total_size = logitsUbSize + reduceTmpSize + castTmpSize + redBufSize + scalarBufSize + submaxOutSize +
                              expOutSize; // out buffer

        return round_up(total_size, 32U);
    }

    Status calAndUpdateTmpSize(uint32_t& baseN, uint32_t& reduceTmpSize, uint32_t dataTypeSize, uint32_t vocabPerChunk,
                               uint32_t chunkNum)
    {
        uint32_t totalSize = calLocalSumExpTmpSize(baseN, reduceTmpSize, dataTypeSize, vocabPerChunk, chunkNum);

        // 如果超出UB大小限制，逐步减小baseN
        while (totalSize > LocalSumExpConstValueInfo::UB_BYTE_SIZE) {
            baseN /= 2;
            if (baseN < LocalSumExpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize) {
                OP_LOGE(ctx->GetNodeName(), "BaseN less than %d.",
                        LocalSumExpConstValueInfo::DATA_BYTESIZE_PER_VECTOR / dataTypeSize);
                return ge::GRAPH_FAILED;
            }
            totalSize = calLocalSumExpTmpSize(baseN, reduceTmpSize, dataTypeSize, vocabPerChunk, chunkNum);
        }
        return ge::GRAPH_SUCCESS;
    }
};

} // namespace optiling

#endif // _MLP_CHUNK_SUM_EXP_TILING_ST_
