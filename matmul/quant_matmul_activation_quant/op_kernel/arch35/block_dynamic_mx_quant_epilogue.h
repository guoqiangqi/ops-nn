/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Dynamic MX Quant Epilogue模块：BF16 → FP8 + E8M0 Scale
 */

#pragma once

#include "kernel_operator.h"

namespace QbmmGeluQuantFusion {
namespace Block {

template <class T_IN, class T_OUT, class T_SCALE, uint64_t BLOCK_SIZE>
class BlockDynamicMxQuantEpilogue {
public:
    using DTypeIn = T_IN;
    using DTypeOut = T_OUT;
    using DTypeScale = T_SCALE;
    
    struct Params {
        GM_ADDR y;
        GM_ADDR y_scale;
        GM_ADDR workspace;
        uint64_t blockSize;
    };
    
    __aicore__ inline BlockDynamicMxQuantEpilogue() {}
    
    __aicore__ inline void Init(const Params& params) {
        yGM_ = params.y;
        yScaleGM_ = params.y_scale;
        workspace_ = params.workspace;
        blockSize_ = params.blockSize;
    }
    
    __aicore__ inline void Process(
        LocalTensor<T_IN>& srcTensor,
        LocalTensor<T_OUT>& dstTensor,
        LocalTensor<T_SCALE>& scaleTensor,
        const uint64_t M,
        const uint64_t N)
    {
        const uint64_t totalElements = M * N;
        const uint64_t blockNum = CeilDiv(N, blockSize_);
        
        LocalTensor<float> absTensor = srcTensor.ReinterpretCast<float>();
        Abs(absTensor, absTensor, totalElements);
        
        for (uint64_t blockIdx = 0; blockIdx < blockNum; blockIdx++) {
            uint64_t blockStart = blockIdx * blockSize_;
            uint64_t blockEnd = Min(blockStart + blockSize_, N);
            uint64_t blockLen = blockEnd - blockStart;
            
            LocalTensor<float> blockAbs = absTensor[blockStart];
            float maxVal = ReduceMax<float>(blockAbs, blockLen);
            
            fp8_e8m0_t scaleVal = ComputeE8M0Scale(maxVal);
            scaleTensor[blockIdx] = scaleVal;
            
            LocalTensor<T_OUT> quantBlock = dstTensor[blockStart];
            QuantizeBlock(srcTensor[blockStart], quantBlock, scaleVal, blockLen);
        }
        
        DataCopy(dstTensor, yGM_, totalElements);
        DataCopy(scaleTensor, yScaleGM_, blockNum * M);
    }
    
private:
    __aicore__ inline fp8_e8m0_t ComputeE8M0Scale(float maxVal) {
        if (maxVal == 0.0f) {
            return fp8_e8m0_t(0);
        }
        
        float log2Val = log2(maxVal);
        int32_t exponent = static_cast<int32_t>(ceil(log2Val));
        exponent = Max(-127, Min(128, exponent));
        
        fp8_e8m0_t scale;
        scale.val = static_cast<uint8_t>((exponent + 127) & 0xFF);
        return scale;
    }
    
    __aicore__ inline void QuantizeBlock(
        LocalTensor<T_IN>& src,
        LocalTensor<T_OUT>& dst,
        fp8_e8m0_t scale,
        uint64_t count)
    {
        float scaleFloat = exp2(static_cast<float>(scale.val - 127));
        float invScale = 1.0f / scaleFloat;
        
        LocalTensor<float> scaledTensor = src.ReinterpretCast<float>();
        Mul(scaledTensor, scaledTensor, invScale, count);
        Cast(dst, scaledTensor, RoundMode::CAST_RINT, count);
    }
    
    GM_ADDR yGM_;
    GM_ADDR yScaleGM_;
    GM_ADDR workspace_;
    uint64_t blockSize_;
};

}