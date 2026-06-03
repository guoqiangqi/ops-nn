/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Dynamic Quant Epilogue模块：支持OCP/cuBLAS/自定义FP4量化算法
 */

#pragma once

#include "kernel_operator.h"

namespace QuantMatmulActivationQuant {
namespace Block {

template <class T_IN, class T_OUT, class T_SCALE, uint64_t SCALE_ALG, uint64_t BLOCK_SIZE>
class BlockDynamicQuantEpilogue {
public:
    using DTypeIn = T_IN;
    using DTypeOut = T_OUT;
    using DTypeScale = T_SCALE;
    
    struct Params {
        GM_ADDR y;
        GM_ADDR y_scale;
        GM_ADDR workspace;
        uint64_t axis;
        uint64_t scaleAlg;
        uint64_t roundMode;
        double dstTypeMax;
    };
    
    __aicore__ inline BlockDynamicQuantEpilogue() {}
    
    __aicore__ inline void Init(const Params& params) {
        yGM_ = params.y;
        yScaleGM_ = params.y_scale;
        workspace_ = params.workspace;
        axis_ = params.axis;
        scaleAlg_ = params.scaleAlg;
        roundMode_ = params.roundMode;
        dstTypeMax_ = params.dstTypeMax;
    }
    
    __aicore__ inline void Process(
        LocalTensor<T_IN>& srcTensor,
        LocalTensor<T_OUT>& dstTensor,
        LocalTensor<T_SCALE>& scaleTensor,
        const uint64_t M,
        const uint64_t N)
    {
        if constexpr (SCALE_ALG == OCP) {
            ProcessOCPQuant(srcTensor, dstTensor, scaleTensor, M, N);
        } else if constexpr (SCALE_ALG == CUBLAS) {
            ProcessCUBLASQuant(srcTensor, dstTensor, scaleTensor, M, N);
        } else if constexpr (SCALE_ALG == CUSTOM_FP4) {
            ProcessCustomFP4Quant(srcTensor, dstTensor, scaleTensor, M, N);
        }
        
        DataCopy(dstTensor, yGM_, M * N);
        DataCopy(scaleTensor, yScaleGM_, M * (N / BLOCK_SIZE));
    }
    
private:
    __aicore__ inline void ProcessOCPQuant(
        LocalTensor<T_IN>& src,
        LocalTensor<T_OUT>& dst,
        LocalTensor<T_SCALE>& scale,
        uint64_t M,
        uint64_t N)
    {
        const uint64_t totalElements = M * N;
        const uint64_t blockNum = CeilDiv(N, BLOCK_SIZE);
        
        LocalTensor<float> absTensor = src.ReinterpretCast<float>();
        Abs(absTensor, absTensor, totalElements);
        
        for (uint64_t blockIdx = 0; blockIdx < blockNum; blockIdx++) {
            uint64_t blockStart = blockIdx * BLOCK_SIZE;
            uint64_t blockEnd = Min(blockStart + BLOCK_SIZE, N);
            uint64_t blockLen = blockEnd - blockStart;
            
            LocalTensor<float> blockAbs = absTensor[blockStart];
            float maxVal = ReduceMax<float>(blockAbs, blockLen);
            
            fp8_e8m0_t scaleVal = ComputeE8M0Scale(maxVal, dstTypeMax_);
            scale[blockIdx] = scaleVal;
            
            LocalTensor<T_OUT> quantBlock = dst[blockStart];
            QuantizeBlockOCP(src[blockStart], quantBlock, scaleVal, blockLen);
        }
    }
    
    __aicore__ inline void ProcessCUBLASQuant(
        LocalTensor<T_IN>& src,
        LocalTensor<T_OUT>& dst,
        LocalTensor<T_SCALE>& scale,
        uint64_t M,
        uint64_t N)
    {
        // cuBLAS量化算法实现
        // 与OCP类似，但scale计算方式不同
        const uint64_t totalElements = M * N;
        const uint64_t blockNum = CeilDiv(N, BLOCK_SIZE);
        
        LocalTensor<float> absTensor = src.ReinterpretCast<float>();
        Abs(absTensor, absTensor, totalElements);
        
        for (uint64_t blockIdx = 0; blockIdx < blockNum; blockIdx++) {
            uint64_t blockStart = blockIdx * BLOCK_SIZE;
            uint64_t blockEnd = Min(blockStart + BLOCK_SIZE, N);
            uint64_t blockLen = blockEnd - blockStart;
            
            LocalTensor<float> blockAbs = absTensor[blockStart];
            float maxVal = ReduceMax<float>(blockAbs, blockLen);
            
            fp8_e8m0_t scaleVal = ComputeCUBLASScale(maxVal);
            scale[blockIdx] = scaleVal;
            
            LocalTensor<T_OUT> quantBlock = dst[blockStart];
            QuantizeBlockCUBLAS(src[blockStart], quantBlock, scaleVal, blockLen);
        }
    }
    
    __aicore__ inline void ProcessCustomFP4Quant(
        LocalTensor<T_IN>& src,
        LocalTensor<T_OUT>& dst,
        LocalTensor<T_SCALE>& scale,
        uint64_t M,
        uint64_t N)
    {
        // 自定义FLOAT4_E2M1量化算法
        const uint64_t totalElements = M * N;
        const uint64_t blockNum = CeilDiv(N, BLOCK_SIZE);
        
        LocalTensor<float> absTensor = src.ReinterpretCast<float>();
        Abs(absTensor, absTensor, totalElements);
        
        for (uint64_t blockIdx = 0; blockIdx < blockNum; blockIdx++) {
            uint64_t blockStart = blockIdx * BLOCK_SIZE;
            uint64_t blockEnd = Min(blockStart + BLOCK_SIZE, N);
            uint64_t blockLen = blockEnd - blockStart;
            
            LocalTensor<float> blockAbs = absTensor[blockStart];
            float maxVal = ReduceMax<float>(blockAbs, blockLen);
            
            fp8_e8m0_t scaleVal = ComputeCustomFP4Scale(maxVal);
            scale[blockIdx] = scaleVal;
            
            LocalTensor<T_OUT> quantBlock = dst[blockStart];
            QuantizeBlockCustomFP4(src[blockStart], quantBlock, scaleVal, blockLen);
        }
    }
    
    __aicore__ inline fp8_e8m0_t ComputeE8M0Scale(float maxVal, double dstMax) {
        if (maxVal == 0.0f) {
            return fp8_e8m0_t(0);
        }
        
        float targetMax = static_cast<float>(dstMax > 0 ? dstMax : 6.0);
        float scaleFloat = maxVal / targetMax;
        
        float log2Val = log2(scaleFloat);
        int32_t exponent = static_cast<int32_t>(ceil(log2Val));
        exponent = Max(-127, Min(128, exponent));
        
        fp8_e8m0_t scale;
        scale.val = static_cast<uint8_t>((exponent + 127) & 0xFF);
        return scale;
    }
    
    __aicore__ inline fp8_e8m0_t ComputeCUBLASScale(float maxVal) {
        if (maxVal == 0.0f) {
            return fp8_e8m0_t(0);
        }
        
        float log2Val = log2(maxVal);
        int32_t exponent = static_cast<int32_t>(floor(log2Val));
        exponent = Max(-127, Min(128, exponent));
        
        fp8_e8m0_t scale;
        scale.val = static_cast<uint8_t>((exponent + 127) & 0xFF);
        return scale;
    }
    
    __aicore__ inline fp8_e8m0_t ComputeCustomFP4Scale(float maxVal) {
        if (maxVal == 0.0f) {
            return fp8_e8m0_t(0);
        }
        
        float scaleFloat = maxVal / 6.0f;
        float log2Val = log2(scaleFloat);
        int32_t exponent = static_cast<int32_t>(ceil(log2Val));
        exponent = Max(-127, Min(128, exponent));
        
        fp8_e8m0_t scale;
        scale.val = static_cast<uint8_t>((exponent + 127) & 0xFF);
        return scale;
    }
    
    __aicore__ inline void QuantizeBlockOCP(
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
    
    __aicore__ inline void QuantizeBlockCUBLAS(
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
    
    __aicore__ inline void QuantizeBlockCustomFP4(
        LocalTensor<T_IN>& src,
        LocalTensor<T_OUT>& dst,
        fp8_e8m0_t scale,
        uint64_t count)
    {
        float scaleFloat = exp2(static_cast<float>(scale.val - 127));
        float invScale = 1.0f / scaleFloat;
        
        LocalTensor<float> scaledTensor = src.ReinterpretCast<float>();
        Mul(scaledTensor, scaledTensor, invScale, count);
        
        // FP4特殊处理：限制范围到E2M1格式
        Max(scaledTensor, scaledTensor, -6.0f, count);
        Min(scaledTensor, scaledTensor, 6.0f, count);
        
        Cast(dst, scaledTensor, RoundMode::CAST_RINT, count);
    }
    
    GM_ADDR yGM_;
    GM_ADDR yScaleGM_;
    GM_ADDR workspace_;
    uint64_t axis_;
    uint64_t scaleAlg_;
    uint64_t roundMode_;
    double dstTypeMax_;
};

}