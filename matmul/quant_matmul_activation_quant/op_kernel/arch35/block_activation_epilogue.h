/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Activation Epilogue模块：支持GELU_TANH和GELU_ERF
 */

#pragma once

#include "kernel_operator.h"

namespace QuantMatmulActivationQuant {
namespace Block {

template <class T, uint64_t ACTIVATION_TYPE>
class BlockActivationEpilogue {
public:
    using DType = T;
    
    struct Params {
        GM_ADDR workspace;
        uint64_t activationType;
    };
    
    __aicore__ inline BlockActivationEpilogue() {}
    
    __aicore__ inline void Init(const Params& params) {
        workspace_ = params.workspace;
        activationType_ = params.activationType;
    }
    
    __aicore__ inline void Process(
        LocalTensor<T>& srcTensor,
        LocalTensor<T>& dstTensor,
        const uint64_t elementCount)
    {
        if constexpr (ACTIVATION_TYPE == GELU_TANH) {
            ProcessGeluTanh(srcTensor, dstTensor, elementCount);
        } else if constexpr (ACTIVATION_TYPE == GELU_ERF) {
            ProcessGeluErf(srcTensor, dstTensor, elementCount);
        }
    }
    
private:
    __aicore__ inline void ProcessGeluTanh(
        LocalTensor<T>& src,
        LocalTensor<T>& dst,
        uint64_t count)
    {
        // GELU tanh近似: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        constexpr float sqrt2OverPi = 0.7978845608f;  // sqrt(2/pi)
        constexpr float coef = 0.044715f;
        
        LocalTensor<float> floatTensor = src.ReinterpretCast<float>();
        LocalTensor<float> tempTensor = dst.ReinterpretCast<float>();
        
        // x^3
        Mul(tempTensor, floatTensor, floatTensor, count);
        Mul(tempTensor, tempTensor, floatTensor, count);
        
        // 0.044715 * x^3
        Mul(tempTensor, tempTensor, coef, count);
        
        // x + 0.044715 * x^3
        Add(tempTensor, floatTensor, tempTensor, count);
        
        // sqrt(2/pi) * (x + 0.044715 * x^3)
        Mul(tempTensor, tempTensor, sqrt2OverPi, count);
        
        // tanh(sqrt(2/pi) * (x + 0.044715 * x^3))
        Tanh(tempTensor, tempTensor, count);
        
        // 1 + tanh(...)
        Add(tempTensor, tempTensor, 1.0f, count);
        
        // 0.5 * x * (1 + tanh(...))
        Mul(tempTensor, tempTensor, 0.5f, count);
        Cast(dst, tempTensor, RoundMode::CAST_RINT, count);
        Mul(dst, dst, src, count);
    }
    
    __aicore__ inline void ProcessGeluErf(
        LocalTensor<T>& src,
        LocalTensor<T>& dst,
        uint64_t count)
    {
        // GELU erf版本: 0.5 * x * (1 + erf(x/sqrt(2)))
        constexpr float sqrt2 = 1.41421356237f;
        constexpr float coef = 0.5f;
        
        LocalTensor<float> floatTensor = src.ReinterpretCast<float>();
        LocalTensor<float> geluTensor = dst.ReinterpretCast<float>();
        
        // x / sqrt(2)
        Div(floatTensor, floatTensor, sqrt2, count);
        
        // erf(x / sqrt(2))
        Erf(floatTensor, floatTensor, count);
        
        // 1 + erf(...)
        Add(floatTensor, floatTensor, 1.0f, count);
        
        // 0.5 * (1 + erf(...))
        Mul(floatTensor, floatTensor, coef, count);
        
        Cast(geluTensor, floatTensor, RoundMode::CAST_RINT, count);
        
        // 0.5 * x * (1 + erf(...))
        Mul(dst, dst, src, count);
    }
    
    GM_ADDR workspace_;
    uint64_t activationType_;
};

}