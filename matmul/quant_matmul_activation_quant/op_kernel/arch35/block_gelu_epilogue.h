/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * GELU Epilogue模块：接收L0C BF16数据，执行GELU激活
 */

#pragma once

#include "kernel_operator.h"

namespace QbmmGeluQuantFusion {
namespace Block {

template <class T>
class BlockGeluEpilogue {
public:
    using DType = T;
    
    struct Params {
        GM_ADDR workspace;
        uint64_t blockSize;
    };
    
    __aicore__ inline BlockGeluEpilogue() {}
    
    __aicore__ inline void Init(const Params& params) {
        workspace_ = params.workspace;
        blockSize_ = params.blockSize;
    }
    
    __aicore__ inline void Process(
        LocalTensor<T>& srcTensor,
        LocalTensor<T>& dstTensor,
        const uint64_t elementCount)
    {
        constexpr float sqrt2 = 1.41421356237f;
        constexpr float coef = 0.5f;
        
        LocalTensor<float> floatTensor = srcTensor.ReinterpretCast<float>();
        LocalTensor<float> geluTensor = dstTensor.ReinterpretCast<float>();
        
        Div(floatTensor, floatTensor, sqrt2, elementCount);
        Erf(floatTensor, floatTensor, elementCount);
        Add(floatTensor, floatTensor, 1.0f, elementCount);
        Mul(floatTensor, floatTensor, coef, elementCount);
        
        Cast(geluTensor, floatTensor, RoundMode::CAST_RINT, elementCount);
        Mul(dstTensor, dstTensor, srcTensor, elementCount);
    }
    
private:
    GM_ADDR workspace_;
    uint64_t blockSize_;
};

}