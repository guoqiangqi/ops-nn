/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file foreach_expm1.cpp
 * \brief ForeachExpm1 kernel entry with INT16/INT8/UINT8 support
 */

#include "kernel_operator.h"

#include "foreach_implict_output.h"

using namespace AscendC;
using namespace Common::OpKernel;

template <typename T>
__aicore__ void Expm1Adapter(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const int32_t& uValue)
{
    T scalarVal = T(-1);
    PipeBarrier<PIPE_V>();
    Exp(dstLocal, srcLocal, uValue);
    PipeBarrier<PIPE_V>();
    Adds(dstLocal, srcLocal, scalarVal, uValue);
}

extern "C" __global__ __aicore__ void foreach_expm1(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    GM_ADDR userWS = nullptr;

    if (TILING_KEY_IS(1)) {
        ForeachImplictOutput<half, half, Expm1Adapter<half>, 2, 1> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        ForeachImplictOutput<float, float, Expm1Adapter<float>, 2, 1> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    }
#if __CCE_AICORE__ >= 220 && !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    else if (TILING_KEY_IS(4)) {
        ForeachImplictOutput<bfloat16_t, float, Expm1Adapter<float>, 2, 1> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    }
#endif
    else if (TILING_KEY_IS(5)) {
        ForeachImplictOutput<int16_t, float, Expm1Adapter<float>, 2, 1> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(7)) {
        ForeachImplictOutput<int8_t, float, Expm1Adapter<float>, 2, 1> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(8)) {
        ForeachImplictOutput<uint8_t, float, Expm1Adapter<float>, 2, 1> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    }
}