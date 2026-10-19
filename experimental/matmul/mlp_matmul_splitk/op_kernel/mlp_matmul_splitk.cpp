/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
using namespace matmul;

template <typename aType, typename bType, typename cType, bool transA, bool transB>
class MatmulSplitkKernel {
public:
    __aicore__ inline MatmulSplitkKernel(){};
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, MlpMatmulSplitkTilingData& tiling,
                                TPipe* tPipe);
    __aicore__ inline void Process();

    TPipe* pipe;
    // matmul obj
    using inputType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, aType, transA>;
    using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bType, transB>;
    using outputType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, cType>;
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, cType>;
    using matmulType = MatmulImpl<inputType, weightType, outputType, biasType, CFG_MDL>;
    matmulType mm;

    GlobalTensor<aType> inputGm;
    GlobalTensor<bType> weightGm;
    GlobalTensor<cType> outputGm;

    MlpMatmulSplitkTilingData tilingData;
    int32_t blockIdx = 0;
    int32_t usedCoreNum = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t Ka = 0;
    uint32_t Kb = 0;
    uint32_t blockM = 0;
    uint32_t blockN = 0;
    uint32_t blockK = 0;

    uint64_t offsetA = 0;
    uint64_t offsetB = 0;
    uint64_t offsetC = 0;
};

template <typename aType, typename bType, typename cType, bool transA, bool transB>
__aicore__ inline void MatmulSplitkKernel<aType, bType, cType, transA, transB>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                                                     GM_ADDR workspace,
                                                                                     MlpMatmulSplitkTilingData& tiling,
                                                                                     TPipe* tPipe)
{
    pipe = tPipe;
    tilingData = tiling;
    const TCubeTiling* __restrict mmTiling = &(tilingData.cubeTilingData);

    mm.SetSubBlockIdx(0);
    PRELOAD(4);
    mm.Init(mmTiling, pipe);

    blockIdx = GetBlockIdx();
    usedCoreNum = mmTiling->usedCoreNum;
    M = mmTiling->M;
    N = mmTiling->N;
    Ka = mmTiling->Ka;
    Kb = mmTiling->Kb;
    blockM = tilingData.blockM;
    blockN = tilingData.blockN;
    blockK = tilingData.blockK;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ aType*>(a), M * Ka);
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ bType*>(b), Kb * N);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ cType*>(c), M * N);
}

template <typename aType, typename bType, typename cType, bool transA, bool transB>
__aicore__ inline void MatmulSplitkKernel<aType, bType, cType, transA, transB>::Process()
{
    if (blockIdx >= usedCoreNum) {
        return;
    }

    uint32_t curSingleM = blockM;
    uint32_t curSingleN = blockN;
    if (blockIdx == usedCoreNum - 1) {
        curSingleM = M - blockIdx * blockM;
    }
    mm.SetSingleShape(curSingleM, N, blockK);
    if (transA)
        offsetA = blockIdx * blockM;
    else
        offsetA = blockIdx * blockM * Ka;
    offsetC = blockIdx * blockM * N;
    // 这里需确保 K 是 blockK 整数倍
    uint32_t loopTimes = Ka / blockK;
    uint32_t loopOffsetA = 0;
    uint32_t loopOffsetB = 0;
    uint32_t loopOffsetC = 0;

    for (uint32_t loopIdx = 0; loopIdx < loopTimes; loopIdx++) {
        if (transA)
            loopOffsetA = loopIdx * blockK * M;
        else
            loopOffsetA = loopIdx * blockK;
        if (transB)
            loopOffsetB = loopIdx * blockK;
        else
            loopOffsetB = loopIdx * blockK * blockN;
        mm.SetTensorA(inputGm[offsetA + loopOffsetA], transA);
        mm.SetTensorB(weightGm[offsetB + loopOffsetB], transB);
        if (unlikely(loopIdx == 0)) {
            mm.template IterateAll<false>(outputGm[offsetC], /*enAtomic*/ false);
        } else {
            mm.template IterateAll<false>(outputGm[offsetC], /*enAtomic*/ true);
        }
    }
}

extern "C" __global__ __aicore__ void mlp_matmul_splitk(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    if ASCEND_IS_AIV {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;

    if (TILING_KEY_IS(0)) {
        MatmulSplitkKernel<float, float, float, false, false> matmulKernel;
        matmulKernel.Init(a, b, c, workspace, tilingData, &pipe);
        matmulKernel.Process();
    } else if (TILING_KEY_IS(1)) {
        MatmulSplitkKernel<float, float, float, false, true> matmulKernel;
        matmulKernel.Init(a, b, c, workspace, tilingData, &pipe);
        matmulKernel.Process();
    } else if (TILING_KEY_IS(2)) {
        MatmulSplitkKernel<float, float, float, true, false> matmulKernel;
        matmulKernel.Init(a, b, c, workspace, tilingData, &pipe);
        matmulKernel.Process();
    } else if (TILING_KEY_IS(3)) {
        MatmulSplitkKernel<float, float, float, true, true> matmulKernel;
        matmulKernel.Init(a, b, c, workspace, tilingData, &pipe);
        matmulKernel.Process();
    }
}
