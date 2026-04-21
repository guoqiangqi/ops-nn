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
 * \file gru_grad.h
 * \brief
 */
#ifndef _GRU_GRAD_H_
#define _GRU_GRAD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "impl/dav_c220/kernel_operator_reg_others_impl.h"
#include "lib/matmul_intf.h"

namespace GruGradOp {
using namespace AscendC;

class GruGrad {
public:
    __aicore__ inline GruGrad(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
                                GM_ADDR init_h, GM_ADDR output_h,
                                GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
                                GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                GM_ADDR dx, GM_ADDR dh_prev,
                                GM_ADDR dw_input, GM_ADDR dw_hidden,
                                GM_ADDR db_input, GM_ADDR db_hidden,
                                const GruGradTilingData* __restrict rnnTiling,
                                GM_ADDR workspace, TPipe* inputPipe);
private:
    struct InputGm {
        __aicore__ inline InputGm() = default;
        AscendC::GlobalTensor<T> xGm;
        AscendC::GlobalTensor<T> wInputGm;
        AscendC::GlobalTensor<T> wHiddenGm;
        AscendC::GlobalTensor<T> initHGm;
        AscendC::GlobalTensor<T> outputHGm;
        AscendC::GlobalTensor<T> resetGateGm;
        AscendC::GlobalTensor<T> updateGateGm;
        AscendC::GlobalTensor<T> newGateGm;
        AscendC::GlobalTensor<T> hNGm;
        AscendC::GlobalTensor<T> dyGm;
        AscendC::GlobalTensor<T> dhGm;
        AscendC::GlobalTensor<T> batchSizesGm;
    };

    struct OutputGm {
        __aicore__ inline OutputGm() = default;
        AscendC::GlobalTensor<T> dxGm;
        AscendC::GlobalTensor<T> dhPrevGm;
        AscendC::GlobalTensor<T> dwInputGm;
        AscendC::GlobalTensor<T> dwHiddenGm;
        AscendC::GlobalTensor<T> dbInputGm;
        AscendC::GlobalTensor<T> dbHiddenGm;
        AscendC::GlobalTensor<float> dgateGm; 
        AscendC::GlobalTensor<float> xhGm;
        AscendC::GlobalTensor<float> dxhGm;
        AscendC::GlobalTensor<float> wInputFp32Gm;
        AscendC::GlobalTensor<float> wHiddenFp32Gm;
        AscendC::GlobalTensor<float> dwInputFp32Gm;
        AscendC::GlobalTensor<float> dwHiddenFp32Gm;
        AscendC::GlobalTensor<float> dhPrevFp32Gm;
    };

    __aicore__ inline void InitGlobalBuffers(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
                                              GM_ADDR init_h, GM_ADDR output_h,
                                              GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
                                              GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                              GM_ADDR dx, GM_ADDR dh_prev,
                                              GM_ADDR dw_input, GM_ADDR dw_hidden,
                                              GM_ADDR db_input, GM_ADDR db_hidden,
                                              GM_ADDR workspace);

    __aicore__ inline void InitVars() {
        blockSize = BLOCK_BYTES / paraBytes;
    }

    TPipe* pipe;
    OutputGm outputGm;
    InputGm inputGm;
    
    GruGradTilingData tiling;
    CutBatchTiling dxhInputTiling;
    CutBatchTiling dxhHiddenTiling;
    CutBatchTiling xhInputTiling;
    CutBatchTiling xhHiddenTiling;
    
    int64_t allCellSize = 0;
    int64_t oneCellSize = 0;
    int64_t aivCoreNum = DEFAULT_AIV_CORE_NUM;
    int64_t paraBytes = sizeof(T);
    int64_t blockSize = 0;
};

template <typename T, const MatmulConfig &MM_GATE_CFG, const MatmulConfig &MM_WEIGHT_CFG, 
          bool DXH_HUGE, bool XH_HUGE>
__aicore__ inline void GruGrad<T, MM_GATE_CFG, MM_WEIGHT_CFG, DXH_HUGE, XH_HUGE>::Init(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
                                                                                       GM_ADDR init_h, GM_ADDR output_h,
                                                                                       GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
                                                                                       GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                                                                       GM_ADDR dx, GM_ADDR dh_prev,
                                                                                       GM_ADDR dw_input, GM_ADDR dw_hidden,
                                                                                       GM_ADDR db_input, GM_ADDR db_hidden,
                                                                                       const GruGradTilingData* __restrict rnnTiling,
                                                                                       GM_ADDR workspace, TPipe* inputPipe) {
    pipe = inputPipe;
    ascendc_assert(GetBlockNum() != 0 && "block dim can not be zero!");
    aivCoreNum = GetBlockNum() * AIC_AIV_NUM;
    tiling = *rnnTiling;
    dxhInputTiling = rnnTiling->dxhInputTiling;
    dxhHiddenTiling = rnnTiling->dxhHiddenTiling;
    xhInputTiling = rnnTiling->xhInputTiling;
    xhHiddenTiling = rnnTiling->xhHiddenTiling;
    
    InitGlobalBuffers(x, w_input, w_hidden, init_h, output_h,
                      reset_gate, update_gate, new_gate, h_n, dy, dh, batch_sizes,
                      dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden, workspace);
    InitVars();
}

template <typename T, const MatmulConfig &MM_GATE_CFG, const MatmulConfig &MM_WEIGHT_CFG, bool DXH_HUGE, bool XH_HUGE>
__aicore__ inline void GruGrad<T, MM_GATE_CFG, MM_WEIGHT_CFG, DXH_HUGE, XH_HUGE>::InitGlobalBuffers(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
                                                                                                    GM_ADDR init_h, GM_ADDR output_h,
                                                                                                    GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
                                                                                                    GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                                                                                    GM_ADDR dx, GM_ADDR dh_prev,
                                                                                                    GM_ADDR dw_input, GM_ADDR dw_hidden,
                                                                                                    GM_ADDR db_input, GM_ADDR db_hidden,
                                                                                                    GM_ADDR workspace) {
    oneCellSize = tiling.batch * tiling.hiddenSize;
    allCellSize = oneCellSize * GRU_GATE_SIZE;

    inputGm.xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x),
                                tiling.timeStep * tiling.batch * tiling.inputSize);
    inputGm.wInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w_input),
                                     GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize);
    inputGm.wHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w_hidden),
                                      GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize);
    inputGm.initHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(init_h),
                                    tiling.batch * tiling.hiddenSize);
    inputGm.outputHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output_h),
                                      tiling.timeStep * tiling.batch * tiling.hiddenSize);
    inputGm.resetGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(reset_gate),
                                        tiling.timeStep * tiling.batch * tiling.hiddenSize);
    inputGm.updateGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update_gate),
                                         tiling.timeStep * tiling.batch * tiling.hiddenSize);
    inputGm.newGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(new_gate),
                                      tiling.timeStep * tiling.batch * tiling.hiddenSize);
    inputGm.hNGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h_n),
                                 tiling.batch * tiling.hiddenSize);
    inputGm.dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dy),
                                 tiling.timeStep * tiling.batch * tiling.hiddenSize);
    inputGm.dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dh),
                                 tiling.batch * tiling.hiddenSize);
    if (tiling.isSeqLength == SEQ_LENGTH_ENABLED) {
        inputGm.batchSizesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batch_sizes),
                                             tiling.timeStep);
    }

    outputGm.dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx),
                                  tiling.timeStep * tiling.batch * tiling.inputSize);
    outputGm.dhPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dh_prev),
                                      tiling.batch * tiling.hiddenSize);
    outputGm.dwInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dw_input),
                                       GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize);
    outputGm.dwHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dw_hidden),
                                        GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize);
    outputGm.dbInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(db_input),
                                       GRU_GATE_SIZE * tiling.hiddenSize);
    outputGm.dbHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(db_hidden),
                                        GRU_GATE_SIZE * tiling.hiddenSize);

    outputGm.dgateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace),
                                     tiling.timeStep * tiling.batch * GRU_GATE_SIZE * tiling.hiddenSize);
    
    int64_t dxhGmOffset = tiling.timeStep * tiling.batch * GRU_GATE_SIZE * tiling.hiddenSize * FLOAT_BYTES;
    outputGm.dxhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + dxhGmOffset),
                                   tiling.batch * (tiling.hiddenSize + tiling.inputSize));
    
    int64_t xhGmOffset = dxhGmOffset + tiling.batch * (tiling.hiddenSize + tiling.inputSize) * FLOAT_BYTES;
    outputGm.xhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + xhGmOffset),
                                  tiling.timeStep * tiling.batch * (tiling.hiddenSize + tiling.inputSize));

    if constexpr (!std::is_same<T, float>::value) {
        int64_t wInputFp32GmOffset = xhGmOffset + tiling.timeStep * tiling.batch * 
                                     (tiling.hiddenSize + tiling.inputSize) * FLOAT_BYTES;
        outputGm.wInputFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + wInputFp32GmOffset),
                                              GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize);
        
        int64_t wHiddenFp32GmOffset = wInputFp32GmOffset + 
                                      GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize * FLOAT_BYTES;
        outputGm.wHiddenFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + wHiddenFp32GmOffset),
                                               GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize);
        
        int64_t dwInputFp32GmOffset = wHiddenFp32GmOffset + 
                                      GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize * FLOAT_BYTES;
        outputGm.dwInputFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + dwInputFp32GmOffset),
                                               GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize);
        
        int64_t dwHiddenFp32GmOffset = dwInputFp32GmOffset + 
                                       GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize * FLOAT_BYTES;
        outputGm.dwHiddenFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + dwHiddenFp32GmOffset),
                                                GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize);
        
        int64_t dhPrevFp32GmOffset = dwHiddenFp32GmOffset + 
                                     GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize * FLOAT_BYTES;
        outputGm.dhPrevFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + dhPrevFp32GmOffset),
                                              tiling.batch * tiling.hiddenSize);
    } else {
        outputGm.dhPrevFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dh_prev),
                                              tiling.batch * tiling.hiddenSize);
        outputGm.wInputFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_input),
                                              GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize);
        outputGm.wHiddenFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_hidden),
                                               GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize);
        outputGm.dwInputFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw_input),
                                               GRU_GATE_SIZE * tiling.hiddenSize * tiling.inputSize);
        outputGm.dwHiddenFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw_hidden),
                                                GRU_GATE_SIZE * tiling.hiddenSize * tiling.hiddenSize);
    }
}

} // namespace GruGradOp
#endif // _GRU_GRAD_H_