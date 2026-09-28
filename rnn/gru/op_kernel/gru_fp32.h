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
 * \file gru_fp32.h
 * \brief
 */

#ifndef _GRU_FP32_H_
#define _GRU_FP32_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "adv_api/math/tanh.h"
#include "gru_tiling_data.h"
#include <type_traits>
using namespace AscendC;

constexpr int64_t GRU_GATE_SIZE = 3;
constexpr int64_t FLOAT_BYTES = 4;
constexpr int64_t ALIGN_8_BYTES = 8;
constexpr int64_t ALIGN_16_BYTES = 16;
constexpr int64_t ALIGN_32_BYTES = 32;
constexpr int64_t FLOAT_HALF_SIZE_RATIO = 2; // sizeof(float) / sizeof(half)
//  偏移量结构
struct TRnnOffsets {
    int64_t AOffset{0};
    int64_t BOffset{0};
    int64_t COffset{0};
    int64_t BiasOffset{0};
};

//  UB分块信息结构
struct tailSize {
    int64_t tailSingleCoreN{0};   //  N维度尾块大小，即最后一个N分块的元素数量
    int64_t tailSingleCoreM{0};   //  M维度尾块大小，即最后一个M分块的元素数量
    int64_t notTailNCoreCount{0}; //  N维度完整分块的数量，即除去最后一个尾块的分块数量
    int64_t notTailMCoreCount{0}; //  M维度完整分块的数量，即除去最后一个尾块的分块数量
    int32_t nCoreLoop{0};         //  N维度分块的总循环次数，包括尾块
    int32_t mCoreLoop{0};         //  M维度分块的总循环次数，包括尾块
    int64_t nCoreIndx{0};         //  当前处理的N维度分块索引
    int64_t mCoreIndx{0};         //  当前处理的M维度分块索引
};

template <typename T>
class GruFP32 {
public:
    __aicore__ inline GruFP32() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR wi, GM_ADDR wh, GM_ADDR bi, GM_ADDR bh, GM_ADDR batch_sizes,
                                GM_ADDR init_h, GM_ADDR y, GM_ADDR output_h, GM_ADDR r, GM_ADDR z, GM_ADDR n,
                                GM_ADDR n_h, const GruTilingData* __restrict gruTiling, GM_ADDR workspace)
    {
        this->tiling = gruTiling;
        this->inputMMTiling = this->tiling->inputMMParam;
        this->hiddenMMTiling = this->tiling->hiddenMMParam;

        this->InitGlobalBuffers(x, wi, wh, bi, bh, batch_sizes, init_h, y, output_h, r, z, n, n_h, workspace);
        this->InitVectorBuf();
    }

    __aicore__ inline void Process()
    {
        this->PrefillInitHGmOut();

        //  计算input的matmul
        this->ProcessInputMM();
        SyncAll();
        //  如果没有初始隐藏态，初始化状态
        if (this->tiling->isInith == 0) {
            //  执行一次T,生成初始隐藏态
            this->ProcessInitHZero();
            //  根据方向，更新下一时刻隐藏态
            if (this->tiling->direction == 1) {
                //  定长:padded 不定长:compact  offset=0
                if (this->tiling->isSeqLength != 0) {
                    this->inputGm.initHGm = this->outputGm.outHGm;
                } else {
                    this->inputGm.initHGm = this->outputGm.outHGm[(this->tiling->timeStep - 1) * this->tiling->batch *
                                                                  this->tiling->hiddenSize];
                }
            } else {
                this->inputGm.initHGm = this->outputGm.outHGm;
            }
            SyncAll();
        }

        int64_t tIdx = this->tiling->isInith == 0 ? 1 : 0;
        for (; tIdx < this->tiling->timeStep; tIdx++) {
            //  计算hidden的matmul
            this->ProcessHiddenMM(tIdx);

            SyncAll();

            this->ProcessVector(tIdx);

            SyncAll();
            // 更新下一时刻的初始隐藏态
            if (this->tiling->isSeqLength != 0) {
                //  不定长:outHGm紧凑[B,H],每步覆盖写活跃batch
                this->inputGm.initHGm = this->outputGm.outHGm;
            } else if (this->tiling->direction == 1) {
                this->inputGm.initHGm = this->outputGm.outHGm[(this->tiling->timeStep - 1 - tIdx) *
                                                              this->tiling->batch * this->tiling->hiddenSize];
            } else {
                this->inputGm.initHGm = this->outputGm.outHGm[tIdx * this->tiling->batch * this->tiling->hiddenSize];
            }
        }
    }

    AscendC::TPipe pipe;

    // describe Matmul input/output dtype&format
    matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>>
        inputMM;

    matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>>
        hiddenMM;

private:
    // input GlobalTensors
    struct InputGm {
        __aicore__ inline InputGm() = default;
        AscendC::GlobalTensor<T> xGm;
        AscendC::GlobalTensor<T> weightInputGm;
        AscendC::GlobalTensor<T> weightHiddenGm;
        AscendC::GlobalTensor<T> biasInputGm;
        AscendC::GlobalTensor<T> biasHiddenGm;
        AscendC::GlobalTensor<T> initHGm;
        AscendC::GlobalTensor<int64_t> batchSizesGm;
    };

    // output GlobalTensors
    struct OutputGm {
        __aicore__ inline OutputGm() = default;
        AscendC::GlobalTensor<T> outYGm;
        AscendC::GlobalTensor<T> outHGm;
        AscendC::GlobalTensor<T> outRGm;
        AscendC::GlobalTensor<T> outZGm;
        AscendC::GlobalTensor<T> outNGm;
        AscendC::GlobalTensor<T> outNHGm;
        AscendC::GlobalTensor<float> inputMMWorkspace;
        AscendC::GlobalTensor<float> hiddenMMWorkspace;
    };

    // LocalTensor
    AscendC::LocalTensor<float> ubLocal1;
    AscendC::LocalTensor<float> ubLocal2;
    AscendC::LocalTensor<float> ubLocal3;
    AscendC::LocalTensor<float> ubLocal4;
    AscendC::LocalTensor<float> ubLocal5;
    AscendC::LocalTensor<half> ubFp16;

    TBuf<AscendC::TPosition::VECCALC> buf1;
    TBuf<AscendC::TPosition::VECCALC> buf2;
    TBuf<AscendC::TPosition::VECCALC> buf3;
    TBuf<AscendC::TPosition::VECCALC> buf4;
    TBuf<AscendC::TPosition::VECCALC> buf5;
    TBuf<AscendC::TPosition::VECCALC> buf6;

    OutputGm outputGm;
    InputGm inputGm;

    TRnnOffsets inputOffsets;
    TRnnOffsets hiddenOffsets;

    int64_t allCellSize;
    int64_t oneCellSize;
    int64_t calBlockSize;
    int64_t floatCalBlockSize;
    tailSize hiddenTail;
    tailSize inputTail;
    TRnnOffsets oriHiddenOffsets;

    const GruTilingData* __restrict tiling;
    TCubeTiling inputMMTiling;
    TCubeTiling hiddenMMTiling;

#include "gru_fp32_init.h"

#include "gru_fp32_vector.h"
};

#endif
