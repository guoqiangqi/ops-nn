/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_test.h
 * \brief
*/
#ifndef LOGSOFTMAX_H
#define LOGSOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log_softmax_test_tiling_data.h"
#include "log_softmax_test_tiling_key.h"


using namespace AscendC;

__aicore__ inline int align_to(int a, int b) {
    return (a + b - 1) / b * b;
}

class LogSoftmax {
public:
    __aicore__ inline LogSoftmax() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR out, int m, int n)
    {
        this->inputGm.SetGlobalBuffer((__gm__ float *)input);
        this->outGm.SetGlobalBuffer((__gm__ float *)out);
        this->m = m;
        this->n = n;
        
        int len = n;
        int i = 0;
        while(len > 64) {
            this->length[i] = len;
            len = (len + 7) / 8;
            i++;
        }
        this->iters = i;
        this->length[i] = len;
        
        pipe.InitBuffer(inQueue, 2, 32768);
        pipe.InitBuffer(outQueue, 2, 32768);
        pipe.InitBuffer(workQueue1, 16384);
    }
#if defined(HIGH_PERFORMANCE)&&HIGH_PERFORMANCE == 1
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<half> workLocal1 = workQueue1.Get<half>();
        LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
        inQueue.EnQue(inputLocal);
        
        for(int i = start; i != end; i++) {
            inputLocal = inQueue.DeQue<float>();
            if(i != end - 1) {
                LocalTensor<float> aLocal = inQueue.AllocTensor<float>();
                DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
                inQueue.EnQue(aLocal);
            }
            Cast(workLocal1, inputLocal, RoundMode::CAST_RINT, n);
            ReduceMax<half>(workLocal1, workLocal1, workLocal1, n, true);
            half maxIndex = workLocal1.GetValue(1);
            uint16_t realIndex = *reinterpret_cast<uint16_t*>(&maxIndex);

            LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
            
            Adds(outLocal, inputLocal, -inputLocal(int(realIndex)), n);
            Exp(inputLocal, outLocal, n);
            
            SetMaskCount();
            for(int j = 0; j != iters; j++) {
                SetVectorMask<float>(0, length[j]);
                BlockReduceSum<float, false>(inputLocal, inputLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(0, length[iters]);
            WholeReduceSum<float, false>(inputLocal, inputLocal, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Ln(inputLocal, inputLocal, 8);
            
            Adds(outLocal, outLocal, -inputLocal(0), n);
            
            outQueue.EnQue(outLocal);
            outQueue.DeQue<float>();
            
            if(n%8) {
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
                DataCopyPad(outGm[i*n], outLocal, copyParams);
            } else {
                DataCopy(outGm[i*n], outLocal, n);
            }
            outQueue.FreeTensor(outLocal);
            
            inQueue.FreeTensor(inputLocal);
        }
    }
#else
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
        inQueue.EnQue(inputLocal);
        
        for(int i = start; i != end; i++) {
            inputLocal = inQueue.DeQue<float>();
            if(i != end - 1) {
                LocalTensor<float> aLocal = inQueue.AllocTensor<float>();
                DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
                inQueue.EnQue(aLocal);
            }
            
            LocalTensor<float> srcLocal = inputLocal;
            LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
            
            SetMaskCount();
            for(int j = 0; j != iters; j++) {
                SetVectorMask<float>(0, length[j]);
                BlockReduceMax<float, false>(outLocal, srcLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
                srcLocal = outLocal;
            }
            SetVectorMask<float>(0, length[iters]);
            WholeReduceMax<float, false>(outLocal, srcLocal, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Adds(outLocal, inputLocal, -outLocal(0), n);
            Exp(inputLocal, outLocal, n);
            
            SetMaskCount();
            for(int j = 0; j != iters; j++) {
                SetVectorMask<float>(0, length[j]);
                BlockReduceSum<float, false>(inputLocal, inputLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(0, length[iters]);
            WholeReduceSum<float, false>(inputLocal, inputLocal, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Ln(inputLocal, inputLocal, 8);
            
            Adds(outLocal, outLocal, -inputLocal(0), n);
            
            outQueue.EnQue(outLocal);
            outQueue.DeQue<float>();
            
            if(n%8) {
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
                DataCopyPad(outGm[i*n], outLocal, copyParams);
            } else {
                DataCopy(outGm[i*n], outLocal, n);
            }
            outQueue.FreeTensor(outLocal);
            
            inQueue.FreeTensor(inputLocal);
        }
    }
#endif
    
private:
    static constexpr int BUFFER_NUM = 2;
    static constexpr int chunksize = 8192;
    
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<TPosition::VECCALC> workQueue1;
    
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outGm;
    
    int m, n, iters;
    int length[4];
};

class LogSoftmaxCol {
public:
    __aicore__ inline LogSoftmaxCol() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR out, int m, int n)
    {
        this->inputGm.SetGlobalBuffer((__gm__ float *)input);
        this->outGm.SetGlobalBuffer((__gm__ float *)out);
        this->m = m;
        this->n = n;
        
        coliters = (m + 63) / 64;
        coltail = m % 64;
        if(!coltail) coltail = 64;
        rowiters = (n + 127) / 128;
        rowtail = n % 128;
        if(!rowtail) rowtail = 128;
        
        pipe.InitBuffer(inQueue, 2, 32768);
        pipe.InitBuffer(workQueue, 32768);
        pipe.InitBuffer(outQueue, 2, 32768);
    }
    
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<float> workLocal = workQueue.Get<float>();
        LocalTensor<float> oldmax = workLocal[64];
        LocalTensor<float> newmax = workLocal[192];
        LocalTensor<float> expsum = workLocal[320];
        LocalTensor<float> expmax = workLocal[448];
        if(coliters == 1) {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 128;
                LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
                
                DataCopyExtParams copyParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>((n-len) * sizeof(float)), static_cast<uint32_t>(16-(len+7)/8), 0};
                DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

                DataCopyPad(inputLocal, inputGm[batch*m*n + index*128], copyParams, padParams);
                inQueue.EnQue(inputLocal);
                inputLocal = inQueue.DeQue<float>();

                LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
                Duplicate(newmax, -1e10f, 128);
                Max(newmax, inputLocal, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});
                Max(newmax[64], inputLocal[64], newmax[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});

                Sub(outLocal, inputLocal, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                Sub(outLocal[64], inputLocal[64], newmax[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                
                Exp(inputLocal, outLocal, coltail*128);

                Duplicate(expsum, 0.0f, 128);
                Add(expsum, inputLocal, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});
                Add(expsum[64], inputLocal[64], expsum[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});

                Ln(expsum, expsum, 128);

                Sub(outLocal, outLocal, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                Sub(outLocal[64], outLocal[64], expsum[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});

                outQueue.EnQue(outLocal);
                outQueue.DeQue<float>();

                DataCopyExtParams copyoutParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>(16-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(float)), 0};
                
                DataCopyPad(outGm[batch*m*n + index*128], outLocal, copyoutParams);
                outQueue.FreeTensor(outLocal);

                inQueue.FreeTensor(inputLocal);
            }
        } else {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 128;
                Duplicate(oldmax, -1e10f, 128);
                Duplicate(expsum, 0.0f, 128);
                for(int j = 0; j != coliters; j++) {
                    LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
                    int collen = j == (coliters - 1) ? coltail : 64;
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>((n-len) * sizeof(float)), static_cast<uint32_t>(16-(len+7)/8), 0};
                    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, inputGm[batch*m*n + index*128 + j*64*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<float>();
                    
                    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
                    Duplicate(newmax, -1e10f, 128);
                    Max(newmax, inputLocal, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Max(newmax[64], inputLocal[64], newmax[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Max(newmax, newmax, oldmax, 128);
                    Sub(outLocal, inputLocal, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 16, 16, 0});
                    Sub(outLocal[64], inputLocal[64], newmax[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 16, 16, 0});

                    Exp(outLocal, outLocal, collen*128);
                    Sub(expmax, oldmax, newmax, 128);
                    Exp(expmax, expmax, 128);
                    Mul(expsum, expmax, expsum, 128);
                    
                    Add(expsum, outLocal, expsum, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Add(expsum[64], outLocal[64], expsum[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    // DumpTensor(expsum, 1, 8);
                    // DumpTensor(outLocal, 2, 64);
                    Copy(outLocal, inputLocal, 64, static_cast<uint8_t>(collen*2), { 1, 1, 8, 8 });

                    outQueue.EnQue(outLocal);
                    outQueue.DeQue<float>();

                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>(16-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(float)), 0};

                    DataCopyPad(outGm[batch*m*n + index*128 + j*64*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);

                    inQueue.FreeTensor(inputLocal);
                    Copy(oldmax, newmax, 64, 2, { 1, 1, 8, 8 });
                }
                Ln(expsum, expsum, 128);
                Add(oldmax, oldmax, expsum, 128);
                Muls(oldmax, oldmax, -1.0f, 128);
                // DumpTensor(expsum, 1, 8);
                // DumpTensor(oldmax, 2, 8);
                LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
                Adds(outLocal, oldmax, 0.0f, 64, 64, {1, 1, 16, 0});
                Adds(outLocal[64], oldmax[64], 0.0f, 64, 64, {1, 1, 16, 0});
                outQueue.EnQue(outLocal);
                outQueue.DeQue<float>();
                
                SetAtomicAdd<float>();
                for(int j = 0; j != coliters; j++) {
                    int collen = j == (coliters - 1) ? coltail : 64;
                    
                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>(16-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(float)), 0};

                    DataCopyPad(outGm[batch*m*n + index*128 + j*64*n], outLocal, copyoutParams);
                }
                SetAtomicNone();
                outQueue.FreeTensor(outLocal);
            }
        }
    }
    
private:
    static constexpr int BUFFER_NUM = 2;
    static constexpr int chunksize = 8192;
    
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TBuf<TPosition::VECCALC> workQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outGm;
    
    int m, n, coliters, coltail, rowiters, rowtail;
};


class LogSoftmaxHalf {
public:
    __aicore__ inline LogSoftmaxHalf() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR out, int m, int n)
    {
        this->inputGm.SetGlobalBuffer((__gm__ half *)input);
        this->outGm.SetGlobalBuffer((__gm__ half *)out);
        this->m = m;
        this->n = n;
        
        int len = n;
        int i = 0;
        while(len > 128) {
            this->lengthHalf[i] = len;
            len = (len + 15) / 16;
            i++;
        }
        this->itersHalf = i;
        this->lengthHalf[i] = len;
        
        len = n;
        i = 0;
        while(len > 64) {
            this->length[i] = len;
            len = (len + 7) / 8;
            i++;
        }
        this->iters = i;
        this->length[i] = len;
        
        pipe.InitBuffer(inQueue, 2, 16384);
        pipe.InitBuffer(workQueue1, 32768);
        pipe.InitBuffer(workQueue2, 32768);
        pipe.InitBuffer(outQueue, 2, 16384);
    }
    
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
        DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
        inQueue.EnQue(inputLocal);
        
        LocalTensor<float> workLocal1 = workQueue1.Get<float>();
        LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        
        for(int i = start; i != end; i++) {
            inputLocal = inQueue.DeQue<half>();
            if(i != end - 1) {
                LocalTensor<half> aLocal = inQueue.AllocTensor<half>();
                DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
                inQueue.EnQue(aLocal);
            }
            
            LocalTensor<half> srcLocal = inputLocal;
            LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
            
            SetMaskCount();
            for(int j = 0; j != itersHalf; j++) {
                SetVectorMask<half>(0, lengthHalf[j]);
                BlockReduceMax<half, false>(outLocal, srcLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
                srcLocal = outLocal;
            }
            SetVectorMask<half>(0, lengthHalf[itersHalf]);
            WholeReduceMax<half, false>(outLocal, srcLocal, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, n);
            
            Adds(workLocal2, workLocal1, -((float)outLocal(0)), n);
            Exp(workLocal1, workLocal2, n);
            
            SetMaskCount();
            for(int j = 0; j != iters; j++) {
                SetVectorMask<float>(0, length[j]);
                BlockReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(0, length[iters]);
            WholeReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Ln(workLocal1, workLocal1, 8);
            
            Adds(workLocal2, workLocal2, -workLocal1(0), n);
            
            Cast(outLocal, workLocal2, RoundMode::CAST_RINT, n);
            
            outQueue.EnQue(outLocal);
            outQueue.DeQue<half>();
            
            if(n%8) {
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
                DataCopyPad(outGm[i*n], outLocal, copyParams);
            } else {
                DataCopy(outGm[i*n], outLocal, n);
            }
            outQueue.FreeTensor(outLocal);
            
            inQueue.FreeTensor(inputLocal);
        }
    }
    
private:
    static constexpr int BUFFER_NUM = 2;
    static constexpr int chunksize = 8192;
    
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<TPosition::VECCALC> workQueue1;
    TBuf<TPosition::VECCALC> workQueue2;
    
    GlobalTensor<half> inputGm;
    GlobalTensor<half> outGm;
    
    int m, n, iters, itersHalf;
    int length[4], lengthHalf[4];
};

class LogSoftmaxHalfCol {
public:
    __aicore__ inline LogSoftmaxHalfCol() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR out, int m, int n)
    {
        this->inputGm.SetGlobalBuffer((__gm__ half *)input);
        this->outGm.SetGlobalBuffer((__gm__ half *)out);
        this->m = m;
        this->n = n;
        
        coliters = (m + 31) / 32;
        coltail = m % 32;
        if(!coltail) coltail = 32;
        rowiters = (n + 255) / 256;
        rowtail = n % 256;
        if(!rowtail) rowtail = 256;
        
        pipe.InitBuffer(inQueue, 2, 32768);
        pipe.InitBuffer(workQueue, 32768);
        pipe.InitBuffer(workQueue1, 32768);
        pipe.InitBuffer(outQueue, 2, 32768);
    }
    
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<float> workLocal = workQueue.Get<float>();
        LocalTensor<float> workLocal1 = workQueue1.Get<float>();
        LocalTensor<float> oldmax = workLocal[64];
        LocalTensor<float> newmax = workLocal[320];
        LocalTensor<float> expsum = workLocal[576];
        LocalTensor<float> expmax = workLocal[832];
        if(coliters == 1) {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 256;
                LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
                
                DataCopyExtParams copyParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>((n-len) * sizeof(half)), static_cast<uint32_t>(16-(len+15)/16), 0};
                DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

                DataCopyPad(inputLocal, inputGm[batch*m*n + index*256], copyParams, padParams);
                inQueue.EnQue(inputLocal);
                inputLocal = inQueue.DeQue<half>();

                LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
                Duplicate(outLocal[128], half(-65504), 256);
                Max(outLocal[128], inputLocal, outLocal[128], 128, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});
                Max(outLocal[256], inputLocal[128], outLocal[256], 128, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});

                Cast(newmax, outLocal[128], RoundMode::CAST_NONE, 256);
                Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*256);

                Sub(workLocal1, workLocal1, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                Sub(workLocal1[64], workLocal1[64], newmax[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                Sub(workLocal1[128], workLocal1[128], newmax[128], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                Sub(workLocal1[192], workLocal1[192], newmax[192], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                
                Exp(workLocal1, workLocal1, coltail*256);

                Duplicate(expsum, 0.0f, 256);
                Add(expsum, workLocal1, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 32, 0});
                Add(expsum[64], workLocal1[64], expsum[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 32, 0});
                Add(expsum[128], workLocal1[128], expsum[128], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 32, 0});
                Add(expsum[192], workLocal1[192], expsum[192], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 32, 0});

                Ln(expsum, expsum, 256);
                Add(expsum, expsum, newmax, 256);
                Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*256);

                Sub(workLocal1, workLocal1, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                Sub(workLocal1[64], workLocal1[64], expsum[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                Sub(workLocal1[128], workLocal1[128], expsum[128], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});
                Sub(workLocal1[192], workLocal1[192], expsum[192], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 32, 32, 0});

                Cast(outLocal, workLocal1, RoundMode::CAST_RINT, coltail*256);

                outQueue.EnQue(outLocal);
                outQueue.DeQue<half>();

                DataCopyExtParams copyoutParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>(16-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(half)), 0};
                
                DataCopyPad(outGm[batch*m*n + index*256], outLocal, copyoutParams);
                outQueue.FreeTensor(outLocal);

                inQueue.FreeTensor(inputLocal);
            }
        } else {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 256;
                Duplicate(oldmax, -1e10f, 256);
                Duplicate(expsum, 0.0f, 256);
                for(int j = 0; j != coliters; j++) {
                    LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
                    int collen = j == (coliters - 1) ? coltail : 32;
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>((n-len) * sizeof(half)), static_cast<uint32_t>(16-(len+15)/16), 0};
                    DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, inputGm[batch*m*n + index*256 + j*32*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<half>();
                    
                    LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
                    Duplicate(outLocal[128], half(-65504), 256);
                    Max(outLocal[128], inputLocal, outLocal[128], 128, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Max(outLocal[256], inputLocal[128], outLocal[256], 128, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Cast(newmax, outLocal[128], RoundMode::CAST_NONE, 256);
                    Max(newmax, newmax, oldmax, 256);
                    Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, collen*256);

                    Sub(workLocal1, workLocal1, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 32, 32, 0});
                    Sub(workLocal1[64], workLocal1[64], newmax[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 32, 32, 0});
                    Sub(workLocal1[128], workLocal1[128], newmax[128], 64, static_cast<uint8_t>(collen), {1, 1, 1, 32, 32, 0});
                    Sub(workLocal1[192], workLocal1[192], newmax[192], 64, static_cast<uint8_t>(collen), {1, 1, 1, 32, 32, 0});

                    Exp(workLocal1, workLocal1, collen*256);
                    Sub(expmax, oldmax, newmax, 256);
                    Exp(expmax, expmax, 256);
                    Mul(expsum, expmax, expsum, 256);
                    
                    Add(expsum, workLocal1, expsum, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 32, 0});
                    Add(expsum[64], workLocal1[64], expsum[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 32, 0});
                    Add(expsum[128], workLocal1[128], expsum[128], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 32, 0});
                    Add(expsum[192], workLocal1[192], expsum[192], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 32, 0});
                    // DumpTensor(expsum, 1, 8);
                    // DumpTensor(outLocal, 2, 64);
                    Copy(outLocal, inputLocal, 128, static_cast<uint8_t>(collen*2), { 1, 1, 8, 8 });

                    outQueue.EnQue(outLocal);
                    outQueue.DeQue<half>();

                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>(16-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(half)), 0};

                    DataCopyPad(outGm[batch*m*n + index*256 + j*32*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);

                    inQueue.FreeTensor(inputLocal);
                    Copy(oldmax, newmax, 64, 4, { 1, 1, 8, 8 });
                }
                Ln(expsum, expsum, 256);
                Add(oldmax, oldmax, expsum, 256);
                Muls(oldmax, oldmax, -1.0f, 256);
                // DumpTensor(expsum, 1, 8);
                // DumpTensor(oldmax, 2, 8);
                // DumpTensor(oldmax[128], 3, 8);

                LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
                Cast(outLocal[8192+128], oldmax, RoundMode::CAST_RINT, 256);
                Adds(outLocal, outLocal[8192+128], half(0.0f), 128, 32, {1, 1, 16, 0});
                Adds(outLocal[128], outLocal[8192+256], half(0.0f), 128, 32, {1, 1, 16, 0});
                
                outQueue.EnQue(outLocal);
                outQueue.DeQue<half>();
                
                SetAtomicAdd<half>();
                for(int j = 0; j != coliters; j++) {
                    int collen = j == (coliters - 1) ? coltail : 32;
                    
                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>(16-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(half)), 0};

                    DataCopyPad(outGm[batch*m*n + index*256 + j*32*n], outLocal, copyoutParams);
                }
                SetAtomicNone();
                outQueue.FreeTensor(outLocal);
            }
        }
    }
    
private:
    static constexpr int BUFFER_NUM = 2;
    static constexpr int chunksize = 8192;
    
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TBuf<TPosition::VECCALC> workQueue;
    TBuf<TPosition::VECCALC> workQueue1;
    TQue<QuePosition::VECOUT, 1> outQueue;
    
    GlobalTensor<half> inputGm;
    GlobalTensor<half> outGm;
    
    int m, n, coliters, coltail, rowiters, rowtail;
};

class LogSoftmaxBf16 {
public:
    __aicore__ inline LogSoftmaxBf16() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR out, int m, int n)
    {
        this->inputGm.SetGlobalBuffer((__gm__ bfloat16_t *)input);
        this->outGm.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        this->m = m;
        this->n = n;
        
        int len = n;
        int i = 0;
        while(len > 64) {
            this->length[i] = len;
            len = (len + 7) / 8;
            i++;
        }
        this->iters = i;
        this->length[i] = len;
        
        pipe.InitBuffer(inQueue, 2, 16384);
        pipe.InitBuffer(workQueue1, 32768);
        pipe.InitBuffer(workQueue2, 32768);
        pipe.InitBuffer(outQueue, 2, 16384);
    }
    
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
        DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
        inQueue.EnQue(inputLocal);
        
        LocalTensor<float> workLocal1 = workQueue1.Get<float>();
        LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        
        for(int i = start; i != end; i++) {
            inputLocal = inQueue.DeQue<bfloat16_t>();
            if(i != end - 1) {
                LocalTensor<bfloat16_t> aLocal = inQueue.AllocTensor<bfloat16_t>();
                DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
                inQueue.EnQue(aLocal);
            }
            
            Cast(workLocal1, inputLocal, RoundMode::CAST_RINT, n);
            
            LocalTensor<float> srcLocal = workLocal1;
            LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
            
            SetMaskCount();
            for(int j = 0; j != iters; j++) {
                SetVectorMask<float>(0, length[j]);
                BlockReduceMax<float, false>(workLocal2, srcLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
                srcLocal = workLocal2;
            }
            SetVectorMask<float>(0, length[iters]);
            WholeReduceMax<float, false>(workLocal2, srcLocal, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Adds(workLocal2, workLocal1, -workLocal2(0), n);
            Exp(workLocal1, workLocal2, n);
            
            SetMaskCount();
            for(int j = 0; j != iters; j++) {
                SetVectorMask<float>(0, length[j]);
                BlockReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(0, length[iters]);
            WholeReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
                1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            
            Ln(workLocal1, workLocal1, 8);
            
            Adds(workLocal2, workLocal2, -workLocal1(0), n);
            
            Cast(outLocal, workLocal2, RoundMode::CAST_RINT, n);
            
            outQueue.EnQue(outLocal);
            outQueue.DeQue<bfloat16_t>();
            
            if(n%8) {
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
                DataCopyPad(outGm[i*n], outLocal, copyParams);
            } else {
                DataCopy(outGm[i*n], outLocal, n);
            }
            outQueue.FreeTensor(outLocal);
            
            inQueue.FreeTensor(inputLocal);
        }
    }
    
private:
    static constexpr int BUFFER_NUM = 2;
    static constexpr int chunksize = 8192;
    
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<TPosition::VECCALC> workQueue1;
    TBuf<TPosition::VECCALC> workQueue2;
    
    GlobalTensor<bfloat16_t> inputGm;
    GlobalTensor<bfloat16_t> outGm;
    
    int m, n, iters;
    int length[4];
};

class LogSoftmaxBF16Col {
public:
    __aicore__ inline LogSoftmaxBF16Col() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR out, int m, int n)
    {
        this->inputGm.SetGlobalBuffer((__gm__ bfloat16_t *)input);
        this->outGm.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        this->m = m;
        this->n = n;
        
        coliters = (m + 63) / 64;
        coltail = m % 64;
        if(!coltail) coltail = 64;
        rowiters = (n + 127) / 128;
        rowtail = n % 128;
        if(!rowtail) rowtail = 128;
        
        pipe.InitBuffer(inQueue, 2, 32768);
        pipe.InitBuffer(workQueue, 32768);
        pipe.InitBuffer(workQueue1, 32768);
        pipe.InitBuffer(outQueue, 2, 32768);
    }
    
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<float> workLocal = workQueue.Get<float>();
        LocalTensor<float> workLocal1 = workQueue1.Get<float>();
        LocalTensor<float> oldmax = workLocal[64];
        LocalTensor<float> newmax = workLocal[192];
        LocalTensor<float> expsum = workLocal[320];
        LocalTensor<float> expmax = workLocal[448];
        if(coliters == 1) {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 128;
                LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
                
                DataCopyExtParams copyParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), static_cast<uint32_t>(16-(len+15)/16), 0};
                DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};

                DataCopyPad(inputLocal, inputGm[batch*m*n + index*128], copyParams, padParams);
                inQueue.EnQue(inputLocal);
                inputLocal = inQueue.DeQue<bfloat16_t>();

                LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
                Duplicate(newmax, -1e10f, 128);
                Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*128);
                Max(newmax, workLocal1, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});
                Max(newmax[64], workLocal1[64], newmax[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});

                Sub(workLocal1, workLocal1, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                Sub(workLocal1[64], workLocal1[64], newmax[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                
                Exp(workLocal1, workLocal1, coltail*128);

                Duplicate(expsum, 0.0f, 128);
                Add(expsum, workLocal1, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});
                Add(expsum[64], workLocal1[64], expsum[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 16, 0});

                Ln(expsum, expsum, 128);
                Add(expsum, expsum, newmax, 128);
                Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*128);

                Sub(workLocal1, workLocal1, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                Sub(workLocal1[64], workLocal1[64], expsum[64], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 16, 16, 0});
                Cast(outLocal, workLocal1, RoundMode::CAST_RINT, coltail*128);

                outQueue.EnQue(outLocal);
                outQueue.DeQue<bfloat16_t>();

                DataCopyExtParams copyoutParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>(16-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), 0};
                
                DataCopyPad(outGm[batch*m*n + index*128], outLocal, copyoutParams);
                outQueue.FreeTensor(outLocal);

                inQueue.FreeTensor(inputLocal);
            }
        } else {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 128;
                Duplicate(oldmax, -1e10f, 128);
                Duplicate(expsum, 0.0f, 128);
                for(int j = 0; j != coliters; j++) {
                    LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
                    int collen = j == (coliters - 1) ? coltail : 64;
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), static_cast<uint32_t>(16-(len+7)/8), 0};
                    DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, inputGm[batch*m*n + index*128 + j*64*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<bfloat16_t>();
                    
                    LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
                    Duplicate(newmax, -1e10f, 128);
                    Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*128);

                    Max(newmax, workLocal1, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Max(newmax[64], workLocal1[64], newmax[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Max(newmax, newmax, oldmax, 128);
                    Sub(workLocal1, workLocal1, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 16, 16, 0});
                    Sub(workLocal1[64], workLocal1[64], newmax[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 16, 16, 0});

                    Exp(workLocal1, workLocal1, collen*128);
                    Sub(expmax, oldmax, newmax, 128);
                    Exp(expmax, expmax, 128);
                    Mul(expsum, expmax, expsum, 128);
                    
                    Add(expsum, workLocal1, expsum, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    Add(expsum[64], workLocal1[64], expsum[64], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 16, 0});
                    // DumpTensor(expsum, 1, 8);
                    // DumpTensor(outLocal, 2, 64);
                    Copy(outLocal, inputLocal, 64, static_cast<uint8_t>(collen*2), { 1, 1, 8, 8 });

                    outQueue.EnQue(outLocal);
                    outQueue.DeQue<bfloat16_t>();

                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>(16-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), 0};

                    DataCopyPad(outGm[batch*m*n + index*128 + j*64*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);

                    inQueue.FreeTensor(inputLocal);
                    Copy(oldmax, newmax, 64, 2, { 1, 1, 8, 8 });
                }
                Ln(expsum, expsum, 128);
                Add(oldmax, oldmax, expsum, 128);
                Muls(oldmax, oldmax, -1.0f, 128);
                // DumpTensor(expsum, 1, 8);
                // DumpTensor(oldmax, 2, 8);
                LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
                Cast(outLocal[8192], oldmax, RoundMode::CAST_RINT, 128);
                Copy(outLocal, outLocal[8192], 128, 64, { 1, 1, 8, 0 });
                outQueue.EnQue(outLocal);
                outQueue.DeQue<bfloat16_t>();
                
                SetAtomicAdd<bfloat16_t>();
                for(int j = 0; j != coliters; j++) {
                    int collen = j == (coliters - 1) ? coltail : 64;
                    
                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>(16-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), 0};

                    DataCopyPad(outGm[batch*m*n + index*128 + j*64*n], outLocal, copyoutParams);
                }
                SetAtomicNone();
                outQueue.FreeTensor(outLocal);
            }
        }
    }
    
private:
    static constexpr int BUFFER_NUM = 2;
    static constexpr int chunksize = 8192;
    
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TBuf<TPosition::VECCALC> workQueue;
    TBuf<TPosition::VECCALC> workQueue1;
    TQue<QuePosition::VECOUT, 1> outQueue;
    
    GlobalTensor<bfloat16_t> inputGm;
    GlobalTensor<bfloat16_t> outGm;
    
    int m, n, coliters, coltail, rowiters, rowtail;
};

#endif // LOGSOFTMAX_H