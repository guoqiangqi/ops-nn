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
        pipe.InitBuffer(workQueue2, 16384);
    }
#if defined(HIGH_PERFORMANCE)&&HIGH_PERFORMANCE == 1
//     __aicore__ inline void Process1(int start, int end)
//     {
//         LocalTensor<half> workLocal1 = workQueue1.Get<half>();
//         LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
//         DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
//         inQueue.EnQue(inputLocal);
        
//         for(int i = start; i != end; i++) {
//             inputLocal = inQueue.DeQue<float>();
//             if(i != end - 1) {
//                 LocalTensor<float> aLocal = inQueue.AllocTensor<float>();
//                 DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
//                 inQueue.EnQue(aLocal);
//             }
//             Cast(workLocal1, inputLocal, RoundMode::CAST_RINT, align_to(n, 16));
//             ReduceMax<half>(workLocal1, workLocal1, workLocal1, n, true);
//             half maxIndex = workLocal1.GetValue(1);
//             uint16_t realIndex = *reinterpret_cast<uint16_t*>(&maxIndex);

//             LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
            
//             Adds(outLocal, inputLocal, -inputLocal(int(realIndex)), n);
//             Exp(inputLocal, outLocal, n);
            
//             SetMaskCount();
//             for(int j = 0; j != iters; j++) {
//                 SetVectorMask<float>(0, length[j]);
//                 BlockReduceSum<float, false>(inputLocal, inputLocal, 1, MASK_PLACEHOLDER,
//                     1, 1, 8);
//                 PipeBarrier<PIPE_V>();
//             }
//             SetVectorMask<float>(0, length[iters]);
//             WholeReduceSum<float, false>(inputLocal, inputLocal, 1, MASK_PLACEHOLDER,
//                 1, 1, 8);
//             PipeBarrier<PIPE_V>();
//             SetMaskNorm();
            
//             Ln(inputLocal, inputLocal, 8);
            
//             Adds(outLocal, outLocal, -inputLocal(0), n);
            
//             outQueue.EnQue(outLocal);
//             outQueue.DeQue<float>();
            
//             if(n%8) {
//                 DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
//                 DataCopyPad(outGm[i*n], outLocal, copyParams);
//             } else {
//                 DataCopy(outGm[i*n], outLocal, n);
//             }
//             outQueue.FreeTensor(outLocal);
            
//             inQueue.FreeTensor(inputLocal);
//         }
//     }
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<half> workLocal1 = workQueue1.Get<half>();
        LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        // Duplicate(workLocal1, half(-65504), 8192);
        LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        int align_n;
        if(n <= 128) {
            align_n = 128;
        } else if(n <= 2048) {
            align_n = 2048;
        } else {
            align_n = 8192;
        }
        int step = 8192 / align_n;
        int loop = (end - start + step - 1) / step;
        int tail = (end - start) % step;
        tail = tail == 0 ? step : tail; 
        DataCopyExtParams copyParams{uint16_t(tail), uint32_t(n*4), 0, uint32_t((align_n-n)/8), 0}; // 结构体DataCopyExtParams最后一个参数是rsv保留位
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        // DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
        DataCopyPad(inputLocal, inputGm[start*n], copyParams, padParams);
        inQueue.EnQue(inputLocal);
        DataCopyExtParams copyParamsOut{uint16_t(tail), static_cast<uint32_t>(n * 4), uint32_t((align_n-n)/8), 0, 0};
        int offset = start * n;
        for(int i = 0; i != loop; i++) {
            inputLocal = inQueue.DeQue<float>();
            if(i != loop - 1) {
                LocalTensor<float> aLocal = inQueue.AllocTensor<float>();
                copyParams.blockCount = step;
                DataCopyPad(aLocal, inputGm[(i*step+start+tail)*n], copyParams, padParams);
                // DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
                inQueue.EnQue(aLocal);
            }
            int lines = i == 0 ? tail : step;
            Cast(workLocal1, inputLocal, RoundMode::CAST_RINT, lines*align_n);
            LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
            // SetMaskCount();
            // if(align_n == 128) {
            //     SetVectorMask<half>(0, lines * 128);
            //     WholeReduceMax<half, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
            //         1, 1, 8);
            //     PipeBarrier<PIPE_V>();
            // } else if(align_n == 2048) {
            //     int next = (n + 15) / 16;
            //     for(int j = 0; j != lines; j++) {
            //         SetVectorMask<half>(0, n);
            //         BlockReduceMax<half, false>(workLocal1[j*2048], workLocal1[j*2048], 1, MASK_PLACEHOLDER,
            //             1, 1, 8);
            //         PipeBarrier<PIPE_V>();
            //         SetVectorMask<half>(0, next);
            //         WholeReduceMax<half, false>(workLocal1[j*128], workLocal1[j*128], 1, MASK_PLACEHOLDER,
            //             1, 1, 8);
            //         PipeBarrier<PIPE_V>();
            //     }
            // } else {
            //     SetVectorMask<half>(0, n);
            //     BlockReduceMax<half, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
            //         1, 1, 8);
            //     int next = (n + 15) / 16;
            //     PipeBarrier<PIPE_V>();
            //     SetVectorMask<half>(0, next);
            //     BlockReduceMax<half, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
            //         1, 1, 8);
            //     next = (next + 15) / 16;
            //     PipeBarrier<PIPE_V>();
            //     SetVectorMask<half>(0, next);
            //     WholeReduceMax<half, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
            //         1, 1, 8);
            //     PipeBarrier<PIPE_V>();
            // }
            // SetMaskNorm();
            // // DumpTensor(workLocal1, 1, 16);
            // Cast(outLocal, workLocal1, RoundMode::CAST_NONE, align_to(lines, 32));
            // // DumpTensor(outLocal, 1, 8);
            // Brcb(workLocal2, outLocal, uint8_t((lines+7)/8), {1, 8});
            // if(align_n == 128) {
            //     Sub(outLocal, inputLocal, workLocal2, 64, uint8_t(lines), {1, 1, 0, 16, 16, 1});
            //     Sub(outLocal[64], inputLocal[64], workLocal2, 64, uint8_t(lines), {1, 1, 0, 16, 16, 1});
            // } else if(align_n == 2048) {
            //     for(int j = 0; j != lines; j++) {
            //         Adds(outLocal[j*2048], inputLocal[j*2048], -float(workLocal1(j*128)), n);
            //     }
            // } else {
            //     Adds(outLocal, inputLocal, -workLocal2(0), n);
            // }
            
            if(align_n == 128) {
                for(int j = 0; j != lines; j++) {
                    ReduceMax<half>(workLocal1[j*128], workLocal1[j*128], workLocal1[j*128], n, true);
                    half maxIndex = workLocal1.GetValue(1+j*128);
                    uint16_t realIndex = *reinterpret_cast<uint16_t*>(&maxIndex);
                    Adds(outLocal[j*128], inputLocal[j*128], -float(inputLocal(j*128+realIndex)), n);
                }
            } else if(align_n == 2048) {
                for(int j = 0; j != lines; j++) {
                    ReduceMax<half>(workLocal1[j*2048], workLocal1[j*2048], workLocal1[j*2048], n, true);
                    half maxIndex = workLocal1.GetValue(1+j*2048);
                    uint16_t realIndex = *reinterpret_cast<uint16_t*>(&maxIndex);
                    Adds(outLocal[j*2048], inputLocal[j*2048], -float(inputLocal(j*2048+realIndex)), n);
                }
            } else {
                ReduceMax<half>(workLocal1, workLocal1, workLocal1, n, true);
                half maxIndex = workLocal1.GetValue(1);
                uint16_t realIndex = *reinterpret_cast<uint16_t*>(&maxIndex);
                Adds(outLocal, inputLocal, -float(inputLocal(realIndex)), n);
            }
            
            if(align_n == 8192) {
                Exp(inputLocal, outLocal, n);
            } else {
                Exp(inputLocal, outLocal, align_n*lines);
            }
            
            SetMaskCount();
            for(int k = 0; k != lines; k++) {
                for(int j = 0; j != iters; j++) {
                    SetVectorMask<float>(0, length[j]);
                    BlockReduceSum<float, false>(inputLocal[align_n*k], inputLocal[align_n*k], 1, MASK_PLACEHOLDER,
                        1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                SetVectorMask<float>(0, length[iters]);
                WholeReduceSum<float, false>(inputLocal[align_n*k], inputLocal[align_n*k], 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();

            for(int j = 0; j != lines; j++) {
                Ln(inputLocal[align_n*j], inputLocal[align_n*j], 8);
            
                Adds(outLocal[align_n*j], outLocal[align_n*j], -inputLocal(align_n*j), n);
            }
            inQueue.FreeTensor(inputLocal);
            outQueue.EnQue(outLocal);
            outQueue.DeQue<float>();
            
            copyParamsOut.blockCount = lines;
            DataCopyPad(outGm[offset], outLocal, copyParamsOut);
            offset += lines * n;
            outQueue.FreeTensor(outLocal);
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
    TBuf<TPosition::VECCALC> workQueue2;
    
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
        if(n <= 1024) {
            coliters = (m + 127) / 128;
            coltail = m % 128;
            if(!coltail) coltail = 128;
            rowiters = (n + 63) / 64;
            rowtail = n % 64;
            if(!rowtail) rowtail = 64;
        } else {
            coliters = (m + 63) / 64;
            coltail = m % 64;
            if(!coltail) coltail = 64;
            rowiters = (n + 127) / 128;
            rowtail = n % 128;
            if(!rowtail) rowtail = 128;
        }
        
        pipe.InitBuffer(inQueue, 2, 32768);
        pipe.InitBuffer(workQueue, 32768);
        pipe.InitBuffer(outQueue, 2, 32768);
    }
    
    __aicore__ inline void Process1(int start, int end)
    {
        LocalTensor<float> workLocal = workQueue.Get<float>();
        LocalTensor<float> oldmax = workLocal[64];
        LocalTensor<float> newmax = workLocal[128];
        LocalTensor<float> expsum = workLocal[192];
        LocalTensor<float> expmax = workLocal[256];
        if(coliters == 1) {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 64;
                LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
                
                DataCopyExtParams copyParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>((n-len) * sizeof(float)), static_cast<uint32_t>(8-(len+7)/8), 0};
                DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

                DataCopyPad(inputLocal, inputGm[batch*m*n + index*64], copyParams, padParams);
                inQueue.EnQue(inputLocal);
                inputLocal = inQueue.DeQue<float>();

                LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
                Duplicate(newmax, -3.4028235e38f, 64);
                Max(newmax, inputLocal, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 8, 0});

                Sub(outLocal, inputLocal, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 8, 8, 0});
                
                Exp(inputLocal, outLocal, coltail*64);

                Duplicate(expsum, 0.0f, 64);
                Add(expsum, inputLocal, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 8, 0});

                Ln(expsum, expsum, 64);

                Sub(outLocal, outLocal, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 8, 8, 0});

                outQueue.EnQue(outLocal);
                outQueue.DeQue<float>();

                DataCopyExtParams copyoutParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>(8-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(float)), 0};
                
                DataCopyPad(outGm[batch*m*n + index*64], outLocal, copyoutParams);
                outQueue.FreeTensor(outLocal);

                inQueue.FreeTensor(inputLocal);
            }
        } else {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 64;
                Duplicate(oldmax, -3.4028235e38f, 64);
                Duplicate(expsum, 0.0f, 64);
                for(int j = 0; j != coliters; j++) {
                    LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
                    int collen = j == (coliters - 1) ? coltail : 128;
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>((n-len) * sizeof(float)), static_cast<uint32_t>(8-(len+7)/8), 0};
                    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, inputGm[batch*m*n + index*64 + j*128*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<float>();
                    
                    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
                    Duplicate(newmax, -3.4028235e38f, 64);
                    Max(newmax, inputLocal, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 8, 0});
                    Max(newmax, newmax, oldmax, 64);
                    Sub(outLocal, inputLocal, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 8, 8, 0});

                    Exp(outLocal, outLocal, collen*64);
                    Sub(expmax, oldmax, newmax, 64);
                    Exp(expmax, expmax, 64);
                    Mul(expsum, expmax, expsum, 64);
                    
                    Add(expsum, outLocal, expsum, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 8, 0});
                    // DumpTensor(expsum, 1, 8);
                    // DumpTensor(outLocal, 2, 64);
                    Copy(outLocal, inputLocal, 64, static_cast<uint8_t>(collen), { 1, 1, 8, 8 });

                    outQueue.EnQue(outLocal);
                    outQueue.DeQue<float>();

                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>(8-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(float)), 0};

                    DataCopyPad(outGm[batch*m*n + index*64 + j*128*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);

                    inQueue.FreeTensor(inputLocal);
                    Copy(oldmax, newmax, 64, 1, { 1, 1, 8, 8 });
                }
                Ln(expsum, expsum, 64);
                Add(oldmax, oldmax, expsum, 64);
                Muls(oldmax, oldmax, -1.0f, 64);
                // DumpTensor(expsum, 1, 8);
                // DumpTensor(oldmax, 2, 8);
                LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
                Adds(outLocal, oldmax, 0.0f, 64, 128, {1, 1, 8, 0});
                outQueue.EnQue(outLocal);
                outQueue.DeQue<float>();
                
                SetAtomicAdd<float>();
                for(int j = 0; j != coliters; j++) {
                    int collen = j == (coliters - 1) ? coltail : 128;
                    
                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(float)), static_cast<uint32_t>(8-(len+7)/8), static_cast<uint32_t>((n-len) * sizeof(float)), 0};

                    DataCopyPad(outGm[batch*m*n + index*64 + j*128*n], outLocal, copyoutParams);
                }
                SetAtomicNone();
                outQueue.FreeTensor(outLocal);
            }
        }
    }
    
    __aicore__ inline void Process2(int start, int end)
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
                Duplicate(newmax, -3.4028235e38f, 128);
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
                Duplicate(oldmax, -3.4028235e38f, 128);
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
                    Duplicate(newmax, -3.4028235e38f, 128);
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
        pipe.InitBuffer(workQueue1, 32768+256);
        pipe.InitBuffer(workQueue2, 32768);
        pipe.InitBuffer(outQueue, 2, 16384);
    }
    
//     __aicore__ inline void Process1(int start, int end)
//     {
//         LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
//         DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
//         inQueue.EnQue(inputLocal);
        
//         LocalTensor<float> workLocal1 = workQueue1.Get<float>();
//         LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        
//         for(int i = start; i != end; i++) {
//             inputLocal = inQueue.DeQue<half>();
//             if(i != end - 1) {
//                 LocalTensor<half> aLocal = inQueue.AllocTensor<half>();
//                 DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
//                 inQueue.EnQue(aLocal);
//             }
            
//             LocalTensor<half> srcLocal = inputLocal;
//             LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
            
//             SetMaskCount();
//             for(int j = 0; j != itersHalf; j++) {
//                 SetVectorMask<half>(0, lengthHalf[j]);
//                 BlockReduceMax<half, false>(outLocal, srcLocal, 1, MASK_PLACEHOLDER,
//                     1, 1, 8);
//                 PipeBarrier<PIPE_V>();
//                 srcLocal = outLocal;
//             }
//             SetVectorMask<half>(0, lengthHalf[itersHalf]);
//             WholeReduceMax<half, false>(outLocal, srcLocal, 1, MASK_PLACEHOLDER,
//                 1, 1, 8);
//             PipeBarrier<PIPE_V>();
//             SetMaskNorm();
            
//             Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, n);
            
//             Adds(workLocal2, workLocal1, -((float)outLocal(0)), n);
//             Exp(workLocal1, workLocal2, n);
            
//             SetMaskCount();
//             for(int j = 0; j != iters; j++) {
//                 SetVectorMask<float>(0, length[j]);
//                 BlockReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
//                     1, 1, 8);
//                 PipeBarrier<PIPE_V>();
//             }
//             SetVectorMask<float>(0, length[iters]);
//             WholeReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
//                 1, 1, 8);
//             PipeBarrier<PIPE_V>();
//             SetMaskNorm();
            
//             Ln(workLocal1, workLocal1, 8);
            
//             Adds(workLocal2, workLocal2, -workLocal1(0), n);
            
//             Cast(outLocal, workLocal2, RoundMode::CAST_RINT, n);
            
//             outQueue.EnQue(outLocal);
//             outQueue.DeQue<half>();
            
//             if(n%8) {
//                 DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
//                 DataCopyPad(outGm[i*n], outLocal, copyParams);
//             } else {
//                 DataCopy(outGm[i*n], outLocal, n);
//             }
//             outQueue.FreeTensor(outLocal);
            
//             inQueue.FreeTensor(inputLocal);
//         }
//     }
    
    __aicore__ inline void Process1(int start, int end)
    {
        int align_n = align_to(n, 64);
        int step = 8192 / align_n;
        int loop = (end - start + step - 1) / step;
        int tail = (end - start) % step;
        tail = tail == 0 ? step : tail;
        DataCopyExtParams copyParams{uint16_t(tail), uint32_t(n*2), 0, uint32_t((align_n-n)/16), 0}; 
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
        DataCopyPad(inputLocal, inputGm[start*n], copyParams, padParams);
        inQueue.EnQue(inputLocal);
        int offset = start * n;
        LocalTensor<float> workLocal1 = workQueue1.Get<float>();
        LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        DataCopyExtParams copyParamsOut{uint16_t(tail), static_cast<uint32_t>(n * 2), uint32_t((align_n-n)/16), 0, 0};
        copyParams.blockCount = step;
        for(int i = 0; i != loop; i++) {
            inputLocal = inQueue.DeQue<half>();
            if(i != loop - 1) {
                LocalTensor<half> aLocal = inQueue.AllocTensor<half>();
                DataCopyPad(aLocal, inputGm[(i*step+start+tail)*n], copyParams, padParams);
                inQueue.EnQue(aLocal);
            }
            
            LocalTensor<half> srcLocal, dstLocal;
            LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
            int lines = i == 0 ? tail : step;
            SetMaskCount();
            for(int k = 0; k != lines; k++) {
                srcLocal = inputLocal[k*align_n];
                dstLocal = outLocal[k*align_n];
                for(int j = 0; j != itersHalf; j++) {
                    SetVectorMask<half>(0, lengthHalf[j]);
                    BlockReduceMax<half, false>(dstLocal, srcLocal, 1, MASK_PLACEHOLDER,
                        1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    srcLocal = dstLocal;
                }
                SetVectorMask<half>(0, lengthHalf[itersHalf]);
                WholeReduceMax<half, false>(dstLocal, srcLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            
            Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, align_n*lines);
            inQueue.FreeTensor(inputLocal);
            for(int k = 0; k != lines; k++) {
                Adds(workLocal2[k*align_n], workLocal1[k*align_n], -((float)outLocal(k*align_n)), n);
            }
            Exp(workLocal1, workLocal2, align_n*lines);
            
            SetMaskCount();
            for(int k = 0; k != lines; k++) {
                LocalTensor<float> workLocal = workLocal1[k*align_n];
                for(int j = 0; j != iters; j++) {
                    SetVectorMask<float>(0, length[j]);
                    BlockReduceSum<float, false>(workLocal, workLocal, 1, MASK_PLACEHOLDER,
                        1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                SetVectorMask<float>(0, length[iters]);
                WholeReduceSum<float, false>(workLocal, workLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            
            for(int k = 0; k != lines; k++) {
                Ln(workLocal1[k*align_n], workLocal1[k*align_n], 8);
            
                Adds(workLocal2[k*align_n], workLocal2[k*align_n], -workLocal1(k*align_n), n);
            }
            
            Cast(outLocal, workLocal2, RoundMode::CAST_RINT, lines*align_n);
            
            outQueue.EnQue(outLocal);
            outQueue.DeQue<half>();
            copyParamsOut.blockCount = lines;
            DataCopyPad(outGm[offset], outLocal, copyParamsOut);
            offset += n*lines;
            outQueue.FreeTensor(outLocal);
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
        
        coliters = (m + 127) / 128;
        coltail = m % 128;
        if(!coltail) coltail = 128;
        rowiters = (n + 63) / 64;
        rowtail = n % 64;
        if(!rowtail) rowtail = 64;
        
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
        LocalTensor<float> newmax = workLocal[128];
        LocalTensor<float> expsum = workLocal[192];
        LocalTensor<float> expmax = workLocal[256];
        if(coliters == 1) {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 64;
                LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
                
                DataCopyExtParams copyParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>((n-len) * sizeof(half)), static_cast<uint32_t>(4-(len+15)/16), 0};
                DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

                DataCopyPad(inputLocal, inputGm[batch*m*n + index*64], copyParams, padParams);
                inQueue.EnQue(inputLocal);
                inputLocal = inQueue.DeQue<half>();

                LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
                Duplicate(outLocal[128], half(-65504), 64);
                Max(outLocal[128], inputLocal, outLocal[128], 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 4, 0});

                Cast(newmax, outLocal[128], RoundMode::CAST_NONE, 64);
                Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*64);

                Sub(workLocal1, workLocal1, newmax, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 8, 8, 0});
                
                Exp(workLocal1, workLocal1, coltail*64);

                Duplicate(expsum, 0.0f, 64);
                Add(expsum, workLocal1, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 0, 8, 0});

                Ln(expsum, expsum, 64);
                Add(expsum, expsum, newmax, 64);
                Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, coltail*64);

                Sub(workLocal1, workLocal1, expsum, 64, static_cast<uint8_t>(coltail), {1, 1, 1, 8, 8, 0});

                Cast(outLocal, workLocal1, RoundMode::CAST_RINT, coltail*64);

                outQueue.EnQue(outLocal);
                outQueue.DeQue<half>();

                DataCopyExtParams copyoutParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>(4-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(half)), 0};
                
                DataCopyPad(outGm[batch*m*n + index*64], outLocal, copyoutParams);
                outQueue.FreeTensor(outLocal);

                inQueue.FreeTensor(inputLocal);
            }
        } else {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 64;
                Duplicate(oldmax, -3.4028235e38f, 64);
                Duplicate(expsum, 0.0f, 64);
                for(int j = 0; j != coliters; j++) {
                    LocalTensor<half> inputLocal = inQueue.AllocTensor<half>();
                    int collen = j == (coliters - 1) ? coltail : 128;
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>((n-len) * sizeof(half)), static_cast<uint32_t>(4-(len+15)/16), 0};
                    DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, inputGm[batch*m*n + index*64 + j*128*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<half>();
                    
                    LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
                    Duplicate(outLocal[128], half(-65504), 64);
                    Max(outLocal[128], inputLocal, outLocal[128], 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 4, 0});
                    Cast(newmax, outLocal[128], RoundMode::CAST_NONE, 64);
                    Max(newmax, newmax, oldmax, 64);
                    Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, collen*64);

                    Sub(workLocal1, workLocal1, newmax, 64, static_cast<uint8_t>(collen), {1, 1, 1, 8, 8, 0});

                    Exp(workLocal1, workLocal1, collen*64);
                    Sub(expmax, oldmax, newmax, 64);
                    Exp(expmax, expmax, 64);
                    Mul(expsum, expmax, expsum, 64);
                    
                    Add(expsum, workLocal1, expsum, 64, static_cast<uint8_t>(collen), {1, 1, 1, 0, 8, 0});
                    // DumpTensor(expsum, 1, 8);
                    // DumpTensor(outLocal, 2, 64);
                    Copy(outLocal, inputLocal, 128, static_cast<uint8_t>((collen+1)/2), { 1, 1, 8, 8 });

                    outQueue.EnQue(outLocal);
                    outQueue.DeQue<half>();

                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>(4-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(half)), 0};

                    DataCopyPad(outGm[batch*m*n + index*64 + j*128*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);

                    inQueue.FreeTensor(inputLocal);
                    Copy(oldmax, newmax, 64, 1, { 1, 1, 8, 8 });
                }
                Ln(expsum, expsum, 64);
                Add(oldmax, oldmax, expsum, 64);
                Muls(oldmax, oldmax, -1.0f, 64);
                // DumpTensor(expsum, 1, 8);
                // DumpTensor(oldmax, 2, 8);
                // DumpTensor(oldmax[128], 3, 8);

                LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
                Cast(outLocal[8192+128], oldmax, RoundMode::CAST_RINT, 64);
                Adds(outLocal, outLocal[8192+128], half(0.0f), 64, 128, {1, 1, 4, 0});
                
                outQueue.EnQue(outLocal);
                outQueue.DeQue<half>();
                
                SetAtomicAdd<half>();
                for(int j = 0; j != coliters; j++) {
                    int collen = j == (coliters - 1) ? coltail : 128;
                    
                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(half)), static_cast<uint32_t>(4-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(half)), 0};

                    DataCopyPad(outGm[batch*m*n + index*64 + j*128*n], outLocal, copyoutParams);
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
        pipe.InitBuffer(workQueue1, 32768+256);
        pipe.InitBuffer(workQueue2, 32768);
        pipe.InitBuffer(outQueue, 2, 16384);
    }
    
//     __aicore__ inline void Process1(int start, int end)
//     {
//         LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
//         DataCopy(inputLocal, inputGm[start*n], align_to(n,32));
//         inQueue.EnQue(inputLocal);
        
//         LocalTensor<float> workLocal1 = workQueue1.Get<float>();
//         LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        
//         for(int i = start; i != end; i++) {
//             inputLocal = inQueue.DeQue<bfloat16_t>();
//             if(i != end - 1) {
//                 LocalTensor<bfloat16_t> aLocal = inQueue.AllocTensor<bfloat16_t>();
//                 DataCopy(aLocal, inputGm[(i+1)*n], align_to(n,32));
//                 inQueue.EnQue(aLocal);
//             }
            
//             Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, n);
//             LocalTensor<float> srcLocal = workLocal1;
//             LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
            
//             SetMaskCount();
//             for(int j = 0; j != iters; j++) {
//                 SetVectorMask<float>(0, length[j]);
//                 BlockReduceMax<float, false>(workLocal2, srcLocal, 1, MASK_PLACEHOLDER,
//                     1, 1, 8);
//                 PipeBarrier<PIPE_V>();
//                 srcLocal = workLocal2;
//             }
//             SetVectorMask<float>(0, length[iters]);
//             WholeReduceMax<float, false>(workLocal2, srcLocal, 1, MASK_PLACEHOLDER,
//                 1, 1, 8);
//             PipeBarrier<PIPE_V>();
//             SetMaskNorm();
            
//             Adds(workLocal2, workLocal1, -workLocal2(0), n);
//             Exp(workLocal1, workLocal2, n);
            
//             SetMaskCount();
//             for(int j = 0; j != iters; j++) {
//                 SetVectorMask<float>(0, length[j]);
//                 BlockReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
//                     1, 1, 8);
//                 PipeBarrier<PIPE_V>();
//             }
//             SetVectorMask<float>(0, length[iters]);
//             WholeReduceSum<float, false>(workLocal1, workLocal1, 1, MASK_PLACEHOLDER,
//                 1, 1, 8);
//             PipeBarrier<PIPE_V>();
//             SetMaskNorm();
            
//             Ln(workLocal1, workLocal1, 8);
            
//             Adds(workLocal2, workLocal2, -workLocal1(0), n);
//             Cast(outLocal, workLocal2, RoundMode::CAST_RINT, n);
            
//             outQueue.EnQue(outLocal);
//             outQueue.DeQue<bfloat16_t>();
            
//             if(n%8) {
//                 DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
//                 DataCopyPad(outGm[i*n], outLocal, copyParams);
//             } else {
//                 DataCopy(outGm[i*n], outLocal, n);
//             }
//             outQueue.FreeTensor(outLocal);
            
//             inQueue.FreeTensor(inputLocal);
//         }
//     }
    
    __aicore__ inline void Process1(int start, int end)
    {
        int align_n = align_to(n, 64);
        int step = 8192 / align_n;
        int loop = (end - start + step - 1) / step;
        int tail = (end - start) % step;
        tail = tail == 0 ? step : tail;
        DataCopyExtParams copyParams{uint16_t(tail), uint32_t(n*2), 0, uint32_t((align_n-n)/16), 0}; 
        DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};

        LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
        DataCopyPad(inputLocal, inputGm[start*n], copyParams, padParams);
        inQueue.EnQue(inputLocal);
        int offset = start * n;
        LocalTensor<float> workLocal1 = workQueue1.Get<float>();
        LocalTensor<float> workLocal2 = workQueue2.Get<float>();
        DataCopyExtParams copyParamsOut{uint16_t(tail), static_cast<uint32_t>(n * 2), uint32_t((align_n-n)/16), 0, 0};
        copyParams.blockCount = step;
        for(int i = 0; i != loop; i++) {
            inputLocal = inQueue.DeQue<bfloat16_t>();
            if(i != loop - 1) {
                LocalTensor<bfloat16_t> aLocal = inQueue.AllocTensor<bfloat16_t>();
                DataCopyPad(aLocal, inputGm[(i*step+start+tail)*n], copyParams, padParams);
                inQueue.EnQue(aLocal);
            }
            int lines = i == 0 ? tail : step;
            Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, align_n*lines);
            inQueue.FreeTensor(inputLocal);
            LocalTensor<float> srcLocal, dstLocal;
            LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
            
            SetMaskCount();
            for(int k = 0; k != lines; k++) {
                srcLocal = workLocal1[k*align_n];
                dstLocal = workLocal2[k*align_n];
                for(int j = 0; j != iters; j++) {
                    SetVectorMask<float>(0, length[j]);
                    BlockReduceMax<float, false>(dstLocal, srcLocal, 1, MASK_PLACEHOLDER,
                        1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    srcLocal = dstLocal;
                }
                SetVectorMask<float>(0, length[iters]);
                WholeReduceMax<float, false>(dstLocal, srcLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            
            for(int k = 0; k != lines; k++) {
                float scale = -workLocal2(k*align_n);
                Adds(workLocal2[k*align_n], workLocal1[k*align_n], scale, n);
            }
            Exp(workLocal1, workLocal2, align_n*lines);
            
            SetMaskCount();
            for(int k = 0; k != lines; k++) {
                LocalTensor<float> workLocal = workLocal1[k*align_n];
                for(int j = 0; j != iters; j++) {
                    SetVectorMask<float>(0, length[j]);
                    BlockReduceSum<float, false>(workLocal, workLocal, 1, MASK_PLACEHOLDER,
                        1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                SetVectorMask<float>(0, length[iters]);
                WholeReduceSum<float, false>(workLocal, workLocal, 1, MASK_PLACEHOLDER,
                    1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            
            for(int k = 0; k != lines; k++) {
                Ln(workLocal1[k*align_n], workLocal1[k*align_n], 8);
            
                Adds(workLocal2[k*align_n], workLocal2[k*align_n], -workLocal1(k*align_n), n);
            }
            
            Cast(outLocal, workLocal2, RoundMode::CAST_RINT, lines*align_n);
            
            outQueue.EnQue(outLocal);
            outQueue.DeQue<bfloat16_t>();
            
            copyParamsOut.blockCount = lines;
            DataCopyPad(outGm[offset], outLocal, copyParamsOut);
            offset += n*lines;
            outQueue.FreeTensor(outLocal);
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
                
                DataCopyExtParams copyParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), static_cast<uint32_t>(8-(len+15)/16), 0};
                DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};

                DataCopyPad(inputLocal, inputGm[batch*m*n + index*128], copyParams, padParams);
                inQueue.EnQue(inputLocal);
                inputLocal = inQueue.DeQue<bfloat16_t>();

                LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
                Duplicate(newmax, -3.4028235e38f, 128);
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

                DataCopyExtParams copyoutParams{static_cast<uint16_t>(coltail), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>(8-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), 0};
                
                DataCopyPad(outGm[batch*m*n + index*128], outLocal, copyoutParams);
                outQueue.FreeTensor(outLocal);

                inQueue.FreeTensor(inputLocal);
            }
        } else {
            for(int i = start; i != end; i++) {
                int batch = i / rowiters;
                int index = i % rowiters;
                int len = index == (rowiters - 1) ? rowtail : 128;
                Duplicate(oldmax, -3.4028235e38f, 128);
                Duplicate(expsum, 0.0f, 128);
                for(int j = 0; j != coliters; j++) {
                    LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
                    int collen = j == (coliters - 1) ? coltail : 64;
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), static_cast<uint32_t>(8-(len+15)/16), 0};
                    DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, inputGm[batch*m*n + index*128 + j*64*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<bfloat16_t>();
                    
                    LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
                    Duplicate(newmax, -3.4028235e38f, 128);
                    Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, collen*128);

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

                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>(8-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), 0};

                    DataCopyPad(outGm[batch*m*n + index*128 + j*64*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);

                    inQueue.FreeTensor(inputLocal);
                    Copy(oldmax, newmax, 64, 2, { 1, 1, 8, 8 });
                }
                Ln(expsum, expsum, 128);
                Add(oldmax, oldmax, expsum, 128);
                Muls(oldmax, oldmax, -1.0f, 128);
                int32_t eventIDMTE3_MTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(eventIDMTE3_MTE2);
                WaitFlag<HardEvent::MTE3_MTE2>(eventIDMTE3_MTE2);
                for(int j = 0; j != coliters; j++) {
                    int collen = j == (coliters - 1) ? coltail : 64;
                    LocalTensor<bfloat16_t> inputLocal = inQueue.AllocTensor<bfloat16_t>();
                    DataCopyExtParams copyParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), static_cast<uint32_t>(8-(len+15)/16), 0};
                    DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};

                    DataCopyPad(inputLocal, outGm[batch*m*n + index*128 + j*64*n], copyParams, padParams);
                    inQueue.EnQue(inputLocal);
                    inputLocal = inQueue.DeQue<bfloat16_t>();
                    Cast(workLocal1, inputLocal, RoundMode::CAST_NONE, collen*128);
                    inQueue.FreeTensor(inputLocal);
                    Add(workLocal1, workLocal1, oldmax, 64, uint8_t(collen), {1, 1, 1, 16, 16, 0});
                    Add(workLocal1[64], workLocal1[64], oldmax[64], 64, uint8_t(collen), {1, 1, 1, 16, 16, 0});
                    
                    LocalTensor<bfloat16_t> outLocal = outQueue.AllocTensor<bfloat16_t>();
                    Cast(outLocal, workLocal1, RoundMode::CAST_RINT, collen*128);
                    outQueue.EnQue(outLocal);
                    outQueue.DeQue<bfloat16_t>();
                    
                    DataCopyExtParams copyoutParams{static_cast<uint16_t>(collen), static_cast<uint32_t>(len * sizeof(bfloat16_t)), static_cast<uint32_t>(8-(len+15)/16), static_cast<uint32_t>((n-len) * sizeof(bfloat16_t)), 0};

                    DataCopyPad(outGm[batch*m*n + index*128 + j*64*n], outLocal, copyoutParams);
                    outQueue.FreeTensor(outLocal);
                }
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