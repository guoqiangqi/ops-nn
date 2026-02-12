/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ada_layer_norm_grad_common.h
 * \brief
 */

#ifndef ADA_LAYER_NORM_GRAD_COMMON
#define ADA_LAYER_NORM_GRAD_COMMON

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "ada_layer_norm_grad_determinstic_compute.h"

namespace AdaLayerNormGrad {
using namespace AscendC;

constexpr int32_t COMMON_B32_BLOCK_SIZE = 8;
constexpr int32_t COMMON_B16_BLOCK_SIZE = 16;
constexpr int32_t COMMON_B32_REPEAT_SIZE = 64;
constexpr int32_t COMMON_CONSTANT_TWO = 2;
constexpr int32_t COMMON_CONSTANT_EIGHT = 8;
constexpr int32_t COMMON_CONSTANT_SIXTEEN = 16;
constexpr int32_t COMMON_MAX_REPEAT = 255;
constexpr int32_t COMMON_VC_MAX_REPEAT = 248;

template <typename T, typename U, bool isDeterministic>
class AdaLayerNormGradCommon {
public:
    __aicore__ inline AdaLayerNormGradCommon(){};
    __aicore__ inline void Init(
        GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR scale, GM_ADDR gamma, GM_ADDR beta, GM_ADDR pdX, GM_ADDR pdScale, GM_ADDR pdShift,
        GM_ADDR pdGamma, GM_ADDR pdBeta, GM_ADDR workspace, const AdaLayerNormGradTilingDataCommon* tilingData, TPipe& pipeIn)
    {
        // init gm inputs
        pipe = pipeIn;
        int64_t curRowsNum =
            (GetBlockIdx() != tilingData->blockNum - 1) ? tilingData->blockFormer : tilingData->blockTail;
        int64_t formerBlockLength = tilingData->blockFormer * tilingData->col;//计算内存偏移量
        int64_t curBlockLength = curRowsNum * tilingData->col;//当前内存位置
        int64_t wsLenPerBlock = tilingData->colAlignV * COMMON_CONSTANT_TWO;//workspace_per_block

        //分配四个参数的梯度GM空间
        pdGammaOutTensorGM.SetGlobalBuffer((__gm__ float*)pdGamma, tilingData->col);
        pdBetaOutTensorGM.SetGlobalBuffer((__gm__ float*)pdBeta, tilingData->col);
        //新增输出
        pdScaleOutTensorGM.SetGlobalBuffer((__gm__ float*)pdScale, tilingData->col);
        pdShiftOutTensorGM.SetGlobalBuffer((__gm__ float*)pdShift, tilingData->col);
        workspaceGMOri.SetGlobalBuffer((__gm__ float*)workspace, wsLenPerBlock * tilingData->blockNum);//每一个block需要两行用于存储pdbeta和pdgamma，全部block需要的存储元素总数blocknum*colAlignV*2

        if (GetBlockIdx() < tilingData->blockNum) {
            dyInTensorGM_.SetGlobalBuffer((__gm__ T*)dy + formerBlockLength * GetBlockIdx(), curBlockLength);
            xInTensorGM_.SetGlobalBuffer((__gm__ T*)x + formerBlockLength * GetBlockIdx(), curBlockLength);
            rstdInTensorGM_.SetGlobalBuffer((__gm__ float*)rstd + tilingData->blockFormer * GetBlockIdx(), curRowsNum);
            meanInTensorGM_.SetGlobalBuffer((__gm__ float*)mean + tilingData->blockFormer * GetBlockIdx(), curRowsNum);
            gammaInTensorGM_.SetGlobalBuffer((__gm__ U*)gamma, tilingData->col);
            //新增输入
            betaInTensorGM_.SetGlobalBuffer((__gm__ U*)beta, tilingData->col);
            scaleInTensorGM_.SetGlobalBuffer((__gm__ U*)scale, tilingData->col);
            

            // init gm outputs
            pdXOutTensorGM_.SetGlobalBuffer((__gm__ T*)pdX + formerBlockLength * GetBlockIdx(), curBlockLength);

            // init workspace
            workspaceGM.SetGlobalBuffer((__gm__ float*)workspace + wsLenPerBlock * GetBlockIdx(), wsLenPerBlock);//每个block需要的结果存储大小和指针偏移
            // clear pdGamma/pdBeta outputs
            if constexpr (!isDeterministic) {
                if (GetBlockIdx() == 0) {
                    InitOutput<float>(pdGammaOutTensorGM, tilingData->col, 0.0);
                    InitOutput<float>(pdBetaOutTensorGM, tilingData->col, 0.0);
                    InitOutput<float>(pdScaleOutTensorGM, tilingData->col, 0.0);
                    InitOutput<float>(pdShiftOutTensorGM, tilingData->col, 0.0);
                }
                CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
            }
            PipeBarrier<PIPE_ALL>();

            pipe.InitBuffer(queue0_, 1, tilingData->wholeBufferBytes);
            pipe.InitBuffer(queue1_, 1, tilingData->wholeBufferBytes);
            pipe.InitBuffer(queue2_, 1, tilingData->lastRBufferBytes);
            pipe.InitBuffer(queue3_, 1, tilingData->nlastRBufferBytes);
            pipe.InitBuffer(queue4_, 1, tilingData->nlastRBufferBytes);
            pipe.InitBuffer(queue5_, 1, tilingData->wholeBufferBytes);
            pipe.InitBuffer(queue6_, 1, tilingData->nlastRBufferBytes);
            pipe.InitBuffer(queue7_, 1, tilingData->nlastRBufferBytes);
            pipe.InitBuffer(queue8_, 1, tilingData->nlastRBufferBytes);
            pipe.InitBuffer(queue9_, 1, tilingData->nlastRBufferBytes);
            pipe.InitBuffer(tmpTensor0_, tilingData->wholeBufferBytes);
            pipe.InitBuffer(tmpTensor1_, tilingData->lastBrcbBufferBytes);

            // init attrs
            coff_ = static_cast<float>(1.0) / static_cast<float>(tilingData->col);
        } else if (!isDeterministic) {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
        }
        printf("Value_dy: %f\n", dyInTensorGM_.GetValue(0));
        printf("Value_x: %f\n", xInTensorGM_.GetValue(0));
        printf("Value_mean: %f\n", meanInTensorGM_.GetValue(0));
        printf("Value_rstd: %f\n", rstdInTensorGM_.GetValue(0));
        printf("Value_scale: %f\n", scaleInTensorGM_.GetValue(0));
        printf("Value_gamma: %f\n", gammaInTensorGM_.GetValue(0));
        printf("Value_beta: %f\n", betaInTensorGM_.GetValue(0));
    }

    __aicore__ inline void Process(const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        if (GetBlockIdx() < tilingData->blockNum) {
            int64_t ubLoopCount = (GetBlockIdx() == tilingData->blockNum - 1) ? tilingData->ubLoopOfTailBlock :
                                                                                tilingData->ubLoopOfFormerBlock;//UB循环次数
            int64_t tailRowsNum = (GetBlockIdx() == tilingData->blockNum - 1) ? tilingData->ubTailOfTailBlock :
                                                                                tilingData->ubTailOfFormerBlock;//最后一次循环行数（尾部行数）
            // pre process
            CopyInPhase0(tilingData);
            ComputePhase0(tilingData);
            for (int64_t i = 0; i < ubLoopCount - 1; i++) { //前n-1次循环
                CopyInPhase1(i, tilingData->ubFormer, tilingData);
                ComputePhase1(i, tilingData->ubFormer, tilingData);
                CopyInPhase2(i, tilingData->ubFormer, tilingData);
                ComputePhase2(i, tilingData->ubFormer, tilingData);
                CopyInPhase3(i, tilingData->ubFormer, tilingData);
                ComputePhase3(i, tilingData->ubFormer, tilingData);
                CopyInPhase4(i, tilingData->ubFormer, tilingData);
                ComputePhase4(i, tilingData->ubFormer, tilingData);
                CopyOutPhase0(i, tilingData->ubFormer, tilingData);
                CopyOutPhase1(tilingData);
            }
            //尾部循环
            CopyInPhase1(ubLoopCount - 1, tailRowsNum, tilingData);
            ComputePhase1(ubLoopCount - 1, tailRowsNum, tilingData);
            CopyInPhase2(ubLoopCount - 1, tailRowsNum, tilingData);
            ComputePhase2(ubLoopCount - 1, tailRowsNum, tilingData);
            CopyInPhase3(ubLoopCount - 1, tailRowsNum, tilingData);
            ComputePhase3(ubLoopCount - 1, tailRowsNum, tilingData);
            CopyInPhase4(ubLoopCount - 1, tailRowsNum, tilingData);
            ComputePhase4(ubLoopCount - 1, tailRowsNum, tilingData);
            CopyOutPhase0(ubLoopCount - 1, tailRowsNum, tilingData);
            CopyOutPhase1(tilingData);
            queue4_.FreeTensor(buffer4_);
        }
        // post process
        if constexpr (isDeterministic) {
            CopyOutPhase1Deterministic(tilingData);
        } else if (GetBlockIdx() < tilingData->blockNum) {
            CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
            CopyOutPhase2(tilingData);
        } else {
            CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
        }
    }

private:
    __aicore__ inline void CopyInPhase0(const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // copy_in scale to buffer4_
        buffer4_ = queue4_.AllocTensor<float>();
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = tilingData->col * sizeof(U);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;//stride：数据块间隔
        if constexpr (IsSameType<U, float>::value) {
            DataCopyPad(buffer4_.ReinterpretCast<U>(), scaleInTensorGM_, intriParams, padParams);
        } else {
            DataCopyPad(buffer4_.ReinterpretCast<U>()[tilingData->colAlignM], scaleInTensorGM_, intriParams, padParams);
        }
        queue4_.EnQue(buffer4_);
    }

    __aicore__ inline void ComputePhase0(const AdaLayerNormGradTilingDataCommon* tilingData)//深精度对齐
    {
        // cast scale to buffer4_
        buffer4_ = queue4_.DeQue<float>();
        if constexpr (!IsSameType<U, float>::value) {
            Cast(
                buffer4_, buffer4_.ReinterpretCast<U>()[tilingData->colAlignM], RoundMode::CAST_NONE,
                tilingData->colAlignV);//精度转换，转为计算时所需类型
            PipeBarrier<PIPE_V>();//阻塞相同流水，PIPE_V为流水类别
        }
        // set reduce init value
        buffer3_ = queue3_.AllocTensor<float>();
        Duplicate(buffer3_, static_cast<float>(1.0), tilingData->colAlignV);
        buffer6_ = queue6_.AllocTensor<float>();
        Duplicate(buffer6_, static_cast<float>(0.0), tilingData->colAlignV);
        buffer7_ = queue7_.AllocTensor<float>();
        Duplicate(buffer7_, static_cast<float>(0.0), tilingData->colAlignV);
        buffer8_ = queue8_.AllocTensor<float>();
        Duplicate(buffer8_, static_cast<float>(0.0), tilingData->colAlignV);
        buffer9_ = queue9_.AllocTensor<float>();
        Duplicate(buffer9_, static_cast<float>(0.0), tilingData->colAlignV);//填充操作，将前colAlignV个数填充为0.0
        PipeBarrier<PIPE_V>();

        Add(buffer4_, buffer3_, buffer4_, tilingData->colAlignV);//1+scale
        PipeBarrier<PIPE_V>();

        //copy_in gamma in buffer3_
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = tilingData->col * sizeof(U);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;//stride：数据块间隔
        if constexpr (IsSameType<U, float>::value) {
            DataCopyPad(buffer3_.ReinterpretCast<U>(), gammaInTensorGM_, intriParams, padParams);
        } else {
            DataCopyPad(buffer3_.ReinterpretCast<U>()[tilingData->colAlignM], gammaInTensorGM_, intriParams, padParams);
        }

        // cast gamma to buffer3_
        if constexpr (!IsSameType<U, float>::value) {
            Cast(
                buffer3_, buffer3_.ReinterpretCast<U>()[tilingData->colAlignM], RoundMode::CAST_NONE,
                tilingData->colAlignV);//精度转换，转为计算时所需类型
            PipeBarrier<PIPE_V>();//阻塞相同流水，PIPE_V为流水类别
        }
        buffer10_ = tmpTensor0_.Get<float>();
        buffer11_ = tmpTensor1_.Get<float>();
    }

    __aicore__ inline void CopyInPhase1(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // copy_in dy to buffer1_
        buffer1_ = queue1_.AllocTensor<float>();//分配UB缓冲
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        if (likely(tilingData->colAlignV == tilingData->col)) {
            intriParams.blockCount = 1;
            intriParams.blockLen = curRowsNum * tilingData->col * sizeof(T);//无需对齐时，一个连续块，直接算块总大小
        } else {
            intriParams.blockCount = curRowsNum;//当前需处理行数
            intriParams.blockLen = tilingData->col * sizeof(T);//当前列的大小
            padParams.isPad = true;//需要填充
            padParams.rightPadding = tilingData->colAlignM - tilingData->col;//选择右填充，填充元素个数为（基准对齐数-实际列数）
        }
        intriParams.srcStride = 0;//连续
        intriParams.dstStride = 0;
        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(
                buffer1_.ReinterpretCast<T>(), dyInTensorGM_[tilingData->ubFormer * tilingData->col * outerIdx],
                intriParams, padParams);//为float时，直接计算src偏移后进行copy
        } else {
            DataCopyPad(
                buffer1_.ReinterpretCast<T>()[tilingData->wholeBufferElemNums],
                dyInTensorGM_[tilingData->ubFormer * tilingData->col * outerIdx], intriParams, padParams);
        }//不为float时，dst计算偏移colAlignM*ubFormer，因为为FB16或者half时，元素数量为float的两倍，所以偏移数量为float时的数量

        queue1_.EnQue(buffer1_);//入列
    }

    __aicore__ inline void ComputePhase1(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // reduce0 = reduce dy to tensor7
        buffer1_ = queue1_.DeQue<float>();
        if constexpr (!IsSameType<T, float>::value) {
            CastToFloat(buffer1_, buffer10_, curRowsNum, tilingData);//若数据不为float时，需对齐计算精度为深精度
        }
        PipeBarrier<PIPE_V>();//阻塞PIPE_V类别流水，等待精度对齐
        NlastReduceSum(buffer7_, buffer1_, curRowsNum, tilingData);//reduce dy to buffer7
        PipeBarrier<PIPE_V>();
        Mul(buffer8_, buffer4_, buffer7_, tilingData->colAlignV);//pdbeta
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInPhase2(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // copy_in mean to buffer2_
        buffer2_ = queue2_.AllocTensor<float>();
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curRowsNum * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        DataCopyPad(buffer2_, meanInTensorGM_[tilingData->ubFormer * outerIdx], intriParams, padParams);
        queue2_.EnQue(buffer2_);
    }

    __aicore__ inline void ComputePhase2(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // block_broadcast_2 mean to buffer11_
        buffer2_ = queue2_.DeQue<float>();
        BlockBroadcast<float>(buffer11_, buffer2_, curRowsNum);//用Brcb进行广播（每次取八个数，填充到结果张量的8个datablock中）
        
        queue2_.FreeTensor(buffer2_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInPhase3(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // copy_in x to buffer0_
        buffer0_ = queue0_.AllocTensor<float>();
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        if (likely(tilingData->colAlignV == tilingData->col)) {
            intriParams.blockCount = 1;//列数对齐，一次性拷贝
            intriParams.blockLen = curRowsNum * tilingData->col * sizeof(T);
        } else {
            intriParams.blockCount = curRowsNum;//列数未对齐，每行单独拷贝
            intriParams.blockLen = tilingData->col * sizeof(T);
            padParams.isPad = true;//需要填充
            padParams.rightPadding = tilingData->colAlignM - tilingData->col;
        }
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(
                buffer0_.ReinterpretCast<T>(), xInTensorGM_[tilingData->ubFormer * tilingData->col * outerIdx],
                intriParams, padParams);
        } else {
            DataCopyPad(
                buffer0_.ReinterpretCast<T>()[tilingData->wholeBufferElemNums],
                xInTensorGM_[tilingData->ubFormer * tilingData->col * outerIdx], intriParams, padParams);
        }
        queue0_.EnQue(buffer0_);
    }

    __aicore__ inline void ComputePhase3(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        buffer0_ = queue0_.DeQue<float>();
        // sub_0 = x - block_broadcast_2 to buffer0_
        if constexpr (!IsSameType<T, float>::value) {
            CastToFloat(buffer0_, buffer10_, curRowsNum, tilingData);
        }
        PipeBarrier<PIPE_V>();

        BinElemWithInlinedLastBrcFP32(buffer0_, buffer0_, buffer11_, curRowsNum, tilingData, Sub);//x-μ
        PipeBarrier<PIPE_V>();
        printf("Value_buffer0: %f\n", buffer0_.GetValue(0));
        printf("Value_buffer11: %f\n", buffer11_.GetValue(0));
    }

    __aicore__ inline void CopyInPhase4(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // copy_in rstd to buffer3_
        buffer2_ = queue2_.AllocTensor<float>();
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curRowsNum * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        DataCopyPad(buffer2_, rstdInTensorGM_[tilingData->ubFormer * outerIdx], intriParams, padParams);
        queue2_.EnQue(buffer2_);//将rstd入queue2
    }

    __aicore__ inline void ComputePhase4(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // block_broadcast_1 rstd to buffer11_ 
        buffer2_ = queue2_.DeQue<float>();//rstd到buffer2
        BlockBroadcast<float>(buffer11_, buffer2_, curRowsNum);//rstd广播到curRowsNum行
        PipeBarrier<PIPE_V>();//阻塞流水
        // mul_1 = sub_0 * block_broadcast_1 to buffer0_
        BinElemWithInlinedLastBrcFP32(buffer0_, buffer0_, buffer11_, curRowsNum, tilingData, Mul);//(x-mean)*rstd
        PipeBarrier<PIPE_V>();
        printf("Value_buffer0: %f\n", buffer0_.GetValue(0));
        //(x-mean)*rstd*dy
        buffer5_ = queue5_.AllocTensor<float>();
        Mul(buffer5_, buffer0_, buffer1_, curRowsNum * tilingData->colAlignV);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer5: %f\n", buffer5_.GetValue(0));
        //Σ(x-mean)*rstd*dy
        NlastReduceSum(buffer9_, buffer5_, curRowsNum, tilingData);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer9: %f\n", buffer9_.GetValue(0));
        //pdgamma = (1+scale)*Σ(x-mean)*rstd*dy to buffer9
        Mul(buffer9_, buffer9_, buffer4_, tilingData->colAlignV);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer9: %f\n", buffer9_.GetValue(0));
        //(x-mean)*rstd*gamma to buffer10_
        BinElemWithInlinedNLastBrcFP32(buffer10_, buffer0_, buffer3_, curRowsNum, tilingData, Mul);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer3: %f\n", buffer3_.GetValue(0));
        printf("Value_buffer10: %f\n", buffer10_.GetValue(0));
        //dy*gamma
        BinElemWithInlinedNLastBrcFP32(buffer5_, buffer1_, buffer3_, curRowsNum, tilingData, Mul);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer5: %f\n", buffer5_.GetValue(0));
        //copy_beta to buffer3_
        CopyInPhase5(outerIdx, curRowsNum, tilingData);
        printf("Value_buffer3: %f\n", buffer3_.GetValue(0));
        //(x-mean)*rstd*gamma+beta
        BinElemWithInlinedNLastBrcFP32(buffer10_, buffer10_, buffer3_, curRowsNum, tilingData, Add);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer10: %f\n", buffer10_.GetValue(0));
        //((x-mean)*rstd*gamma+beta)*dy to buffer10_
        Mul(buffer10_, buffer10_, buffer1_, curRowsNum * tilingData->colAlignV);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer10: %f\n", buffer10_.GetValue(0));
        //pdscale = Σ((x-mean)*rstd*gamma+beta)*dy(行规约) to buffer6_
        NlastReduceSum(buffer6_, buffer10_, curRowsNum, tilingData);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer6: %f\n", buffer6_.GetValue(0));
        //Σdy*gamma to buffer2_
        LastReduceSum(buffer2_, buffer5_, buffer10_, curRowsNum, tilingData);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer2: %f\n", buffer2_.GetValue(0));
        //1/N*Σdy*gamma to buffer2_
        Muls(buffer2_, buffer2_, coff_, curRowsNum);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer2: %f\n", buffer2_.GetValue(0));
        //dy*gamma*(1+scale) to buffer5_
        BinElemWithInlinedNLastBrcFP32(buffer5_, buffer5_, buffer4_, curRowsNum, tilingData, Mul);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer5: %f\n", buffer5_.GetValue(0));
        // buffer5 * buffer0 = dy*gamma*(1+scale)*(x-mean)*rstd to buffer1_
        Mul(buffer1_, buffer5_, buffer0_, curRowsNum * tilingData->colAlignV);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer1: %f\n", buffer1_.GetValue(0));
        //block_broadcast 1/N*Σdy*gamma to buffer10
        BlockBroadcast<float>(buffer10_, buffer2_, curRowsNum);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer10: %f\n", buffer10_.GetValue(0));
        //buffer5 - buffer10 = dy*gamma*(1+scale)-1/N*Σdy*gamma to buffer5
        BinElemWithInlinedLastBrcFP32(buffer5_, buffer5_, buffer10_, curRowsNum, tilingData, Sub);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer5: %f\n", buffer5_.GetValue(0));
        //Σdy*gamma*(1+scale)*(x-mean)*rstd(列规约) to buffer2_ and use buffer10_ as tmpBuffer
        LastReduceSum(buffer2_, buffer1_, buffer10_, curRowsNum, tilingData);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer2: %f\n", buffer2_.GetValue(0));
        // 1/N*Σdy*gamma*(1+scale)*(x-mean)*rstd
        Muls(buffer2_, buffer2_, coff_, curRowsNum);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer2: %f\n", buffer2_.GetValue(0));
        //broadcast 1/N*Σdy*gamma*(1+scale)*(x-mean)*rstd to buffer10
        BlockBroadcast<float>(buffer10_, buffer2_, curRowsNum);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer10: %f\n", buffer10_.GetValue(0));
        //(x-mean)*rstd*1/N*Σdy*gamma*(1+scale)*(x-mean)*rstd to buffer0
        BinElemWithInlinedLastBrcFP32(buffer0_, buffer0_, buffer10_,curRowsNum, tilingData, Mul);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer0: %f\n", buffer0_.GetValue(0));
        //buffer5 - buffer0 = dy*gamma*(1+scale)-1/N*Σdy*gamma-(x-mean)*rstd*1/N*Σdy*gamma*(1+scale)*(x-mean)*rstd to buffer5
        Sub(buffer5_, buffer5_, buffer0_, curRowsNum * tilingData->colAlignV);
        PipeBarrier<PIPE_V>();
        printf("Value_buffer5: %f\n", buffer5_.GetValue(0));
        BinElemWithInlinedLastBrcFP32(buffer5_, buffer5_, buffer11_, curRowsNum, tilingData, Mul);
        printf("Value_buffer5: %f\n", buffer5_.GetValue(0));
        // cast mul_10
        if constexpr (!IsSameType<T, float>::value) {
            PipeBarrier<PIPE_V>();
            CastToB16(buffer5_, buffer10_, curRowsNum, tilingData);
        }
        queue5_.EnQue(buffer5_);
    }

    __aicore__ inline void CopyInPhase5(const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData )
    {
        // copy_in beta to buffer4_
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = tilingData->col * sizeof(U);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;//stride：数据块间隔
        if constexpr (IsSameType<U, float>::value) {
            DataCopyPad(buffer3_.ReinterpretCast<U>(), betaInTensorGM_, intriParams, padParams);
        } else {
            DataCopyPad(buffer3_.ReinterpretCast<U>()[tilingData->colAlignM], betaInTensorGM_, intriParams, padParams);
        }

        if constexpr (!IsSameType<U, float>::value) {
            Cast(
                buffer3_, buffer3_.ReinterpretCast<U>()[tilingData->colAlignM], RoundMode::CAST_NONE,
                tilingData->colAlignV);//精度转换，转为计算时所需类型
            PipeBarrier<PIPE_V>();//阻塞相同流水，PIPE_V为流水类别
        }

    }


    __aicore__ inline void CopyOutPhase0(
        const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        // copy_out mul_10 from buffer5_ to pdX
        buffer5_ = queue5_.DeQue<float>();
        DataCopyParams intriParams;
        if (likely(tilingData->colAlignV == tilingData->col)) {
            intriParams.blockCount = 1;
            intriParams.blockLen = curRowsNum * tilingData->col * sizeof(T);
        } else {
            intriParams.blockCount = curRowsNum;
            intriParams.blockLen = tilingData->col * sizeof(T);
        }
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        DataCopyPad(
            pdXOutTensorGM_[tilingData->ubFormer * tilingData->col * outerIdx], buffer5_.ReinterpretCast<T>(),
            intriParams);
        queue5_.FreeTensor(buffer5_);
    }

    __aicore__ inline void CopyOutPhase1(const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = tilingData->col * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        SetAtomicAdd<float>();
        // copy_out reduce_0 from buffer6_ to pdScale and do atomic
        queue6_.EnQue(buffer6_);
        buffer6_ = queue6_.DeQue<float>();
        DataCopyPad(pdScaleOutTensorGM, buffer6_, intriParams);
        queue6_.FreeTensor(buffer6_);
        // copy_out reduce_1 from buffer7_ to pdShift and do atomic
        queue7_.EnQue(buffer7_);
        buffer7_ = queue7_.DeQue<float>();
        DataCopyPad(pdShiftOutTensorGM, buffer7_, intriParams);
        queue7_.FreeTensor(buffer7_);
        SetAtomicNone(); 
    }


    __aicore__ inline void CopyOutPhase2(const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = tilingData->col * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        SetAtomicAdd<float>();
        // copy_out reduce_0 from buffer8_ to pdBeta and do atomic
        queue8_.EnQue(buffer8_);
        buffer8_ = queue8_.DeQue<float>();
        DataCopyPad(pdBetaOutTensorGM, buffer8_, intriParams);
        queue8_.FreeTensor(buffer8_);
        // copy_out reduce_1 from buffer9_ to pdGamma and do atomic
        queue9_.EnQue(buffer9_);
        buffer9_ = queue9_.DeQue<float>();
        DataCopyPad(pdGammaOutTensorGM, buffer9_, intriParams);
        queue9_.FreeTensor(buffer9_);
        SetAtomicNone();
    }

    __aicore__ inline void CopyOutPhase1Deterministic(const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        if (GetBlockIdx() < tilingData->blockNum) {
            DataCopyParams intriParams;
            intriParams.blockCount = 1;
            intriParams.blockLen = tilingData->colAlignV * sizeof(float);
            intriParams.srcStride = 0;
            intriParams.dstStride = 0;
            queue8_.EnQue(buffer8_);
            buffer8_ = queue8_.DeQue<float>();
            DataCopyPad(workspaceGM[tilingData->colAlignV], buffer8_, intriParams);
            queue8_.FreeTensor(buffer8_);
            queue9_.EnQue(buffer9_);
            buffer9_ = queue9_.DeQue<float>();
            DataCopyPad(workspaceGM, buffer9_, intriParams);
            queue9_.FreeTensor(buffer9_);
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Reset();
        SyncAll();
        AdaLayerNormGradDeterminsticCompute op;
        op.initBuffer(pipe, pdGammaOutTensorGM, pdBetaOutTensorGM, workspaceGMOri, COMMON_CONSTANT_TWO);
        op.FinalProcessDeterministic(tilingData->colAlignV, tilingData->blockNum, tilingData->col);
    }

    __aicore__ inline void CastToFloat(
        const LocalTensor<float>& buffer, const LocalTensor<float>& tmpBuffer, const int64_t curRowsNum,
        const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        if (tilingData->colAlignM == tilingData->colAlignV || tilingData->colAlignV == tilingData->col) {
            Cast(
                buffer, buffer.ReinterpretCast<T>()[tilingData->wholeBufferElemNums], RoundMode::CAST_NONE,
                curRowsNum * tilingData->colAlignV);
        } else {
            DataCopyParams copyIntriParams;
            copyIntriParams.blockCount = 1;
            copyIntriParams.blockLen = curRowsNum * tilingData->colAlignM / COMMON_CONSTANT_SIXTEEN;
            copyIntriParams.srcStride = 0;
            copyIntriParams.dstStride = 0;
            DataCopy(
                tmpBuffer.ReinterpretCast<T>(), buffer.ReinterpretCast<T>()[tilingData->wholeBufferElemNums],
                copyIntriParams);
            PipeBarrier<PIPE_V>();
            int64_t formerColLoops = tilingData->colAlignV / COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = tilingData->colAlignV - formerColLoops * COMMON_B32_REPEAT_SIZE;
            int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;
            UnaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.srcBlkStride = 1;
            intriParams.dstRepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
            intriParams.srcRepStride = tilingData->colAlignM / COMMON_CONSTANT_SIXTEEN;
            for (int64_t i = 0; i < repeatLoops; i++) {
                int64_t srcRepeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignM;
                int64_t dstRepeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignV;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer[dstRepeatOffset + colOffset],
                        tmpBuffer.ReinterpretCast<T>()[srcRepeatOffset + colOffset], RoundMode::CAST_NONE,
                        COMMON_B32_REPEAT_SIZE, COMMON_MAX_REPEAT, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer[dstRepeatOffset + colOffset],
                        tmpBuffer.ReinterpretCast<T>()[srcRepeatOffset + colOffset], RoundMode::CAST_NONE, remainderCol,
                        COMMON_MAX_REPEAT, intriParams);
                }
            }
            if (likely(remainderRepeat != 0)) {
                int64_t srcRepeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignM;
                int64_t dstRepeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignV;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer[dstRepeatOffset + colOffset],
                        tmpBuffer.ReinterpretCast<T>()[srcRepeatOffset + colOffset], RoundMode::CAST_NONE,
                        COMMON_B32_REPEAT_SIZE, remainderRepeat, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer[dstRepeatOffset + colOffset],
                        tmpBuffer.ReinterpretCast<T>()[srcRepeatOffset + colOffset], RoundMode::CAST_NONE, remainderCol,
                        remainderRepeat, intriParams);
                }
            }
        }
    }

    __aicore__ inline void CastToB16(
        const LocalTensor<float>& buffer, const LocalTensor<float>& tmpBuffer, const int64_t curRowsNum,
        const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        RoundMode b16RoundMode = IsSameType<T, bfloat16_t>::value ? RoundMode::CAST_ROUND : RoundMode::CAST_NONE;
        if (tilingData->colAlignM == tilingData->colAlignV || tilingData->colAlignV == tilingData->col) {
            Cast(buffer.ReinterpretCast<T>(), buffer, b16RoundMode, curRowsNum * tilingData->colAlignV);
        } else {
            DataCopyParams copyIntriParams;
            copyIntriParams.blockCount = 1;
            copyIntriParams.blockLen = curRowsNum * tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
            copyIntriParams.srcStride = 0;
            copyIntriParams.dstStride = 0;
            DataCopy(tmpBuffer, buffer, copyIntriParams);
            PipeBarrier<PIPE_V>();
            int64_t formerColLoops = tilingData->colAlignV / COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = tilingData->colAlignV - formerColLoops * COMMON_B32_REPEAT_SIZE;
            int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;
            UnaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.srcBlkStride = 1;
            intriParams.dstRepStride = tilingData->colAlignM / COMMON_CONSTANT_SIXTEEN;
            intriParams.srcRepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
            for (int64_t i = 0; i < repeatLoops; i++) {
                int64_t srcRepeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignV;
                int64_t dstRepeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignM;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer.ReinterpretCast<T>()[dstRepeatOffset + colOffset],
                        tmpBuffer[srcRepeatOffset + colOffset], b16RoundMode, COMMON_B32_REPEAT_SIZE, COMMON_MAX_REPEAT,
                        intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer.ReinterpretCast<T>()[dstRepeatOffset + colOffset],
                        tmpBuffer[srcRepeatOffset + colOffset], b16RoundMode, remainderCol, COMMON_MAX_REPEAT,
                        intriParams);
                }
            }
            if (likely(remainderRepeat != 0)) {
                int64_t srcRepeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignV;
                int64_t dstRepeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignM;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer.ReinterpretCast<T>()[dstRepeatOffset + colOffset],
                        tmpBuffer[srcRepeatOffset + colOffset], b16RoundMode, COMMON_B32_REPEAT_SIZE, remainderRepeat,
                        intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                    Cast(
                        buffer.ReinterpretCast<T>()[dstRepeatOffset + colOffset],
                        tmpBuffer[srcRepeatOffset + colOffset], b16RoundMode, remainderCol, remainderRepeat,
                        intriParams);
                }
            }
        }
    }

    template <typename dType>
    __aicore__ inline void BlockBroadcast(
        const LocalTensor<dType>& dst, const LocalTensor<dType>& src, const int64_t curRowsNum)
    {
        // repeat must less than 255
        Brcb(dst, src, (curRowsNum + COMMON_CONSTANT_EIGHT - 1) / COMMON_CONSTANT_EIGHT, {1, COMMON_CONSTANT_EIGHT});
    }

    __aicore__ inline void BinElemWithInlinedLastBrcFP32(//行操作
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&))
    {
        // src1 need to do inline broadcast
        int64_t formerColLoops = tilingData->colAlignV / COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = tilingData->colAlignV - formerColLoops * COMMON_B32_REPEAT_SIZE;
        int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;
        int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;
        BinaryRepeatParams intriParams;
        intriParams.dstBlkStride = 1;
        intriParams.src0BlkStride = 1;
        intriParams.src1BlkStride = 0;//8个块重叠（将一个块广播为8个块（64个数）用于计算）  用于rstd和mean时，一个块存某一行的均值或方差倒数
        intriParams.dstRepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;//每次跳一行
        intriParams.src0RepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
        intriParams.src1RepStride = 1;
        for (int64_t i = 0; i < repeatLoops; i++) {
            int64_t repeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignV;
            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                func(
                    dst[repeatOffset + colOffset], src0[repeatOffset + colOffset],
                    src1[i * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], COMMON_B32_REPEAT_SIZE, COMMON_MAX_REPEAT,
                    intriParams);
            }
            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                func(
                    dst[repeatOffset + colOffset], src0[repeatOffset + colOffset],
                    src1[i * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], remainderCol, COMMON_MAX_REPEAT, intriParams);
            }
        }
        if (likely(remainderRepeat != 0)) {
            int64_t repeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignV;
            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                func(
                    dst[repeatOffset + colOffset], src0[repeatOffset + colOffset],
                    src1[repeatLoops * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], COMMON_B32_REPEAT_SIZE,
                    remainderRepeat, intriParams);
            }
            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                func(
                    dst[repeatOffset + colOffset], src0[repeatOffset + colOffset],
                    src1[repeatLoops * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], remainderCol, remainderRepeat,
                    intriParams);
            }
        }
    }

    __aicore__ inline void BinElemWithInlinedNLastBrcFP32(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&))
    {
        // src1 need to do inline broadcast
        int64_t formerColLoops = tilingData->colAlignV / COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = tilingData->colAlignV - formerColLoops * COMMON_B32_REPEAT_SIZE;
        int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;
        int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;
        BinaryRepeatParams intriParams;
        intriParams.dstBlkStride = 1;
        intriParams.src0BlkStride = 1;
        intriParams.src1BlkStride = 1;
        intriParams.dstRepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
        intriParams.src0RepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
        intriParams.src1RepStride = 0;
        for (int64_t i = 0; i < repeatLoops; i++) {
            int64_t repeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignV;
            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                func(dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset],
                    COMMON_B32_REPEAT_SIZE, COMMON_MAX_REPEAT, intriParams);
            }
            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                func(dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset], remainderCol,
                    COMMON_MAX_REPEAT, intriParams);
            }
        }
        if (likely(remainderRepeat != 0)) {
            int64_t repeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignV;
            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                func(dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset],
                    COMMON_B32_REPEAT_SIZE, remainderRepeat, intriParams);
            }
            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                func(dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset], remainderCol,
                    remainderRepeat, intriParams);
            }
        }
    }

    __aicore__ inline void NlastReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const int64_t curRowsNum,
        const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        //将2D矩阵按行归约，结果累加到1D向量dst[colAlignV]
        int64_t formerColLoops = tilingData->colAlignV / COMMON_B32_REPEAT_SIZE;//一次最多处理64个元素、按64列分块
        int64_t remainderCol = tilingData->colAlignV - formerColLoops * COMMON_B32_REPEAT_SIZE;//除64余数
        int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;//重复计算loop，一次最大重复255，一个周期执行一次计算，但一个操作的重复执行最多支持255次，超过需要重新计数（最多累计进行此操作255）
        int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;//除255余数
        BinaryRepeatParams intriParams;
        intriParams.dstBlkStride = 1;
        intriParams.src0BlkStride = 1;
        intriParams.src1BlkStride = 1;
        intriParams.dstRepStride = 0;
        intriParams.src0RepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
        intriParams.src1RepStride = 0;
        for (int64_t i = 0; i < repeatLoops; i++) {
            int64_t repeatOffset = i * COMMON_MAX_REPEAT * tilingData->colAlignV;//repeat之间的下标偏移量，一个完整repeat涉及元素255*colAlignV
            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;//每次计算64个元素，即每次输入64个元素，每次计算之间的下标偏移量为64
                Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], COMMON_B32_REPEAT_SIZE,
                    COMMON_MAX_REPEAT, intriParams);
            }
            if (likely(remainderCol != 0)) {//计算列的剩余
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], remainderCol, COMMON_MAX_REPEAT,
                    intriParams);
            }
            PipeBarrier<PIPE_V>();
        }
        if (likely(remainderRepeat != 0)) {//计算行的剩余
            int64_t repeatOffset = repeatLoops * COMMON_MAX_REPEAT * tilingData->colAlignV;
            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], COMMON_B32_REPEAT_SIZE,
                    remainderRepeat, intriParams);
            }
            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], remainderCol, remainderRepeat,
                    intriParams);
            }
        }
    }

    __aicore__ inline void LastReduceSum(//列归约，沿行求和
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const LocalTensor<float>& tmp,
        const int64_t curRowsNum, const AdaLayerNormGradTilingDataCommon* tilingData)
    {
        if (tilingData->colAlignV <= COMMON_B32_REPEAT_SIZE) {
            // curRowsNum may larger than 255
            int64_t repeatLoops = curRowsNum / COMMON_VC_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_VC_MAX_REPEAT;
            for (int64_t i = 0; i < repeatLoops; i++) {
                WholeReduceSum(
                    dst[i * COMMON_VC_MAX_REPEAT], src[i * COMMON_VC_MAX_REPEAT * tilingData->colAlignV],
                    tilingData->colAlignV, COMMON_VC_MAX_REPEAT, 1, 1, tilingData->colAlignV / COMMON_CONSTANT_EIGHT);
            }
            if (likely(remainderRepeat != 0)) {
                WholeReduceSum(
                    dst[repeatLoops * COMMON_VC_MAX_REPEAT],
                    src[repeatLoops * COMMON_VC_MAX_REPEAT * tilingData->colAlignV], tilingData->colAlignV,
                    remainderRepeat, 1, 1, tilingData->colAlignV / COMMON_CONSTANT_EIGHT);
            }
        } else {
            // curRowsNum must less than 255
            DataCopyParams copyIntriParams;
            copyIntriParams.blockCount = curRowsNum;
            copyIntriParams.blockLen = COMMON_CONSTANT_EIGHT;
            copyIntriParams.srcStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT - COMMON_CONSTANT_EIGHT;
            copyIntriParams.dstStride = 0;
            // copy first REPEAT_B32_SIZE elements of each row
            DataCopy(tmp, src, copyIntriParams);
            PipeBarrier<PIPE_V>();
            int64_t formerColLoops = tilingData->colAlignV / COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = tilingData->colAlignV - formerColLoops * COMMON_B32_REPEAT_SIZE;
            BinaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.src0BlkStride = 1;
            intriParams.src1BlkStride = 1;
            intriParams.dstRepStride = COMMON_CONSTANT_EIGHT;
            intriParams.src0RepStride = COMMON_CONSTANT_EIGHT;
            intriParams.src1RepStride = tilingData->colAlignV / COMMON_CONSTANT_EIGHT;
            for (int64_t i = 1; i < formerColLoops; i++) {//i从1开始，避开copy时候tmp已存储src的前八个块数据
                Add(tmp, tmp, src[i * COMMON_B32_REPEAT_SIZE], COMMON_B32_REPEAT_SIZE, curRowsNum, intriParams);//每次计算8个块（64个元素）长度的和，迭代次数：当前行数
                PipeBarrier<PIPE_V>();
            }
            if (likely(remainderCol != 0)) {
                Add(tmp, tmp, src[formerColLoops * COMMON_B32_REPEAT_SIZE], remainderCol, curRowsNum, intriParams);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, tmp, COMMON_B32_REPEAT_SIZE, curRowsNum, 1, 1, COMMON_CONSTANT_EIGHT);
        }
    }

private:
    TPipe pipe;
    constexpr static uint16_t SYNC_AIV_ONLY_ALL = 14;

    TQue<QuePosition::VECIN, 1> queue0_;
    TQue<QuePosition::VECIN, 1> queue1_;
    TQue<QuePosition::VECIN, 1> queue2_;
    TQue<QuePosition::VECIN, 1> queue3_;
    TQue<QuePosition::VECIN, 1> queue4_;
    TQue<QuePosition::VECOUT, 1> queue5_;
    TQue<QuePosition::VECOUT, 1> queue6_;
    TQue<QuePosition::VECOUT, 1> queue7_;
    TQue<QuePosition::VECOUT, 1> queue8_;
    TQue<QuePosition::VECOUT, 1> queue9_;
    TBuf<> tmpTensor0_;
    TBuf<> tmpTensor1_;

    LocalTensor<float> buffer0_;
    LocalTensor<float> buffer1_;
    LocalTensor<float> buffer2_;
    LocalTensor<float> buffer3_;
    LocalTensor<float> buffer4_;
    LocalTensor<float> buffer5_;
    LocalTensor<float> buffer6_;
    LocalTensor<float> buffer7_;
    LocalTensor<float> buffer8_;
    LocalTensor<float> buffer9_;
    LocalTensor<float> buffer10_;
    LocalTensor<float> buffer11_;

    GlobalTensor<T> dyInTensorGM_;
    GlobalTensor<T> xInTensorGM_;
    GlobalTensor<float> rstdInTensorGM_;
    GlobalTensor<float> meanInTensorGM_;
    GlobalTensor<U> gammaInTensorGM_;
    GlobalTensor<U> scaleInTensorGM_;
    GlobalTensor<U> betaInTensorGM_;

    GlobalTensor<T> pdXOutTensorGM_;
    GlobalTensor<float> pdGammaOutTensorGM;
    GlobalTensor<float> pdBetaOutTensorGM;
    GlobalTensor<float> pdScaleOutTensorGM;
    GlobalTensor<float> pdShiftOutTensorGM;
    GlobalTensor<float> workspaceGM;
    GlobalTensor<float> workspaceGMOri;

    float coff_;
};
} // namespace AdaLayerNormGrad
#endif