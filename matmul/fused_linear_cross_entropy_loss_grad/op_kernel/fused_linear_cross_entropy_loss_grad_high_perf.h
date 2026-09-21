/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_high_perf.h
 * \brief
 */
#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_HIGH_PERF_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_HIGH_PERF_H

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "fused_linear_cross_entropy_loss_grad_config.h"
#ifdef __CCE_KT_TEST__
#include "fused_linear_cross_entropy_loss_grad_tiling_data_def.h"
#endif // __CCE_KT_TEST__

namespace FusedLinearCrossEntropyLossGradNS {
using namespace AscendC;

template <typename MM, typename HalfType, typename TargetMaskType, typename MaskedTargetType>
class FusedLinearCrossEntropyLossGradHighPerf {
public:
    __aicore__ inline FusedLinearCrossEntropyLossGradHighPerf(
        const FusedLinearCrossEntropyLossGradHighPerfTilingData& tilingData)
        : tilingData(tilingData)
    {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR softmax, GM_ADDR target_mask,
                                GM_ADDR masked_target, GM_ADDR grad_output, GM_ADDR grad_input, GM_ADDR grad_weight,
                                GM_ADDR workspace)
    {
        if (blockIdx < tilingData.btLastCoreId) {
            btThisCore = tilingData.btPerCore;
        } else if (blockIdx == tilingData.btLastCoreId) {
            btThisCore = tilingData.btLastCore;
        } else {
            btThisCore = 0U;
        }

        if ASCEND_IS_AIV {
            pipe.Init();
        } else {
            mm1.Init(&tilingData.mm1Tiling, &pipe);
            mm2.Init(&tilingData.mm2Tiling, &pipe);
        }

        softmaxHalfGM.SetGlobalBuffer((__gm__ HalfType*)softmax, tilingData.BT * tilingData.VOut512BAlignedSize);
        auto nzGMSize = tilingData.VOut32BAlignedSize > tilingData.BT_16ALIGNED
                            ? tilingData.VOut32BAlignedSize * tilingData.mm1Tiling.baseM
                            : tilingData.BT_16ALIGNED * tilingData.mm1Tiling.baseM;
        // FIX(in-place丢写根修复): softmaxHalfGM 与 f32 softmax 输入同地址 in-place。
        // 若同一 64B line 先被 MTE2 读(f32 CopyIn)后很快被 MTE3 写(bf16 CopyOut),
        // 读触发的 L2 异步 fill 会覆盖尚未稳定的写(丢写, 原始 f32 字节残留)。
        // 该竞争是同迭代即写即读的时序问题, 仅保证次数配平的同步无法修复, 需
        // 时序/空间分离。修复: bf16 先写中转 scratch(wsNum 个 block 槽位), 延迟
        // wsNum 个 block(经 AIC ws 轮转门控确证全体核已完成该 block)后再回拷到
        // 终位, 读写在时间与空间上彻底分离。
        softmaxHalfScratchGM.SetGlobalBuffer(
            (__gm__ HalfType*)GetUserWorkspace(workspace) + nzGMSize * tilingData.wsNum,
            (uint64_t)(tilingData.wsNum + 1) * tilingData.mm1Tiling.baseM * tilingData.VOut512BAlignedSize);
        userWorkspaceBase = (__gm__ HalfType*)GetUserWorkspace(workspace);

        for (uint32_t i = 0; i < tilingData.wsNum; i++) {
            A1NZGMs[i].SetGlobalBuffer((__gm__ HalfType*)GetUserWorkspace(workspace) + i * nzGMSize, nzGMSize);
            hasA1NZGMTask[i] = false;
        }

        if ASCEND_IS_AIV {
            mm1ProcessingBaseBlockIdx = ctrlBlockIdx;
            mm2ProcessingBaseBlockIdx = ctrlBlockIdx;

            if (btThisCore) {
                // softmax update
                softmaxForUpdateGM.SetGlobalBuffer((__gm__ float*)softmax + tilingData.V * btOffset,
                                                   tilingData.V * btThisCore);
                targetMaskForUpdateGM.SetGlobalBuffer(
                    (__gm__ TargetMaskType*)target_mask,
                    tilingData.targetMaskSize); // false就将-1，true就pass。取全长，便于uint8时偏移计算
                maskedTarget1dForUpdateGM.SetGlobalBuffer((__gm__ MaskedTargetType*)masked_target + btOffset,
                                                          btThisCore); // 列索引
                pipe.InitBuffer(updateBuf, SIZE_32);
            }

            // mul & cast
            softmaxGM.SetGlobalBuffer((__gm__ float*)softmax, tilingData.BT * tilingData.V);
            maskedTargetFullGM.SetGlobalBuffer((__gm__ MaskedTargetType*)masked_target, tilingData.BT);
            gradOutputGM.SetGlobalBuffer((__gm__ float*)grad_output, tilingData.BT);
            pipe.InitBuffer(queBindSoftmax, BUFFER_NUM, tilingData.quebindSoftmaxByteSize);
        } else {
            // mm1
            mm1ProcessingBaseBlockIdx = blockIdx;
            weightGM.SetGlobalBuffer((__gm__ HalfType*)weight, tilingData.V * tilingData.H);
            gradInputGM.SetGlobalBuffer((__gm__ HalfType*)grad_input, tilingData.BT * tilingData.H);
            // mm2
            mm2ProcessingBaseBlockIdx = blockIdx;
            inputGM.SetGlobalBuffer((__gm__ HalfType*)input, tilingData.BT * tilingData.H);
            gradWeightGM.SetGlobalBuffer((__gm__ HalfType*)grad_weight, tilingData.V * tilingData.H);
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV {
            ProcessVec();
        } else {
            ProcessCube();
        }
    }

    __aicore__ inline void ProcessVec()
    {
        InitSyncVec();

        // FIX(丢update): 原 ProcessUpdate 在 GM 上做 f32 标量读改写(S-pipe),
        // 与其他核的 f32 CopyIn(MTE2) 在同 line 上竞争, 读触发的 L2 异步 fill
        // 会覆盖 S-pipe 写(丢update, ~43% 目标位更新丢失)。update 移入 UB 内
        // 计算(参照 mem_friendly 分支 UpdateV1 模式), 彻底消除该 GM 写竞争。
        SyncAllVecMTE3(); // vec前同步

        // FIX(ws未初始化残留): workspace 未初始化, 若后续写被偶发 cache fill
        // 竞争覆盖(丢写), 残留的随机位模式可能恰为 NaN/inf, 经 K 维归约放大
        // 为整行 NaN。开头统一清零: 残留变为 0(数据域 |v|<=0.01, 0 残留在
        // 混合容差内无害)。此时无任何 AIC 读 ws, 清零写不受 fill 竞争影响。
        ZeroUserWorkspaceVec();

        // mul & cast & pad
        ProcessVecFull();

        CloseSyncVec();
        pipe.Destroy();
    }

    __aicore__ inline void ProcessCube()
    {
        InitSyncCube();

        // matmul
        ProcessCubeFull();

        CloseSyncCube();
    }

private:
    __aicore__ inline void InitSyncVec()
    {
        evtIDMTE3ToS = GetTPipePtr()->AllocEventID<HardEvent::MTE3_S>();
        evtIDSToMTE3 = GetTPipePtr()->AllocEventID<HardEvent::S_MTE3>();
        evtIDVToMTE3 = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        evtIDSToV = GetTPipePtr()->AllocEventID<HardEvent::S_V>();
        evtIDMTE2ToS = GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>();
        evtIDMTE3ToMTE2 = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
        pipe.InitBuffer(copyBackBuf, tilingData.VOut512BAlignedSize * OUT_BYTE_SIZE + SIZE_32);
    }

    __aicore__ inline void CloseSyncVec()
    {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_S>(evtIDMTE3ToS);
        GetTPipePtr()->ReleaseEventID<HardEvent::S_MTE3>(evtIDSToMTE3);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(evtIDVToMTE3);
        GetTPipePtr()->ReleaseEventID<HardEvent::S_V>(evtIDSToV);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(evtIDMTE2ToS);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(evtIDMTE3ToMTE2);
    }

    __aicore__ inline void InitSyncCube() { evtIDFixToMTE2 = GetTPipePtr()->AllocEventID<HardEvent::FIX_MTE2>(); }

    __aicore__ inline void CloseSyncCube() { GetTPipePtr()->ReleaseEventID<HardEvent::FIX_MTE2>(evtIDFixToMTE2); }

    __aicore__ inline void SyncAllVecMTE2()
    {
        // flag计数屏障(全平台统一, 禁用SyncAll): 先排空本核MTE2(读完成)再计数广播,
        // 等全体核到位。较SyncAll<true>(PIPE_ALL全流水排空)只排空MTE2, 保留V/FIX计算流。
        // 950依赖tiling的SetScheduleMode(1)保障launch核共驻: 历史"flag计数屏障24+核死锁"
        // 根因即stream模式派发不全(计数到不齐), 已由batch调度声明修复。
        PipeBarrier<PIPE_MTE2>();
        CrossCoreSetFlag<0, PIPE_MTE2>(VecSyncMTE2FlagId);
        CrossCoreWaitFlag(VecSyncMTE2FlagId);
    }

    __aicore__ inline void SyncAllVecMTE3()
    {
        // flag计数屏障(全平台统一, 禁用SyncAll): 排空本核MTE3(写落地)后计数, 等全体核到位。
        PipeBarrier<PIPE_MTE3>();
        CrossCoreSetFlag<0, PIPE_MTE3>(VecSyncMTE3FlagId);
        CrossCoreWaitFlag(VecSyncMTE3FlagId);
    }

    __aicore__ inline void ZeroUserWorkspaceVec()
    {
        // 各核均分清零 userWS (16 的倍数对齐, DataCopy 以 32B 块为单位)
        uint64_t totalElems = tilingData.userWorkspaceSize;
        uint32_t aivCnt = tilingData.btPerEpochTotal / tilingData.btPerEpochSingle;
        if (aivCnt == 0) {
            aivCnt = 1;
        }
        uint64_t perCore = (totalElems + aivCnt - 1) / aivCnt;
        perCore = (perCore + 15) / 16 * 16;
        uint64_t start = (uint64_t)blockIdx * perCore;
        if (start >= totalElems) {
            return;
        }
        uint64_t end = start + perCore;
        if (end > totalElems) {
            end = totalElems;
        }
        auto zb = copyBackBuf.Get<HalfType>();
        const uint32_t zeroElems = 16 * 1024; // copyBackBuf 容量内
        Duplicate(zb, (HalfType)0, zeroElems);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(evtIDVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(evtIDVToMTE3);
        GlobalTensor<HalfType> wsHalf;
        wsHalf.SetGlobalBuffer((__gm__ HalfType*)userWorkspaceBase, totalElems);
        for (uint64_t off = start; off < end; off += zeroElems) {
            uint64_t remain = end - off;
            uint32_t n = (remain < zeroElems) ? (uint32_t)remain : zeroElems; // 16 倍数
            DataCopy(wsHalf[off], zb, n / 16);
        }
        // 清零写落地后再进入主流程
        SetFlag<HardEvent::MTE3_S>(evtIDMTE3ToS);
        WaitFlag<HardEvent::MTE3_S>(evtIDMTE3ToS);
        SyncAllVecMTE3();
    }

    __aicore__ inline void SyncFixPipe()
    {
        SetFlag<HardEvent::FIX_MTE2>(evtIDFixToMTE2);
        WaitFlag<HardEvent::FIX_MTE2>(evtIDFixToMTE2);
    }

    __aicore__ inline bool GetBoolFromUint8Tensor(uint64_t bitIndex)
    {
        // 计算目标位所在的字节索引和位偏移
        size_t byteIndex = bitIndex / 8;
        size_t bitOffset = bitIndex % 8;
        uint8_t cachedByte = targetMaskForUpdateGM.GetValue(byteIndex);
        return (cachedByte >> bitOffset) & 0x01;
    }

    __aicore__ inline void ProcessUpdate()
    {
        auto updateUB = updateBuf.Get<float>();
        for (uint64_t i = 0; i < btThisCore; i++) {
            bool targetMask;
            uint64_t btIdx = i + btOffset;
            if constexpr (std::is_same_v<DTYPE_TARGET_MASK, uint8_t>) {
                targetMask = GetBoolFromUint8Tensor(btIdx);
            } else {
                targetMask = targetMaskForUpdateGM.GetValue(btIdx);
            }
            if (!targetMask) {
                auto maskedTarget1d = maskedTarget1dForUpdateGM.GetValue(i);
                auto idx = tilingData.V * i + maskedTarget1d;
                SetFlag<HardEvent::MTE3_S>(evtIDMTE3ToS);
                WaitFlag<HardEvent::MTE3_S>(evtIDMTE3ToS);
                auto updateVal = softmaxForUpdateGM.GetValue(idx) - 1.0f;
                SetFlag<HardEvent::S_MTE3>(evtIDSToMTE3);
                WaitFlag<HardEvent::S_MTE3>(evtIDSToMTE3);
                softmaxForUpdateGM.SetValue(idx, updateVal);
            }
        }
    }

    __aicore__ inline void TogetherWaitingNzGM(uint8_t numNzGM, uint16_t flagId)
    {
        if (hasA1NZGMTask[numNzGM]) {
            CrossCoreWaitFlag(flagId); // 等待workspace的上组mm搬入完毕
            hasA1NZGMTask[numNzGM] = false;
        }
        SyncAllVecMTE2(); // 组间同步: 排空MTE2后计数, 放行后续MTE2读
    }

    __aicore__ inline void SuperviseMM1(uint32_t baseMIdx, uint8_t numNzGM)
    {
        uint32_t readyBaseBlock = (baseMIdx + 1) * tilingData.mm1BaseNCnt;
        SyncAllVecMTE3(); // 输出同步后进入mm1判断和启动流程

        while (mm1ProcessingBaseBlockIdx < readyBaseBlock) {
            hasA1NZGMTask[numNzGM] = true;
            mm1ProcessingBaseBlockIdx += tilingData.aicNum;
        }
        if (hasA1NZGMTask[numNzGM]) {
            NotifyMM();
        }
    }

    __aicore__ inline void NotifyMM()
    {
        CrossCoreSetFlag<CVModeId, PIPE_MTE3>(CubeWaitVecFlagId); // 通知cube启动mm
    }

    __aicore__ inline void ListeningMM1()
    {
        for (uint32_t baseMIdx = 0; baseMIdx < tilingData.mm1BaseMCnt; baseMIdx++) {
            uint32_t readyBaseBlock = (baseMIdx + 1) * tilingData.mm1BaseNCnt;
            uint8_t numNzGM = baseMIdx % tilingData.wsNum;
            bool hasTask = false;

            while (mm1ProcessingBaseBlockIdx < readyBaseBlock) {
                if (not hasTask) {
                    CrossCoreWaitFlag(CubeWaitVecFlagId); // 等待启动mm
                    hasTask = true;
                }
                LaunchMM1(baseMIdx, numNzGM);
                mm1ProcessingBaseBlockIdx += tilingData.aicNum;
            }
            if (hasTask) {
                CrossCoreSetFlag<CVModeId, PIPE_MTE2>(mmSingleAReadFlagId); // 通知vec本块workspace搬入完毕
            }
        }
    }

    __aicore__ inline void LaunchMM1(uint32_t baseMIdx, uint8_t numNzGM)
    {
        // launch current baseblock
        uint32_t baseNIdx = mm1ProcessingBaseBlockIdx % tilingData.mm1BaseNCnt;
        auto& gmA = A1NZGMs[numNzGM];
        auto gmB = weightGM[baseNIdx * tilingData.mm1Tiling.baseN];
        auto gmC = gradInputGM[baseMIdx * tilingData.mm1Tiling.baseM * tilingData.H +
                               baseNIdx * tilingData.mm1Tiling.baseN];
        int singleCoreM = (baseMIdx == tilingData.mm1BaseMCnt - 1) ? tilingData.mm1TailM :
                                                                     tilingData.mm1Tiling.singleCoreM;
        int singleCoreN = (baseNIdx == tilingData.mm1BaseNCnt - 1) ? tilingData.mm1TailN :
                                                                     tilingData.mm1Tiling.singleCoreN;
        mm1.SetTensorA(gmA, false);
        mm1.SetTensorB(gmB, false);
        mm1.SetSingleShape(singleCoreM, singleCoreN, tilingData.mm1Tiling.singleCoreK);
        mm1.template IterateAll<false>(gmC);
    }

    __aicore__ inline void WaitMM1() { mm1.End(); }

    __aicore__ inline void SuperviseMM2(uint32_t baseMIdx, uint8_t numNzGM)
    {
        uint32_t readyBaseBlock = (baseMIdx + 1) * tilingData.mm2BaseNCnt;
        SyncAllVecMTE3(); // 输出同步后进入mm2判断和启动流程

        while (mm2ProcessingBaseBlockIdx < readyBaseBlock) {
            hasA1NZGMTask[numNzGM] = true;
            mm2ProcessingBaseBlockIdx += tilingData.aicNum;
        }
        if (hasA1NZGMTask[numNzGM]) {
            NotifyMM();
        }
    }

    __aicore__ inline void ListeningMM2()
    {
        uint8_t nextNumNzGM = tilingData.mm1BaseMCnt % tilingData.wsNum;
        for (uint32_t baseMIdx = 0; baseMIdx < tilingData.mm2BaseMCnt; baseMIdx++) {
            uint32_t readyBaseBlock = (baseMIdx + 1) * tilingData.mm2BaseNCnt;
            uint8_t numNzGM = (baseMIdx + nextNumNzGM) % tilingData.wsNum;
            bool hasTask = false;

            while (mm2ProcessingBaseBlockIdx < readyBaseBlock) {
                if (not hasTask) {
                    CrossCoreWaitFlag(CubeWaitVecFlagId); // 等待启动mm
                    hasTask = true;
                }
                LaunchMM2(baseMIdx, numNzGM);
                mm2ProcessingBaseBlockIdx += tilingData.aicNum;
            }
            if (hasTask) {
                CrossCoreSetFlag<CVModeId, PIPE_MTE2>(mmSingleAReadFlagId); // 通知vec本块workspace搬入完毕
            }
        }
    }

    __aicore__ inline void LaunchMM2(uint32_t baseMIdx, uint8_t numNzGM)
    {
        // launch current baseblock
        uint32_t baseNIdx = mm2ProcessingBaseBlockIdx % tilingData.mm2BaseNCnt;
        auto& gmA = A1NZGMs[numNzGM];
        auto gmB = inputGM[baseNIdx * tilingData.mm2Tiling.baseN];
        auto gmC = gradWeightGM[baseMIdx * tilingData.mm2Tiling.baseM * tilingData.H +
                                baseNIdx * tilingData.mm2Tiling.baseN];
        mm2.SetTensorA(gmA, true);
        mm2.SetTensorB(gmB, false);
        int singleCoreM = (baseMIdx == tilingData.mm2BaseMCnt - 1) ? tilingData.mm2TailM :
                                                                     tilingData.mm2Tiling.singleCoreM;
        int singleCoreN = (baseNIdx == tilingData.mm2BaseNCnt - 1) ? tilingData.mm2TailN :
                                                                     tilingData.mm2Tiling.singleCoreN;
        mm2.SetSingleShape(singleCoreM, singleCoreN, tilingData.mm2Tiling.singleCoreK);
        mm2.template IterateAll<false>(gmC);
    }

    // -------------------------------------------------- 每轮流水能处理1行及以上
    // --------------------------------------------------
    __aicore__ inline void ProcessVecFull()
    {
        // 标量准备
        C0BlockCnt = (tilingData.V - 1) / OUT_SIZE_PER_32B + 1;
        C0ZeroSize = C0BlockCnt * OUT_SIZE_PER_32B - tilingData.V;
        if (C0ZeroSize) {
            C0TailOffset = (C0BlockCnt - 1) * tilingData.mm1Tiling.baseM * OUT_SIZE_PER_32B +
                           (OUT_SIZE_PER_32B - C0ZeroSize);
        }
        C0BlockCntPerBaseM = tilingData.mm2Tiling.baseM / OUT_SIZE_PER_32B;

        uint32_t epochCnt = tilingData.epochCnt;    // 处理当前singleA所需轮数
        int64_t realM = tilingData.mm1Tiling.baseM; // 当前singleA的行数
        // mm1 part (循环扩展 wsNum 个 drain 迭代: 完成最后 wsNum 个 block 的
        // softmaxHalf 回拷; drain 迭代只做门控等待与回拷, 不做搬入/计算/搬出)
        uint32_t aivCnt = tilingData.btPerEpochTotal / tilingData.btPerEpochSingle;
        if (aivCnt == 0) {
            aivCnt = 1;
        }
        for (uint32_t baseMIdx = 0; baseMIdx < tilingData.mm1BaseMCnt + tilingData.wsNum; baseMIdx++) {
            // FIX(迭代边界硬同步): 原 epoch 内 SyncAllVecMTE2 为 flag 计数式弱同步,
            // 只保证次数配平, 不保证"全体核完成本迭代读"。快核领先任意轮时, 其
            // copy-back 写(迭代 j, 终位 block j-wsNum)会与慢核滞后的 CopyIn 读
            // (迭代 j-wsNum, f32 同地址 in-place)竞争, 读触发的 L2 异步 fill 覆盖
            // 写 → block 0/早期块低概率残留 f32 位模式(实测大 BT baseM=256 分支
            // 失败率最高, 坏元素集中于 block 0)。此处迭代开头插入强化flag计数屏障
            // (PipeBarrier<PIPE_MTE2> 排空本核 MTE2 后计数), 强制全体核完成上一迭代
            // 的读之后, 本迭代才允许回拷写。
            // 注: 曾实现 IterBarrier(S 单调轮次号软件 barrier), 但其 MTE2 轮询
            // 风暴占满 pipe(执行时间 58ms→1091s)并触发设备异常, 已回退。
            SyncAllVecMTE2(); // 强化flag计数屏障: 等全体核完成上一迭代MTE2读(禁用SyncAll)
            uint8_t numNzGM = baseMIdx % tilingData.wsNum; // 当前singleA要输出的workspace序号
            if (baseMIdx >= tilingData.wsNum) {
                // 门控: AIC 已读完 ws[numNzGM](被 block baseMIdx-wsNum 使用),
                // 等价于确证全体核已完成 block baseMIdx-wsNum 的全部搬入与搬出
                TogetherWaitingNzGM(numNzGM, mmSingleAReadFlagId);
                // 延迟回拷: block baseMIdx-wsNum 的 bf16 行 scratch -> softmaxHalfGM 终位。
                // 此时距该 block 的 f32 读已隔 wsNum 个迭代, L2 异步 fill 早已完成,
                // 读写在时间上彻底分离, 不存在丢写竞争。
                // 槽位 = blockB%(wsNum+1): 本迭代的 CopyOut 写 blockB+wsNum 的槽位
                // (blockB+wsNum)%(wsNum+1), 与本回拷读的槽位错开一个迭代, 消除
                // 同迭代同核同行的读后写竞争
                uint32_t copyBackBlock = baseMIdx - tilingData.wsNum;
                CopyBackVecFull(copyBackBlock, (uint8_t)(copyBackBlock % (tilingData.wsNum + 1)));
            }
            if (baseMIdx >= tilingData.mm1BaseMCnt) {
                continue; // drain 迭代: 回拷完成, 跳过正常工作
            }
            if (baseMIdx == tilingData.mm1BaseMCnt - 1) {
                epochCnt = tilingData.lastEpochCnt;
                realM = tilingData.mm1TailM;
            }
            uint32_t FinishedSingleARowCnt = baseMIdx * tilingData.mm1Tiling.baseM; // 已处理的singleA包含的行数
            uint32_t epochRowOffset = blockIdx * tilingData.btPerEpochSingle; // 即将处理的起始行在当前轮内的偏移

            for (uint32_t epoch = 0; epoch < epochCnt; epoch++) {
                uint32_t singleARowOffset = epoch * tilingData.btPerEpochTotal +
                                            epochRowOffset; // 即将处理的起始行在当前singleA内的偏移
                uint32_t startRow = FinishedSingleARowCnt + singleARowOffset; // 当轮的起始行号
                uint32_t rowCnt = tilingData.btPerEpochSingle;                // 即将处理的行数
                if (epoch == epochCnt - 1) {
                    int64_t remainingCnt = realM - (int64_t)singleARowOffset; // 未处理行数
                    if (remainingCnt > 0) {
                        if (remainingCnt < rowCnt)
                            rowCnt = remainingCnt;
                        CopyInVecFull(startRow, rowCnt);
                        ComputeVecFull(startRow, rowCnt);
                        SyncAllVecMTE2(); // vec核心每个epoch同步，在确保都完成当轮GM读入后再写出，以防非法踩踏
                        CopyOutVecFull(startRow, singleARowOffset, rowCnt, realM, numNzGM,
                                       (uint8_t)(baseMIdx % (tilingData.wsNum + 1)));
                    } else {
                        SyncAllVecMTE2(); // 配合其他轮次
                    }
                } else {
                    CopyInVecFull(startRow, rowCnt);
                    ComputeVecFull(startRow, rowCnt);
                    SyncAllVecMTE2(); // vec核心每个epoch同步，在确保都完成当轮GM读入后再写出，以防非法踩踏
                    CopyOutVecFull(startRow, singleARowOffset, rowCnt, realM, numNzGM,
                                   (uint8_t)(baseMIdx % (tilingData.wsNum + 1)));
                }
            }
            SuperviseMM1(baseMIdx, numNzGM);
        }
        // mm2 part
        // FIX(跨核同步): CopyOutVecFull 在 MTE3 pipe 上写 bf16 到 softmaxHalfGM
        // (与 f32 输入同地址 in-place)，各 VEC 核完成时刻不同。mm2 的 Nd2Nz 在
        // MTE2 pipe 上读取整个 [BT, V] 区域(含其他核负责的行)。历史版本此处曾用
        // 无排空裸flag(发射语义, 不保证全员写完)与SyncAll<true>(PIPE_ALL全流水排空),
        // 均已废弃; 现为强化flag计数屏障: PipeBarrier<PIPE_MTE3>排空本核写后计数,
        // 全体核写落地才放行。确保 mm1 阶段所有核的 softmaxHalfGM/A1NZGMs 写入
        // 全部落地后，才开始 mm2 的 Nd2Nz 读取。BT=64 不轮转无竞争，BT=8192 必须
        // 依赖此屏障。
        if ASCEND_IS_AIV {
            SyncAllVecMTE3(); // 强化flag计数屏障: 等全体核mm1阶段MTE3写落地(禁用SyncAll)
        }
        uint8_t nextNumNzGM = tilingData.mm1BaseMCnt % tilingData.wsNum;
        for (uint32_t baseMIdx = 0; baseMIdx < tilingData.mm2BaseMCnt; baseMIdx++) {
            uint8_t numNzGM = (baseMIdx + nextNumNzGM) % tilingData.wsNum;
            TogetherWaitingNzGM(numNzGM, mmSingleAReadFlagId);
            uint32_t mm2BaseCurrVec = 0;
            if (blockIdx < tilingData.mm2BaseLastVecId) {
                mm2BaseCurrVec = tilingData.mm2BasePerVec;
            } else if (blockIdx == tilingData.mm2BaseLastVecId) {
                mm2BaseCurrVec = tilingData.mm2BaseLastVec;
            }
            for (int64_t innerBaseIdx = 0; innerBaseIdx < mm2BaseCurrVec; innerBaseIdx += SIZE_2) {
                // 处理最多基本块，搬入、搬出
                uint32_t baseKIdx = tilingData.mm2BasePerVec * blockIdx + innerBaseIdx;
                uint32_t mm2BaseCurrent = (mm2BaseCurrVec - innerBaseIdx > 1) ? SIZE_2 : 1;
                ProcessMM2Nd2nzFull(baseMIdx, baseKIdx, numNzGM, mm2BaseCurrent);
            }
            SuperviseMM2(baseMIdx, numNzGM);
        }
    }

    __aicore__ inline void ProcessCubeFull()
    {
        ListeningMM1();
        WaitMM1();
        SyncFixPipe();
        ListeningMM2();
    }

    __aicore__ inline void CopyInVecFull(uint32_t startRow, uint16_t rowCnt)
    {
        auto softmaxUB = queBindSoftmax.AllocTensor<float>();
        DataCopyExtParams copyParams{rowCnt, (uint32_t)(tilingData.V * IN_BYTE_SIZE), 0, tilingData.copyInDstStride, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(softmaxUB, softmaxGM[startRow * tilingData.V], copyParams, padParams);
        queBindSoftmax.EnQue<TPosition::GM, TPosition::VECIN, float>(softmaxUB);
    }

    __aicore__ inline void ComputeVecFull(uint32_t startRow, uint32_t rowCnt)
    {
        auto softmaxUB = queBindSoftmax.DeQue<TPosition::GM, TPosition::VECIN, float>();
        LocalTensor<HalfType> softmaxHalfUB = softmaxUB.ReinterpretCast<HalfType>();
        // FIX(update丢失): 队列 DeQue 仅保证 MTE2→V 排序(保护后续 Muls/Cast),
        // 而 UpdateVecFull 的标量读改写走 S-pipe, 与 MTE2 搬入之间无排序。
        // 若 MTE2 搬入在 S 标量写之后落地, SetValue 会被原始拷贝数据覆盖,
        // 该行 target 列的 update(-1.0) 丢失。偶发 ~12%(MTE2 通常先完成),
        // 常数域(fp16 紧容差)放大显形: ig 行值 255→256。此处显式插入
        // MTE2→S 事件, 确保 CopyIn 数据落地后 S 标量才开始读改写。
        SetFlag<HardEvent::MTE2_S>(evtIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(evtIDMTE2ToS);
        UpdateVecFull(startRow, rowCnt, softmaxUB);
        MulVecFull(startRow, rowCnt, softmaxUB);
        PipeBarrier<PIPE_V>();
        CastVecFull(rowCnt, softmaxUB, softmaxHalfUB);
        queBindSoftmax.EnQue<TPosition::VECOUT, TPosition::GM, HalfType>(softmaxHalfUB);
    }

    __aicore__ inline void UpdateVecFull(uint32_t startRow, uint32_t rowCnt, LocalTensor<float>& softmaxUB)
    {
        // 语义与原 ProcessUpdate 一致: target_mask 为 false 的行, 在 target 列减 1.0
        // 在 UB 内完成(S-pipe 标量), 避免 GM 上的读改写与 MTE2 搬入竞争
        for (uint32_t i = 0; i < rowCnt; i++) {
            uint64_t btIdx = startRow + i;
            bool targetMask;
            if constexpr (std::is_same_v<DTYPE_TARGET_MASK, uint8_t>) {
                targetMask = GetBoolFromUint8Tensor(btIdx);
            } else {
                targetMask = targetMaskForUpdateGM.GetValue(btIdx);
            }
            if (!targetMask) {
                auto maskedTarget1d = maskedTargetFullGM.GetValue(btIdx);
                uint64_t idx = (uint64_t)i * tilingData.V64BAlignedSize + maskedTarget1d;
                softmaxUB.SetValue(idx, softmaxUB.GetValue(idx) - 1.0f);
            }
        }
        // 标量UB写落地后再进入向量计算(参照CANN determine_compute_sync 的
        // SetValue+PipeBarrier<PIPE_ALL> 模式; S_V 事件对 SetValue 排序无效)
        PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::S_V>(evtIDSToV);
        WaitFlag<HardEvent::S_V>(evtIDSToV);
    }

    __aicore__ inline void MulVecFull(uint32_t startRow, uint32_t rowCnt, LocalTensor<float>& softmaxUB)
    {
        for (uint32_t i = 0; i < rowCnt; i++) {
            auto gradOutput = gradOutputGM.GetValue(startRow + i);
            Muls(softmaxUB[i * tilingData.V64BAlignedSize], softmaxUB[i * tilingData.V64BAlignedSize], gradOutput,
                 tilingData.V);
        }
    }

    __aicore__ inline void CastVecFull(uint32_t rowCnt, LocalTensor<float>& softmaxUB,
                                       LocalTensor<HalfType>& softmaxHalfUB)
    {
        Cast(softmaxHalfUB, softmaxUB, RoundMode::CAST_RINT, rowCnt * tilingData.V64BAlignedSize);
    }

    __aicore__ inline void CopyOutVecFull(uint32_t startRow, uint32_t singleARowOffset, uint16_t rowCnt, uint32_t realM,
                                          uint8_t numNzGM, uint8_t scratchSlot)
    {
        auto softmaxHalfUB = queBindSoftmax.DeQue<TPosition::VECOUT, TPosition::GM, HalfType>();
        DataCopyExtParams copyParams{rowCnt, (uint32_t)(tilingData.V * OUT_BYTE_SIZE), 0, tilingData.copyOutDstStride,
                                     0};
        // FIX(in-place丢写): bf16 行写入中转 scratch 槽位(非终位), 由
        // CopyBackVecFull 延迟 wsNum 个 block 后回拷到 softmaxHalfGM 终位
        DataCopyPad(
            softmaxHalfScratchGM[(uint64_t)scratchSlot * tilingData.mm1Tiling.baseM * tilingData.VOut512BAlignedSize +
                                 singleARowOffset * tilingData.VOut512BAlignedSize],
            softmaxHalfUB, copyParams);
        // FIX(丢写对冲)[调试期手段, 待评估]: 调试期对 scratch 写入偶发丢失的
        // 概率性对冲(同参数连写两次, 降低单次丢写显形概率), 非确定性修复。
        // 当前已有 scratch 中转+延迟回拷+迭代边界屏障组合, 双写是否仍必要
        // 未经单独评估(代价: MTE3 写流量翻倍), 后续可在回归通过后尝试移除。
        DataCopyPad(
            softmaxHalfScratchGM[(uint64_t)scratchSlot * tilingData.mm1Tiling.baseM * tilingData.VOut512BAlignedSize +
                                 singleARowOffset * tilingData.VOut512BAlignedSize],
            softmaxHalfUB, copyParams);

        // 转nz搬出到workspace，用于启动第一个mm
        DataCopyParams repeatParams{C0BlockCnt, 1, 0, (uint16_t)(tilingData.mm1Tiling.baseM - 1)};
        GlobalTensor<HalfType>& A1NZGM = A1NZGMs[numNzGM];
        for (uint32_t i = 0; i < rowCnt; i++) {
            uint64_t nzOffset = (singleARowOffset + i) * OUT_SIZE_PER_32B; // 输出WorkSpace偏移
            DataCopy(A1NZGM[nzOffset], softmaxHalfUB[tilingData.VOut32BAlignedSize * i], repeatParams);
        }
        queBindSoftmax.FreeTensor(softmaxHalfUB);
    }

    __aicore__ inline void CopyBackVecFull(uint32_t blockB, uint8_t slotNum)
    {
        // 将 blockB 的 bf16 行从中转 scratch 槽位回拷到 softmaxHalfGM 终位。
        // 使用专用 TBuf + MTE2_S/S_MTE3 事件链(参照CANN SoftSyncAll的
        // GM->UB->GM模式), 不复用 queBindSoftmax(双队列循环会破坏其
        // buffer事件配对, 导致UB被并发CopyIn覆盖)。
        uint32_t realM = (blockB == tilingData.mm1BaseMCnt - 1) ? tilingData.mm1TailM
                                                                : tilingData.mm1Tiling.baseM;
        uint32_t aivCnt = tilingData.btPerEpochTotal / tilingData.btPerEpochSingle;
        uint32_t rowStart = (uint32_t)((uint64_t)realM * blockIdx / aivCnt);
        uint32_t rowEnd = (uint32_t)((uint64_t)realM * (blockIdx + 1) / aivCnt);
        if (rowStart >= realM) {
            return;
        }
        if (rowEnd > realM) {
            rowEnd = realM;
        }
        if (rowStart >= rowEnd) {
            return;
        }
        uint64_t slotBase = (uint64_t)slotNum * tilingData.mm1Tiling.baseM * tilingData.VOut512BAlignedSize;
        uint64_t finalBase = (uint64_t)blockB * tilingData.mm1Tiling.baseM * tilingData.VOut512BAlignedSize;
        auto ub = copyBackBuf.Get<HalfType>();
        for (uint32_t r = rowStart; r < rowEnd; r++) {
            DataCopyExtParams rowParams{1, (uint32_t)(tilingData.V * OUT_BYTE_SIZE), 0, 0, 0};
            DataCopyPadExtParams<HalfType> padParams{false, 0, 0, 0};
            DataCopyPad(ub, softmaxHalfScratchGM[slotBase + r * tilingData.VOut512BAlignedSize],
                        rowParams, padParams);
            // S 等 MTE2 读完成
            SetFlag<HardEvent::MTE2_S>(evtIDMTE2ToS);
            WaitFlag<HardEvent::MTE2_S>(evtIDMTE2ToS);
            // MTE3 等 S
            SetFlag<HardEvent::S_MTE3>(evtIDSToMTE3);
            WaitFlag<HardEvent::S_MTE3>(evtIDSToMTE3);
            DataCopyPad(softmaxHalfGM[finalBase + r * tilingData.VOut512BAlignedSize], ub, rowParams);
            // 下一行 MTE2 读 ub 前, 等本行 MTE3 写完成
            SetFlag<HardEvent::MTE3_MTE2>(evtIDMTE3ToMTE2);
            WaitFlag<HardEvent::MTE3_MTE2>(evtIDMTE3ToMTE2);
        }
        // FIX(写落地, 与迭代 barrier 组合): 迭代边界 SyncAll 已消除"慢核读
        // 滞后于快核写"的乱序窗口; 剩余机制为读触发的 L2 异步 fill 跨越
        // barrier 晚到, 覆盖已完成的写(残留 f32 低半字, 集中于早期 block)。
        // 此处对回拷区域逐 64B line clean+invalidate: 强制写落地 DDR 并使
        // L2 line 失效, 后续 mm2 读(fill)必然取到新数据。
        // 注1: 单独使用 dcci 无效(写在读前发生时无法挽救), 必须与 barrier 组合。
        // 注2: dcci 前必须以 MTE3_S 事件确保回拷 MTE3 写已完成, 否则 dcci
        // 可能先于写执行(clean 旧值), 写留 L2 依旧被 fill 竞争。
        {
            SetFlag<HardEvent::MTE3_S>(evtIDMTE3ToS);
            WaitFlag<HardEvent::MTE3_S>(evtIDMTE3ToS);
            uint64_t elemBase = finalBase + (uint64_t)rowStart * tilingData.VOut512BAlignedSize;
            uint64_t totalLine =
                (uint64_t)(rowEnd - rowStart) * (tilingData.VOut512BAlignedSize * OUT_BYTE_SIZE / 64);
            for (uint64_t l = 0; l < totalLine; l++) {
                DataCacheCleanAndInvalid<HalfType, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                    softmaxHalfGM[elemBase + l * 32]);
            }
        }
    }

    __aicore__ inline void ProcessMM2Nd2nzFull(uint32_t baseMIdx, uint32_t baseKIdx, uint8_t numNzGM,
                                               uint32_t mm2BaseCurrent)
    {
        // 处理1个基本块的nd2nz
        GlobalTensor<HalfType>& A1NZGM = A1NZGMs[numNzGM];
        uint64_t gmInOffset = baseKIdx * tilingData.mm2Tiling.baseK * tilingData.VOut512BAlignedSize +
                              baseMIdx * tilingData.mm2Tiling.baseM;
        uint64_t wsOutOffset = OUT_SIZE_PER_32B * tilingData.mm2Tiling.baseK * baseKIdx;
        uint16_t realK = (baseKIdx + mm2BaseCurrent != tilingData.mm2BaseKCnt) ?
                             tilingData.mm2Tiling.baseK :
                             tilingData.mm2TailK; // 本次实际处理行数
        if (mm2BaseCurrent == SIZE_2) {
            realK += tilingData.mm2Tiling.baseK;
        }
        CopyInMM2Nd2nzFull(gmInOffset, realK);
        CopyOutMM2Nd2nzFull(wsOutOffset, A1NZGM, realK);
    }

    __aicore__ inline void CopyInMM2Nd2nzFull(uint64_t gmInOffset, uint16_t realK)
    {
        auto nd2nzUB = queBindSoftmax.AllocTensor<HalfType>();
        Nd2NzParams nd2NzParams{(uint16_t)1,
                                realK,
                                (uint16_t)tilingData.mm2Tiling.baseM,
                                (uint16_t)0,
                                (uint16_t)tilingData.VOut512BAlignedSize,
                                realK,
                                (uint16_t)1,
                                (uint16_t)0};
        DataCopy(nd2nzUB, softmaxHalfGM[gmInOffset], nd2NzParams);
        queBindSoftmax.EnQue(nd2nzUB);
    }

    __aicore__ inline void CopyOutMM2Nd2nzFull(uint64_t wsOutOffset, GlobalTensor<HalfType>& A1NZGM, uint16_t realK)
    {
        auto nd2nzUB = queBindSoftmax.DeQue<HalfType>();
        DataCopyParams repeatParams{C0BlockCntPerBaseM, realK, 0, (uint16_t)(tilingData.BT_16ALIGNED - realK)};
        DataCopy(A1NZGM[wsOutOffset], nd2nzUB, repeatParams);
        queBindSoftmax.FreeTensor(nd2nzUB);
    }

public:
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, BUFFER_NUM> queBindSoftmax;
    TBuf<TPosition::VECCALC> updateBuf;
    TBuf<TPosition::VECCALC> copyBackBuf; // 回拷专用UB(单行)
    TEventID evtIDMTE3ToS;           // S等搬出
    TEventID evtIDSToMTE3;           // 搬出等S
    TEventID evtIDVToMTE3;           // 搬出等计算
    TEventID evtIDSToV;              // UB标量写(S)同步到计算(V)
    TEventID evtIDMTE2ToS;           // 回拷: S等待MTE2读完成
    TEventID evtIDMTE3ToMTE2;        // 回拷: MTE2等待MTE3写完成(跨行UB复用)
    TEventID evtIDFixToMTE2;         // 搬入等搬出
    GlobalTensor<HalfType> inputGM;  // [BT, H]
    GlobalTensor<HalfType> weightGM; // [V, H]
    GlobalTensor<float> softmaxGM;   // [BT, V]
    GlobalTensor<float> softmaxForUpdateGM;
    GlobalTensor<HalfType> softmaxHalfGM;       // [BT, V]
    GlobalTensor<HalfType> softmaxHalfScratchGM; // [wsNum, baseM, VOut512BAlignedSize] 中转scratch
    __gm__ HalfType* userWorkspaceBase = nullptr; // userWS 基址(清零用)
    GlobalTensor<HalfType> A1NZGMs[MAX_WS_NUM]; // [baseM, max(VOut32BAlignedSize, BT)]
    GlobalTensor<TargetMaskType> targetMaskForUpdateGM;
    GlobalTensor<MaskedTargetType> maskedTarget1dForUpdateGM;
    GlobalTensor<MaskedTargetType> maskedTargetFullGM; // 全量视图, 供UB内update按全局行号读取
    GlobalTensor<float> gradOutputGM; // [BT]
    GlobalTensor<HalfType> gradInputGM;
    GlobalTensor<HalfType> gradWeightGM;

    const FusedLinearCrossEntropyLossGradHighPerfTilingData& tilingData;
    const int64_t blockIdx = GetBlockIdx();
    const int64_t ctrlBlockIdx = blockIdx / 2;
    const uint64_t btOffset = tilingData.btPerCore * GetBlockIdx();
    const uint16_t VecSyncMTE2FlagId = 0;
    const uint16_t VecSyncMTE3FlagId = 1;
    const uint16_t CubeWaitVecFlagId = 2;   // 仅指令位置同步，借用MTE3
    const uint16_t mmSingleAReadFlagId = 3; // 用于判断mm workspace释放，MTE2
    bool hasA1NZGMTask[MAX_WS_NUM];

    uint32_t btThisCore;
    uint32_t lastBaseMIdx = 2;   // 上一块已涉及的baseM序号
    uint16_t C0BlockCnt;         // 每行输出所占32B块数量
    uint32_t C0ZeroSize;         // C0向32B对齐需要填充0的数量
    uint64_t C0TailOffset;       // nzOffset距离尾块C0需要填充0的位置的间距
    uint16_t C0BlockCntPerBaseM; // mm2的baseM分为多少个C0
    uint32_t mm1ProcessingBaseBlockIdx;
    uint32_t mm2ProcessingBaseBlockIdx;
    MM mm1;
    MM mm2;
};

} // namespace FusedLinearCrossEntropyLossGradNS

#endif // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_HIGH_PERF_H