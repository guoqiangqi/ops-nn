/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file dynamic_augru_grad.h
 * \brief DynamicAUGRUGrad kernel实现（ascend950/arch35 regbase范式）
 *
 * AUGRU反向BPTT，单kernel按时间步倒序执行（语义对齐canndev AUGRUHiddenGradCell）：
 *   1. 向量阶段：grad_h_t = mask[t] * dhPrevWs + dy[t]。mask为融合的RnnGenMaskV2功能：
 *      seq_mask[t,b] = (t < seq_length[b]) ? 1 : 0，通过GM标量读seq_length在线生成，
 *      不物化[T,B,H]掩码张量；随后计算各门梯度并写出dGi/dGh/hPrev/dhFromH；
 *   2. cube阶段：dhPrevWs = dGh[t] @ w_hidden^T（matmul）；
 *   3. 向量阶段：dhPrevWs += grad_h_t * update_att[t]。
 * 循环结束后：dh_prev输出、dw_input/dw_hidden/dx三个matmul、db_input/db_hidden列归约、
 * dw_att逐行归约（向量阶段内完成）。
 *
 * 数据通路设计：
 * - cube路径统一fp32：workspace（dGi/dGh/hPrev/dhPrevWs等）恒为fp32；fp32模式下
 *   matmul操作数直接别名原始GM张量（零拷贝），fp16模式在kernel首尾做一次性Cast
 *   （x/w_input/w_hidden转fp32副本；dw_input/dw_hidden/dx结果转回fp16输出），
 *   任意dtype复用同一条已验证的fp32 cube通路；
 * - GM载入的DataCopyPad恒开isPad零填充：非32B整块尾部的gap列在UB中清0，
 *   下游逐元素向量计算继承0（dw_att行归约等的gap无贡献）。gap清零不可依赖
 *   标量SetValue（标量写与向量读间无auto_sync=false下的可靠屏障，真机实测）；
 * - fp16的GM<->UB搬运经TQue暂存转fp32（队列框架保证跨流水缓冲复用安全）；
 * - MTE2载入前置V/MTE3->MTE2同步，防止UB缓冲跨迭代复用竞争（真机必需，模拟器不可见）。
 */

#ifndef __DYNAMIC_AUGRU_GRAD_H__
#define __DYNAMIC_AUGRU_GRAD_H__

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "dynamic_augru_grad_tiling_data.h"

namespace NsDynamicAUGRUGrad {

using namespace AscendC;

constexpr int64_t GATE_NUM = 3;
constexpr int64_t FP32_BYTES = 4;
constexpr int64_t FP32_ALIGN = 8;        // fp32向量32B块对齐元素数
constexpr int64_t B32_REPEAT_ELEMS = 64; // 一个向量repeat的fp32元素数(256B)
constexpr int64_t MAX_REDUCE_REPEAT = 248;
constexpr int64_t MAX_ROW_ACC = 512;     // bTile上限（bTile <= ubLength/8 <= 2048/8）
constexpr int64_t REDUCE_TMP_ROWS = 64;  // hAligned > 64时bTile < 64

struct MMOffsets {
    int64_t aOffset = 0;
    int64_t bOffset = 0;
    int64_t cOffset = 0;
};

struct MMTail {
    int64_t mLoop = 1;
    int64_t nLoop = 1;
    int64_t mIdx = 0;
    int64_t nIdx = 0;
    int64_t tailM = 0;
    int64_t tailN = 0;
};

// fp32统一cube类型
using MMAtype = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MMAtypeTrans = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, true>;
using MMBiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;

template <typename DTYPE>
class DynamicAUGRUGradKernel {
public:
    __aicore__ inline DynamicAUGRUGradKernel() = default;

    TPipe pipe;

    // MM1: dh = dgate_h[t] @ w_hidden^T, A=[B,3H]不转置, B=[H,3H]转置
    matmul::Matmul<MMAtype, matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, true>, MMAtype, MMBiasType>
        dgateMM;

    // MM2: dw_input = x^T @ dgate_x, A=x[TB,I]转置, B=dGi[TB,3H]不转置
    matmul::Matmul<MMAtypeTrans, MMAtype, MMAtype, MMBiasType> dwInputMM;

    // MM3: dw_hidden = h_prev^T @ dgate_h, A=hPrev[TB,H]转置, B=dGh[TB,3H]不转置
    matmul::Matmul<MMAtypeTrans, MMAtype, MMAtype, MMBiasType> dwHiddenMM;

    // MM4: dx = dgate_x @ w_input^T, A=dGi[TB,3H]不转置, B=wInput[I,3H]转置
    matmul::Matmul<MMAtype, matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, true>, MMAtype, MMBiasType>
        dxMM;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weightInput, GM_ADDR weightHidden, GM_ADDR weightAtt,
                                GM_ADDR y, GM_ADDR initH, GM_ADDR h, GM_ADDR dy, GM_ADDR dh, GM_ADDR update,
                                GM_ADDR updateAtt, GM_ADDR reset, GM_ADDR newGate, GM_ADDR hiddenNew,
                                GM_ADDR seqLength, GM_ADDR mask, GM_ADDR dwInput, GM_ADDR dwHidden,
                                GM_ADDR dbInput, GM_ADDR dbHidden, GM_ADDR dx, GM_ADDR dhPrev, GM_ADDR dwAtt,
                                GM_ADDR workspace, const DynamicAUGRUGradTilingData* tilingData)
    {
        (void)y;
        (void)mask;
        tiling_ = tilingData;
        T_ = tilingData->timeStep;
        B_ = tilingData->batchSize;
        H_ = tilingData->hiddenSize;
        I_ = tilingData->inputSize;
        hPad_ = tilingData->hPad;
        bTile_ = tilingData->bTile;
        hTile_ = tilingData->hTile;
        ubLength_ = tilingData->ubLength;
        threeH_ = GATE_NUM * H_;
        threeHPad_ = GATE_NUM * hPad_;
        tb_ = T_ * B_;
        padH_ = (hPad_ != H_);
        zSlot_ = (tilingData->gateOrder == DYNAMIC_AUGRU_GRAD_GATE_ZRH) ? 0 : 1;
        rSlot_ = 1 - zSlot_;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(x), tb_ * I_);
        wInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(weightInput), I_ * threeH_);
        wHiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(weightHidden), H_ * threeH_);
        attGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(weightAtt), tb_ * H_);
        initHGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(initH), B_ * H_);
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(h), tb_ * H_);
        dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dy), tb_ * H_);
        dhGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dh), B_ * H_);
        updateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(update), tb_ * H_);
        uAttGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(updateAtt), tb_ * H_);
        resetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(reset), tb_ * H_);
        newGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(newGate), tb_ * H_);
        hiddenNewGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(hiddenNew), tb_ * H_);
        if (tiling_->isSeqLength == 1) {
            seqLenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seqLength), B_);
        }

        dwInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dwInput), I_ * threeH_);
        dwHiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dwHidden), H_ * threeH_);
        dbInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dbInput), threeH_);
        dbHiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dbHidden), threeH_);
        dxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dx), tb_ * I_);
        dhPrevGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dhPrev), B_ * H_);
        dwAttGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dwAtt), tb_);

        // workspace布局（fp32元素）：dGh[TS,3H] dGi[TS,3H] hPrev[TS,H] dhPrevWs[B,H] dhFromH[B,H]
        // 布局：dGh[TS,3HPad] dGi[TS,3HPad] hPrev[TS,HPad] dhPrev[B,H] dhFromH[B,H]
        //       + (fp16/padH)权重padded副本 + (fp16)xFp32 + 输出padded中转区
        constexpr bool isHalfType = (sizeof(DTYPE) == 2);
        needWsCopy_ = isHalfType || padH_;          // 权重需pad/cast副本
        // K维防越界pad：dwInputMM/dwHiddenMM的K=tb，mmlib可能选baseK>tb，
        // dGh/dGi/hPrev按tbPad=Ceil(tb,16)行分配（pad行清零）
        tbPad_ = Ceil(tb_, static_cast<int64_t>(16)) * 16;
        __gm__ float* ws = reinterpret_cast<__gm__ float*>(GetUserWorkspace(workspace));
        int64_t off = 0;
        dGhGm_.SetGlobalBuffer(ws + off, tbPad_ * threeHPad_);
        off += tbPad_ * threeHPad_;
        dGiGm_.SetGlobalBuffer(ws + off, tbPad_ * threeHPad_);
        off += tbPad_ * threeHPad_;
        hPrevGm_.SetGlobalBuffer(ws + off, tbPad_ * hPad_);
        off += tbPad_ * hPad_;
        dhPrevWsGm_.SetGlobalBuffer(ws + off, B_ * hPad_); // dgateMM的C按N=HPad写（尾列垃圾）
        off += B_ * hPad_;
        dhFromHGm_.SetGlobalBuffer(ws + off, B_ * H_);
        off += B_ * H_;
        // 权重副本[H,3HPad]/[I,3HPad]：fp16或padH时从workspace分配，否则别名原始张量
        if (needWsCopy_) {
            // wHidden副本含尾行[H,HPad)整行零（供dgateMM的N=HPad读）
            wHiddenFp32Gm_.SetGlobalBuffer(ws + off, hPad_ * threeHPad_);
            off += hPad_ * threeHPad_;
            wInputFp32Gm_.SetGlobalBuffer(ws + off, I_ * threeHPad_);
            off += I_ * threeHPad_;
        } else {
            wHiddenFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weightHidden), H_ * threeH_);
            wInputFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weightInput), I_ * threeH_);
        }
        // x副本[TS,I]：仅fp16
        if constexpr (isHalfType) {
            xFp32Gm_.SetGlobalBuffer(ws + off, tb_ * I_);
            off += tb_ * I_;
        } else {
            xFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), tb_ * I_);
        }
        // 输出中转：dwInput/dwHidden的C为[rows,3HPad]（fp16恒需cast中转，
        // fp32仅padH时需行距中转）；dxFp32行距=I
        if constexpr (isHalfType) {
            dwInputFp32Gm_.SetGlobalBuffer(ws + off, I_ * threeHPad_);
            off += I_ * threeHPad_;
            dwHiddenFp32Gm_.SetGlobalBuffer(ws + off, hPad_ * threeHPad_); // M=HPad（尾行垃圾）
            off += hPad_ * threeHPad_;
            dxFp32Gm_.SetGlobalBuffer(ws + off, tb_ * I_);
        } else {
            if (padH_) {
                dwInputFp32Gm_.SetGlobalBuffer(ws + off, I_ * threeHPad_);
                off += I_ * threeHPad_;
                dwHiddenFp32Gm_.SetGlobalBuffer(ws + off, hPad_ * threeHPad_);
            } else {
                dwInputFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dwInput), I_ * threeH_);
                dwHiddenFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dwHidden), H_ * threeH_);
            }
            dxFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dx), tb_ * I_);
        }

        CalcMMOffsets();

        pipe.InitBuffer(vbGradH_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbHPrev_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbUpdate_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbUAtt_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbAtt_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbReset_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbNew_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbHN_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbGate_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbTmp_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbTmp2_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbTmp3_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbDNT_, ubLength_ * FP32_BYTES);
        pipe.InitBuffer(vbRowAcc_, MAX_ROW_ACC * FP32_BYTES);
        pipe.InitBuffer(vbRowSum_, MAX_ROW_ACC * FP32_BYTES);
        pipe.InitBuffer(vbReduceTmp_, REDUCE_TMP_ROWS * B32_REPEAT_ELEMS * FP32_BYTES);
        if constexpr (sizeof(DTYPE) == 2) {
            pipe.InitBuffer(stagingInQueue_, 1, ubLength_ * static_cast<int64_t>(sizeof(DTYPE)));
            pipe.InitBuffer(stagingOutQueue_, 1, ubLength_ * static_cast<int64_t>(sizeof(DTYPE)));
        }

        ubGradH_ = vbGradH_.Get<float>();
        ubHPrev_ = vbHPrev_.Get<float>();
        ubUpdate_ = vbUpdate_.Get<float>();
        ubUAtt_ = vbUAtt_.Get<float>();
        ubAtt_ = vbAtt_.Get<float>();
        ubReset_ = vbReset_.Get<float>();
        ubNew_ = vbNew_.Get<float>();
        ubHN_ = vbHN_.Get<float>();
        ubGate_ = vbGate_.Get<float>();
        ubTmp_ = vbTmp_.Get<float>();
        ubTmp2_ = vbTmp2_.Get<float>();
        ubTmp3_ = vbTmp3_.Get<float>();
        ubDNT_ = vbDNT_.Get<float>();
        ubRowAcc_ = vbRowAcc_.Get<float>();
        ubRowSum_ = vbRowSum_.Get<float>();
        ubReduceTmp_ = vbReduceTmp_.Get<float>();
    }

    // K维pad行清零：dGh/dGi的[tb,tbPad)行、hPrev的[tb,tbPad)行
    __aicore__ inline void ZeroKPadRows()
    {
        int64_t padRows = tbPad_ - tb_;
        if (padRows <= 0) {
            return;
        }
        ZeroKPadRegion(dGhGm_, padRows, threeHPad_);
        ZeroKPadRegion(dGiGm_, padRows, threeHPad_);
        ZeroKPadRegion(hPrevGm_, padRows, hPad_);
    }

    // 单区域清零：[start+tb*stride起)的rows行×stride列，按核分片
    __aicore__ inline void ZeroKPadRegion(GlobalTensor<float>& gm, int64_t rows, int64_t stride)
    {
        int64_t total = rows * stride;
        for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * ubLength_; start < total;
             start += static_cast<int64_t>(GetBlockNum()) * ubLength_) {
            int64_t cnt = Min(ubLength_, total - start);
            int64_t cntAligned = Ceil(cnt, FP32_ALIGN) * FP32_ALIGN;
            Duplicate(ubTmp2_, 0.0f, static_cast<int32_t>(cntAligned));
            PipeBarrier<PIPE_V>();
            CopyOutTileF(gm, ubTmp2_, start + tb_ * stride, 1, cnt, cnt, cntAligned);
        }
    }

    __aicore__ inline void Process()
    {
        ZeroKPadRows();
        if (needWsCopy_) {
            // fp16或H非对齐：先做权重/输入副本的fp32化+pad（cube路径统一fp32/padded）
            CastInputToFp32();
            SyncAll();
        }

        // 注意：尾MM的SetTensorA/B必须在BPTT写出dGi/dGh之后调用
        // （在写入前SetTensor会导致cube侧读到陈旧数据——950 mmlib GM模式实测）
        if (GetBlockIdx() < dgateMMTiling_.usedCoreNum) {
            dgateMM.SetTensorB(wHiddenFp32Gm_[dgateOff_.bOffset], true);
        }

        InitDhPrev();
        for (int64_t t = T_ - 1; t >= 0; t--) {
            ProcessVector(t);
            SyncAll();
            ProcessDgateMM(t);
            SyncAll();
            AccumulateDhPrev(t);
        }
        // bias归约先于尾MM（向量读dGi/dGh，避开cube读后的潜在一致性问题）
        SyncAll();
        ProcessBiasReduce(dGiGm_, dbInputGm_);
        ProcessBiasReduce(dGhGm_, dbHiddenGm_);
        ProcessDwInputMM();
        ProcessDwHiddenMM();
        ProcessDxMM();

        SyncAll();
        WriteBackOutputs();
        // 结尾排空MTE3：fp16队列路径的写出无逐次MTE3完成等待，
        // kernel退出前必须等待所有挂起MTE3落盘（否则尾部写出被丢弃）
        SyncM3toV();
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline int64_t Ceil(int64_t a, int64_t b) { return (a + b - 1) / b; }

    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return (a < b) ? a : b; }

    __aicore__ inline void SyncM2toV()
    {
        event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
    }

    __aicore__ inline void SyncVtoM2Wait()
    {
        // MTE2等待V与MTE3完成：防止本缓冲上一轮的V消费/MTE3读出未结束时被新一轮MTE2载入覆盖
        event_t evV = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(evV);
        WaitFlag<HardEvent::V_MTE2>(evV);
        event_t evM3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(evM3);
        WaitFlag<HardEvent::MTE3_MTE2>(evM3);
    }

    __aicore__ inline void SyncVtoM3()
    {
        event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
    }

    __aicore__ inline void SyncM3toV()
    {
        event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventId);
        WaitFlag<HardEvent::MTE3_V>(eventId);
    }

    // ---- GM(DTYPE, 可为fp16) [rows,len] -> UB fp32 ----
    __aicore__ inline void CopyInTile(GlobalTensor<DTYPE>& gm, LocalTensor<float>& ub, int64_t gmOffset,
                                      int64_t rows, int64_t len, int64_t gmRowStride, int64_t ubRowStride)
    {
        if constexpr (sizeof(DTYPE) == 2) {
            SyncVtoM2Wait();
            LocalTensor<DTYPE> staging = stagingInQueue_.template AllocTensor<DTYPE>();
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * sizeof(DTYPE)),
                                 static_cast<uint32_t>((gmRowStride - len) * sizeof(DTYPE)),
                                 static_cast<uint32_t>((ubRowStride - len) * sizeof(DTYPE)), 0);
            DataCopyPadExtParams<DTYPE> pp(true, 0, 0, 0);
            DataCopyPad(staging, gm[gmOffset], cp, pp);
            stagingInQueue_.EnQue(staging);
            LocalTensor<DTYPE> stagingReady = stagingInQueue_.template DeQue<DTYPE>();
            Cast(ub, stagingReady, RoundMode::CAST_NONE, static_cast<int32_t>(rows * ubRowStride));
            PipeBarrier<PIPE_V>();
            stagingInQueue_.FreeTensor(stagingReady);
        } else {
            SyncVtoM2Wait();
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * sizeof(DTYPE)),
                                 static_cast<uint32_t>((gmRowStride - len) * sizeof(DTYPE)),
                                 static_cast<uint32_t>((ubRowStride - len) * sizeof(DTYPE)), 0);
            DataCopyPadExtParams<DTYPE> pp(true, 0, 0, 0);
            DataCopyPad(ub, gm[gmOffset], cp, pp);
            SyncM2toV();
        }
    }

    // ---- GM fp32 [rows,len] -> UB fp32 ----
    __aicore__ inline void CopyInTileF(GlobalTensor<float>& gm, LocalTensor<float>& ub, int64_t gmOffset,
                                       int64_t rows, int64_t len, int64_t gmRowStride, int64_t ubRowStride)
    {
        SyncVtoM2Wait();
        DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * FP32_BYTES),
                             static_cast<uint32_t>((gmRowStride - len) * FP32_BYTES),
                             static_cast<uint32_t>((ubRowStride - len) * FP32_BYTES), 0);
        DataCopyPadExtParams<float> pp(true, 0, 0, 0);
        DataCopyPad(ub, gm[gmOffset], cp, pp);
        SyncM2toV();
    }

    // ---- GM fp32 [rows,len] -> UB fp32[ubOffset起] ----
    __aicore__ inline void CopyInTileFOff(GlobalTensor<float>& gm, LocalTensor<float>& ub, int64_t ubOffset,
                                          int64_t gmOffset, int64_t rows, int64_t len, int64_t gmRowStride,
                                          int64_t ubRowStride)
    {
        SyncVtoM2Wait();
        DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * FP32_BYTES),
                             static_cast<uint32_t>((gmRowStride - len) * FP32_BYTES),
                             static_cast<uint32_t>((ubRowStride - len) * FP32_BYTES), 0);
        DataCopyPadExtParams<float> pp(true, 0, 0, 0);
        DataCopyPad(ub[ubOffset], gm[gmOffset], cp, pp);
        SyncM2toV();
    }

    // ---- GM(DTYPE) [rows,len] -> UB fp32[ubOffset起]（fp16经staging队列转） ----
    __aicore__ inline void CopyInTileOffT(GlobalTensor<DTYPE>& gm, LocalTensor<float>& ub, int64_t ubOffset,
                                          int64_t gmOffset, int64_t rows, int64_t len, int64_t gmRowStride,
                                          int64_t ubRowStride)
    {
        if constexpr (sizeof(DTYPE) == 2) {
            SyncVtoM2Wait();
            LocalTensor<DTYPE> staging = stagingInQueue_.template AllocTensor<DTYPE>();
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * sizeof(DTYPE)),
                                 static_cast<uint32_t>((gmRowStride - len) * sizeof(DTYPE)),
                                 static_cast<uint32_t>((ubRowStride - len) * sizeof(DTYPE)), 0);
            DataCopyPadExtParams<DTYPE> pp(true, 0, 0, 0);
            DataCopyPad(staging, gm[gmOffset], cp, pp);
            stagingInQueue_.EnQue(staging);
            LocalTensor<DTYPE> stagingReady = stagingInQueue_.template DeQue<DTYPE>();
            Cast(ub[ubOffset], stagingReady, RoundMode::CAST_NONE, static_cast<int32_t>(rows * len));
            PipeBarrier<PIPE_V>();
            stagingInQueue_.FreeTensor(stagingReady);
        } else {
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * sizeof(DTYPE)),
                                 static_cast<uint32_t>((gmRowStride - len) * sizeof(DTYPE)),
                                 static_cast<uint32_t>((ubRowStride - len) * sizeof(DTYPE)), 0);
            SyncVtoM2Wait();
            DataCopyPadExtParams<DTYPE> pp(true, 0, 0, 0);
            DataCopyPad(ub[ubOffset], gm[gmOffset], cp, pp);
            SyncM2toV();
        }
    }

    // ---- UB fp32 -> GM(DTYPE, 可为fp16) [rows,len] ----
    __aicore__ inline void CopyOutTile(GlobalTensor<DTYPE>& gm, LocalTensor<float>& ub, int64_t gmOffset,
                                       int64_t rows, int64_t len, int64_t gmRowStride, int64_t ubRowStride)
    {
        if constexpr (sizeof(DTYPE) == 2) {
            LocalTensor<DTYPE> staging = stagingOutQueue_.template AllocTensor<DTYPE>();
            Cast(staging, ub, RoundMode::CAST_RINT, static_cast<int32_t>(rows * ubRowStride));
            PipeBarrier<PIPE_V>();
            stagingOutQueue_.EnQue(staging);
            LocalTensor<DTYPE> stagingReady = stagingOutQueue_.template DeQue<DTYPE>();
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * sizeof(DTYPE)),
                                 static_cast<uint32_t>((ubRowStride - len) * sizeof(DTYPE)),
                                 static_cast<uint32_t>((gmRowStride - len) * sizeof(DTYPE)), 0);
            DataCopyPad(gm[gmOffset], stagingReady, cp);
            stagingOutQueue_.FreeTensor(stagingReady);
        } else {
            SyncVtoM3();
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * sizeof(DTYPE)),
                                 static_cast<uint32_t>((ubRowStride - len) * sizeof(DTYPE)),
                                 static_cast<uint32_t>((gmRowStride - len) * sizeof(DTYPE)), 0);
            DataCopyPad(gm[gmOffset], ub, cp);
            SyncM3toV();
        }
    }

    // ---- UB fp32 -> GM fp32 [rows,len] ----
    __aicore__ inline void CopyOutTileF(GlobalTensor<float>& gm, LocalTensor<float>& ub, int64_t gmOffset,
                                        int64_t rows, int64_t len, int64_t gmRowStride, int64_t ubRowStride)
    {
        SyncVtoM3();
        DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * FP32_BYTES),
                             static_cast<uint32_t>((ubRowStride - len) * FP32_BYTES),
                             static_cast<uint32_t>((gmRowStride - len) * FP32_BYTES), 0);
        DataCopyPad(gm[gmOffset], ub, cp);
        SyncM3toV();
    }

    // ---- UB fp32[ubOffset起] -> GM fp32 [rows,len] ----
    __aicore__ inline void CopyOutTileFOff(GlobalTensor<float>& gm, LocalTensor<float>& ub, int64_t ubOffset,
                                           int64_t gmOffset, int64_t rows, int64_t len, int64_t gmRowStride,
                                           int64_t ubRowStride)
    {
        SyncVtoM3();
        DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(len * FP32_BYTES),
                             static_cast<uint32_t>((ubRowStride - len) * FP32_BYTES),
                             static_cast<uint32_t>((gmRowStride - len) * FP32_BYTES), 0);
        DataCopyPad(gm[gmOffset], ub[ubOffset], cp);
        SyncM3toV();
    }

    __aicore__ inline bool GetCoreRows(int64_t& mStart, int64_t& mCnt)
    {
        int64_t blockDim = GetBlockNum();
        int64_t bPerCore = Ceil(B_, blockDim);
        int64_t usedCores = Ceil(B_, bPerCore);
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= usedCores) {
            mCnt = 0;
            return false;
        }
        mStart = blockIdx * bPerCore;
        mCnt = Min(bPerCore, B_ - mStart);
        return mCnt > 0;
    }

    // 行归约: src[rows, colAlign] -> dst[rows]，参照layer_norm_grad_v3的LastReduceSum
    __aicore__ inline void ReduceRows(LocalTensor<float>& dst, LocalTensor<float>& src, int64_t rows,
                                      int64_t colAlign)
    {
        PipeBarrier<PIPE_V>();
        if (colAlign <= B32_REPEAT_ELEMS) {
            int64_t loops = rows / MAX_REDUCE_REPEAT;
            int64_t rem = rows - loops * MAX_REDUCE_REPEAT;
            for (int64_t i = 0; i < loops; i++) {
                WholeReduceSum(dst[i * MAX_REDUCE_REPEAT], src[i * MAX_REDUCE_REPEAT * colAlign],
                               static_cast<int32_t>(colAlign), static_cast<int32_t>(MAX_REDUCE_REPEAT), 1, 1,
                               static_cast<int32_t>(colAlign / FP32_ALIGN));
            }
            if (rem != 0) {
                WholeReduceSum(dst[loops * MAX_REDUCE_REPEAT], src[loops * MAX_REDUCE_REPEAT * colAlign],
                               static_cast<int32_t>(colAlign), static_cast<int32_t>(rem), 1, 1,
                               static_cast<int32_t>(colAlign / FP32_ALIGN));
            }
        } else {
            DataCopyParams copyParams;
            copyParams.blockCount = static_cast<uint16_t>(rows);
            copyParams.blockLen = static_cast<uint16_t>(B32_REPEAT_ELEMS / FP32_ALIGN);
            copyParams.srcStride = static_cast<uint16_t>(colAlign / FP32_ALIGN - B32_REPEAT_ELEMS / FP32_ALIGN);
            copyParams.dstStride = 0;
            DataCopy(ubReduceTmp_, src, copyParams);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams addParams;
            addParams.dstBlkStride = 1;
            addParams.src0BlkStride = 1;
            addParams.src1BlkStride = 1;
            addParams.dstRepStride = B32_REPEAT_ELEMS / FP32_ALIGN;
            addParams.src0RepStride = B32_REPEAT_ELEMS / FP32_ALIGN;
            addParams.src1RepStride = colAlign / FP32_ALIGN;
            int64_t colLoops = colAlign / B32_REPEAT_ELEMS;
            int64_t remCol = colAlign - colLoops * B32_REPEAT_ELEMS;
            for (int64_t i = 1; i < colLoops; i++) {
                Add(ubReduceTmp_, ubReduceTmp_, src[i * B32_REPEAT_ELEMS], B32_REPEAT_ELEMS,
                    static_cast<int32_t>(rows), addParams);
                PipeBarrier<PIPE_V>();
            }
            if (remCol != 0) {
                Add(ubReduceTmp_, ubReduceTmp_, src[colLoops * B32_REPEAT_ELEMS], remCol,
                    static_cast<int32_t>(rows), addParams);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(dst, ubReduceTmp_, B32_REPEAT_ELEMS, static_cast<int32_t>(rows), 1, 1,
                           B32_REPEAT_ELEMS / FP32_ALIGN);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CalcMMTail(TCubeTiling& param, MMTail& t)
    {
        t.mLoop = Ceil(param.M, param.singleCoreM);
        t.nLoop = Ceil(param.N, param.singleCoreN);
        int64_t blockIdx = GetBlockIdx();
        t.mIdx = (t.mLoop <= 1) ? 0 : (blockIdx / t.nLoop);
        t.nIdx = (t.nLoop <= 1) ? 0 : (blockIdx % t.nLoop);
        t.tailM = param.M - (t.mLoop - 1) * param.singleCoreM;
        t.tailN = param.N - (t.nLoop - 1) * param.singleCoreN;
    }

    __aicore__ inline void ApplyMMTail(matmul::Matmul<MMAtype, MMAtypeTrans, MMAtype, MMBiasType>& mm,
                                       TCubeTiling& param, MMTail& t)
    {
        if (t.nIdx == t.nLoop - 1 && t.mIdx == t.mLoop - 1) {
            mm.SetTail(t.tailM, t.tailN);
        } else if (t.nIdx == t.nLoop - 1) {
            mm.SetTail(param.singleCoreM, t.tailN);
        } else if (t.mIdx == t.mLoop - 1) {
            mm.SetTail(t.tailM, param.singleCoreN);
        }
    }

    __aicore__ inline void ApplyMMTailTransA(matmul::Matmul<MMAtypeTrans, MMAtype, MMAtype, MMBiasType>& mm,
                                             TCubeTiling& param, MMTail& t)
    {
        if (t.nIdx == t.nLoop - 1 && t.mIdx == t.mLoop - 1) {
            mm.SetTail(t.tailM, t.tailN);
        } else if (t.nIdx == t.nLoop - 1) {
            mm.SetTail(param.singleCoreM, t.tailN);
        } else if (t.mIdx == t.mLoop - 1) {
            mm.SetTail(t.tailM, param.singleCoreN);
        }
    }

    __aicore__ inline void CalcMMOffsets()
    {
        dgateMMTiling_ = tiling_->dgateMMParam;
        dwInputMMTiling_ = tiling_->dwInputMMParam;
        dwHiddenMMTiling_ = tiling_->dwHiddenMMParam;
        dxMMTiling_ = tiling_->dxMMParam;

        CalcMMTail(dgateMMTiling_, dgateTail_);
        CalcMMTail(dwInputMMTiling_, dwInputTail_);
        CalcMMTail(dwHiddenMMTiling_, dwHiddenTail_);
        CalcMMTail(dxMMTiling_, dxTail_);

        // MM1: A=dGh[B,3HPad]不转置(行偏移*3HPad), B=wHiddenFp32[H,3HPad]转置(行偏移*3HPad), C=dhPrevWs[B,H]
        dgateOff_.aOffset = dgateTail_.mIdx * dgateMMTiling_.singleCoreM * threeHPad_;
        dgateOff_.bOffset = dgateTail_.nIdx * dgateMMTiling_.singleCoreN * threeHPad_;
        dgateOff_.cOffset = dgateTail_.mIdx * hPad_ * dgateMMTiling_.singleCoreM +
                            dgateTail_.nIdx * dgateMMTiling_.singleCoreN;
        // MM2: A=xFp32[TB,I]转置(列偏移), B=dGi[TB,3HPad]不转置(列偏移), C=dwInputFp32[I,3HPad]
        dwInputOff_.aOffset = dwInputTail_.mIdx * dwInputMMTiling_.singleCoreM;
        dwInputOff_.bOffset = dwInputTail_.nIdx * dwInputMMTiling_.singleCoreN;
        dwInputOff_.cOffset = dwInputTail_.mIdx * threeHPad_ * dwInputMMTiling_.singleCoreM +
                              dwInputTail_.nIdx * dwInputMMTiling_.singleCoreN;
        // MM3: A=hPrev[TB,HPad]转置(列偏移), B=dGh[TB,3HPad]不转置(列偏移), C=dwHiddenFp32[H,3HPad]
        dwHiddenOff_.aOffset = dwHiddenTail_.mIdx * dwHiddenMMTiling_.singleCoreM;
        dwHiddenOff_.bOffset = dwHiddenTail_.nIdx * dwHiddenMMTiling_.singleCoreN;
        dwHiddenOff_.cOffset = dwHiddenTail_.mIdx * threeHPad_ * dwHiddenMMTiling_.singleCoreM +
                               dwHiddenTail_.nIdx * dwHiddenMMTiling_.singleCoreN;
        // MM4: A=dGi[TB,3HPad]不转置(行偏移*3HPad), B=wInputFp32[I,3HPad]转置(行偏移*3HPad), C=dxFp32[TB,I]
        dxOff_.aOffset = dxTail_.mIdx * dxMMTiling_.singleCoreM * threeHPad_;
        dxOff_.bOffset = dxTail_.nIdx * dxMMTiling_.singleCoreN * threeHPad_;
        dxOff_.cOffset = dxTail_.mIdx * I_ * dxMMTiling_.singleCoreM + dxTail_.nIdx * dxMMTiling_.singleCoreN;
    }

    // 权重padded副本：[rows,3H] -> [rowsPad,3HPad]。分槽分块拷入（块宽<=ubLength，
    // 支持任意H），槽尾[H,HPad)清零；尾行[rows,padRows)整行清零。
    // matmul的N/K维pad区恒0无贡献
    __aicore__ inline void CastWeightPadded(GlobalTensor<DTYPE>& src, GlobalTensor<float>& dst, int64_t dstRows,
                                             int64_t padRows)
    {
        int64_t hTail = hPad_ - H_;
        for (int64_t r = GetBlockIdx(); r < padRows; r += GetBlockNum()) {
            if (r < dstRows) {
                for (int64_t slot = 0; slot < GATE_NUM; slot++) {
                    for (int64_t c0 = 0; c0 < H_; c0 += ubLength_) {
                        int64_t cnt = Min(ubLength_, H_ - c0);
                        int64_t cntAligned = Ceil(cnt, FP32_ALIGN) * FP32_ALIGN;
                        CopyInTileOffT(src, ubTmp3_, 0, r * threeH_ + slot * H_ + c0, 1, cnt, threeH_, cntAligned);
                        CopyOutTileF(dst, ubTmp3_, r * threeHPad_ + slot * hPad_ + c0, 1, cnt, threeHPad_, cntAligned);
                    }
                    if (hTail > 0) {
                        Duplicate(ubTmp3_, 0.0f, static_cast<int32_t>(hTail));
                        PipeBarrier<PIPE_V>();
                        CopyOutTileF(dst, ubTmp3_, r * threeHPad_ + slot * hPad_ + H_, 1, hTail, hTail, hTail);
                    }
                }
            } else {
                // 尾行：整行清零
                for (int64_t c0 = 0; c0 < threeHPad_; c0 += ubLength_) {
                    int64_t cnt = Min(ubLength_, threeHPad_ - c0);
                    int64_t cntAligned = Ceil(cnt, FP32_ALIGN) * FP32_ALIGN;
                    Duplicate(ubTmp3_, 0.0f, static_cast<int32_t>(cntAligned));
                    PipeBarrier<PIPE_V>();
                    CopyOutTileF(dst, ubTmp3_, r * threeHPad_ + c0, 1, cnt, threeHPad_, cntAligned);
                }
            }
        }
    }

    // fp16/padH模式：x/w_input/w_hidden -> fp32副本（权重padded行距3HPad，pad列清0）
    __aicore__ inline void CastInputToFp32()
    {
        // x：仅fp16需要（行距I原样）
        if constexpr (sizeof(DTYPE) == 2) {
            int64_t total = tb_ * I_;
            int64_t chunk = bTile_ * hTile_;
            int64_t rows = Ceil(total, chunk);
            for (int64_t blk = GetBlockIdx(); blk < rows; blk += GetBlockNum()) {
                int64_t start = blk * chunk;
                int64_t cnt = Min(chunk, total - start);
                if (cnt <= 0) {
                    continue;
                }
                CopyInTile(xGm_, ubTmp_, start, 1, cnt, cnt, Ceil(cnt, FP32_ALIGN) * FP32_ALIGN);
                CopyOutTileF(xFp32Gm_, ubTmp_, start, 1, cnt, cnt, Ceil(cnt, FP32_ALIGN) * FP32_ALIGN);
            }
        }
        // 权重：needWsCopy_时按[H,3HPad]/[I,3HPad] padded行距复制（每行3H拷入+pad清0）
        if (needWsCopy_) {
            CastWeightPadded(wHiddenGm_, wHiddenFp32Gm_, H_, hPad_);
            CastWeightPadded(wInputGm_, wInputFp32Gm_, I_, I_);
        }
    }

    // 行回写：padded中转[rowsN,3HPad]（z/pad/r/pad/n槽布局）-> 紧凑输出[rowsN,3H]
    // padH时须逐槽拷贝（整行连续拷会把pad区带进输出）；对齐时整行拷贝即可；
    // 两者均按ubLength分块（支持任意H）
    __aicore__ inline void WriteBackRows(GlobalTensor<DTYPE>& dstGm, GlobalTensor<float>& srcGm, int64_t rowsN)
    {
        if (!padH_) {
            for (int64_t r = GetBlockIdx(); r < rowsN; r += GetBlockNum()) {
                for (int64_t c0 = 0; c0 < threeH_; c0 += ubLength_) {
                    int64_t cnt = Min(ubLength_, threeH_ - c0);
                    int64_t cntAligned = Ceil(cnt, FP32_ALIGN) * FP32_ALIGN;
                    CopyInTileF(srcGm, ubTmp_, r * threeHPad_ + c0, 1, cnt, threeHPad_, cntAligned);
                    CopyOutTile(dstGm, ubTmp_, r * threeH_ + c0, 1, cnt, threeH_, cntAligned);
                }
            }
            return;
        }
        for (int64_t r = GetBlockIdx(); r < rowsN; r += GetBlockNum()) {
            if (r >= H_) {
                break; // M=HPad时尾行[H,HPad)为垃圾，不写回
            }
            for (int64_t slot = 0; slot < GATE_NUM; slot++) {
                for (int64_t c0 = 0; c0 < H_; c0 += ubLength_) {
                    int64_t cnt = Min(ubLength_, H_ - c0);
                    int64_t cntAligned = Ceil(cnt, FP32_ALIGN) * FP32_ALIGN;
                    CopyInTileF(srcGm, ubTmp_, r * threeHPad_ + slot * hPad_ + c0, 1, cnt, threeHPad_, cntAligned);
                    CopyOutTile(dstGm, ubTmp_, r * threeH_ + slot * H_ + c0, 1, cnt, threeH_, cntAligned);
                }
            }
        }
    }

    // 输出中转回写：dw_input/dw_hidden从padded C中转拷回[H,3H]紧凑输出；
    // fp16额外做fp32->half转换（dx行距=I无pad，fp32直写、fp16转出）。
    // fp32+H对齐时C本就直写输出张量（dwInputFp32/dwHiddenFp32别名输出），无需回写
    __aicore__ inline void WriteBackOutputs()
    {
        if (needWsCopy_) {
            // dw_input/dw_hidden：行距3HPad -> 紧凑3H（fp32中转仅padH时存在；fp16恒存在）
            WriteBackRows(dwInputGm_, dwInputFp32Gm_, I_);
            WriteBackRows(dwHiddenGm_, dwHiddenFp32Gm_, hPad_); // M=HPad，内部裁剪到H行
        }
        // dx：fp16时从fp32副本转half（行距I）；fp32已直写输出
        if constexpr (sizeof(DTYPE) == 2) {
            int64_t total = tb_ * I_;
            int64_t chunk = bTile_ * hTile_;
            int64_t rows = Ceil(total, chunk);
            for (int64_t blk = GetBlockIdx(); blk < rows; blk += GetBlockNum()) {
                int64_t start = blk * chunk;
                int64_t cnt = Min(chunk, total - start);
                if (cnt <= 0) {
                    continue;
                }
                CopyInTileF(dxFp32Gm_, ubTmp_, start, 1, cnt, cnt, Ceil(cnt, FP32_ALIGN) * FP32_ALIGN);
                CopyOutTile(dxGm_, ubTmp_, start, 1, cnt, cnt, Ceil(cnt, FP32_ALIGN) * FP32_ALIGN);
            }
        }
    }

    __aicore__ inline void InitDhPrev()
    {
        int64_t mStart = 0;
        int64_t mCnt = 0;
        if (!GetCoreRows(mStart, mCnt)) {
            return;
        }
        for (int64_t bOff = 0; bOff < mCnt; bOff += bTile_) {
            int64_t bRows = Min(bTile_, mCnt - bOff);
            int64_t hTiles = Ceil(H_, hTile_);
            for (int64_t ht = 0; ht < hTiles; ht++) {
                int64_t hOff = ht * hTile_;
                int64_t hLen = Min(hTile_, H_ - hOff);
                int64_t hAligned = Ceil(hLen, FP32_ALIGN) * FP32_ALIGN;
                CopyInTile(dhGm_, ubTmp_, (mStart + bOff) * H_ + hOff, bRows, hLen, H_, hAligned);
                CopyOutTileF(dhPrevWsGm_, ubTmp_, (mStart + bOff) * hPad_ + hOff, bRows, hLen, hPad_, hAligned);
            }
        }
    }

    // pad区清零：dGi/dGh行内三槽尾[H,HPad)、hPrev行尾[H,HPad)
    // （每(t,b)行执行一次；pad列恒0保证dw_input/dx/dw_hidden的matmul无贡献）
    __aicore__ inline void ZeroPadRows(int64_t t, int64_t bStart, int64_t bRows)
    {
        if (!padH_) {
            return;
        }
        int64_t hTail = hPad_ - H_;
        int64_t rows = bRows;
        while (rows > 0) {
            int64_t cnt = Min(rows, Min(ubLength_ / hPad_, bTile_));
            if (cnt <= 0) {
                cnt = 1;
            }
            Duplicate(ubTmp2_, 0.0f, static_cast<int32_t>(Min(hTail, ubLength_)));
            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < cnt; r++) {
                int64_t row = t * B_ + bStart + r;
                // dGi/dGh三槽尾 + hPrev行尾（每次清一行尾，借用ubTmp2_头部）
                for (int64_t slot = 0; slot < 3; slot++) {
                    CopyOutTileF(dGiGm_, ubTmp2_, row * threeHPad_ + slot * hPad_ + H_, 1, hTail, hTail, hTail);
                    CopyOutTileF(dGhGm_, ubTmp2_, row * threeHPad_ + slot * hPad_ + H_, 1, hTail, hTail, hTail);
                }
                CopyOutTileF(hPrevGm_, ubTmp2_, row * hPad_ + H_, 1, hTail, hTail, hTail);
            }
            bStart += cnt;
            rows -= cnt;
        }
    }

    __aicore__ inline void ProcessVector(int64_t t)
    {
        int64_t mStart = 0;
        int64_t mCnt = 0;
        if (!GetCoreRows(mStart, mCnt)) {
            return;
        }
        int64_t hTiles = Ceil(H_, hTile_);
        for (int64_t bOff = 0; bOff < mCnt; bOff += bTile_) {
            int64_t bRows = Min(bTile_, mCnt - bOff);
            Duplicate(ubRowAcc_, 0.0f, static_cast<int32_t>(bRows));
            PipeBarrier<PIPE_V>();
            for (int64_t ht = 0; ht < hTiles; ht++) {
                ProcessVectorHTile(t, mStart + bOff, bRows, ht);
            }
            StoreDwAtt(t, mStart + bOff, bRows);
        }
        // pad区清零（每个核负责的行，逐批执行）
        ZeroPadRows(t, mStart, mCnt);
    }

    __aicore__ inline void ProcessVectorHTile(int64_t t, int64_t bStart, int64_t bRows, int64_t ht)
    {
        int64_t hOff = ht * hTile_;
        int64_t hLen = Min(hTile_, H_ - hOff);
        int64_t hAligned = Ceil(hLen, FP32_ALIGN) * FP32_ALIGN;
        int64_t blkAligned = bRows * hAligned;

        int64_t tbhOff = t * B_ * H_ + bStart * H_ + hOff;
        int64_t giRowOff = (t * B_ + bStart) * threeHPad_ + hOff; // dGi/dGh行距3HPad
        int64_t giSlotStride = hPad_;                              // 槽位偏移HPad
        int64_t bhOff = bStart * H_ + hOff;

        // 1. grad_h_t = mask[t] * dhPrevWs + dy[t]（融合掩码生成，等价RnnGenMaskV2语义）
        CopyInTile(dyGm_, ubGradH_, tbhOff, bRows, hLen, H_, hAligned);
        CopyInTileF(dhPrevWsGm_, ubTmp_, bStart * hPad_ + hOff, bRows, hLen, hPad_, hAligned);
        if (tiling_->isSeqLength == 1) {
            for (int64_t r = 0; r < bRows; r++) {
                int64_t b = bStart + r;
                float mask = (t < static_cast<int64_t>(seqLenGm_.GetValue(b))) ? 1.0f : 0.0f;
                if (mask != 1.0f) {
                    Muls(ubTmp_[r * hAligned], ubTmp_[r * hAligned], mask, static_cast<int32_t>(hAligned));
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Add(ubGradH_, ubGradH_, ubTmp_, static_cast<int32_t>(blkAligned));

        // 2. 加载门控与前向隐状态
        CopyInTile(updateGm_, ubUpdate_, tbhOff, bRows, hLen, H_, hAligned);
        CopyInTile(uAttGm_, ubUAtt_, tbhOff, bRows, hLen, H_, hAligned);
        CopyInTile(attGm_, ubAtt_, tbhOff, bRows, hLen, H_, hAligned);
        CopyInTile(resetGm_, ubReset_, tbhOff, bRows, hLen, H_, hAligned);
        CopyInTile(newGm_, ubNew_, tbhOff, bRows, hLen, H_, hAligned);
        CopyInTile(hiddenNewGm_, ubHN_, tbhOff, bRows, hLen, H_, hAligned);
        if (t == 0) {
            CopyInTile(initHGm_, ubHPrev_, bhOff, bRows, hLen, H_, hAligned);
        } else {
            CopyInTile(hGm_, ubHPrev_, (t - 1) * B_ * H_ + bStart * H_ + hOff, bRows, hLen, H_, hAligned);
        }

        Duplicate(ubGate_, 1.0f, static_cast<int32_t>(blkAligned));
        PipeBarrier<PIPE_V>();

        // 3. dhFromH = grad_h_t * update_att（下一步h通路），写fp32 workspace
        Mul(ubTmp_, ubGradH_, ubUAtt_, static_cast<int32_t>(blkAligned));
        CopyOutTileF(dhFromHGm_, ubTmp_, bhOff, bRows, hLen, H_, hAligned);


        // 4. hPrev写workspace（供dw_hidden matmul使用，行距HPad）
        CopyOutTileF(hPrevGm_, ubHPrev_, (t * B_ + bStart) * hPad_ + hOff, bRows, hLen, hPad_, hAligned);

        // 5. dnt = grad_h_t * (1-u) * (1-n^2) -> dGi[n]
        Sub(ubTmp_, ubGate_, ubUAtt_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp2_, ubGradH_, ubTmp_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp_, ubNew_, ubNew_, static_cast<int32_t>(blkAligned));
        Sub(ubTmp_, ubGate_, ubTmp_, static_cast<int32_t>(blkAligned));
        Mul(ubDNT_, ubTmp2_, ubTmp_, static_cast<int32_t>(blkAligned));
        CopyOutTileF(dGiGm_, ubDNT_, giRowOff + 2 * giSlotStride, bRows, hLen, threeHPad_, hAligned);

        // 6. dn_h = dnt * r -> dGh[n]
        Mul(ubTmp2_, ubDNT_, ubReset_, static_cast<int32_t>(blkAligned));
        CopyOutTileF(dGhGm_, ubTmp2_, giRowOff + 2 * giSlotStride, bRows, hLen, threeHPad_, hAligned);

        // 7. dr = dnt * r * (1-r) * hidden_new -> dGi[r], dGh[r]
        Sub(ubTmp_, ubGate_, ubReset_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp_, ubTmp_, ubReset_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp_, ubTmp_, ubHN_, static_cast<int32_t>(blkAligned));
        Mul(ubHN_, ubDNT_, ubTmp_, static_cast<int32_t>(blkAligned));
        CopyOutTileF(dGiGm_, ubHN_, giRowOff + rSlot_ * giSlotStride, bRows, hLen, threeHPad_, hAligned);
        CopyOutTileF(dGhGm_, ubHN_, giRowOff + rSlot_ * giSlotStride, bRows, hLen, threeHPad_, hAligned);

        // 8. ghn = grad_h_t * (hp - n)，dz = ghn * (1-att) * z * (1-z) -> dGi[z], dGh[z]
        Sub(ubTmp_, ubHPrev_, ubNew_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp3_, ubGradH_, ubTmp_, static_cast<int32_t>(blkAligned));
        Sub(ubTmp_, ubGate_, ubAtt_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp2_, ubTmp3_, ubTmp_, static_cast<int32_t>(blkAligned));
        Sub(ubTmp_, ubGate_, ubUpdate_, static_cast<int32_t>(blkAligned));
        Mul(ubTmp_, ubTmp_, ubUpdate_, static_cast<int32_t>(blkAligned));
        Mul(ubAtt_, ubTmp2_, ubTmp_, static_cast<int32_t>(blkAligned));
        CopyOutTileF(dGiGm_, ubAtt_, giRowOff + zSlot_ * giSlotStride, bRows, hLen, threeHPad_, hAligned);
        CopyOutTileF(dGhGm_, ubAtt_, giRowOff + zSlot_ * giSlotStride, bRows, hLen, threeHPad_, hAligned);

        // 9. dw_att_t = -(ghn * z)，逐行归约累加
        Mul(ubTmp2_, ubTmp3_, ubUpdate_, static_cast<int32_t>(blkAligned));
        Muls(ubTmp2_, ubTmp2_, -1.0f, static_cast<int32_t>(blkAligned));
        PipeBarrier<PIPE_V>();
        if (hLen < hAligned) {
            // 尾tile gap列清零。正常路径下gap恒0（CopyIn系列DataCopyPad开启isPad
            // 零填充，下游逐元素计算继承0），此标量清零仅为冗余保护：标量写与
            // 后续向量归约间无硬件屏障（auto_sync=false下不可靠），不可作为
            // 正确性依赖
            for (int64_t r = 0; r < bRows; r++) {
                for (int64_t j = hLen; j < hAligned; j++) {
                    ubTmp2_.SetValue(r * hAligned + j, 0.0f);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        ReduceRows(ubRowSum_, ubTmp2_, bRows, hAligned);
        Add(ubRowAcc_, ubRowAcc_, ubRowSum_, static_cast<int32_t>(bRows));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreDwAtt(int64_t t, int64_t bStart, int64_t bRows)
    {
        if constexpr (sizeof(DTYPE) == 2) {
            LocalTensor<DTYPE> staging = stagingOutQueue_.template AllocTensor<DTYPE>();
            Cast(staging, ubRowAcc_, RoundMode::CAST_RINT, static_cast<int32_t>(bRows));
            PipeBarrier<PIPE_V>();
            stagingOutQueue_.EnQue(staging);
            LocalTensor<DTYPE> stagingReady = stagingOutQueue_.template DeQue<DTYPE>();
            DataCopyExtParams cp(1, static_cast<uint32_t>(bRows * sizeof(DTYPE)), 0, 0, 0);
            DataCopyPad(dwAttGm_[t * B_ + bStart], stagingReady, cp);
            stagingOutQueue_.FreeTensor(stagingReady);
        } else {
            SyncVtoM3();
            DataCopyExtParams cp(1, static_cast<uint32_t>(bRows * sizeof(DTYPE)), 0, 0, 0);
            DataCopyPad(dwAttGm_[t * B_ + bStart], ubRowAcc_, cp);
            SyncM3toV();
        }
    }

    // dhPrevWs = dGh[t] @ w_hidden^T
    __aicore__ inline void ProcessDgateMM(int64_t t)
    {
        if (GetBlockIdx() >= dgateMMTiling_.usedCoreNum) {
            return;
        }
        dgateMM.SetTensorA(dGhGm_[t * B_ * threeHPad_ + dgateOff_.aOffset], false);
        ApplyMMTail(dgateMM, dgateMMTiling_, dgateTail_);
        dgateMM.IterateAll(dhPrevWsGm_[dgateOff_.cOffset], false);
    }

    // dhPrevWs += dhFromH；t==0时合并StoreDhPrev（直接写dh_prev输出，省一轮GM读）
    __aicore__ inline void AccumulateDhPrev(int64_t t)
    {
        int64_t mStart = 0;
        int64_t mCnt = 0;
        if (!GetCoreRows(mStart, mCnt)) {
            return;
        }
        for (int64_t bOff = 0; bOff < mCnt; bOff += bTile_) {
            int64_t bRows = Min(bTile_, mCnt - bOff);
            int64_t hTiles = Ceil(H_, hTile_);
            for (int64_t ht = 0; ht < hTiles; ht++) {
                int64_t hOff = ht * hTile_;
                int64_t hLen = Min(hTile_, H_ - hOff);
                int64_t hAligned = Ceil(hLen, FP32_ALIGN) * FP32_ALIGN;
                int64_t off = (mStart + bOff) * hPad_ + hOff;
                int64_t offH = (mStart + bOff) * H_ + hOff;
                CopyInTileF(dhPrevWsGm_, ubTmp_, off, bRows, hLen, hPad_, hAligned);
                CopyInTileF(dhFromHGm_, ubTmp2_, offH, bRows, hLen, H_, hAligned);
                Add(ubTmp3_, ubTmp_, ubTmp2_, static_cast<int32_t>(bRows * hAligned));
                if (t == 0) {
                    CopyOutTile(dhPrevGm_, ubTmp3_, offH, bRows, hLen, H_, hAligned);
                } else {
                    CopyOutTileF(dhPrevWsGm_, ubTmp3_, off, bRows, hLen, hPad_, hAligned);
                }
            }
        }
    }

    // dw_input = x^T @ dGi（SetTensor在BPTT写出dGi之后）
    __aicore__ inline void ProcessDwInputMM()
    {
        if (GetBlockIdx() >= dwInputMMTiling_.usedCoreNum) {
            return;
        }
        dwInputMM.SetTensorA(xFp32Gm_[dwInputOff_.aOffset], true);
        dwInputMM.SetTensorB(dGiGm_[dwInputOff_.bOffset], false);
        ApplyMMTailTransA(dwInputMM, dwInputMMTiling_, dwInputTail_);
        dwInputMM.IterateAll(dwInputFp32Gm_[dwInputOff_.cOffset], false);
    }

    // dw_hidden = hPrev^T @ dGh（SetTensor在BPTT写出dGh/hPrev之后）
    __aicore__ inline void ProcessDwHiddenMM()
    {
        if (GetBlockIdx() >= dwHiddenMMTiling_.usedCoreNum) {
            return;
        }
        dwHiddenMM.SetTensorA(hPrevGm_[dwHiddenOff_.aOffset], true);
        dwHiddenMM.SetTensorB(dGhGm_[dwHiddenOff_.bOffset], false);
        ApplyMMTailTransA(dwHiddenMM, dwHiddenMMTiling_, dwHiddenTail_);
        dwHiddenMM.IterateAll(dwHiddenFp32Gm_[dwHiddenOff_.cOffset], false);
    }

    // dx = dGi @ wInput^T（SetTensor在BPTT写出dGi之后）
    __aicore__ inline void ProcessDxMM()
    {
        if (GetBlockIdx() >= dxMMTiling_.usedCoreNum) {
            return;
        }
        dxMM.SetTensorA(dGiGm_[dxOff_.aOffset], false);
        dxMM.SetTensorB(wInputFp32Gm_[dxOff_.bOffset], true);
        ApplyMMTail(dxMM, dxMMTiling_, dxTail_);
        dxMM.IterateAll(dxFp32Gm_[dxOff_.cOffset], false);
    }

    // padded布局逐槽列归约：[TS,3HPad](z/pad/r/pad/n) -> [3H]紧凑输出
    // 按槽×槽内列块切核（槽内段不跨槽），归约结果写dst对应槽内偏移
    __aicore__ inline void ProcessBiasReduceSlot(GlobalTensor<float>& srcGm, GlobalTensor<DTYPE>& dstGm)
    {
        int64_t rows = tb_;
        int64_t blockDim = GetBlockNum();
        int64_t chunk = tiling_->singleCoreReduceN; // 槽内列块宽度
        // 全局块号 = slot * Ceil(H,chunk) + 槽内块号
        int64_t blocksPerSlot = Ceil(H_, chunk);
        int64_t blockCnt = GATE_NUM * blocksPerSlot;
        for (int64_t blk = GetBlockIdx(); blk < blockCnt; blk += blockDim) {
            int64_t slot = blk / blocksPerSlot;
            int64_t sub = blk % blocksPerSlot;
            int64_t inSlotStart = sub * chunk;
            int64_t nCnt = Min(chunk, H_ - inSlotStart);
            if (nCnt <= 0) {
                continue;
            }
            for (int64_t cStart = 0; cStart < nCnt; cStart += ubLength_) {
                int64_t cCnt = Min(ubLength_, nCnt - cStart);
                int64_t cAligned = Ceil(cCnt, FP32_ALIGN) * FP32_ALIGN;
                Duplicate(ubTmp_, 0.0f, static_cast<int32_t>(cAligned));
                PipeBarrier<PIPE_V>();
                int64_t maxRows = ubLength_ / cAligned;
                for (int64_t r0 = 0; r0 < rows; r0 += maxRows) {
                    int64_t rCnt = Min(maxRows, rows - r0);
                    // 逐行搬入该槽该列段（有效列，源行距3HPad、槽距hPad）
                    for (int64_t rr = 0; rr < rCnt; rr++) {
                        int64_t row = r0 + rr;
                        CopyInTileFOff(srcGm, ubTmp2_, rr * cAligned,
                                       row * threeHPad_ + slot * hPad_ + inSlotStart + cStart, 1, cCnt, cCnt,
                                       cAligned);
                    }
                    for (int64_t rr = 0; rr < rCnt; rr++) {
                        Add(ubTmp_, ubTmp_, ubTmp2_[rr * cAligned], static_cast<int32_t>(cAligned));
                    }
                }
                // 写出到dst的槽内偏移（紧凑3H布局）
                CopyOutTile(dstGm, ubTmp_, slot * H_ + inSlotStart + cStart, 1, cCnt, cCnt, cAligned);
            }
        }
    }

    // 对[TS, cols]沿TS列归约得[cols]；列块按blockDim跨核循环，任意blockDim均覆盖全部列
    __aicore__ inline void ProcessBiasReduce(GlobalTensor<float>& srcGm, GlobalTensor<DTYPE>& dstGm)
    {
        int64_t rows = tb_;
        // padH时源为槽间含pad的padded布局（z/pad/r/pad/n），按槽归约后拼接；
        // 对齐时（hPad==H）padded与紧凑等价，整行归约即可
        if (padH_) {
            ProcessBiasReduceSlot(srcGm, dstGm);
            return;
        }
        int64_t cols = threeH_;
        int64_t srcStride = threeHPad_;
        int64_t blockDim = GetBlockNum();
        int64_t blockCnt = Ceil(cols, tiling_->singleCoreReduceN);
        for (int64_t blk = GetBlockIdx(); blk < blockCnt; blk += blockDim) {
            int64_t nStart = blk * tiling_->singleCoreReduceN;
            int64_t nCnt = Min(tiling_->singleCoreReduceN, cols - nStart);
            if (nCnt <= 0) {
                continue;
            }
            for (int64_t cStart = 0; cStart < nCnt; cStart += ubLength_) {
                int64_t cCnt = Min(ubLength_, nCnt - cStart);
                int64_t cAligned = Ceil(cCnt, FP32_ALIGN) * FP32_ALIGN;
                Duplicate(ubTmp_, 0.0f, static_cast<int32_t>(cAligned));
                PipeBarrier<PIPE_V>();
                // 按行块读入累加：每次最多行数受UB容量限制（ubTmp2_单缓冲）
                int64_t maxRows = ubLength_ / cAligned;
                for (int64_t r0 = 0; r0 < rows; r0 += maxRows) {
                    int64_t rCnt = Min(maxRows, rows - r0);
                    CopyInTileF(srcGm, ubTmp2_, r0 * srcStride + nStart + cStart, rCnt, cCnt, srcStride, cAligned);
                    // rCnt行×cAligned列逐行累加到ubTmp_
                    for (int64_t rr = 0; rr < rCnt; rr++) {
                        Add(ubTmp_, ubTmp_, ubTmp2_[rr * cAligned], static_cast<int32_t>(cAligned));
                    }
                }
                CopyOutTile(dstGm, ubTmp_, nStart + cStart, 1, cCnt, cCnt, cAligned);
            }
        }
    }

private:
    GlobalTensor<DTYPE> xGm_;
    GlobalTensor<DTYPE> wInputGm_;
    GlobalTensor<DTYPE> wHiddenGm_;
    GlobalTensor<DTYPE> attGm_;
    GlobalTensor<DTYPE> initHGm_;
    GlobalTensor<DTYPE> hGm_;
    GlobalTensor<DTYPE> dyGm_;
    GlobalTensor<DTYPE> dhGm_;
    GlobalTensor<DTYPE> updateGm_;
    GlobalTensor<DTYPE> uAttGm_;
    GlobalTensor<DTYPE> resetGm_;
    GlobalTensor<DTYPE> newGm_;
    GlobalTensor<DTYPE> hiddenNewGm_;
    GlobalTensor<int32_t> seqLenGm_;

    GlobalTensor<DTYPE> dwInputGm_;
    GlobalTensor<DTYPE> dwHiddenGm_;
    GlobalTensor<DTYPE> dbInputGm_;
    GlobalTensor<DTYPE> dbHiddenGm_;
    GlobalTensor<DTYPE> dxGm_;
    GlobalTensor<DTYPE> dhPrevGm_;
    GlobalTensor<DTYPE> dwAttGm_;

    GlobalTensor<float> dGhGm_;
    GlobalTensor<float> dGiGm_;
    GlobalTensor<float> hPrevGm_;
    GlobalTensor<float> dhPrevWsGm_;
    GlobalTensor<float> dhFromHGm_;
    GlobalTensor<float> wHiddenFp32Gm_;
    GlobalTensor<float> wInputFp32Gm_;
    GlobalTensor<float> xFp32Gm_;
    GlobalTensor<float> dwInputFp32Gm_;
    GlobalTensor<float> dwHiddenFp32Gm_;
    GlobalTensor<float> dxFp32Gm_;

    TBuf<TPosition::VECCALC> vbGradH_;
    TBuf<TPosition::VECCALC> vbHPrev_;
    TBuf<TPosition::VECCALC> vbUpdate_;
    TBuf<TPosition::VECCALC> vbUAtt_;
    TBuf<TPosition::VECCALC> vbAtt_;
    TBuf<TPosition::VECCALC> vbReset_;
    TBuf<TPosition::VECCALC> vbNew_;
    TBuf<TPosition::VECCALC> vbHN_;
    TBuf<TPosition::VECCALC> vbGate_;
    TBuf<TPosition::VECCALC> vbTmp_;
    TBuf<TPosition::VECCALC> vbTmp2_;
    TBuf<TPosition::VECCALC> vbTmp3_;
    TBuf<TPosition::VECCALC> vbDNT_;
    TBuf<TPosition::VECCALC> vbRowAcc_;
    TBuf<TPosition::VECCALC> vbRowSum_;
    TBuf<TPosition::VECCALC> vbReduceTmp_;
    // fp16暂存走TQue：队列框架保证MTE2/MTE3/V跨流水staging复用安全（真机必需）
    TQue<QuePosition::VECIN, 1> stagingInQueue_;
    TQue<QuePosition::VECOUT, 1> stagingOutQueue_;

    LocalTensor<float> ubGradH_;
    LocalTensor<float> ubHPrev_;
    LocalTensor<float> ubUpdate_;
    LocalTensor<float> ubUAtt_;
    LocalTensor<float> ubAtt_;
    LocalTensor<float> ubReset_;
    LocalTensor<float> ubNew_;
    LocalTensor<float> ubHN_;
    LocalTensor<float> ubGate_;
    LocalTensor<float> ubTmp_;
    LocalTensor<float> ubTmp2_;
    LocalTensor<float> ubTmp3_;
    LocalTensor<float> ubDNT_;
    LocalTensor<float> ubRowAcc_;
    LocalTensor<float> ubRowSum_;
    LocalTensor<float> ubReduceTmp_;

    const DynamicAUGRUGradTilingData* tiling_ = nullptr;
    int64_t T_ = 0;
    int64_t B_ = 0;
    int64_t H_ = 0;
    int64_t I_ = 0;
    int64_t hPad_ = 0;
    int64_t tbPad_ = 0;
    int64_t threeHPad_ = 0;
    bool padH_ = false;
    bool needWsCopy_ = false;
    int64_t threeH_ = 0;
    int64_t tb_ = 0;
    int64_t bTile_ = 0;
    int64_t hTile_ = 0;
    int64_t ubLength_ = 0;
    int64_t zSlot_ = 0;
    int64_t rSlot_ = 1;

    TCubeTiling dgateMMTiling_;
    TCubeTiling dwInputMMTiling_;
    TCubeTiling dwHiddenMMTiling_;
    TCubeTiling dxMMTiling_;
    MMOffsets dgateOff_;
    MMOffsets dwInputOff_;
    MMOffsets dwHiddenOff_;
    MMOffsets dxOff_;
    MMTail dgateTail_;
    MMTail dwInputTail_;
    MMTail dwHiddenTail_;
    MMTail dxTail_;
};

} // namespace NsDynamicAUGRUGrad
#endif // __DYNAMIC_AUGRU_GRAD_H__
