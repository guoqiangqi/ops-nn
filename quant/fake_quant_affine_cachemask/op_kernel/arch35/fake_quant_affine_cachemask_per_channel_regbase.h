/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_per_channel_regbase.h
 * \brief FakeQuantAffineCachemask per-channel kernel (arch35, regbase, MicroAPI VF)
 *
 * 支持两种 blockAxis（对齐 quantize per-channel 设计模式）：
 *
 * blockAxis=0（按行切分，新增字段前的旧逻辑）：
 *   每核负责 blockFactor 行 × 完整 tailDim 列；scale/zp 从列 0 开始。
 *   外层切「N 块」(nBlockNum = ceil(headRowsThisCore / baseN))
 *   中层切「Len 段」(lenLoopNum = tailDim / baseLen, 余 lenLoopTail)
 *   内层逐 N 行做 CopyInX/Compute/CopyOut，scale/zp 在中层一次加载。
 *
 * blockAxis=1（按列切分，新增）：
 *   每核负责全部 headNum 行 × blockFactor 列（colOffset_ 段）；
 *   scale/zp 也从 colOffset_ 段加载，跨 headNum 行复用同一 scale 段。
 *   相比 blockAxis=0，行间不连续（srcStride = tailDim - curLen），用 DataCopyExtParams 实现。
 *
 * 注：旧 xGm_ 预偏移写法在多核场景下存在 double-count bug；
 *   本版本改为 xGm_ 指向全量 tensor，所有偏移以绝对坐标计算。
 */

#ifndef FAKE_QUANT_AFFINE_CACHEMASK_PER_CHANNEL_REGBASE_H_
#define FAKE_QUANT_AFFINE_CACHEMASK_PER_CHANNEL_REGBASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_affine_cachemask_tiling_data.h"
#include "fake_quant_affine_cachemask_tiling_key.h"
#include "fake_quant_affine_cachemask_base.h"

namespace NsFakeQuantAffineCachemask {
using namespace AscendC;

// 注：FQ_BUFFER_NUM / FQ_BLOCK_SIZE 由 per_tensor 头里的 constexpr 提供，直接复用。

template <typename T, typename ZpT>
class FakeQuantPerChannelRegbase {
public:
    __aicore__ inline FakeQuantPerChannelRegbase() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point, GM_ADDR y, GM_ADDR mask,
        const FakeQuantAffineCachemaskRegbaseTilingData* tilingData)
    {
        totalNum_         = tilingData->totalNum;
        blockFactor_      = tilingData->blockFactor;
        blockTailFactor_  = tilingData->blockTailFactor;
        quantMin_         = static_cast<int32_t>(tilingData->quantMin);
        quantMax_         = static_cast<int32_t>(tilingData->quantMax);
        headNum_          = tilingData->headNum;
        tailDim_          = tilingData->tailDim;
        baseN_            = tilingData->baseN;
        baseLen_          = tilingData->baseLen;
        blockAxis_        = tilingData->blockAxis;
        usedCoreNum_      = tilingData->numCore;
        if (baseN_ < 1)          { baseN_ = 1; }
        if (usedCoreNum_ <= 0)   { usedCoreNum_ = 1; }

        blockIdx_ = AscendC::GetBlockIdx();
        if (blockIdx_ >= usedCoreNum_) {
            headRowsThisCore_ = 0;
            headRowOffset_    = 0;
            colOffset_        = 0;
            colsThisCore_     = 0;
            return;
        }

        // xGm_/yGm_/maskGm_ 全部指向原始全量张量，不做预偏移。
        // 所有偏移均以绝对坐标计算，避免多核场景双重计数。
        xGm_.SetGlobalBuffer((__gm__ T*)x,           totalNum_);
        yGm_.SetGlobalBuffer((__gm__ T*)y,           totalNum_);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask, totalNum_);
        scaleGm_.SetGlobalBuffer((__gm__ T*)scale,   tailDim_);
        zpGm_.SetGlobalBuffer((__gm__ ZpT*)zero_point, tailDim_);

        if (blockAxis_ == 0) {
            // 按行切分
            headRowOffset_    = blockIdx_ * blockFactor_;
            headRowsThisCore_ = (blockIdx_ == usedCoreNum_ - 1) ? blockTailFactor_ : blockFactor_;
            colOffset_        = 0;
            colsThisCore_     = tailDim_;
        } else {
            // 按列切分（blockAxis=1）
            headRowOffset_    = 0;
            headRowsThisCore_ = headNum_;
            colOffset_        = blockIdx_ * blockFactor_;
            colsThisCore_     = (blockIdx_ == usedCoreNum_ - 1) ? blockTailFactor_ : blockFactor_;
        }

        // ---- UB 分配：行相关 baseN×baseLen，行无关 scale/zp 按 baseLen ----
        int64_t xyElems = baseN_ * baseLen_;
        if (xyElems < baseLen_) { xyElems = baseLen_; }
        pipe_.InitBuffer(inQueueX_,     FQ_BUFFER_NUM, xyElems * sizeof(T));
        pipe_.InitBuffer(outQueueY_,    FQ_BUFFER_NUM, xyElems * sizeof(T));
        pipe_.InitBuffer(outQueueMask_, FQ_BUFFER_NUM, xyElems * sizeof(uint8_t));
        pipe_.InitBuffer(inQueueScale_, FQ_BUFFER_NUM, baseLen_ * sizeof(T));
        pipe_.InitBuffer(inQueueZp_,    FQ_BUFFER_NUM, baseLen_ * sizeof(ZpT));
    }

    __aicore__ inline void Process()
    {
        if (headRowsThisCore_ == 0 || baseLen_ == 0) {
            return;
        }
        if (blockAxis_ == 0) {
            ProcessBlockAxis0();
        } else {
            ProcessBlockAxis1();
        }
    }

private:
    // -----------------------------------------------------------------------
    // blockAxis=0：按行切分
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessBlockAxis0()
    {
        if (tailDim_ == 0) { return; }
        int64_t nBlockNum   = (headRowsThisCore_ + baseN_ - 1) / baseN_;
        int64_t headRowsTail = headRowsThisCore_ - (nBlockNum - 1) * baseN_;
        int64_t lenLoopNum  = tailDim_ / baseLen_;
        int64_t lenLoopTail = tailDim_ - lenLoopNum * baseLen_;

        for (int64_t nBlk = 0; nBlk < nBlockNum; ++nBlk) {
            int64_t rowsThisBlk = (nBlk == nBlockNum - 1) ? headRowsTail : baseN_;
            // 绝对行号（xGm_ 无预偏移）
            int64_t absFirstRow = headRowOffset_ + nBlk * baseN_;

            for (int64_t lenIdx = 0; lenIdx < lenLoopNum; ++lenIdx) {
                ProcessSegmentAxis0(rowsThisBlk, absFirstRow, lenIdx * baseLen_, baseLen_);
            }
            if (lenLoopTail > 0) {
                ProcessSegmentAxis0(rowsThisBlk, absFirstRow, lenLoopNum * baseLen_, lenLoopTail);
            }
        }
    }

    __aicore__ inline void ProcessSegmentAxis0(
        int64_t rowsThisBlk, int64_t absFirstRow, int64_t tailOffset, int64_t curLen)
    {
        CopyInScale(curLen, tailOffset);
        CopyInZp(curLen, tailOffset);
        LocalTensor<T>   sLocal = inQueueScale_.DeQue<T>();
        LocalTensor<ZpT> zLocal = inQueueZp_.DeQue<ZpT>();

        for (int64_t n = 0; n < rowsThisBlk; ++n) {
            int64_t xElemOffset = (absFirstRow + n) * tailDim_ + tailOffset;
            CopyInXSingle(curLen, xElemOffset);
            Compute(curLen, sLocal, zLocal);
            CopyOutSingle(curLen, xElemOffset);
        }

        inQueueScale_.FreeTensor(sLocal);
        inQueueZp_.FreeTensor(zLocal);
    }

    // -----------------------------------------------------------------------
    // blockAxis=1：按列切分（新增）
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessBlockAxis1()
    {
        if (colsThisCore_ == 0) { return; }
        int64_t nBlockNum    = (headRowsThisCore_ + baseN_ - 1) / baseN_;
        int64_t nTail        = headRowsThisCore_ - (nBlockNum - 1) * baseN_;
        int64_t lenLoopNum   = colsThisCore_ / baseLen_;
        int64_t lenLoopTail  = colsThisCore_ - lenLoopNum * baseLen_;

        for (int64_t nBlk = 0; nBlk < nBlockNum; ++nBlk) {
            int64_t rowsThisBlk = (nBlk == nBlockNum - 1) ? nTail : baseN_;
            int64_t absFirstRow = nBlk * baseN_;  // headRowOffset_=0 for blockAxis=1

            for (int64_t lenIdx = 0; lenIdx < lenLoopNum; ++lenIdx) {
                int64_t curCol = colOffset_ + lenIdx * baseLen_;
                ProcessSegmentAxis1(rowsThisBlk, absFirstRow, curCol, baseLen_);
            }
            if (lenLoopTail > 0) {
                int64_t curCol = colOffset_ + lenLoopNum * baseLen_;
                ProcessSegmentAxis1(rowsThisBlk, absFirstRow, curCol, lenLoopTail);
            }
        }
    }

    // blockAxis=1 的 segment 处理：scale/zp 按 curLen 段加载，x/y/mask 逐行处理。
    // 行间 x 不连续（tailDim_ 宽），每行单独 CopyIn；scale/zp 同 colStart 段。
    __aicore__ inline void ProcessSegmentAxis1(
        int64_t rowsThisBlk, int64_t absFirstRow, int64_t colStart, int64_t curLen)
    {
        CopyInScale(curLen, colStart);
        CopyInZp(curLen, colStart);
        LocalTensor<T>   sLocal = inQueueScale_.DeQue<T>();
        LocalTensor<ZpT> zLocal = inQueueZp_.DeQue<ZpT>();

        for (int64_t n = 0; n < rowsThisBlk; ++n) {
            // 绝对元素偏移：row(absFirstRow+n), col=colStart
            int64_t xElemOffset = (absFirstRow + n) * tailDim_ + colStart;
            CopyInXSingle(curLen, xElemOffset);
            Compute(curLen, sLocal, zLocal);
            CopyOutSingle(curLen, xElemOffset);
        }

        inQueueScale_.FreeTensor(sLocal);
        inQueueZp_.FreeTensor(zLocal);
    }

    // -----------------------------------------------------------------------
    // 数据搬运辅助函数
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyInScale(int64_t count, int64_t tailOffset)
    {
        LocalTensor<T> sLocal = inQueueScale_.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(sLocal, scaleGm_[tailOffset], params, {false, 0, 0, 0});
        inQueueScale_.EnQue(sLocal);
    }

    __aicore__ inline void CopyInZp(int64_t count, int64_t tailOffset)
    {
        LocalTensor<ZpT> zLocal = inQueueZp_.AllocTensor<ZpT>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(ZpT)), 0, 0, 0};
        DataCopyPad(zLocal, zpGm_[tailOffset], params, {false, 0, 0, 0});
        inQueueZp_.EnQue(zLocal);
    }

    // 单行 x 搬入（blockAxis=0/1 通用：xGm_ 无预偏移，xElemOffset 为绝对位置）
    __aicore__ inline void CopyInXSingle(int64_t count, int64_t xElemOffset)
    {
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, xGm_[xElemOffset], params, {false, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOutSingle(int64_t count, int64_t xElemOffset)
    {
        LocalTensor<T>       yLocal    = outQueueY_.DeQue<T>();
        LocalTensor<uint8_t> maskLocal = outQueueMask_.DeQue<uint8_t>();
        DataCopyExtParams yParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyExtParams mParams{1, static_cast<uint32_t>(count * sizeof(uint8_t)), 0, 0, 0};
        DataCopyPad(yGm_[xElemOffset],    yLocal,    yParams);
        DataCopyPad(maskGm_[xElemOffset], maskLocal, mParams);
        outQueueY_.FreeTensor(yLocal);
        outQueueMask_.FreeTensor(maskLocal);
    }

    // VF 计算：scale/zp 是已经在 UB 里的 LocalTensor，按 VL 偏移逐 RegTensor 加载。
    // 主路径用 Reciprocal/Div/Mul/Add 全向量；mask 链路 + qmin/qmax 标量化。
    __aicore__ inline void Compute(int64_t calCount, LocalTensor<T>& sLocal, LocalTensor<ZpT>& zLocal)
    {
        LocalTensor<T>       xLocal    = inQueueX_.DeQue<T>();
        LocalTensor<T>       yLocal    = outQueueY_.AllocTensor<T>();
        LocalTensor<uint8_t> maskLocal = outQueueMask_.AllocTensor<uint8_t>();

        __local_mem__ T*       xAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
        __local_mem__ T*       yAddr = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ uint8_t* mAddr = (__local_mem__ uint8_t*)maskLocal.GetPhyAddr();
        __local_mem__ T*       sAddr = (__local_mem__ T*)sLocal.GetPhyAddr();
        __local_mem__ ZpT*     zAddr = (__local_mem__ ZpT*)zLocal.GetPhyAddr();

        const uint16_t VL       = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t vfLoopNum = static_cast<uint16_t>((calCount + VL - 1) / VL);
        const float qMinF = static_cast<float>(quantMin_);
        const float qMaxF = static_cast<float>(quantMax_);

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T>       vregXT;
            AscendC::MicroAPI::RegTensor<T>       vregYT;
            AscendC::MicroAPI::RegTensor<float>   vregX;
            AscendC::MicroAPI::RegTensor<float>   vregS;
            AscendC::MicroAPI::RegTensor<float>   vregZ;
            AscendC::MicroAPI::RegTensor<float>   vregF;
            AscendC::MicroAPI::RegTensor<float>   vregQ;
            AscendC::MicroAPI::RegTensor<float>   vregY;
            AscendC::MicroAPI::RegTensor<float>   vregMaskF;
            AscendC::MicroAPI::RegTensor<float>   vregOne;
            AscendC::MicroAPI::RegTensor<float>   vregZero;
            AscendC::MicroAPI::RegTensor<T>       vregST;
            AscendC::MicroAPI::RegTensor<half>    vregZHalf;
            AscendC::MicroAPI::RegTensor<int32_t> vregInt;
            AscendC::MicroAPI::RegTensor<int16_t> vregInt16;
            AscendC::MicroAPI::RegTensor<half>    vregHalf;
            AscendC::MicroAPI::RegTensor<uint8_t> vregU8;

            AscendC::MicroAPI::MaskReg mask;
            AscendC::MicroAPI::MaskReg maskGe;
            AscendC::MicroAPI::MaskReg maskLe;

            AscendC::MicroAPI::Duplicate(vregOne,  1.0f);
            AscendC::MicroAPI::Duplicate(vregZero, 0.0f);

            uint32_t count = static_cast<uint32_t>(calCount);
            for (uint16_t i = 0; i < vfLoopNum; ++i) {
                mask = AscendC::MicroAPI::UpdateMask<float>(count);

                // ---- Load x → fp32 ----
                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregX, xAddr + i * VL);
                } else {
                    AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        vregXT, xAddr + i * VL);
                    AscendC::MicroAPI::Cast<float, half, FakeQuantBase::CAST_TRAIT_HALF_TO_FP32>(
                        vregX, vregXT, mask);
                }

                // ---- Load scale 段 → fp32 ----
                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregS, sAddr + i * VL);
                } else {
                    AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        vregST, sAddr + i * VL);
                    AscendC::MicroAPI::Cast<float, half, FakeQuantBase::CAST_TRAIT_HALF_TO_FP32>(
                        vregS, vregST, mask);
                }

                // ---- Load zp 段 → fp32（按 ZpT 分支） ----
                if constexpr (AscendC::IsSameType<ZpT, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregZ, (__local_mem__ float*)(zAddr + i * VL));
                } else if constexpr (AscendC::IsSameType<ZpT, int32_t>::value) {
                    AscendC::MicroAPI::DataCopy<int32_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregInt, (__local_mem__ int32_t*)(zAddr + i * VL));
                    AscendC::MicroAPI::Cast<float, int32_t, FakeQuantBase::CAST_TRAIT_INT32_TO_FP32>(
                        vregZ, vregInt, mask);
                } else {  // half
                    AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        vregZHalf, (__local_mem__ half*)(zAddr + i * VL));
                    AscendC::MicroAPI::Cast<float, half, FakeQuantBase::CAST_TRAIT_HALF_TO_FP32>(
                        vregZ, vregZHalf, mask);
                }

                // ---- q_pre = x / scale + zp ----
                {
                    static constexpr AscendC::MicroAPI::DivSpecificMode kDivMode = {
                        AscendC::MicroAPI::MaskMergeMode::ZEROING, false};
                    AscendC::MicroAPI::Div<float, &kDivMode>(vregF, vregX, vregS, mask);
                }
                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vregF, vregF, vregZ, mask);

                // ---- round → int32 → fp32 ----
                AscendC::MicroAPI::Cast<int32_t, float, FakeQuantBase::CAST_TRAIT_FP32_TO_INT32_RINT>(
                    vregInt, vregF, mask);
                AscendC::MicroAPI::Cast<float, int32_t, FakeQuantBase::CAST_TRAIT_INT32_TO_FP32>(
                    vregQ, vregInt, mask);

                // ---- mask 链路 ----
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::GE>(
                    maskGe, vregQ, qMinF, mask);
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::LE>(
                    maskLe, vregQ, qMaxF, mask);
                AscendC::MicroAPI::Select(vregMaskF, vregOne,   vregZero, maskGe);
                AscendC::MicroAPI::Select(vregMaskF, vregMaskF, vregZero, maskLe);

                AscendC::MicroAPI::Cast<int16_t, float, FakeQuantBase::CAST_TRAIT_FP32_TO_INT16>(
                    vregInt16, vregMaskF, mask);
                AscendC::MicroAPI::Cast<half, int16_t, FakeQuantBase::CAST_TRAIT_INT16_TO_HALF>(
                    vregHalf, vregInt16, mask);
                AscendC::MicroAPI::Cast<uint8_t, half, FakeQuantBase::CAST_TRAIT_HALF_TO_UINT8>(
                    vregU8, vregHalf, mask);
                AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    mAddr + i * VL, vregU8, mask);

                // ---- clamp + dequant ----
                AscendC::MicroAPI::Maxs(vregF, vregQ, qMinF, mask);
                AscendC::MicroAPI::Mins(vregF, vregF, qMaxF, mask);
                AscendC::MicroAPI::Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vregF, vregF, vregZ, mask);
                AscendC::MicroAPI::Mul(vregY, vregF, vregS, mask);

                // ---- Store y ----
                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                        yAddr + i * VL, vregY, mask);
                } else {
                    AscendC::MicroAPI::Cast<half, float, FakeQuantBase::CAST_TRAIT_FP32_TO_HALF>(
                        vregYT, vregY, mask);
                    AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                        yAddr + i * VL, vregYT, mask);
                }
            }
        }

        outQueueY_.EnQue<T>(yLocal);
        outQueueMask_.EnQue<uint8_t>(maskLocal);
        inQueueX_.FreeTensor(xLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  FQ_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN,  FQ_BUFFER_NUM> inQueueScale_;
    TQue<QuePosition::VECIN,  FQ_BUFFER_NUM> inQueueZp_;
    TQue<QuePosition::VECOUT, FQ_BUFFER_NUM> outQueueY_;
    TQue<QuePosition::VECOUT, FQ_BUFFER_NUM> outQueueMask_;

    GlobalTensor<T>       xGm_, yGm_, scaleGm_;
    GlobalTensor<ZpT>     zpGm_;
    GlobalTensor<uint8_t> maskGm_;

    int64_t totalNum_         = 0;
    int64_t blockFactor_      = 0;
    int64_t blockTailFactor_  = 0;
    int64_t headNum_          = 0;
    int64_t tailDim_          = 0;
    int64_t baseN_            = 1;
    int64_t baseLen_          = 0;
    int64_t blockAxis_        = 0;
    int64_t usedCoreNum_      = 0;
    int64_t blockIdx_         = 0;
    int64_t headRowsThisCore_ = 0;
    int64_t headRowOffset_    = 0;
    int64_t colOffset_        = 0;  // blockAxis=1 专用：列起始偏移
    int64_t colsThisCore_     = 0;  // blockAxis=1 专用：本核负责的列数
    int32_t quantMin_         = 0;
    int32_t quantMax_         = 0;
};

}  // namespace NsFakeQuantAffineCachemask

#endif  // FAKE_QUANT_AFFINE_CACHEMASK_PER_CHANNEL_REGBASE_H_
