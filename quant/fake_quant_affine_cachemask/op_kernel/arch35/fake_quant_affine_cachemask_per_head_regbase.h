/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_per_head_regbase.h
 * \brief FakeQuantAffineCachemask per-head kernel (arch35, regbase, MicroAPI VF)
 *        重构版（2026-05-14）：三维 [dim0, dim1, dim2] 视图 + 三轴 blockAxis 支持
 *
 * 形状语义（与 tiling 对齐）：
 *   dim0 = product(x.shape[0..axisNorm-1])         (outer B)
 *   dim1 = x.shape[axisNorm] = scaleLen            (scale 轴，cycling stride)
 *   dim2 = product(x.shape[axisNorm+1..rank-1])    (inner N)
 *
 * blockAxis=0：每核负责 blockFactor 个 dim0 × 全 dim1 × 全 dim2
 * blockAxis=1：每核负责 1 个 dim0 × blockFactor 个 dim1 × 全 dim2
 * blockAxis=2：每核负责 1 个 (dim0×dim1) 组合 × blockFactor 个 dim2
 *
 * ProcessParamOneLoop 批量搬入：
 *   DataCopyExtParams{blockCount=nLoopLen, blockLen=baseLen_*sizeof(T),
 *                     srcStride=(dim2_-baseLen_)*sizeof(T)}
 *   支持 ubAxis=2（列段切分）时的跨行 GM stride 读取。
 *
 * Compute 路径：per-head 标量 scale/zp（Muls/Adds），与旧版完全一致。
 */

#ifndef FAKE_QUANT_AFFINE_CACHEMASK_PER_HEAD_REGBASE_H_
#define FAKE_QUANT_AFFINE_CACHEMASK_PER_HEAD_REGBASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_affine_cachemask_tiling_data.h"
#include "fake_quant_affine_cachemask_tiling_key.h"
#include "fake_quant_affine_cachemask_base.h"

namespace NsFakeQuantAffineCachemask {
using namespace AscendC;

// FQ_BUFFER_NUM / FQ_BLOCK_SIZE 在 per_tensor_regbase.h 中定义，编译单元先包含该头

template <typename T, typename ZpT>
class FakeQuantPerHeadRegbase {
public:
    __aicore__ inline FakeQuantPerHeadRegbase() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point, GM_ADDR y, GM_ADDR mask,
        const FakeQuantAffineCachemaskRegbaseTilingData* tilingData)
    {
        dim0_            = tilingData->dim0;
        dim1_            = tilingData->dim1;
        dim2_            = tilingData->dim2;
        blockAxis_       = tilingData->blockAxis;
        blockUnion_      = tilingData->blockUnion;
        baseN_           = tilingData->baseN;
        baseLen_         = tilingData->baseLen;
        scaleLen_        = tilingData->scaleLen;
        blockFactor_     = tilingData->blockFactor;
        blockTailFactor_ = tilingData->blockTailFactor;
        quantMin_        = static_cast<int32_t>(tilingData->quantMin);
        quantMax_        = static_cast<int32_t>(tilingData->quantMax);
        usedCoreNum_     = tilingData->numCore;

        blockIdx_ = AscendC::GetBlockIdx();

        if (dim0_ <= 0 || dim1_ <= 0 || dim2_ <= 0 || baseLen_ <= 0 ||
            scaleLen_ <= 0 || usedCoreNum_ <= 0 || blockIdx_ >= usedCoreNum_) {
            blockB_ = 0;
            return;
        }
        if (blockUnion_ < 1) { blockUnion_ = 1; }
        if (baseN_ < 1)      { baseN_ = 1; }

        ParseCoreBlocks();
        CalcGmOffset();

        if (blockB_ <= 0 || blockN_ <= 0 || blockLen_ <= 0) {
            blockB_ = 0;
            return;
        }

        // GM 映射（全量，不做预偏移）
        int64_t totalNum = dim0_ * dim1_ * dim2_;
        xGm_.SetGlobalBuffer((__gm__ T*)x,              totalNum);
        yGm_.SetGlobalBuffer((__gm__ T*)y,              totalNum);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask,  totalNum);
        scaleGm_.SetGlobalBuffer((__gm__ T*)scale,      scaleLen_);
        zpGm_.SetGlobalBuffer((__gm__ ZpT*)zero_point,  scaleLen_);

        // UB 分配：baseN_ × baseLen_ 批次缓冲
        int64_t xyElems = baseN_ * baseLen_;
        if (xyElems < 1) { xyElems = 1; }
        pipe_.InitBuffer(inQueueX_,     FQ_BUFFER_NUM, static_cast<uint32_t>(xyElems * sizeof(T)));
        pipe_.InitBuffer(outQueueY_,    FQ_BUFFER_NUM, static_cast<uint32_t>(xyElems * sizeof(T)));
        pipe_.InitBuffer(outQueueMask_, FQ_BUFFER_NUM, static_cast<uint32_t>(xyElems * sizeof(uint8_t)));
        pipe_.InitBuffer(inQueueScale_, 1, FQ_BLOCK_SIZE);
        pipe_.InitBuffer(inQueueZp_,    1, FQ_BLOCK_SIZE);
    }

    __aicore__ inline void Process()
    {
        if (blockB_ == 0 || baseLen_ == 0) { return; }
        ProcessLoop();
    }

private:
    // -----------------------------------------------------------------------
    // ParseCoreBlocks：根据 blockAxis 确定本核工作量
    // -----------------------------------------------------------------------
    __aicore__ inline void ParseCoreBlocks()
    {
        bool isLast = ((blockIdx_ % blockUnion_) == (blockUnion_ - 1));
        if (blockAxis_ == 0) {
            // 切 dim0：每核负责连续 blockFactor 个 dim0 片
            blockB_   = isLast ? blockTailFactor_ : blockFactor_;
            blockN_   = dim1_;
            blockLen_ = dim2_;
        } else if (blockAxis_ == 1) {
            // 切 dim1：每核负责 1 个 dim0 × blockFactor 个 dim1
            blockB_   = 1;
            blockN_   = isLast ? blockTailFactor_ : blockFactor_;
            blockLen_ = dim2_;
        } else {
            // 切 dim2：每核负责 1 个 (dim0×dim1) 对 × blockFactor 个 dim2
            blockB_   = 1;
            blockN_   = 1;
            blockLen_ = isLast ? blockTailFactor_ : blockFactor_;
        }
    }

    // -----------------------------------------------------------------------
    // CalcGmOffset：计算本核在 x / scale 上的起始偏移
    // -----------------------------------------------------------------------
    __aicore__ inline void CalcGmOffset()
    {
        if (blockAxis_ == 0) {
            gmXOffset_ = blockIdx_ * blockFactor_ * dim1_ * dim2_;
            gmSOffset_ = 0;
        } else if (blockAxis_ == 1) {
            gmXOffset_ = (blockIdx_ / blockUnion_) * dim1_ * dim2_
                       + (blockIdx_ % blockUnion_) * blockFactor_ * dim2_;
            gmSOffset_ = (blockIdx_ % blockUnion_) * blockFactor_;
        } else {
            // blockAxis=2：(blockIdx_/blockUnion_) = 线性 (dim0*dim1) 索引
            gmXOffset_ = (blockIdx_ / blockUnion_) * dim2_
                       + (blockIdx_ % blockUnion_) * blockFactor_;
            gmSOffset_ = blockIdx_ / blockUnion_;
        }
    }

    // -----------------------------------------------------------------------
    // ProcessLoop：外层 dim0 循环（blockB_ 次）
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessLoop()
    {
        int64_t xOff = gmXOffset_;
        int64_t sOff = gmSOffset_;
        for (int64_t b = 0; b < blockB_; ++b) {
            ProcessParamLoop(sOff, xOff);
            xOff += dim1_ * dim2_;
            // sOff 不随 dim0 变化：每个 dim0 片都从同一 scale 偏移开始 cycling
        }
    }

    // -----------------------------------------------------------------------
    // ProcessParamLoop：中层 dim1 按 baseN_ 分批，内层按 baseLen_ 切 dim2 列段
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessParamLoop(int64_t sOff, int64_t xOff)
    {
        // 内层：沿 blockLen_（dim2 方向）切 baseLen_ 段
        int64_t lenLoopNum  = blockLen_ / baseLen_;
        int64_t lenLoopTail = blockLen_ - lenLoopNum * baseLen_;
        // 外层：沿 blockN_（dim1 方向）切 baseN_ 批
        int64_t fullLoops = blockN_ / baseN_;
        int64_t tailN     = blockN_ - fullLoops * baseN_;

        for (int64_t i = 0; i < fullLoops; ++i) {
            for (int64_t lenIdx = 0; lenIdx < lenLoopNum; ++lenIdx) {
                ProcessParamOneLoop(baseN_, baseLen_, sOff, xOff + lenIdx * baseLen_);
            }
            if (lenLoopTail > 0) {
                ProcessParamOneLoop(baseN_, lenLoopTail, sOff, xOff + lenLoopNum * baseLen_);
            }
            sOff += baseN_;
            xOff += baseN_ * dim2_;
        }
        if (tailN > 0) {
            for (int64_t lenIdx = 0; lenIdx < lenLoopNum; ++lenIdx) {
                ProcessParamOneLoop(tailN, baseLen_, sOff, xOff + lenIdx * baseLen_);
            }
            if (lenLoopTail > 0) {
                ProcessParamOneLoop(tailN, lenLoopTail, sOff, xOff + lenLoopNum * baseLen_);
            }
        }
    }

    // -----------------------------------------------------------------------
    // ProcessParamOneLoop：批量搬入 nLoopLen 行 × curLen 列，逐行标量计算，批量写出
    //   curLen：本次处理的列宽（通常 = baseLen_，尾段时 < baseLen_）
    //   行在 UB 内仍按 baseLen_ stride 排布（UB 按 baseN_×baseLen_ 预分配）
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessParamOneLoop(
        int64_t nLoopLen, int64_t curLen, int64_t sOff, int64_t xOff)
    {
        // ---- 1. 批量搬入 x（nLoopLen 行 × curLen 列；行间 GM stride = dim2_ - curLen）----
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
        {
            uint16_t blockCount = static_cast<uint16_t>(nLoopLen);
            uint32_t blockLen   = static_cast<uint32_t>(curLen * sizeof(T));
            uint32_t srcStride  = (dim2_ > curLen)
                ? static_cast<uint32_t>((dim2_ - curLen) * sizeof(T)) : 0U;
            DataCopyExtParams xParams{blockCount, blockLen, srcStride, 0, 0};
            DataCopyPad(xLocal, xGm_[xOff], xParams, {false, 0, 0, 0});
        }
        inQueueX_.EnQue(xLocal);
        LocalTensor<T> xBatch = inQueueX_.DeQue<T>();

        // ---- 2. 分配输出批次缓冲 ----
        LocalTensor<T>       yBatch = outQueueY_.AllocTensor<T>();
        LocalTensor<uint8_t> mBatch = outQueueMask_.AllocTensor<uint8_t>();

        // ---- 3. 逐行：加载标量 scale/zp，VF 计算 curLen 元素 ----
        for (int64_t n = 0; n < nLoopLen; ++n) {
            int64_t scaleIdx = (sOff + n) % scaleLen_;

            // 加载标量 scale
            LocalTensor<T> sTmp = inQueueScale_.AllocTensor<T>();
            DataCopyExtParams sParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(sTmp, scaleGm_[scaleIdx], sParams, {false, 0, 0, 0});
            inQueueScale_.EnQue(sTmp);
            sTmp = inQueueScale_.DeQue<T>();
            float scaleValFp32 = static_cast<float>(sTmp.GetValue(0));
            inQueueScale_.FreeTensor(sTmp);

            // 加载标量 zp
            LocalTensor<ZpT> zTmp = inQueueZp_.AllocTensor<ZpT>();
            DataCopyExtParams zParams{1, static_cast<uint32_t>(sizeof(ZpT)), 0, 0, 0};
            DataCopyPad(zTmp, zpGm_[scaleIdx], zParams, {false, 0, 0, 0});
            inQueueZp_.EnQue(zTmp);
            zTmp = inQueueZp_.DeQue<ZpT>();
            float zpValFp32 = static_cast<float>(zTmp.GetValue(0));
            inQueueZp_.FreeTensor(zTmp);

            // VF 计算本行（UB 内按 baseLen_ stride 索引，只计算前 curLen 元素）
            int64_t rowOff = n * baseLen_;
            ComputeRow(curLen, scaleValFp32, zpValFp32,
                       xBatch[rowOff], yBatch[rowOff], mBatch[rowOff]);
        }

        // ---- 4. 批量写出 y/mask（UB→GM，dstStride = dim2_ - curLen）----
        outQueueY_.EnQue<T>(yBatch);
        outQueueMask_.EnQue<uint8_t>(mBatch);
        inQueueX_.FreeTensor(xBatch);

        {
            LocalTensor<T>       yOut = outQueueY_.DeQue<T>();
            LocalTensor<uint8_t> mOut = outQueueMask_.DeQue<uint8_t>();

            uint16_t blockCount  = static_cast<uint16_t>(nLoopLen);
            uint32_t yBlockLen   = static_cast<uint32_t>(curLen * sizeof(T));
            uint32_t mBlockLen   = static_cast<uint32_t>(curLen * sizeof(uint8_t));
            uint32_t yDstStride  = (dim2_ > curLen)
                ? static_cast<uint32_t>((dim2_ - curLen) * sizeof(T)) : 0U;
            uint32_t mDstStride  = (dim2_ > curLen)
                ? static_cast<uint32_t>((dim2_ - curLen) * sizeof(uint8_t)) : 0U;

            DataCopyExtParams yParams{blockCount, yBlockLen, 0, yDstStride, 0};
            DataCopyExtParams mParams{blockCount, mBlockLen, 0, mDstStride, 0};
            DataCopyPad(yGm_[xOff],    yOut, yParams);
            DataCopyPad(maskGm_[xOff], mOut, mParams);
            outQueueY_.FreeTensor(yOut);
            outQueueMask_.FreeTensor(mOut);
        }
    }

    // -----------------------------------------------------------------------
    // ComputeRow：对单行 baseLen_ 元素做 VF 计算（标量 scale/zp 路径，与旧版一致）
    // -----------------------------------------------------------------------
    __aicore__ inline void ComputeRow(
        int64_t calCount, float scaleValFp32, float zpValFp32,
        LocalTensor<T> xSlice, LocalTensor<T> ySlice, LocalTensor<uint8_t> mSlice)
    {
        __local_mem__ T*       xAddr = (__local_mem__ T*)xSlice.GetPhyAddr();
        __local_mem__ T*       yAddr = (__local_mem__ T*)ySlice.GetPhyAddr();
        __local_mem__ uint8_t* mAddr = (__local_mem__ uint8_t*)mSlice.GetPhyAddr();

        const uint16_t VL       = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t vfLoopNum = static_cast<uint16_t>((calCount + VL - 1) / VL);
        const float invScale = (scaleValFp32 != 0.0f) ? (1.0f / scaleValFp32) : 0.0f;
        const float qMinF    = static_cast<float>(quantMin_);
        const float qMaxF    = static_cast<float>(quantMax_);
        const float negZp    = -zpValFp32;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T>       vregXT;
            AscendC::MicroAPI::RegTensor<T>       vregYT;
            AscendC::MicroAPI::RegTensor<float>   vregX;
            AscendC::MicroAPI::RegTensor<float>   vregF;
            AscendC::MicroAPI::RegTensor<float>   vregQ;
            AscendC::MicroAPI::RegTensor<float>   vregY;
            AscendC::MicroAPI::RegTensor<float>   vregMaskF;
            AscendC::MicroAPI::RegTensor<float>   vregOne;
            AscendC::MicroAPI::RegTensor<float>   vregZero;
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
                    AscendC::MicroAPI::DataCopy<float,
                        AscendC::MicroAPI::LoadDist::DIST_NORM>(vregX, xAddr + i * VL);
                } else {
                    AscendC::MicroAPI::DataCopy<half,
                        AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregXT, xAddr + i * VL);
                    AscendC::MicroAPI::Cast<float, half,
                        FakeQuantBase::CAST_TRAIT_HALF_TO_FP32>(vregX, vregXT, mask);
                }

                // ---- q_pre = x * invScale + zp ----
                AscendC::MicroAPI::Muls(vregF, vregX, invScale, mask);
                AscendC::MicroAPI::Adds(vregF, vregF, zpValFp32, mask);

                // ---- round → int32 → fp32 ----
                AscendC::MicroAPI::Cast<int32_t, float,
                    FakeQuantBase::CAST_TRAIT_FP32_TO_INT32_RINT>(vregInt, vregF, mask);
                AscendC::MicroAPI::Cast<float, int32_t,
                    FakeQuantBase::CAST_TRAIT_INT32_TO_FP32>(vregQ, vregInt, mask);

                // ---- mask 链路 ----
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::GE>(
                    maskGe, vregQ, qMinF, mask);
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::LE>(
                    maskLe, vregQ, qMaxF, mask);
                AscendC::MicroAPI::Select(vregMaskF, vregOne,    vregZero, maskGe);
                AscendC::MicroAPI::Select(vregMaskF, vregMaskF,  vregZero, maskLe);

                AscendC::MicroAPI::Cast<int16_t, float,
                    FakeQuantBase::CAST_TRAIT_FP32_TO_INT16>(vregInt16, vregMaskF, mask);
                AscendC::MicroAPI::Cast<half, int16_t,
                    FakeQuantBase::CAST_TRAIT_INT16_TO_HALF>(vregHalf, vregInt16, mask);
                AscendC::MicroAPI::Cast<uint8_t, half,
                    FakeQuantBase::CAST_TRAIT_HALF_TO_UINT8>(vregU8, vregHalf, mask);
                AscendC::MicroAPI::DataCopy<uint8_t,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(mAddr + i * VL, vregU8, mask);

                // ---- clamp + dequant ----
                AscendC::MicroAPI::Maxs(vregF, vregQ, qMinF, mask);
                AscendC::MicroAPI::Mins(vregF, vregF,  qMaxF, mask);
                AscendC::MicroAPI::Adds(vregF, vregF,  negZp, mask);
                AscendC::MicroAPI::Muls(vregY, vregF,  scaleValFp32, mask);

                // ---- Store y ----
                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float,
                        AscendC::MicroAPI::StoreDist::DIST_NORM>(yAddr + i * VL, vregY, mask);
                } else {
                    AscendC::MicroAPI::Cast<half, float,
                        FakeQuantBase::CAST_TRAIT_FP32_TO_HALF>(vregYT, vregY, mask);
                    AscendC::MicroAPI::DataCopy<half,
                        AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(yAddr + i * VL, vregYT, mask);
                }
            }
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  FQ_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN,  1>             inQueueScale_;
    TQue<QuePosition::VECIN,  1>             inQueueZp_;
    TQue<QuePosition::VECOUT, FQ_BUFFER_NUM> outQueueY_;
    TQue<QuePosition::VECOUT, FQ_BUFFER_NUM> outQueueMask_;

    GlobalTensor<T>       xGm_, yGm_, scaleGm_;
    GlobalTensor<ZpT>     zpGm_;
    GlobalTensor<uint8_t> maskGm_;

    // 三维形状（与 tiling dim0/dim1/dim2 直接对应）
    int64_t dim0_            = 0;
    int64_t dim1_            = 0;
    int64_t dim2_            = 0;
    // 切核参数
    int64_t blockAxis_       = 0;
    int64_t blockUnion_      = 1;
    int64_t blockFactor_     = 0;
    int64_t blockTailFactor_ = 0;
    int64_t usedCoreNum_     = 0;
    int64_t blockIdx_        = 0;
    // UB tile 参数
    int64_t baseN_           = 1;
    int64_t baseLen_         = 0;
    // scale cycling stride
    int64_t scaleLen_        = 0;
    // 本核工作量（ParseCoreBlocks 填充）
    int64_t blockB_          = 0;   // dim0 片数
    int64_t blockN_          = 0;   // dim1 行数
    int64_t blockLen_        = 0;   // dim2 段长
    // GM 绝对偏移（CalcGmOffset 填充）
    int64_t gmXOffset_       = 0;
    int64_t gmSOffset_       = 0;

    int32_t quantMin_        = 0;
    int32_t quantMax_        = 0;
};

}  // namespace NsFakeQuantAffineCachemask

#endif  // FAKE_QUANT_AFFINE_CACHEMASK_PER_HEAD_REGBASE_H_
