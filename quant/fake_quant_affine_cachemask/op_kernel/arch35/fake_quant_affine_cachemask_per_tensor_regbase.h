/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_per_tensor_regbase.h
 * \brief FakeQuantAffineCachemask per-tensor kernel (arch35, regbase, MicroAPI VF)
 *
 * 4 个 dtype 组合（4 个 TilingKey 模板特化）共享同一个模板类：
 *   K_PT_FP32_INT32 : T=float, ZpT=int32_t
 *   K_PT_FP16_INT32 : T=half,  ZpT=int32_t
 *   K_PT_FP16_FP16  : T=half,  ZpT=half
 *   K_PT_FP32_FP32  : T=float, ZpT=float
 *
 * 计算路径全部在 fp32 域完成（与设计文档 §5 对齐）：
 *   1) (fp16 路径) Load half + Cast→fp32; (fp32 路径) Load float 直通
 *   2) tmp   = Muls(xFp32, 1/scale)
 *   3) tmp   = Adds(tmp, zpFp32)
 *   4) qInt  = Cast(tmp, FP32->INT32, RINT)
 *   5) qF    = Cast(qInt, INT32->FP32)         // 用于 mask & clamp
 *   6) maskF = (qF >= qmin) ? 1.0 : 0.0; maskF = (qF <= qmax) ? maskF : 0.0
 *      mask  = Cast(maskF, FP32->INT16->HALF->UINT8) -> {0,1} uint8
 *   7) clip  = Mins(Maxs(qF, qmin), qmax)
 *   8) yFp32 = (clip - zp) * scale
 *   9) (fp16 路径) Cast yFp32→half + Store; (fp32 路径) Store 直通
 *
 * 注：scale / zp 标量在 LoadScaleAndZp() 内一次性 Cast 到 fp32 寄存器常量；VF 内不再 per-element 加载。
 */

#ifndef FAKE_QUANT_AFFINE_CACHEMASK_PER_TENSOR_REGBASE_H_
#define FAKE_QUANT_AFFINE_CACHEMASK_PER_TENSOR_REGBASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_affine_cachemask_tiling_data.h"
#include "fake_quant_affine_cachemask_tiling_key.h"
#include "fake_quant_affine_cachemask_base.h"

namespace NsFakeQuantAffineCachemask {
using namespace AscendC;

constexpr int32_t FQ_BUFFER_NUM = 2;
constexpr int64_t FQ_BLOCK_SIZE = 32;  // 32 bytes minimum DMA

template <typename T, typename ZpT>
class FakeQuantPerTensorRegbase {
public:
    __aicore__ inline FakeQuantPerTensorRegbase() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point, GM_ADDR y, GM_ADDR mask,
        const FakeQuantAffineCachemaskRegbaseTilingData* tilingData)
    {
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;
        blockTailFactor_ = tilingData->blockTailFactor;
        tileLength_ = tilingData->tileLength;
        quantMin_ = static_cast<int32_t>(tilingData->quantMin);
        quantMax_ = static_cast<int32_t>(tilingData->quantMax);

        blockIdx_ = AscendC::GetBlockIdx();
        usedCoreNum_ = (blockFactor_ == 0) ? 0 :
            static_cast<int64_t>((totalNum_ + blockFactor_ - 1) / blockFactor_);

        if (blockIdx_ >= usedCoreNum_) {
            blockLength_ = 0;
            blockOffset_ = 0;
            return;
        }
        blockOffset_ = blockIdx_ * blockFactor_;
        blockLength_ = (blockIdx_ == usedCoreNum_ - 1) ? blockTailFactor_ : blockFactor_;

        xGm_.SetGlobalBuffer((__gm__ T*)x + blockOffset_, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ T*)y + blockOffset_, blockLength_);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask + blockOffset_, blockLength_);
        scaleGm_.SetGlobalBuffer((__gm__ T*)scale, 1);
        zpGm_.SetGlobalBuffer((__gm__ ZpT*)zero_point, 1);

        pipe_.InitBuffer(inQueueX_, FQ_BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, FQ_BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueMask_, FQ_BUFFER_NUM, tileLength_ * sizeof(uint8_t));
        pipe_.InitBuffer(inQueueScale_, 1, FQ_BLOCK_SIZE);
        pipe_.InitBuffer(inQueueZp_, 1, FQ_BLOCK_SIZE);
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ == 0) {
            return;
        }
        LoadScaleAndZp();
        int64_t loopCount = blockLength_ / tileLength_;
        int64_t tailLen = blockLength_ % tileLength_;
        for (int64_t i = 0; i < loopCount; ++i) {
            CopyIn(i * tileLength_, tileLength_);
            Compute(tileLength_);
            CopyOut(i * tileLength_, tileLength_);
        }
        if (tailLen > 0) {
            CopyIn(loopCount * tileLength_, tailLen);
            Compute(tailLen);
            CopyOut(loopCount * tileLength_, tailLen);
        }
    }

private:
    // 标量 scale / zp：DataCopyPad 一个元素 -> GetValue -> Cast 为 fp32 常量
    // 模板化以兼容 ZpT ∈ {int32_t, half, float}
    __aicore__ inline void LoadScaleAndZp()
    {
        LocalTensor<T> sLocal = inQueueScale_.AllocTensor<T>();
        DataCopyExtParams sParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(sLocal, scaleGm_, sParams, {false, 0, 0, 0});
        inQueueScale_.EnQue(sLocal);
        sLocal = inQueueScale_.DeQue<T>();
        scaleValFp32_ = static_cast<float>(sLocal.GetValue(0));
        inQueueScale_.FreeTensor(sLocal);

        LocalTensor<ZpT> zLocal = inQueueZp_.AllocTensor<ZpT>();
        DataCopyExtParams zParams{1, static_cast<uint32_t>(sizeof(ZpT)), 0, 0, 0};
        DataCopyPad(zLocal, zpGm_, zParams, {false, 0, 0, 0});
        inQueueZp_.EnQue(zLocal);
        zLocal = inQueueZp_.DeQue<ZpT>();
        zpValFp32_ = static_cast<float>(zLocal.GetValue(0));
        inQueueZp_.FreeTensor(zLocal);
    }

    __aicore__ inline void CopyIn(int64_t offset, int64_t count)
    {
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, xGm_[offset], copyParams, {false, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t count)
    {
        LocalTensor<T> yLocal = outQueueY_.DeQue<T>();
        LocalTensor<uint8_t> maskLocal = outQueueMask_.DeQue<uint8_t>();
        DataCopyExtParams yParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyExtParams mParams{1, static_cast<uint32_t>(count * sizeof(uint8_t)), 0, 0, 0};
        DataCopyPad(yGm_[offset], yLocal, yParams);
        DataCopyPad(maskGm_[offset], maskLocal, mParams);
        outQueueY_.FreeTensor(yLocal);
        outQueueMask_.FreeTensor(maskLocal);
    }

    __aicore__ inline void Compute(int64_t calCount)
    {
        LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
        LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
        LocalTensor<uint8_t> maskLocal = outQueueMask_.AllocTensor<uint8_t>();

        __local_mem__ T* xAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
        __local_mem__ T* yAddr = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ uint8_t* mAddr = (__local_mem__ uint8_t*)maskLocal.GetPhyAddr();

        // VL 始终按 fp32 视图（中间计算都是 fp32）= 64
        const uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t vfLoopNum = static_cast<uint16_t>((calCount + VL - 1) / VL);
        const float invScale = 1.0f / scaleValFp32_;
        const float qMinF = static_cast<float>(quantMin_);
        const float qMaxF = static_cast<float>(quantMax_);
        const float negZp = -zpValFp32_;

        __VEC_SCOPE__
        {
            // x / y 走 T 视图，中间运算走 fp32 视图
            AscendC::MicroAPI::RegTensor<T>       vregXT;     // 仅 fp16 路径用
            AscendC::MicroAPI::RegTensor<T>       vregYT;     // 仅 fp16 路径用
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

            AscendC::MicroAPI::Duplicate(vregOne, 1.0f);
            AscendC::MicroAPI::Duplicate(vregZero, 0.0f);

            uint32_t count = static_cast<uint32_t>(calCount);
            for (uint16_t i = 0; i < vfLoopNum; ++i) {
                mask = AscendC::MicroAPI::UpdateMask<float>(count);

                // ---- Load x → fp32 ----
                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregX, xAddr + i * VL);
                } else {  // half
                    AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        vregXT, xAddr + i * VL);
                    AscendC::MicroAPI::Cast<
                        float, half, FakeQuantBase::CAST_TRAIT_HALF_TO_FP32>(
                        vregX, vregXT, mask);
                }

                // ---- Step 1+2: q = x*invScale + zp（标量路径） ----
                AscendC::MicroAPI::Muls(vregF, vregX, invScale, mask);
                AscendC::MicroAPI::Adds(vregF, vregF, zpValFp32_, mask);

                // ---- Step 3+4: round → int32 → fp32（保留整数语义，便于后续 clamp & 比较） ----
                AscendC::MicroAPI::Cast<
                    int32_t, float, FakeQuantBase::CAST_TRAIT_FP32_TO_INT32_RINT>(
                    vregInt, vregF, mask);
                AscendC::MicroAPI::Cast<
                    float, int32_t, FakeQuantBase::CAST_TRAIT_INT32_TO_FP32>(
                    vregQ, vregInt, mask);

                // ---- Step 5: mask = (qF >= qMin) AND (qF <= qMax) → uint8 {0,1} ----
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::GE>(
                    maskGe, vregQ, qMinF, mask);
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::LE>(
                    maskLe, vregQ, qMaxF, mask);
                AscendC::MicroAPI::Select(vregMaskF, vregOne, vregZero, maskGe);
                AscendC::MicroAPI::Select(vregMaskF, vregMaskF, vregZero, maskLe);

                // fp32 → int16 → half → uint8（与旧版 fp32 kernel 完全对齐）
                AscendC::MicroAPI::Cast<
                    int16_t, float, FakeQuantBase::CAST_TRAIT_FP32_TO_INT16>(
                    vregInt16, vregMaskF, mask);
                AscendC::MicroAPI::Cast<
                    half, int16_t, FakeQuantBase::CAST_TRAIT_INT16_TO_HALF>(
                    vregHalf, vregInt16, mask);
                AscendC::MicroAPI::Cast<
                    uint8_t, half, FakeQuantBase::CAST_TRAIT_HALF_TO_UINT8>(
                    vregU8, vregHalf, mask);
                AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    mAddr + i * VL, vregU8, mask);

                // ---- Step 6+7+8: y = (clamp(qF, qMin, qMax) - zp) * scale ----
                AscendC::MicroAPI::Maxs(vregF, vregQ, qMinF, mask);
                AscendC::MicroAPI::Mins(vregF, vregF, qMaxF, mask);
                AscendC::MicroAPI::Adds(vregF, vregF, negZp, mask);
                AscendC::MicroAPI::Muls(vregY, vregF, scaleValFp32_, mask);

                // ---- Step 9: Store y ----
                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                        yAddr + i * VL, vregY, mask);
                } else {  // half: Cast fp32→half 再 DIST_PACK_B32 落 UB
                    // 注意：Cast<half,float,ZERO> 将 fp16 值写入每个 fp32 lane 的低 16 位
                    // (interleaved at every-other 16-bit slot)，需用 DIST_PACK_B32 紧缩；
                    // DIST_PACK_B16 从连续 16-bit 槽读取，会混入空槽导致输出近零（bug 已确认）。
                    AscendC::MicroAPI::Cast<
                        half, float, FakeQuantBase::CAST_TRAIT_FP32_TO_HALF>(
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
    TQue<QuePosition::VECIN, FQ_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueScale_;
    TQue<QuePosition::VECIN, 1> inQueueZp_;
    TQue<QuePosition::VECOUT, FQ_BUFFER_NUM> outQueueY_;
    TQue<QuePosition::VECOUT, FQ_BUFFER_NUM> outQueueMask_;

    GlobalTensor<T> xGm_, yGm_, scaleGm_;
    GlobalTensor<ZpT> zpGm_;
    GlobalTensor<uint8_t> maskGm_;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t blockTailFactor_ = 0;
    int64_t tileLength_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t blockIdx_ = 0;
    int64_t blockLength_ = 0;
    int64_t blockOffset_ = 0;
    int32_t quantMin_ = 0;
    int32_t quantMax_ = 0;
    float scaleValFp32_ = 1.0f;
    float zpValFp32_ = 0.0f;
};

}  // namespace NsFakeQuantAffineCachemask

#endif  // FAKE_QUANT_AFFINE_CACHEMASK_PER_TENSOR_REGBASE_H_
