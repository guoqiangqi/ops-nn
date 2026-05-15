/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_transpose_perchannel_regbase.h
 * \brief FakeQuantAffineCachemask transpose-per-channel kernel (arch35, regbase, MicroAPI VF)
 *
 * 本模板对应 aclnn L2 通过 Transpose 将 axis 移到 dim 0 后的等价实现；
 * kernel 自身视输入为 [axisDim, tailNum]，axisDim==dim0，scale/zp 是长度
 * axisDim 的 1-D 向量，同一 axis 行内所有元素共享同一对 scale/zp 标量。
 * VF 内仍走 per-tensor 标量路径（Muls/Adds），仅外层循环按 axis 行切换标量。
 *
 * 4 个 dtype 组合（4 个 TilingKey 模板特化）共享同一个模板类：
 *   K_TPC_FP32_INT32 / K_TPC_FP16_INT32 / K_TPC_FP16_FP16 / K_TPC_FP32_FP32
 *
 * Layout 假设（Host L2 已通过 Transpose 把 axis 移到 dim 0）：
 *   x / y / mask : [axisDim, tailNum]     // axisDim 在外，tailNum 在内（连续）
 *   scale / zp   : [axisDim]              // 1-D 向量
 *
 * 多核切分（简化版，仅迭代二+三主线代码）：
 *   blockFactor      : 每核处理的 axis 行数 (沿 axisDim)
 *   blockTailFactor  : 末核处理的 axis 行数
 *   每核负责连续若干 axis 行 × 完整 tailNum 元素
 *
 * 计算路径：复用 per-tensor fp32 中转流程；只是 scale/zp 改成「每条 axis 行从 UB 向量
 * 中 GetValue 取 scalar」，VF 内仍是标量 Muls/Adds（Option A 实现）。
 *
 * 设计文档对应：DESIGN §6.2 (per-channel 行) + §7.2；本文件对 §6.2 的
 * 「VF 内 Mul(vreg, vregS) 向量乘」做了简化：考虑到 axis 在外维（host transpose
 * 到 dim 0），同一 axis 行内的所有元素共享同一个 scale/zp 标量，VF 内不需要按元素
 * 加载 scale 向量；改为外层循环按 axis 行换标量、内层循环按 per-tensor 标量路径
 * 走 fp32 计算。这种实现既正确又最大化复用 per-tensor 已验证逻辑（DESIGN §11.1.1
 * 修订记录追加）。
 */

#ifndef FAKE_QUANT_AFFINE_CACHEMASK_TRANSPOSE_PERCHANNEL_REGBASE_H_
#define FAKE_QUANT_AFFINE_CACHEMASK_TRANSPOSE_PERCHANNEL_REGBASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_affine_cachemask_tiling_data.h"
#include "fake_quant_affine_cachemask_tiling_key.h"
#include "fake_quant_affine_cachemask_base.h"

namespace NsFakeQuantAffineCachemask {
using namespace AscendC;

// 复用 per_tensor 头里定义的 FQ_BUFFER_NUM / FQ_BLOCK_SIZE（namespace-scope constexpr
// 不能被 #ifndef 防御性二次定义，apt.cpp 已先 include per_tensor 头，此处直接复用）

template <typename T, typename ZpT>
class FakeQuantTransposePerChannelRegbase {
public:
    __aicore__ inline FakeQuantTransposePerChannelRegbase() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point, GM_ADDR y, GM_ADDR mask,
        const FakeQuantAffineCachemaskRegbaseTilingData* tilingData)
    {
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;        // 每核 axis 行数
        blockTailFactor_ = tilingData->blockTailFactor;
        tileLength_ = tilingData->tileLength;          // 内层 tailNum 切 tile 大小
        quantMin_ = static_cast<int32_t>(tilingData->quantMin);
        quantMax_ = static_cast<int32_t>(tilingData->quantMax);
        axisDim_ = tilingData->axisDim;
        tailNum_ = tilingData->tailNum;

        blockIdx_ = AscendC::GetBlockIdx();
        usedCoreNum_ = (blockFactor_ == 0) ? 0 :
            static_cast<int64_t>((axisDim_ + blockFactor_ - 1) / blockFactor_);

        if (blockIdx_ >= usedCoreNum_) {
            axisRowsThisCore_ = 0;
            axisRowOffset_ = 0;
            return;
        }
        axisRowOffset_ = blockIdx_ * blockFactor_;
        axisRowsThisCore_ = (blockIdx_ == usedCoreNum_ - 1) ? blockTailFactor_ : blockFactor_;

        // GM 指针：每核负责的 axis 行连续 + 完整 tailNum
        int64_t elemOffset = axisRowOffset_ * tailNum_;
        int64_t elemCount  = axisRowsThisCore_ * tailNum_;
        xGm_.SetGlobalBuffer((__gm__ T*)x + elemOffset, elemCount);
        yGm_.SetGlobalBuffer((__gm__ T*)y + elemOffset, elemCount);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask + elemOffset, elemCount);

        // scale/zp 是完整 axisDim 向量（1-D），core 内只读自己负责的窗口
        scaleGm_.SetGlobalBuffer((__gm__ T*)scale + axisRowOffset_, axisRowsThisCore_);
        zpGm_.SetGlobalBuffer((__gm__ ZpT*)zero_point + axisRowOffset_, axisRowsThisCore_);

        pipe_.InitBuffer(inQueueX_, FQ_BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, FQ_BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueMask_, FQ_BUFFER_NUM, tileLength_ * sizeof(uint8_t));
        // scale/zp 一次性加载本核窗口；axisDim 通常较小（典型 ≤ 4096），向上对齐到 32B
        int64_t sBytes = (axisRowsThisCore_ * sizeof(T) + FQ_BLOCK_SIZE - 1) /
                         FQ_BLOCK_SIZE * FQ_BLOCK_SIZE;
        int64_t zBytes = (axisRowsThisCore_ * sizeof(ZpT) + FQ_BLOCK_SIZE - 1) /
                         FQ_BLOCK_SIZE * FQ_BLOCK_SIZE;
        if (sBytes < FQ_BLOCK_SIZE) { sBytes = FQ_BLOCK_SIZE; }
        if (zBytes < FQ_BLOCK_SIZE) { zBytes = FQ_BLOCK_SIZE; }
        pipe_.InitBuffer(inQueueScale_, 1, sBytes);
        pipe_.InitBuffer(inQueueZp_, 1, zBytes);
    }

    __aicore__ inline void Process()
    {
        if (axisRowsThisCore_ == 0 || tailNum_ == 0) {
            return;
        }
        // 1) 一次性加载本核窗口的 scale / zp 向量
        LocalTensor<T>   sLocal = inQueueScale_.AllocTensor<T>();
        LocalTensor<ZpT> zLocal = inQueueZp_.AllocTensor<ZpT>();
        DataCopyExtParams sParams{1, static_cast<uint32_t>(axisRowsThisCore_ * sizeof(T)), 0, 0, 0};
        DataCopyExtParams zParams{1, static_cast<uint32_t>(axisRowsThisCore_ * sizeof(ZpT)), 0, 0, 0};
        DataCopyPad(sLocal, scaleGm_, sParams, {false, 0, 0, 0});
        DataCopyPad(zLocal, zpGm_, zParams, {false, 0, 0, 0});
        inQueueScale_.EnQue(sLocal);
        inQueueZp_.EnQue(zLocal);
        sLocal = inQueueScale_.DeQue<T>();
        zLocal = inQueueZp_.DeQue<ZpT>();

        // 2) 外层循环：每条 axis 行 (按本核窗口)
        int64_t loopCountInner = tailNum_ / tileLength_;
        int64_t tailLenInner   = tailNum_ % tileLength_;
        for (int64_t r = 0; r < axisRowsThisCore_; ++r) {
            float scaleValFp32 = static_cast<float>(sLocal.GetValue(r));
            float zpValFp32    = static_cast<float>(zLocal.GetValue(r));
            int64_t rowOffset = r * tailNum_;

            // 3) 内层循环：tile 化处理 tailNum 元素，与 per-tensor 一致
            for (int64_t i = 0; i < loopCountInner; ++i) {
                CopyIn(rowOffset + i * tileLength_, tileLength_);
                Compute(tileLength_, scaleValFp32, zpValFp32);
                CopyOut(rowOffset + i * tileLength_, tileLength_);
            }
            if (tailLenInner > 0) {
                CopyIn(rowOffset + loopCountInner * tileLength_, tailLenInner);
                Compute(tailLenInner, scaleValFp32, zpValFp32);
                CopyOut(rowOffset + loopCountInner * tileLength_, tailLenInner);
            }
        }

        inQueueScale_.FreeTensor(sLocal);
        inQueueZp_.FreeTensor(zLocal);
    }

private:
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

    // 与 per-tensor Compute 的差异：scaleValFp32/zpValFp32 由参数传入（每条 axis 行）
    __aicore__ inline void Compute(int64_t calCount, float scaleValFp32, float zpValFp32)
    {
        LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
        LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
        LocalTensor<uint8_t> maskLocal = outQueueMask_.AllocTensor<uint8_t>();

        __local_mem__ T* xAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
        __local_mem__ T* yAddr = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ uint8_t* mAddr = (__local_mem__ uint8_t*)maskLocal.GetPhyAddr();

        const uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t vfLoopNum = static_cast<uint16_t>((calCount + VL - 1) / VL);
        const float invScale = 1.0f / scaleValFp32;
        const float qMinF = static_cast<float>(quantMin_);
        const float qMaxF = static_cast<float>(quantMax_);
        const float negZp = -zpValFp32;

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

            AscendC::MicroAPI::Duplicate(vregOne, 1.0f);
            AscendC::MicroAPI::Duplicate(vregZero, 0.0f);

            uint32_t count = static_cast<uint32_t>(calCount);
            for (uint16_t i = 0; i < vfLoopNum; ++i) {
                mask = AscendC::MicroAPI::UpdateMask<float>(count);

                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregX, xAddr + i * VL);
                } else {
                    AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        vregXT, xAddr + i * VL);
                    AscendC::MicroAPI::Cast<
                        float, half, FakeQuantBase::CAST_TRAIT_HALF_TO_FP32>(
                        vregX, vregXT, mask);
                }

                AscendC::MicroAPI::Muls(vregF, vregX, invScale, mask);
                AscendC::MicroAPI::Adds(vregF, vregF, zpValFp32, mask);

                AscendC::MicroAPI::Cast<
                    int32_t, float, FakeQuantBase::CAST_TRAIT_FP32_TO_INT32_RINT>(
                    vregInt, vregF, mask);
                AscendC::MicroAPI::Cast<
                    float, int32_t, FakeQuantBase::CAST_TRAIT_INT32_TO_FP32>(
                    vregQ, vregInt, mask);

                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::GE>(
                    maskGe, vregQ, qMinF, mask);
                AscendC::MicroAPI::CompareScalar<float, AscendC::CMPMODE::LE>(
                    maskLe, vregQ, qMaxF, mask);
                AscendC::MicroAPI::Select(vregMaskF, vregOne, vregZero, maskGe);
                AscendC::MicroAPI::Select(vregMaskF, vregMaskF, vregZero, maskLe);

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

                AscendC::MicroAPI::Maxs(vregF, vregQ, qMinF, mask);
                AscendC::MicroAPI::Mins(vregF, vregF, qMaxF, mask);
                AscendC::MicroAPI::Adds(vregF, vregF, negZp, mask);
                AscendC::MicroAPI::Muls(vregY, vregF, scaleValFp32, mask);

                if constexpr (AscendC::IsSameType<T, float>::value) {
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                        yAddr + i * VL, vregY, mask);
                } else {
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
    int64_t axisDim_ = 0;
    int64_t tailNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t blockIdx_ = 0;
    int64_t axisRowsThisCore_ = 0;
    int64_t axisRowOffset_ = 0;
    int32_t quantMin_ = 0;
    int32_t quantMax_ = 0;
};

}  // namespace NsFakeQuantAffineCachemask

#endif  // FAKE_QUANT_AFFINE_CACHEMASK_TRANSPOSE_PERCHANNEL_REGBASE_H_
