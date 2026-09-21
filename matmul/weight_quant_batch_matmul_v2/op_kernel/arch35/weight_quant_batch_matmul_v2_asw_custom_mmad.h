/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_asw_custom_mmad.h
 * \brief 手写指令版 matmul，替代 matmul::MatmulImpl 在 ASW kernel 中的功能。
 *        数据流：GM -> L1(Nd2Nz) -> L0(LoadData2D) -> Mmad -> L0C -> Fixpipe(随路反量化) -> GM。
 *        仅覆盖 ASW tiling 的使用场景：stepM/stepN = 1，单核处理 baseM x baseN 的子块，K 方向循环累加。
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "../weight_quant_batch_matmul_v2_constant.h"
#include "../tool.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

#define CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS                                                                  \
    template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans, \
              QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
#define CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS \
    xType, wType, biasType, yType, aTrans, bTrans, antiQuantType, hasAntiQuantOffset, quantType

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
class WeightQuantBatchMatmulV2CustomMmad {
    // int4场景下1Byte存放2个元素
    constexpr static uint64_t W_ELEMS_PER_BYTE = AscendC::IsSameType<wType, AscendC::int4b_t>::value ? 2UL : 1UL;
    constexpr static uint64_t C0_SIZE_A = AscendC::AuxGetC0Size<xType>();
    constexpr static uint64_t C0_SIZE_W = AscendC::AuxGetC0Size<wType>();
    constexpr static uint64_t C0_SIZE_BIAS = AscendC::AuxGetC0Size<biasType>();
    constexpr static uint64_t BLOCK_CUBE_SIZE = AscendC::BLOCK_CUBE;
    // L0A/L0B开启双缓冲，L0C按tiling l0cDB使能乒乓双缓冲
    constexpr static uint64_t HALF_L0A_ELEMS = 64 * 1024 / 2 / sizeof(xType);
    constexpr static uint64_t HALF_L0B_ELEMS = 64 * 1024 / 2 * W_ELEMS_PER_BYTE / sizeof(wType);
    // L0C乒乓时单个半区的元素数（int32累加）
    constexpr static uint64_t HALF_L0C_ELEMS = AscendC::TOTAL_L0C_SIZE / 2 / sizeof(int32_t);
    // 硬事件flag id
    constexpr static uint16_t L1_MTE1_MTE2_FLAG = 0; // 0/1: A/B乒乓buffer, 2: bias
    constexpr static uint16_t L1_MTE2_MTE1_FLAG = 0; // 0/1: A/B乒乓buffer
    constexpr static uint16_t BIAS_MTE1_MTE2_FLAG = 2;
    constexpr static uint16_t L0_M_MTE1_FLAG = 3; // 2/3: L0双缓冲
    constexpr static uint16_t L0_MTE1_M_FLAG = 2; // 2/3: L0双缓冲
    constexpr static uint16_t L0C_FIX_M_FLAG = 0; // 0/1: L0C乒乓双缓冲
    constexpr static uint16_t L0C_M_FIX_FLAG = 0; // 0/1: L0C乒乓双缓冲
    constexpr static uint16_t SCALE_FIX_MTE2_FLAG = 0;
    constexpr static uint16_t SCALE_MTE2_FIX_FLAG = 0;
    // unitflag状态：3=最后一次累加，2=非最后一次累加，硬件自动完成M与FIX的同步
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
#if __NPU_ARCH__ == 5102
    constexpr static uint8_t FIX_SHIFT_VAL_LEN_A16W16 = 58;
#endif

public:
    __aicore__ inline WeightQuantBatchMatmulV2CustomMmad()
    {
        // 预设"资源空闲"flag，使首个WaitFlag直接通过
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG + 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG + 1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0C_FIX_M_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0C_FIX_M_FLAG + 1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
    }

    __aicore__ inline ~WeightQuantBatchMatmulV2CustomMmad()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG + 1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG + 1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0C_FIX_M_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0C_FIX_M_FLAG + 1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
    }

    __aicore__ inline void Init(const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWCustomTilingDataParams* tiling);
    __aicore__ inline void SetSubBlockIdx(uint8_t subBlockIdx) {}
    __aicore__ inline void SetSingleShape(int32_t singleM, int32_t singleN, int32_t singleK);
    __aicore__ inline void SetQuantScalar(const uint64_t quantScalar) { quantScalar_ = quantScalar; }
    __aicore__ inline void SetQuantVector(const AscendC::GlobalTensor<uint64_t>& quantTensor)
    {
        scaleGlobal_ = quantTensor;
    }
    __aicore__ inline void SetBias(const AscendC::GlobalTensor<biasType>& biasGlobal)
    {
        biasGlobal_ = biasGlobal;
        hasBias_ = true;
    }
    __aicore__ inline void SetFixShiftValue(uint8_t shiftValue)
    {
#if __NPU_ARCH__ == 5102
        shiftValue_ = shiftValue;
#endif
    }
    __aicore__ inline void SetTensorA(const AscendC::GlobalTensor<xType>& gm, bool isTransposeA = false)
    {
        aGlobal_ = gm;
    }
    __aicore__ inline void SetTensorB(const AscendC::GlobalTensor<wType>& gm, bool isTransposeB = false)
    {
        bGlobal_ = gm;
    }
    template <bool sync = true>
    __aicore__ inline bool Iterate(bool enPartialSum = false);
    template <bool sync = true>
    __aicore__ inline void GetTensorC(const AscendC::GlobalTensor<yType>& gm);
    __aicore__ inline void End() {}

private:
    __aicore__ inline void CopyInA1(uint64_t kGmOffset, uint64_t curK, uint64_t l1BufId);
    __aicore__ inline void CopyInB1(uint64_t kGmOffset, uint64_t curK, uint64_t l1BufId);
    __aicore__ inline void CopyInBiasL1();
    __aicore__ inline void CopyInA2(uint64_t kL1Offset, uint64_t curK, uint64_t curK0, uint64_t l0BufId);
    __aicore__ inline void CopyInB2(uint64_t kL1Offset, uint64_t curK, uint64_t curK0, uint64_t l0BufId);
    __aicore__ inline void CopyInBiasBt();
    __aicore__ inline void MmadCompute(uint64_t curK0, uint64_t l0BufId, uint64_t l0cBufId, bool needBias,
                                       bool needCInit, bool isFinalAccum);
    __aicore__ inline void CopyScaleL1();
    __aicore__ inline void FixpipeOut(const AscendC::GlobalTensor<yType>& gm, uint64_t l0cBufId);

    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWCustomTilingDataParams* tiling_ = nullptr;
    uint64_t singleM_ = 1;
    uint64_t singleN_ = 1;
    uint64_t singleK_ = 1;
    uint64_t baseM_ = 1;
    uint64_t baseN_ = 1;
    uint64_t baseK_ = 1;
    uint64_t kL1_ = 1;           // A/B在L1上单buffer的K方向长度
    uint64_t aL1BufElems_ = 0;   // A单个L1 buffer的元素数
    uint64_t bL1BufElems_ = 0;   // B单个L1 buffer的元素数
    uint64_t bL1ByteOffset_ = 0; // B在L1上的字节偏移
    uint64_t scaleL1ByteOffset_ = 0;
    uint64_t biasL1ByteOffset_ = 0;
    uint64_t l1LoopCnt_ = 0;
    uint64_t l0LoopCnt_ = 0;
    uint64_t l0cPingPong_ = 0;  // L0C乒乓计数，每完成一个tile的搬出自增
    bool enableL0cDb_ = false;  // L0C双缓冲使能，来自tiling l0cDB
    uint64_t quantScalar_ = 0;
    bool hasBias_ = false;
#if __NPU_ARCH__ == 5102
    uint8_t shiftValue_ = 42;
#endif

    AscendC::GlobalTensor<xType> aGlobal_;
    AscendC::GlobalTensor<wType> bGlobal_;
    AscendC::GlobalTensor<biasType> biasGlobal_;
    AscendC::GlobalTensor<uint64_t> scaleGlobal_;

    AscendC::LocalTensor<xType> aL1_;
    AscendC::LocalTensor<wType> bL1_;
    AscendC::LocalTensor<uint64_t> scaleL1_;
    AscendC::LocalTensor<biasType> biasL1_;
    AscendC::LocalTensor<xType> aL0_;
    AscendC::LocalTensor<wType> bL0_;
    AscendC::LocalTensor<int32_t> cL0_;
    AscendC::LocalTensor<biasType> biasBt_;
};

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::Init(
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWCustomTilingDataParams* tiling)
{
    tiling_ = tiling;
    baseM_ = tiling_->baseM;
    baseN_ = tiling_->baseN;
    baseK_ = tiling_->baseK;
    singleK_ = tiling_->Ka;
    // ASW tiling保证stepKa/stepKb互为整数倍，取较小者作为A/B统一的L1 K向切分，保证两侧K进度一致
    uint64_t stepKa = static_cast<uint64_t>(tiling_->stepKa);
    uint64_t stepKb = static_cast<uint64_t>(tiling_->stepKb);
    kL1_ = (stepKa < stepKb ? stepKa : stepKb) * baseK_;
    aL1BufElems_ = baseM_ * kL1_;
    // B 为 NZ 格式，C0 内轴需按 C0 对齐占用 L1：transB 时 K 为内轴，否则 N 为内轴
    bL1BufElems_ = bTrans ? baseN_ * CeilAlign(kL1_, C0_SIZE_W) : CeilAlign(baseN_, C0_SIZE_W) * kL1_;

    // L1布局：A乒乓 | B乒乓 | scale(仅per-channel) | bias(仅有bias)
    uint64_t aL1Bytes = DOUBLE_BUFFER_NUM * aL1BufElems_ * sizeof(xType);
    uint64_t bL1Bytes = DOUBLE_BUFFER_NUM * bL1BufElems_ * sizeof(wType) / W_ELEMS_PER_BYTE;
    bL1ByteOffset_ = aL1Bytes;
    scaleL1ByteOffset_ = aL1Bytes + bL1Bytes;
    uint64_t scaleL1Bytes = (antiQuantType == QuantType::PER_TENSOR) ? 0 :
                                                                       static_cast<uint64_t>(baseN_) * sizeof(uint64_t);
    biasL1ByteOffset_ = scaleL1ByteOffset_ + scaleL1Bytes;

    aL1_ = AscendC::LocalTensor<xType>(AscendC::TPosition::A1, 0, aL1Bytes);
    bL1_ = AscendC::LocalTensor<wType>(AscendC::TPosition::A1, bL1ByteOffset_, bL1Bytes);
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        scaleL1_ = AscendC::LocalTensor<uint64_t>(AscendC::TPosition::A1, scaleL1ByteOffset_, scaleL1Bytes);
    }
    if (static_cast<bool>(tiling_->isBias)) {
        biasL1_ = AscendC::LocalTensor<biasType>(AscendC::TPosition::A1, biasL1ByteOffset_, baseN_ * sizeof(biasType));
    }
    aL0_ = AscendC::LocalTensor<xType>(AscendC::TPosition::A2, 0, 64 * 1024);
    bL0_ = AscendC::LocalTensor<wType>(AscendC::TPosition::B2, 0, 64 * 1024);
    cL0_ = AscendC::LocalTensor<int32_t>(AscendC::TPosition::CO1, 0, 4 * 1024 * 1024);
    biasBt_ = AscendC::LocalTensor<biasType>(AscendC::TPosition::C2, 0, 4 * 1024);
    l1LoopCnt_ = 0;
    l0LoopCnt_ = 0;
    l0cPingPong_ = 0;
    hasBias_ = false;
    // L0C双缓冲：tiling保证l0cDB==2时baseM*baseN*4B*2不超过L0C，此处再防御性校验半区容量
    enableL0cDb_ = tiling_->l0cDB >= DOUBLE_BUFFER_NUM && baseM_ * baseN_ <= HALF_L0C_ELEMS;
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::SetSingleShape(
    int32_t singleM, int32_t singleN, int32_t singleK)
{
    singleM_ = static_cast<uint64_t>(singleM);
    singleN_ = static_cast<uint64_t>(singleN);
    singleK_ = static_cast<uint64_t>(singleK);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyInA1(
    uint64_t kGmOffset, uint64_t curK, uint64_t l1BufId)
{
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    uint64_t nDim = aTrans ? curK : singleM_;
    uint64_t dDim = aTrans ? singleM_ : curK;
    nd2nzParams.nValue = nDim;
    nd2nzParams.dValue = dDim;
    nd2nzParams.srcNdMatrixStride = 1;
    nd2nzParams.srcDValue = aTrans ? tiling_->M : tiling_->Ka;
    nd2nzParams.dstNzC0Stride = CeilAlign(nDim, BLOCK_CUBE_SIZE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 1;
    uint64_t gmOffset = aTrans ? kGmOffset * static_cast<uint64_t>(tiling_->M) : kGmOffset;
    AscendC::DataCopy(aL1_[l1BufId * aL1BufElems_], aGlobal_[gmOffset], nd2nzParams);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyInB1(
    uint64_t kGmOffset, uint64_t curK, uint64_t l1BufId)
{
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    uint64_t nDim = bTrans ? singleN_ : curK;
    uint64_t dDim = bTrans ? curK : singleN_;
    nd2nzParams.nValue = nDim;
    nd2nzParams.dValue = dDim;
    nd2nzParams.srcNdMatrixStride = 1;
    nd2nzParams.srcDValue = bTrans ? tiling_->Kb : tiling_->N;
    nd2nzParams.dstNzC0Stride = CeilAlign(nDim, BLOCK_CUBE_SIZE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 1;
    uint64_t gmOffset = bTrans ? kGmOffset : kGmOffset * static_cast<uint64_t>(tiling_->N);
    AscendC::DataCopy(bL1_[l1BufId * bL1BufElems_], bGlobal_[gmOffset], nd2nzParams);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyInBiasL1()
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
    AscendC::DataCopyPadParams padParams;
    AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(singleN_ * sizeof(biasType)), 0, 0};
    AscendC::DataCopyPad(biasL1_, biasGlobal_, biasParam, padParams);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyInA2(
    uint64_t kL1Offset, uint64_t curK, uint64_t curK0, uint64_t l0BufId)
{
    uint64_t mL1Align = CeilAlign(singleM_, BLOCK_CUBE_SIZE);
    AscendC::LoadData2DParamsV2 loadDataParams;
    loadDataParams.mStartPosition = 0;
    loadDataParams.kStartPosition = 0;
    if constexpr (!aTrans) {
        // (M, K)
        loadDataParams.mStep = CeilDiv(singleM_, BLOCK_CUBE_SIZE);
        loadDataParams.kStep = CeilDiv(curK0, C0_SIZE_A);
        loadDataParams.srcStride = CeilDiv(singleM_, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = loadDataParams.mStep;
        loadDataParams.ifTranspose = false;
    } else {
        // (K, M)
        loadDataParams.mStep = CeilDiv(curK0, BLOCK_CUBE_SIZE);
        loadDataParams.kStep = CeilDiv(singleM_, C0_SIZE_A);
        loadDataParams.srcStride = CeilDiv(curK, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = loadDataParams.kStep;
        loadDataParams.ifTranspose = true;
    }
    uint64_t l1BufId = (l1LoopCnt_ & 1);
    uint64_t aL1Offset = l1BufId * aL1BufElems_ + (aTrans ? (kL1Offset * C0_SIZE_A) : (kL1Offset * mL1Align));
    AscendC::LoadData<xType>(aL0_[l0BufId * HALF_L0A_ELEMS], aL1_[aL1Offset], loadDataParams);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyInB2(
    uint64_t kL1Offset, uint64_t curK, uint64_t curK0, uint64_t l0BufId)
{
    uint64_t l1BufId = (l1LoopCnt_ & 1);
    uint64_t bL1Offset = l1BufId * bL1BufElems_;
    AscendC::LoadData2DParamsV2 loadDataParams;
    loadDataParams.mStartPosition = 0;
    loadDataParams.kStartPosition = 0;
    if constexpr (bTrans) {
        // (N, K)
        uint64_t nL1Align = CeilAlign(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.mStep = CeilDiv(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.kStep = CeilDiv(curK0, C0_SIZE_W);
        loadDataParams.srcStride = CeilDiv(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = loadDataParams.mStep;
        loadDataParams.ifTranspose = false;
        bL1Offset += kL1Offset * nL1Align;
        AscendC::LoadData<wType>(bL0_[l0BufId * HALF_L0B_ELEMS], bL1_[bL1Offset], loadDataParams);
    } else {
        // (K, N)
        loadDataParams.kStep = CeilDiv(singleN_, C0_SIZE_W);
        loadDataParams.srcStride = CeilDiv(curK, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = CeilDiv(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.ifTranspose = true;
        uint16_t fullMStep = static_cast<uint16_t>(CeilDiv(curK0, BLOCK_CUBE_SIZE));
        if constexpr (AscendC::IsSameType<wType, int8_t>::value || AscendC::IsSameType<wType, uint8_t>::value) {
            // int8 转置加载 mStep 最小为 2，按 2 个分型为步长循环加载
            constexpr uint16_t M_STEP_MIN_VAL_B8 = 2;
            uint16_t l0BLoop = static_cast<uint16_t>(
                CeilDiv(static_cast<uint64_t>(fullMStep), static_cast<uint64_t>(M_STEP_MIN_VAL_B8)));
            loadDataParams.mStep = M_STEP_MIN_VAL_B8;
            uint64_t dstOffset = 0;
            // dst 每次步进 Align(n, 16) 个 32B 块
            uint64_t dstAddrStride = CeilAlign(singleN_, BLOCK_CUBE_SIZE) * ONE_BLK_SIZE / sizeof(wType);
            uint16_t oriMstartPos = static_cast<uint16_t>(CeilDiv(kL1Offset, BLOCK_CUBE_SIZE));
            for (uint16_t idx = 0; idx < l0BLoop; ++idx) {
                loadDataParams.mStartPosition = oriMstartPos + M_STEP_MIN_VAL_B8 * idx;
                AscendC::LoadData<wType>(bL0_[l0BufId * HALF_L0B_ELEMS + dstOffset], bL1_[bL1Offset], loadDataParams);
                dstOffset += dstAddrStride;
            }
        } else {
            // int4(b4) 转置加载 mStep 需按 4 对齐
            if constexpr (AscendC::IsSameType<wType, AscendC::int4b_t>::value) {
                constexpr uint16_t M_STEP_MIN_VAL_B4 = 4;
                fullMStep = CeilAlign(fullMStep, M_STEP_MIN_VAL_B4);
            }
            loadDataParams.mStep = fullMStep;
            bL1Offset += kL1Offset * C0_SIZE_W;
            AscendC::LoadData<wType>(bL0_[l0BufId * HALF_L0B_ELEMS], bL1_[bL1Offset], loadDataParams);
        }
    }
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyInBiasBt()
{
    // s32场景要对齐到2，因此是align(n / biasC0, 16 / biasC0)
    uint64_t nL1Align = CeilAlign(singleN_, BLOCK_CUBE_SIZE);
    uint64_t btAlign = BLOCK_CUBE_SIZE / C0_SIZE_BIAS;
    uint16_t burstLen = CeilAlign(nL1Align / C0_SIZE_BIAS, btAlign);
    AscendC::DataCopyParams biasParam{1, burstLen, 0, 0};
#if __NPU_ARCH__ == 5102
    biasParam.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;
#endif
    AscendC::DataCopy(biasBt_, biasL1_, biasParam);
    // bias在L1上的空间随MTE1读完成即可释放
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::MmadCompute(
    uint64_t curK0, uint64_t l0BufId, uint64_t l0cBufId, bool needBias, bool needCInit, bool isFinalAccum)
{
    AscendC::MmadParams mmadParams;
    mmadParams.m = singleM_;
    mmadParams.n = singleN_;
    mmadParams.k = curK0;
    mmadParams.disableGemv = true;
    // L0C乒乓使能时用显式flag同步（unitFlag=0）；未使能时开启unitflag：末次累加置3，硬件自动同步M->FIX
    mmadParams.unitFlag = enableL0cDb_ ? 0 : (isFinalAccum ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION);
    // 每个tile的首个Mmad重新初始化L0C（半区），避免跨tile累加
    mmadParams.cmatrixInitVal = (needCInit && !needBias);
#if __NPU_ARCH__ == 5102
    mmadParams.fixShiftVal = shiftValue_;
#endif
    if (needBias) {
        mmadParams.cmatrixSource = true;
        AscendC::Mmad(cL0_[l0cBufId * HALF_L0C_ELEMS], aL0_[l0BufId * HALF_L0A_ELEMS],
                      bL0_[l0BufId * HALF_L0B_ELEMS], biasBt_, mmadParams);
    } else {
        mmadParams.cmatrixSource = false;
        AscendC::Mmad(cL0_[l0cBufId * HALF_L0C_ELEMS], aL0_[l0BufId * HALF_L0A_ELEMS],
                      bL0_[l0BufId * HALF_L0B_ELEMS], mmadParams);
    }
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::CopyScaleL1()
{
    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
    AscendC::DataCopyPadParams padParams;
    AscendC::DataCopyParams scaleParam{1, static_cast<uint16_t>(singleN_ * sizeof(uint64_t)), 0, 0};
    AscendC::DataCopyPad(scaleL1_, scaleGlobal_, scaleParam, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(SCALE_MTE2_FIX_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(SCALE_MTE2_FIX_FLAG);
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::FixpipeOut(
    const AscendC::GlobalTensor<yType>& gm, uint64_t l0cBufId)
{
    AscendC::FixpipeParamsC310 fixpipeParams;
    fixpipeParams.nSize = singleN_;
    fixpipeParams.mSize = singleM_;
    fixpipeParams.dstStride = tiling_->N;
    fixpipeParams.srcStride = CeilAlign(singleM_, BLOCK_CUBE_SIZE);
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        if constexpr (AscendC::IsSameType<yType, int8_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::REQ8;
        } else if constexpr (AscendC::IsSameType<yType, half>::value) {
            fixpipeParams.quantPre = QuantMode_t::DEQF16;
        } else if constexpr (AscendC::IsSameType<yType, bfloat16_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::QS322BF16_PRE;
        } else {
            fixpipeParams.quantPre = QuantMode_t::NoQuant;
        }
        fixpipeParams.deqScalar = quantScalar_;
    } else {
        if constexpr (AscendC::IsSameType<yType, int8_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::VREQ8;
        } else if constexpr (AscendC::IsSameType<yType, half>::value) {
            fixpipeParams.quantPre = QuantMode_t::VDEQF16;
        } else if constexpr (AscendC::IsSameType<yType, bfloat16_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::VQS322BF16_PRE;
        } else {
            fixpipeParams.quantPre = QuantMode_t::NoQuant;
        }
    }
    // L0C乒乓使能时用显式flag同步（unitFlag=0）；未使能时开启unitflag，硬件自动同步FIX->M
    fixpipeParams.unitFlag = enableL0cDb_ ? 0 : FINAL_ACCUMULATION;
    fixpipeParams.params = {1, 1, 1};
#if __NPU_ARCH__ == 5102
    if constexpr (AscendC::IsSameType<xType, half>::value && AscendC::IsSameType<wType, half>::value) {
        fixpipeParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;
    }
#endif
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        AscendC::Fixpipe(gm, cL0_[l0cBufId * HALF_L0C_ELEMS], fixpipeParams);
    } else {
        AscendC::Fixpipe(gm, cL0_[l0cBufId * HALF_L0C_ELEMS], scaleL1_, fixpipeParams);
    }
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
template <bool sync>
__aicore__ inline bool WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::Iterate(bool enPartialSum)
{
    (void)enPartialSum;
    uint64_t l0cBufId = enableL0cDb_ ? (l0cPingPong_ & 1) : 0;
    if (enableL0cDb_) {
        // 等待两轮前GetTensorC对该半区L0C的fixpipe完成，L0C半区可复用
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0C_FIX_M_FLAG + l0cBufId);
    }
    // 未使能L0C乒乓时，L0C复用由unitflag硬件自动同步（末次累加M->FIX、fixpipe FIX->M）
    uint64_t kL1Iter = CeilDiv(singleK_, kL1_);
    uint64_t kGmOffset = 0;
    bool biasLoaded = false;
    bool needCInit = true;
    for (uint64_t kIter = 0; kIter < kL1Iter; ++kIter) {
        uint64_t curK = (kIter + 1 == kL1Iter) ? (singleK_ - kGmOffset) : kL1_;
        uint64_t l1BufId = l1LoopCnt_ & 1;
        // 1. GM -> L1，乒乓buffer
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG + l1BufId);
        CopyInA1(kGmOffset, curK, l1BufId);
        CopyInB1(kGmOffset, curK, l1BufId);
        bool needBias = hasBias_ && !biasLoaded;
        if (needBias) {
            CopyInBiasL1();
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_MTE2_MTE1_FLAG + l1BufId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1_MTE2_MTE1_FLAG + l1BufId);
        // 2. L1 -> L0 -> Mmad，L0双缓冲
        uint64_t kL0Iter = CeilDiv(curK, baseK_);
        uint64_t kL1Offset = 0;
        for (uint64_t k0Iter = 0; k0Iter < kL0Iter; ++k0Iter) {
            uint64_t curK0 = (k0Iter + 1 == kL0Iter) ? (curK - kL1Offset) : baseK_;
            uint64_t l0BufId = l0LoopCnt_ & 1;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG + l0BufId);
            CopyInA2(kL1Offset, curK, curK0, l0BufId);
            CopyInB2(kL1Offset, curK, curK0, l0BufId);
            if (needBias && k0Iter == 0) {
                CopyInBiasBt();
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0_MTE1_M_FLAG + l0BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0_MTE1_M_FLAG + l0BufId);
            bool isFinalAccum = (kIter + 1 == kL1Iter) && (k0Iter + 1 == kL0Iter);
            MmadCompute(curK0, l0BufId, l0cBufId, needBias && k0Iter == 0, needCInit, isFinalAccum);
            needCInit = false;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG + l0BufId);
            l0LoopCnt_++;
            kL1Offset += curK0;
        }
        // L1 buffer数据已全部读入L0，释放给下一轮MTE2
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG + l1BufId);
        l1LoopCnt_++;
        kGmOffset += curK;
        biasLoaded = biasLoaded || needBias;
    }
    if (enableL0cDb_) {
        // 3. 等待该半区全部Mmad完成
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0C_M_FIX_FLAG + l0cBufId);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0C_M_FIX_FLAG + l0cBufId);
    }
    return false;
}

CUSTOM_MMAD_TEMPLATE_CLASS_PARAMS
template <bool sync>
__aicore__ inline void WeightQuantBatchMatmulV2CustomMmad<CUSTOM_MMAD_TEMPLATE_FUNC_PARAMS>::GetTensorC(
    const AscendC::GlobalTensor<yType>& gm)
{
    uint64_t l0cBufId = enableL0cDb_ ? (l0cPingPong_ & 1) : 0;
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        CopyScaleL1();
    }
    FixpipeOut(gm, l0cBufId);
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        // scale已被fixpipe读取，释放L1空间
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
    }
    if (enableL0cDb_) {
        // 标记该半区L0C空闲，供两轮后的Iterate复用
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0C_FIX_M_FLAG + l0cBufId);
        l0cPingPong_++;
    }
    // 未使能时L0C复用由fixpipe unitflag硬件自动同步，无需显式SetFlag
}

} // namespace WeightQuantBatchMatmulV2::Arch35
