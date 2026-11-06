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
 * \file weight_quant_batch_matmul_v2_adaptive_sliding_window.h
 * \brief 单块ASW kernel（内联手写指令版mmad）。
 *        数据流：GM -> L1(Nd2Nz) -> L0(LoadData2D) -> Mmad -> L0C -> Fixpipe(随路反量化) -> GM。
 *        仅用于多核协作、每核单块且单次Mmad的性能测试。
 */

#pragma once

#include "../weight_quant_batch_matmul_v2_constant.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "lib/matmul_intf.h"
#include "weight_quant_batch_matmul_v2_kernel_util.h"
#include "../tool.h"

using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
namespace WeightQuantBatchMatmulV2::Arch35 {

// 融合算子epilogue类型：RELU由fixpipe硬件在FixpipeOut阶段随路生效。
// 枚举值对齐 quant_batch_matmul_v3_base.h 的 FusedOpType（NONE=0, RELU=1），
// 供薄封装融合算子（fused_weight_quant_mat_mul）以模板参数注入。
enum class FusedOpType : uint8_t {
    NONE = 0,
    RELU = 1,
};

// 含默认值，仅用于类的主声明；类外成员定义须使用 LOCAL_TEMPLATE_OUTLINE_PARAMS（默认参数不可重复声明）
#define LOCAL_TEMPLATE_CLASS_PARAMS                                                                        \
    template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans, \
              QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType, bool hasBias,         \
              FusedOpType fusedOpType = FusedOpType::NONE>
// 不含默认值，用于类外成员定义
#define LOCAL_TEMPLATE_OUTLINE_PARAMS                                                                      \
    template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans, \
              QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType, bool hasBias,         \
              FusedOpType fusedOpType>
#define LOCAL_TEMPLATE_FUNC_PARAMS \
    xType, wType, biasType, yType, aTrans, bTrans, antiQuantType, hasAntiQuantOffset, quantType, hasBias, fusedOpType

LOCAL_TEMPLATE_CLASS_PARAMS
class WeightQuantBatchMatmulV2ASWKernel {
    constexpr static uint64_t C0_SIZE_A = AscendC::AuxGetC0Size<xType>();
    constexpr static uint64_t C0_SIZE_W = AscendC::AuxGetC0Size<wType>();
    constexpr static uint64_t C0_SIZE_BIAS = AscendC::AuxGetC0Size<biasType>();
    constexpr static uint64_t BLOCK_CUBE_SIZE = AscendC::BLOCK_CUBE;
    // 硬事件flag id
    constexpr static uint16_t L1_MTE1_MTE2_FLAG = 0;
    constexpr static uint16_t L1_MTE2_MTE1_FLAG = 0;
    constexpr static uint16_t BIAS_MTE1_MTE2_FLAG = 4;
    constexpr static uint16_t L0_M_MTE1_FLAG = 3;
    constexpr static uint16_t L0_MTE1_M_FLAG = 2;
    constexpr static uint16_t SCALE_FIX_MTE2_FLAG = 0;
    constexpr static uint16_t SCALE_MTE2_FIX_FLAG = 0;
    constexpr static uint16_t BIAS_BT_M_MTE1_FLAG = 5;
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
#if __NPU_ARCH__ == 5102
    constexpr static uint8_t FIX_SHIFT_VAL_LEN_A16W16 = 58;
    // 本kernel固定为A16W8路径（x为fp16、weight为int8），bias搬运定点位宽取29
    constexpr static uint8_t FIX_SHIFT_VAL_LEN_A16W8 = 29;
#endif

public:
    __aicore__ inline ~WeightQuantBatchMatmulV2ASWKernel()
    {
        if ASCEND_IS_AIV {
            return;
        }
        if (singleM_ == 0 || singleN_ == 0) {
            return;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG);
        if constexpr (hasBias) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(BIAS_BT_M_MTE1_FLAG);
        }
        if constexpr (antiQuantType != QuantType::PER_TENSOR) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
        }
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                GM_ADDR quantScale, GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                const void* tilingData);
    __aicore__ inline void UpdateGlobalAddr(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                            GM_ADDR quantScale, GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y,
                                            GM_ADDR workspace);
    __aicore__ inline void Process();
    __aicore__ inline void SetL2CacheHint();

private:
    __aicore__ inline void InitMmad();
    __aicore__ inline void CopyInA1(uint64_t aOffset);
    __aicore__ inline void CopyInB1(uint64_t bOffset);
    __aicore__ inline void CopyInBiasL1(uint64_t nOffset);
    __aicore__ inline void CopyInA2();
    __aicore__ inline void CopyInB2();
    __aicore__ inline void CopyInBiasBt();
    __aicore__ inline void MmadCompute();
    __aicore__ inline void CopyScaleL1(uint64_t nOffset);
    __aicore__ inline void FixpipeOut(uint64_t cOffset);
    __aicore__ inline void Iterate(uint64_t aOffset, uint64_t bOffset, uint64_t nOffset);
    __aicore__ inline void GetTensorC(uint64_t cOffset, uint64_t nOffset);

    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWCustomTilingDataParams* tiling_ = nullptr;
    GlobalTensor<xType> aGlobal_;
    GlobalTensor<wType> bGlobal_;
    GlobalTensor<yType> cGlobal_;
    GlobalTensor<biasType> biasGlobal_;
    GlobalTensor<uint64_t> scaleGlobal_;

    uint64_t singleM_ = 0;
    uint64_t singleN_ = 0;
    uint64_t singleK_ = 1;
    uint64_t quantScalar_ = 0;
#if __NPU_ARCH__ == 5102
    uint8_t shiftValue_ = 42;
#endif

    AscendC::LocalTensor<xType> aL1_;
    AscendC::LocalTensor<wType> bL1_;
    AscendC::LocalTensor<uint64_t> scaleL1_;
    AscendC::LocalTensor<biasType> biasL1_;
    AscendC::LocalTensor<xType> aL0_;
    AscendC::LocalTensor<wType> bL0_;
    AscendC::LocalTensor<int32_t> cL0_;
    AscendC::LocalTensor<biasType> biasBt_;
};

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, const void* tilingData)
{
    if ASCEND_IS_AIV {
        return;
    }
    tiling_ = static_cast<const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWCustomTilingDataParams*>(tilingData);
    UpdateGlobalAddr(x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace);
    InitMmad();
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::InitMmad()
{
    aL1_ = AscendC::LocalTensor<xType>(AscendC::TPosition::A1, 0, tiling_->aL1Bytes);
    bL1_ = AscendC::LocalTensor<wType>(AscendC::TPosition::A1, tiling_->bL1ByteOffset, tiling_->bL1Bytes);
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        scaleL1_ = AscendC::LocalTensor<uint64_t>(AscendC::TPosition::A1, tiling_->scaleL1ByteOffset,
                                                  tiling_->scaleL1Bytes);
    }
    if constexpr (hasBias) {
        biasL1_ = AscendC::LocalTensor<biasType>(AscendC::TPosition::A1, tiling_->biasL1ByteOffset,
                                                 tiling_->baseN * sizeof(biasType));
    }
    aL0_ = AscendC::LocalTensor<xType>(AscendC::TPosition::A2, 0, 64 * 1024);
    bL0_ = AscendC::LocalTensor<wType>(AscendC::TPosition::B2, 0, 64 * 1024);
    cL0_ = AscendC::LocalTensor<int32_t>(AscendC::TPosition::CO1, 0, 4 * 1024 * 1024);
    biasBt_ = AscendC::LocalTensor<biasType>(AscendC::TPosition::C2, 0, 4 * 1024);
#if __NPU_ARCH__ == 5102
    shiftValue_ = static_cast<uint8_t>(tiling_->mmadParam);
#endif
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::UpdateGlobalAddr(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace)
{
    aGlobal_.SetGlobalBuffer((__gm__ xType*)x);
    bGlobal_.SetGlobalBuffer((__gm__ wType*)weight);
    cGlobal_.SetGlobalBuffer((__gm__ yType*)y);
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        quantScalar_ = *((__gm__ uint64_t*)antiquantScale);
    } else {
        scaleGlobal_.SetGlobalBuffer((__gm__ uint64_t*)antiquantScale);
    }
    if constexpr (hasBias) {
        biasGlobal_.SetGlobalBuffer((__gm__ biasType*)bias);
    }
    SetL2CacheHint();
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::SetL2CacheHint()
{
    SetL2CacheHintHelper<xType, wType, biasType, yType>(tiling_->l2CacheDisable, aGlobal_, bGlobal_);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Process()
{
    if ASCEND_IS_AIV {
        return;
    }
    uint64_t blockIdx = GetBlockIdx();
    uint64_t mBlockCnt = CeilDiv(static_cast<uint64_t>(tiling_->m), static_cast<uint64_t>(tiling_->baseM));
    uint64_t nBlockCnt = CeilDiv(static_cast<uint64_t>(tiling_->n), static_cast<uint64_t>(tiling_->baseN));
    if (blockIdx >= mBlockCnt * nBlockCnt) {
        return;
    }
    uint64_t mOffset = (blockIdx / nBlockCnt) * tiling_->baseM;
    uint64_t nOffset = (blockIdx % nBlockCnt) * tiling_->baseN;
    uint64_t remainingM = tiling_->m - mOffset;
    uint64_t remainingN = tiling_->n - nOffset;
    singleM_ = remainingM < tiling_->baseM ? remainingM : tiling_->baseM;
    singleN_ = remainingN < tiling_->baseN ? remainingN : tiling_->baseN;
    singleK_ = tiling_->k;
    uint64_t aOffset = aTrans ? mOffset : mOffset * singleK_;
    uint64_t bOffset = bTrans ? nOffset * singleK_ : nOffset;
    Iterate(aOffset, bOffset, nOffset);
    GetTensorC(mOffset * tiling_->n + nOffset, nOffset);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyInA1(uint64_t aOffset)
{
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    uint64_t nDim = aTrans ? singleK_ : singleM_;
    uint64_t dDim = aTrans ? singleM_ : singleK_;
    nd2nzParams.nValue = nDim;
    nd2nzParams.dValue = dDim;
    nd2nzParams.srcNdMatrixStride = 1;
    nd2nzParams.srcDValue = aTrans ? tiling_->m : tiling_->k;
    nd2nzParams.dstNzC0Stride = CeilAlign(nDim, BLOCK_CUBE_SIZE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 1;
    AscendC::DataCopy(aL1_, aGlobal_[aOffset], nd2nzParams);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyInB1(uint64_t bOffset)
{
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    uint64_t nDim = bTrans ? singleN_ : singleK_;
    uint64_t dDim = bTrans ? singleK_ : singleN_;
    nd2nzParams.nValue = nDim;
    nd2nzParams.dValue = dDim;
    nd2nzParams.srcNdMatrixStride = 1;
    nd2nzParams.srcDValue = bTrans ? tiling_->k : tiling_->n;
    nd2nzParams.dstNzC0Stride = CeilAlign(nDim, BLOCK_CUBE_SIZE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 1;
    AscendC::DataCopy(bL1_, bGlobal_[bOffset], nd2nzParams);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyInBiasL1(uint64_t nOffset)
{
    AscendC::DataCopyPadParams padParams;
    AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(singleN_ * sizeof(biasType)), 0, 0};
    AscendC::DataCopyPad(biasL1_, biasGlobal_[nOffset], biasParam, padParams);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyInA2()
{
    AscendC::LoadData2DParamsV2 loadDataParams;
    loadDataParams.mStartPosition = 0;
    loadDataParams.kStartPosition = 0;
    if constexpr (!aTrans) {
        // (M, K)
        loadDataParams.mStep = CeilDiv(singleM_, BLOCK_CUBE_SIZE);
        loadDataParams.kStep = CeilDiv(singleK_, C0_SIZE_A);
        loadDataParams.srcStride = CeilDiv(singleM_, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = loadDataParams.mStep;
        loadDataParams.ifTranspose = false;
    } else {
        // (K, M)
        loadDataParams.mStep = CeilDiv(singleK_, BLOCK_CUBE_SIZE);
        loadDataParams.kStep = CeilDiv(singleM_, C0_SIZE_A);
        loadDataParams.srcStride = CeilDiv(singleK_, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = loadDataParams.kStep;
        loadDataParams.ifTranspose = true;
    }
    AscendC::LoadData<xType>(aL0_, aL1_, loadDataParams);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyInB2()
{
    AscendC::LoadData2DParamsV2 loadDataParams;
    loadDataParams.mStartPosition = 0;
    loadDataParams.kStartPosition = 0;
    if constexpr (bTrans) {
        // (N, K)
        loadDataParams.mStep = CeilDiv(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.kStep = CeilDiv(singleK_, C0_SIZE_W);
        loadDataParams.srcStride = CeilDiv(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = loadDataParams.mStep;
        loadDataParams.ifTranspose = false;
        AscendC::LoadData<wType>(bL0_, bL1_, loadDataParams);
    } else {
        // (K, N)
        loadDataParams.kStep = CeilDiv(singleN_, C0_SIZE_W);
        loadDataParams.srcStride = CeilDiv(singleK_, BLOCK_CUBE_SIZE);
        loadDataParams.dstStride = CeilDiv(singleN_, BLOCK_CUBE_SIZE);
        loadDataParams.ifTranspose = true;
        uint16_t fullMStep = static_cast<uint16_t>(CeilDiv(singleK_, BLOCK_CUBE_SIZE));
        // int8 转置加载 mStep 最小为 2，按 2 个分型为步长循环加载
        constexpr uint16_t M_STEP_MIN_VAL_B8 = 2;
        uint16_t l0BLoop = static_cast<uint16_t>(
            CeilDiv(static_cast<uint64_t>(fullMStep), static_cast<uint64_t>(M_STEP_MIN_VAL_B8)));
        loadDataParams.mStep = M_STEP_MIN_VAL_B8;
        uint64_t dstOffset = 0;
        // dst 每次步进 Align(n, 16) 个 32B 块
        uint64_t dstAddrStride = CeilAlign(singleN_, BLOCK_CUBE_SIZE) * ONE_BLK_SIZE / sizeof(wType);
        for (uint16_t idx = 0; idx < l0BLoop; ++idx) {
            loadDataParams.mStartPosition = M_STEP_MIN_VAL_B8 * idx;
            AscendC::LoadData<wType>(bL0_[dstOffset], bL1_, loadDataParams);
            dstOffset += dstAddrStride;
        }
    }
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyInBiasBt()
{
    // s32场景要对齐到2，因此是align(n / biasC0, 16 / biasC0)
    uint64_t nL1Align = CeilAlign(singleN_, BLOCK_CUBE_SIZE);
    uint64_t btAlign = BLOCK_CUBE_SIZE / C0_SIZE_BIAS;
    uint16_t burstLen = CeilAlign(nL1Align / C0_SIZE_BIAS, btAlign);
    AscendC::DataCopyParams biasParam{1, burstLen, 0, 0};
#if __NPU_ARCH__ == 5102
    biasParam.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W8 - shiftValue_;
#endif
    AscendC::DataCopy(biasBt_, biasL1_, biasParam);
    // bias在L1上的空间随MTE1读完成即可释放
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::MmadCompute()
{
    AscendC::MmadParams mmadParams;
    mmadParams.m = singleM_;
    mmadParams.n = singleN_;
    mmadParams.k = singleK_;
    mmadParams.disableGemv = true;
    mmadParams.unitFlag = FINAL_ACCUMULATION;
    mmadParams.cmatrixInitVal = !hasBias;
#if __NPU_ARCH__ == 5102
    mmadParams.fixShiftVal = shiftValue_;
#endif
    if constexpr (hasBias) {
        mmadParams.cmatrixSource = true;
        AscendC::Mmad(cL0_, aL0_, bL0_, biasBt_, mmadParams);
    } else {
        mmadParams.cmatrixSource = false;
        AscendC::Mmad(cL0_, aL0_, bL0_, mmadParams);
    }
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyScaleL1(uint64_t nOffset)
{
    AscendC::DataCopyPadParams padParams;
    AscendC::DataCopyParams scaleParam{1, static_cast<uint16_t>(singleN_ * sizeof(uint64_t)), 0, 0};
    AscendC::DataCopyPad(scaleL1_, scaleGlobal_[nOffset], scaleParam, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(SCALE_MTE2_FIX_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(SCALE_MTE2_FIX_FLAG);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::FixpipeOut(uint64_t cOffset)
{
    AscendC::FixpipeParamsC310 fixpipeParams;
    fixpipeParams.nSize = singleN_;
    fixpipeParams.mSize = singleM_;
    fixpipeParams.dstStride = tiling_->n;
    fixpipeParams.srcStride = CeilAlign(singleM_, BLOCK_CUBE_SIZE);
    if constexpr (fusedOpType == FusedOpType::RELU) {
        // fixpipe随路relu：作用于bias加与随路反量化之后、搬出GM之前，relu(mm + bias)语义
        fixpipeParams.reluEn = 1;
    }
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
    fixpipeParams.unitFlag = FINAL_ACCUMULATION;
    fixpipeParams.params = {1, 1, 1};
#if __NPU_ARCH__ == 5102
    if constexpr (AscendC::IsSameType<xType, half>::value && AscendC::IsSameType<wType, half>::value) {
        fixpipeParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;
    }
#endif
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        AscendC::Fixpipe(cGlobal_[cOffset], cL0_, fixpipeParams);
    } else {
        AscendC::Fixpipe(cGlobal_[cOffset], cL0_, scaleL1_, fixpipeParams);
    }
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Iterate(
    uint64_t aOffset, uint64_t bOffset, uint64_t nOffset)
{
    CopyInA1(aOffset);
    CopyInB1(bOffset);
    if constexpr (hasBias) {
        CopyInBiasL1(nOffset);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_MTE2_MTE1_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1_MTE2_MTE1_FLAG);

    CopyInA2();
    CopyInB2();
    if constexpr (hasBias) {
        CopyInBiasBt();
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0_MTE1_M_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0_MTE1_M_FLAG);
    MmadCompute();
    if constexpr (hasBias) {
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(BIAS_BT_M_MTE1_FLAG);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG);
}

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::GetTensorC(
    uint64_t cOffset, uint64_t nOffset)
{
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        CopyScaleL1(nOffset);
    }
    FixpipeOut(cOffset);
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
    }
}

} // namespace WeightQuantBatchMatmulV2::Arch35
