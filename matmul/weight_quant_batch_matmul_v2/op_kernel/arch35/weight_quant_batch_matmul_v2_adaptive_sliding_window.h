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

// 融合算子epilogue类型：RELU由fixpipe硬件在输出阶段随路生效。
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
    constexpr static uint64_t N = 64;
    constexpr static uint64_t K = 128;
    constexpr static uint64_t BASE_M = 16;
    constexpr static uint64_t BASE_N = 16;
    constexpr static uint64_t TOTAL_BLOCK_CNT = 8;
    constexpr static uint64_t A_L1_BYTES = 4096;
    constexpr static uint64_t B_L1_BYTES = 2048;
    constexpr static uint64_t SCALE_L1_BYTES = 128;
    constexpr static uint64_t B_L1_BYTE_OFFSET = 4096;
    constexpr static uint64_t SCALE_L1_BYTE_OFFSET = 6144;
    constexpr static uint64_t BIAS_L1_BYTE_OFFSET = 6272;
    constexpr static uint8_t MMAD_PARAM = 13;
    constexpr static uint64_t C0_SIZE_BIAS = AscendC::AuxGetC0Size<biasType>();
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

public:
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                   GM_ADDR quantScale, GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                   const void* tilingData);
};

LOCAL_TEMPLATE_OUTLINE_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Process(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR bias, GM_ADDR y, GM_ADDR,
    const void*)
{
    if ASCEND_IS_AIV {
        return;
    }
    GlobalTensor<xType> aGlobal;
    GlobalTensor<wType> bGlobal;
    GlobalTensor<yType> cGlobal;
    GlobalTensor<biasType> biasGlobal;
    GlobalTensor<uint64_t> scaleGlobal;
    uint64_t quantScalar = 0;
    AscendC::LocalTensor<xType> aL1;
    AscendC::LocalTensor<wType> bL1;
    AscendC::LocalTensor<uint64_t> scaleL1;
    AscendC::LocalTensor<biasType> biasL1;
    AscendC::LocalTensor<xType> aL0;
    AscendC::LocalTensor<wType> bL0;
    AscendC::LocalTensor<int32_t> cL0;
    AscendC::LocalTensor<biasType> biasBt;

    aGlobal.SetGlobalBuffer((__gm__ xType*)x);
    bGlobal.SetGlobalBuffer((__gm__ wType*)weight);
    cGlobal.SetGlobalBuffer((__gm__ yType*)y);
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        quantScalar = *((__gm__ uint64_t*)antiquantScale);
    } else {
        scaleGlobal.SetGlobalBuffer((__gm__ uint64_t*)antiquantScale);
    }
    if constexpr (hasBias) {
        biasGlobal.SetGlobalBuffer((__gm__ biasType*)bias);
    }

    aL1 = AscendC::LocalTensor<xType>(AscendC::TPosition::A1, 0, A_L1_BYTES);
    bL1 = AscendC::LocalTensor<wType>(AscendC::TPosition::A1, B_L1_BYTE_OFFSET, B_L1_BYTES);
    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        scaleL1 = AscendC::LocalTensor<uint64_t>(AscendC::TPosition::A1, SCALE_L1_BYTE_OFFSET, SCALE_L1_BYTES);
    }
    if constexpr (hasBias) {
        biasL1 = AscendC::LocalTensor<biasType>(AscendC::TPosition::A1, BIAS_L1_BYTE_OFFSET,
                                                BASE_N * sizeof(biasType));
    }
    aL0 = AscendC::LocalTensor<xType>(AscendC::TPosition::A2, 0, 64 * 1024);
    bL0 = AscendC::LocalTensor<wType>(AscendC::TPosition::B2, 0, 64 * 1024);
    cL0 = AscendC::LocalTensor<int32_t>(AscendC::TPosition::CO1, 0, 4 * 1024 * 1024);
    biasBt = AscendC::LocalTensor<biasType>(AscendC::TPosition::C2, 0, 4 * 1024);

    const uint64_t blockIdx = GetBlockIdx();
    if (blockIdx >= TOTAL_BLOCK_CNT) {
        return;
    }
    constexpr uint64_t aOffset = 0;
    constexpr uint64_t bOffset = 0;
    constexpr uint64_t cOffset = 0;
    constexpr uint64_t nOffset = 0;

    AscendC::Nd2NzParams aNd2nzParams;
    aNd2nzParams.ndNum = 1;
    if constexpr (aTrans) {
        aNd2nzParams.nValue = 128;
        aNd2nzParams.dValue = 16;
        aNd2nzParams.srcDValue = 32;
        aNd2nzParams.dstNzC0Stride = 128;
    } else {
        aNd2nzParams.nValue = 16;
        aNd2nzParams.dValue = 128;
        aNd2nzParams.srcDValue = 128;
        aNd2nzParams.dstNzC0Stride = 16;
    }
    aNd2nzParams.srcNdMatrixStride = 1;
    aNd2nzParams.dstNzNStride = 1;
    aNd2nzParams.dstNzMatrixStride = 1;
    AscendC::DataCopy(aL1, aGlobal[aOffset], aNd2nzParams);

    AscendC::Nd2NzParams bNd2nzParams;
    bNd2nzParams.ndNum = 1;
    if constexpr (bTrans) {
        bNd2nzParams.nValue = 16;
        bNd2nzParams.dValue = 128;
        bNd2nzParams.srcDValue = 128;
        bNd2nzParams.dstNzC0Stride = 16;
    } else {
        bNd2nzParams.nValue = 128;
        bNd2nzParams.dValue = 16;
        bNd2nzParams.srcDValue = 64;
        bNd2nzParams.dstNzC0Stride = 128;
    }
    bNd2nzParams.srcNdMatrixStride = 1;
    bNd2nzParams.dstNzNStride = 1;
    bNd2nzParams.dstNzMatrixStride = 1;
    AscendC::DataCopy(bL1, bGlobal[bOffset], bNd2nzParams);

    if constexpr (hasBias) {
        AscendC::DataCopyPadParams biasPadParams;
        AscendC::DataCopyParams biasL1Param{1, static_cast<uint16_t>(BASE_N * sizeof(biasType)), 0, 0};
        AscendC::DataCopyPad(biasL1, biasGlobal[nOffset], biasL1Param, biasPadParams);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_MTE2_MTE1_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1_MTE2_MTE1_FLAG);

    AscendC::LoadData2DParamsV2 aLoadDataParams;
    aLoadDataParams.mStartPosition = 0;
    aLoadDataParams.kStartPosition = 0;
    if constexpr (!aTrans) {
        // (M, K)
        aLoadDataParams.mStep = 1;
        aLoadDataParams.kStep = 8;
        aLoadDataParams.srcStride = 1;
        aLoadDataParams.dstStride = 1;
        aLoadDataParams.ifTranspose = false;
    } else {
        // (K, M)
        aLoadDataParams.mStep = 8;
        aLoadDataParams.kStep = 1;
        aLoadDataParams.srcStride = 8;
        aLoadDataParams.dstStride = 1;
        aLoadDataParams.ifTranspose = true;
    }
    AscendC::LoadData<xType>(aL0, aL1, aLoadDataParams);

    AscendC::LoadData2DParamsV2 bLoadDataParams;
    bLoadDataParams.mStartPosition = 0;
    bLoadDataParams.kStartPosition = 0;
    if constexpr (bTrans) {
        // (N, K)
        bLoadDataParams.mStep = 1;
        bLoadDataParams.kStep = 4;
        bLoadDataParams.srcStride = 1;
        bLoadDataParams.dstStride = 1;
        bLoadDataParams.ifTranspose = false;
        AscendC::LoadData<wType>(bL0, bL1, bLoadDataParams);
    } else {
        // (K, N)
        bLoadDataParams.kStep = 1;
        bLoadDataParams.srcStride = 8;
        bLoadDataParams.dstStride = 1;
        bLoadDataParams.ifTranspose = true;
        bLoadDataParams.mStep = 2;
        AscendC::LoadData<wType>(bL0, bL1, bLoadDataParams);
        bLoadDataParams.mStartPosition = 2;
        AscendC::LoadData<wType>(bL0[512], bL1, bLoadDataParams);
        bLoadDataParams.mStartPosition = 4;
        AscendC::LoadData<wType>(bL0[1024], bL1, bLoadDataParams);
        bLoadDataParams.mStartPosition = 6;
        AscendC::LoadData<wType>(bL0[1536], bL1, bLoadDataParams);
    }

    if constexpr (hasBias) {
        // 固定N=16，s32场景burstLen为2，fp16场景为1
        constexpr uint16_t burstLen = BASE_N / C0_SIZE_BIAS;
        AscendC::DataCopyParams biasBtParam{1, burstLen, 0, 0};
#if __NPU_ARCH__ == 5102
        biasBtParam.fixShiftVal = 16;
#endif
        AscendC::DataCopy(biasBt, biasL1, biasBtParam);
        // bias在L1上的空间随MTE1读完成即可释放
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(BIAS_MTE1_MTE2_FLAG);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0_MTE1_M_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0_MTE1_M_FLAG);

    AscendC::MmadParams mmadParams;
    mmadParams.m = BASE_M;
    mmadParams.n = BASE_N;
    mmadParams.k = K;
    mmadParams.disableGemv = true;
    mmadParams.unitFlag = FINAL_ACCUMULATION;
    mmadParams.cmatrixInitVal = !hasBias;
#if __NPU_ARCH__ == 5102
    mmadParams.fixShiftVal = MMAD_PARAM;
#endif
    if constexpr (hasBias) {
        mmadParams.cmatrixSource = true;
        AscendC::Mmad(cL0, aL0, bL0, biasBt, mmadParams);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(BIAS_BT_M_MTE1_FLAG);
    } else {
        mmadParams.cmatrixSource = false;
        AscendC::Mmad(cL0, aL0, bL0, mmadParams);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_M_MTE1_FLAG);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_MTE1_MTE2_FLAG);

    if constexpr (antiQuantType != QuantType::PER_TENSOR) {
        AscendC::DataCopyPadParams scalePadParams;
        AscendC::DataCopyParams scaleParam{1, SCALE_L1_BYTES, 0, 0};
        AscendC::DataCopyPad(scaleL1, scaleGlobal[nOffset], scaleParam, scalePadParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(SCALE_MTE2_FIX_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(SCALE_MTE2_FIX_FLAG);
    }

    AscendC::FixpipeParamsC310 fixpipeParams;
    fixpipeParams.nSize = BASE_N;
    fixpipeParams.mSize = BASE_M;
    fixpipeParams.dstStride = N;
    fixpipeParams.srcStride = BASE_M;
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
        fixpipeParams.deqScalar = quantScalar;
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
        fixpipeParams.fixShiftVal = 45;
    }
#endif
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        AscendC::Fixpipe(cGlobal[cOffset], cL0, fixpipeParams);
    } else {
        AscendC::Fixpipe(cGlobal[cOffset], cL0, scaleL1, fixpipeParams);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(SCALE_FIX_MTE2_FLAG);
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

} // namespace WeightQuantBatchMatmulV2::Arch35
