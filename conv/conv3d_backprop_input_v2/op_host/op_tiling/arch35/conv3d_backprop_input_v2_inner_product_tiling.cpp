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
 * \file conv3d_backprop_input_v2_inner_product_tiling.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_inner_product_tiling.h"
#include <array>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <log/log.h>
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_key.h"
#include "error_util.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "runtime_kb_api.h"
#include "conv/common/op_host/op_tiling/conv_math_util.h"
#include "conv/common/op_host/op_tiling/convbp_tiling_debug_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_inner_product_w_tile_contract.h"

using Ops::NN::Optiling::RecursiveSum;

namespace {
constexpr uint8_t NO_TILING_HWK = 0;
constexpr uint8_t TILING_HK = 1;
constexpr uint8_t TILING_HK_WK = 2;
constexpr uint8_t ENABLE_C04 = 1;
constexpr uint8_t ENABLE_TILING_HK = 2;
constexpr uint8_t ENABLE_TILING_HK_WK = 3;
constexpr uint8_t ENABLE_SMALL_KERNEL = 4;
constexpr uint32_t MAX_16_BIT_NUM = 65535;
constexpr uint32_t USE_UB_SIZE = 32 * 1024;
constexpr uint32_t F8_C0_BITS = 5;
constexpr uint32_t F16_C0_BITS = 4;
constexpr uint32_t F32_C0_BITS = 3;
constexpr uint32_t BIT8_DATA_SIZE = 1; // for hif8 and fp8
constexpr uint64_t MAX_UINT16 = 65535;
const int32_t kInputSizeDim = 1;
const int32_t kConv3DbpDim = 5;
const int32_t strideIndex = 0;
const int32_t dilationIndex = 2;
const int32_t groupIndex = 3;
constexpr uint8_t SINGLE_CORE_DIN_SIZE = 1;
constexpr uint8_t DEFAULT_FIXED_SHIFT_VAL = 42;
constexpr uint8_t DEFAULT_FIXED_SHIFT_VAL_A16W8 = 13;

// Embedded W-axis fast-path constants.  They are intentionally local to this
// translation unit so no additional selector or template ABI is introduced.
constexpr uint8_t ENABLE_1D_W_TILE = 5;
constexpr uint8_t REVERSE_ONLY = 2;
constexpr uint8_t NO_SPLIT_KERNEL = 0;
constexpr uint64_t M0 = 16;
constexpr uint64_t N0 = 16;
constexpr uint64_t MAX_BASE_M = 256;
constexpr uint64_t MAX_BASE_N = 1024;
constexpr uint64_t A1_BUFFER_COUNT = 2;
constexpr uint64_t L1_SAFETY_BYTES = 16 * 1024;
constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint64_t L0_AB_ALIGN_BYTES = 512;
constexpr uint64_t L0_C_ALIGN_BYTES = 1024;
constexpr uint64_t BIAS_L1_ALIGN_BYTES = 64;
constexpr uint64_t BT_BUFFER_BYTES = 4 * 1024;
constexpr uint64_t MMAD_FIELD_MAX = 4095;
constexpr uint64_t UINT16_MAX_VALUE = std::numeric_limits<uint16_t>::max();
constexpr uint64_t UINT8_MAX_VALUE = std::numeric_limits<uint8_t>::max();

uint64_t FastPathCeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? 0 : value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

uint64_t FastPathAlignUp(uint64_t value, uint64_t alignment)
{
    return alignment == 0 ? 0 : FastPathCeilDiv(value, alignment) * alignment;
}

uint64_t FastPathFloorAlign(uint64_t value, uint64_t alignment)
{
    return alignment == 0 ? 0 : value / alignment * alignment;
}
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

ge::graphStatus Conv3DDXV2InnerProductTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

void Conv3DDXV2InnerProductTiling::Reset()
{
    hasBiasFlag_ = false;
    hasDualOutput_ = false;
    selectedPath_ = InnerProductPath::NORMAL;
    cachedPolyphasePlan_ = {};
    cachedOneDimPlan_ = {};
    isGetTilingFromRepo = false;
    OP_TILING_CHECK(memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), 1,
                             context_->GetRawTilingData()->GetCapacity()) != EOK,
                    CUBE_INNER_ERR_REPORT(opName_, "Fail to clear tiling data"), return);
    auto& dxt = tilingData_;
    dxt.set_batchDim(1);
    dxt.set_groupDim(1);
    dxt.set_mDim(1);
    dxt.set_kDim(1);
    dxt.set_nDim(1);
    dxt.set_dDim(1);
    dxt.set_coreNum(1);
    dxt.set_al0Pbuffer(1);
    dxt.set_bl0Pbuffer(1);
    dxt.set_cl0Pbuffer(1);
    dxt.set_al1Pbuffer(1);
    dxt.set_bl1Pbuffer(1);
    dxt.set_iterateOrder(1);
    dxt.set_c0(1);
    dxt.set_c0BitsA(1);
    dxt.set_c0BitsB(1);
    dxt.set_enlarge(1);
    dxt.set_hf32Flag(1);
    dxt.set_initOutputFlag(1);
    dxt.set_isBiasFullLoad(1);
    dxt.set_enableVecTrans(1);
    dxt.set_enableFullLoad(0);
    dxt.set_quantMode0(0);
    dxt.set_quantMode1(0);
    dxt.set_batch(1);
    dxt.set_cin(1);
    dxt.set_cout(1);
    dxt.set_cinG(1);
    dxt.set_coutG(1);
    dxt.set_cout1(1);
    dxt.set_cin1(1);
    dxt.set_cout1G(1);
    dxt.set_cin1G(1);
    dxt.set_dout(1);
    dxt.set_ho(1);
    dxt.set_wo(1);
    dxt.set_di(1);
    dxt.set_hi(1);
    dxt.set_wi(1);
    dxt.set_dk(1);
    dxt.set_hk(1);
    dxt.set_wk(1);
    dxt.set_group(1);
    dxt.set_oriGroup(1);
    dxt.set_strideD(1);
    dxt.set_strideH(1);
    dxt.set_strideW(1);
    dxt.set_padFront(1);
    dxt.set_padBack(1);
    dxt.set_padUp(1);
    dxt.set_padDown(1);
    dxt.set_padLeft(1);
    dxt.set_padRight(1);
    dxt.set_backpropPadTail(1);
    dxt.set_backpropPadUp(1);
    dxt.set_backpropPadDown(1);
    dxt.set_backpropPadLeft(1);
    dxt.set_backpropPadRight(1);
    dxt.set_dilationD(1);
    dxt.set_dilationH(1);
    dxt.set_dilationW(1);
    dxt.set_singleCoreGroup(1);
    dxt.set_singleCoreCout(1);
    dxt.set_singleCoreCin(1);
    dxt.set_singleCoreDin(1);
    dxt.set_baseM(1);
    dxt.set_baseK(1);
    dxt.set_baseN(1);
    dxt.set_stepKa(1);
    dxt.set_stepKb(1);
    dxt.set_singleIterateDk(1);
    dxt.set_singleCoreBatch(1);
    dxt.set_singleCoreM(1);
    opName_ = nullptr;
}

int32_t Conv3DDXV2InnerProductTiling::CalFmapH(const int32_t& mL1Size, bool isL1SplitHk) const
{
    int32_t hiCal;
    if (mL1Size % runInfo_.dedx_w == 0 || runInfo_.dedx_w % mL1Size == 0) {
        hiCal = Ops::Base::CeilDiv(mL1Size, runInfo_.dedx_w);
    } else if (mL1Size > runInfo_.dedx_w) {
        hiCal = mL1Size / runInfo_.dedx_w + FMAP_H_NUM;
    } else {
        hiCal = FMAP_H_NUM;
    }
    // L1不加载完整地HK时，此时只加载hk=1地数据，因此无需dilation膨胀
    int32_t khDilation = isL1SplitHk ? 1 : (runInfo_.kernel_h - 1) * runInfo_.dilation_h + 1;
    int32_t hoCal = (hiCal - 1) + khDilation;
    int64_t hoExpand = static_cast<int64_t>(runInfo_.dedy_h - 1) * runInfo_.stride_h + 1;
    return static_cast<int32_t>(std::min(static_cast<int64_t>(hoCal), hoExpand));
}

ge::graphStatus Conv3DDXV2InnerProductTiling::GetLargeHkWkTilingMode()
{
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    uint32_t minBaseN = BLOCK_CUBE;
    uint32_t minBaseM = MAX_BASE_MN;
    int32_t curHo = CalFmapH(minBaseM);
    uint64_t minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo * runInfo_.dedy_w * runInfo_.stride_w *
                         blockSize_;
    uint64_t minB1Size = static_cast<uint64_t>(dtypeByteL0b_) * tilingRunInfo_.lenHkWkC0 * minBaseN;
    if ((minA1Size + minB1Size) <= platformInfo_.l1_size && runInfo_.backprop_pad_l <= PAD_DIM_UP &&
        bpPadRight <= PAD_DIM_UP && runInfo_.backprop_pad_u <= PAD_DIM_UP && runInfo_.backprop_pad_d <= PAD_DIM_UP &&
        runInfo_.dilation_h <= PAD_DIM_UP && runInfo_.dilation_w <= PAD_DIM_UP) {
        tilingRunInfo_.tilingHkWkMode = NO_TILING_HWK;
        if (runInfo_.stride_d > runInfo_.kernel_d) {
            runInfo_.initOutputFlag = 1; // 存在跳过场景，默认开启清零
        }
        return ge::GRAPH_SUCCESS;
    }

    runInfo_.initOutputFlag = 1; // 存在跳过场景，默认开启清零
    minB1Size /= runInfo_.kernel_h;
    curHo = CalFmapH(minBaseM, true);
    minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo * runInfo_.dedy_w * runInfo_.stride_w * blockSize_;
    if ((minA1Size + minB1Size) <= platformInfo_.l1_size && runInfo_.dilation_w <= PAD_DIM_UP &&
        runInfo_.backprop_pad_l <= PAD_DIM_UP && bpPadRight <= PAD_DIM_UP) {
        tilingRunInfo_.tilingHkWkMode = TILING_HK;
        tilingRunInfo_.lenHkWkC0 = runInfo_.kernel_w * tilingRunInfo_.k0;
        // kernel_h是单独的循环，不算在L0的K值上
        tilingRunInfo_.kValue = runInfo_.kernel_w * runInfo_.dedy_cout1_g * tilingRunInfo_.k0;
    } else {
        tilingRunInfo_.tilingHkWkMode = TILING_HK_WK;
        tilingRunInfo_.lenHkWkC0 = tilingRunInfo_.k0;
        // kernel_h kernel_w是单独的循环，不算在L0的K值上
        tilingRunInfo_.kValue = runInfo_.dedy_cout1_g * tilingRunInfo_.k0;
    }

    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2InnerProductTiling::SetFuseTilingRunInfo()
{
    const auto fixedShiftVal = context_->GetAttrs()->GetAttrPointer<int64_t>(FIXED_SHIFT_VAL_INDEX);
    const auto fixedShiftValDefault = runInfo_.b_dtype_bytes == 1 ? DEFAULT_FIXED_SHIFT_VAL_A16W8 :
                                                                    DEFAULT_FIXED_SHIFT_VAL;
    if (fixedShiftVal == nullptr || *fixedShiftVal <= 0 ||
        *fixedShiftVal > static_cast<int64_t>(fixedShiftValDefault)) {
        runInfo_.fixedShiftVal = fixedShiftValDefault;
    } else {
        runInfo_.fixedShiftVal = static_cast<uint8_t>(*fixedShiftVal);
    }

    if (opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        const auto dualOutput = context_->GetAttrs()->GetAttrPointer<bool>(DUAL_OUTPUT_EXTEND_CONV_TRANSPOSE_INDEX);
        hasDualOutput_ = dualOutput != nullptr && *dualOutput;
        tilingData_.set_dualOutput(hasDualOutput_);
    }
}

ge::graphStatus Conv3DDXV2InnerProductTiling::GetPublicShapeAttrsInfo()
{
    // 输入输出 dtype校验等
    if (Conv3DDXV2InnerProductTiling::GetShapeAttrsInfoBase() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // input attribute 拦截 （stride dilation）
    if (!SetRunInfoToV2(context_, runInfo_, opType_)) {
        OP_LOGE(context_->GetNodeName(), "SetRunInfoToV2 failed");
        return ge::GRAPH_FAILED;
    }

    auto biasShape = context_->GetOptionalInputShape(BAIS_INDEX);
    auto scale0Shape = context_->GetOptionalInputShape(SCALE0_INDEX);
    const auto scale1Shape = opType_ == optiling::OpTypeV2::kExtendConvTransposeV2 ?
                                 context_->GetOptionalInputShape(SCALE1_INDEX) :
                                 nullptr;
    hasBiasFlag_ = biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0;
    if (scale0Shape != nullptr && scale0Shape->GetStorageShape().GetShapeSize() != 0) {
        runInfo_.quantMode0 = scale0Shape->GetStorageShape().GetDim(0) == 1 ?
                                  static_cast<uint8_t>(QuantMode::SCALAR_QUANT) :
                                  static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
    }
    if (scale1Shape != nullptr && scale1Shape->GetStorageShape().GetShapeSize() != 0) {
        runInfo_.quantMode1 = scale1Shape->GetStorageShape().GetDim(0) == 1 ?
                                  static_cast<uint8_t>(QuantMode::SCALAR_QUANT) :
                                  static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
    }

    const auto offset = context_->GetAttrs()->GetAttrPointer<int64_t>(OFFSET_X_INDEX);
    runInfo_.offsetX = (offset != nullptr) ? static_cast<int8_t>(*offset) : 0;
    runInfo_.fixedShiftVal = 0;
    if (IsSocVersionFuse(context_)) {
        SetFuseTilingRunInfo();
    }
    blockSize_ = BYTE_BLOCK / runInfo_.b_dtype_bytes;
    dtypeByteL0a_ = runInfo_.a_dtype_bytes;
    dtypeByteL0b_ = runInfo_.b_dtype_bytes;
    dtypeByteL0c_ = runInfo_.c_dtype_bytes;

    coreNum_ = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->core_num;
    OP_TILING_CHECK(
        coreNum_ <= 0,
        CUBE_INNER_ERR_REPORT(this->opName_, "Failed to get valid core number from platform information. core num: %d",
                              coreNum_),
        return ge::GRAPH_FAILED);
    SetRunInfoTiling(tilingData_);
    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2InnerProductTiling::CheckBasicSplitKCondition()
{
    // 拦截c04场景,group场景和8bit场景
    if (tilingRunInfo_.enableC04Flag || (unlikely(runInfo_.groups > 1)) ||
        context_->GetOutputDesc(Y_INDEX)->GetDataType() == ge::DT_INT8) {
        tilingRunInfo_.enableSplitK = 0;
        return false;
    }
    return true;
}

void Conv3DDXV2InnerProductTiling::SetSplitKRunInfo(uint32_t hkWk, uint32_t coutThreshold, uint32_t coutSegmentCount)
{
    tilingRunInfo_.kSegment = static_cast<uint64_t>(coutThreshold);
    tilingRunInfo_.kSegmentTail = runInfo_.dedy_cout_g - (coutSegmentCount - 1) * tilingRunInfo_.kSegment;
    // kValueSegment: 每次循环计算的 K 大小 = kSegment * HkWk，对齐到k0
    tilingRunInfo_.kValueSegment = Ops::Base::CeilAlign(tilingRunInfo_.kSegment * hkWk,
                                                        static_cast<uint64_t>(tilingRunInfo_.k0));

    tilingRunInfo_.enableSplitK = (coutSegmentCount > 1) ? 1 : 0;

    if (tilingRunInfo_.enableSplitK) {
        // workspace累加支持fp16、bf16
        if (static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_FLOAT16) ||
            static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_BF16) ||
            static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_HIFLOAT8) ||
            static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_FLOAT8_E4M3FN)) {
            tilingRunInfo_.useUbAccumForSplitK = true;
        }
    } else {
        // 未开启切K且Dtype为fp32
        tilingRunInfo_.useUbAccumForSplitK = false;
    }
}

ge::graphStatus Conv3DDXV2InnerProductTiling::CalcKSegment()
{
    if (!CheckBasicSplitKCondition()) {
        return ge::GRAPH_FAILED;
    }

    // 超出累加阈值准入
    uint64_t kValue = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * tilingRunInfo_.lenHkWkC0;
    uint32_t kValueThreshold = (tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK) ? MAX_K_VALUE_SPLIT_K :
                                                                                  MAX_K_VALUE_TILING_KERNEL;
    if (static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_FLOAT) &&
        runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW) {
        kValueThreshold = MAX_K_VALUE_FP32_DN;
    }
    if (kValue < kValueThreshold) {
        return ge::GRAPH_FAILED;
    }

    uint32_t hkWk;
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK) {
        hkWk = static_cast<uint32_t>(runInfo_.kernel_w);
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        hkWk = 1;
    } else {
        hkWk = static_cast<uint32_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    }

    // CoutThreshold: 每个K段能容纳的Cout数量 -> CoutThreshold = FloorAlign(65536 / HkWk, k0)
    uint32_t coutThreshold = (hkWk >= kValueThreshold) ? runInfo_.dedy_cout_g :
                                                         std::max(Ops::Base::FloorDiv(kValueThreshold, hkWk), ONE_U32);
    coutThreshold = std::max(Ops::Base::FloorAlign(coutThreshold, tilingRunInfo_.k0), ONE_U32);
    // CoutSegmentCount: Cout方向的分段数量 -> CoutSegmentCount = ceil(Cout / CoutThreshold)
    uint32_t coutSegmentCount = std::max(Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedy_cout_g), coutThreshold),
                                         ONE_U32);

    SetSplitKRunInfo(hkWk, coutThreshold, coutSegmentCount);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::SetCoreMemSizeInfo()
{
    OP_TILING_CHECK(context_ == nullptr, CUBE_INNER_ERR_REPORT(this->opName_, "context is null"),
                    return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(this->opName_, "platformInfoPtr is null"),
                    return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0_ab_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0_c_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ub_size);

    OP_LOGD(opName_, "L0ab size:%d, L0c size:%d, L1 size:%d, UB size:%d", platformInfo_.l0_ab_size,
            platformInfo_.l0_c_size, platformInfo_.l1_size, platformInfo_.ub_size);
    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2InnerProductTiling::GetShapeFormatInfo()
{
    size_t aMatrixIndex = OUTPUT_BP_INDEX;
    size_t bMatrixIndex = FILTER_INDEX;

    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
        opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        aMatrixIndex = FILTER_INDEX;
        bMatrixIndex = OUTPUT_BP_INDEX;
    }

    const auto out_backprop_desc = context_->GetInputDesc(aMatrixIndex);
    OP_TILING_CHECK(out_backprop_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "out_backprop_desc is null"),
                    return false);
    runInfo_.outBackpropFormat = out_backprop_desc->GetStorageFormat();

    const auto filter_desc = context_->GetInputDesc(bMatrixIndex);
    OP_TILING_CHECK(filter_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "filter_desc is null"), return false);
    runInfo_.filterFormat = filter_desc->GetStorageFormat();

    const auto y_desc = context_->GetOutputDesc(Y_INDEX);
    OP_TILING_CHECK(y_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "y_desc is null"), return false);
    runInfo_.yFormat = y_desc->GetStorageFormat();
    return true;
}

bool Conv3DDXV2InnerProductTiling::AnalyzeFuseDtype(const DtypeFlags flags, const ge::DataType outputBackpropDtype,
                                                    const ge::DataType filterDtype, const ge::DataType yDtype) const
{
    if (!IsSocVersionFuse(context_)) {
        return true;
    }
    OP_TILING_CHECK(!flags.f16flag && !flags.int8flag && !flags.f16int8flag && !flags.a16w8flag,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        opName_, "out_backprop, filter and y",
                        (ge::TypeUtils::DataTypeToSerialString(outputBackpropDtype) + ", " +
                         ge::TypeUtils::DataTypeToSerialString(filterDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(yDtype))
                            .c_str(),
                        "The dtypes of out_backprop, filter and y must be within the range {DT_FLOAT16, DT_INT8}"),
                    return false);
    return true;
}

DtypeFlags Conv3DDXV2InnerProductTiling::ComputeDtypeFlags(const ge::DataType outputBackpropDtype,
                                                           const ge::DataType filterDtype,
                                                           const ge::DataType yDtype) const
{
    DtypeFlags flags;
    flags.hif8flag = outputBackpropDtype == ge::DT_HIFLOAT8 && filterDtype == ge::DT_HIFLOAT8 &&
                     yDtype == ge::DT_HIFLOAT8;
    flags.fp8e4m3flag = outputBackpropDtype == ge::DT_FLOAT8_E4M3FN && filterDtype == ge::DT_FLOAT8_E4M3FN &&
                        yDtype == ge::DT_FLOAT8_E4M3FN;
    flags.bf16flag = outputBackpropDtype == ge::DT_BF16 && filterDtype == ge::DT_BF16 && yDtype == ge::DT_BF16;
    flags.f16flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_FLOAT16 && yDtype == ge::DT_FLOAT16;
    flags.f32flag = outputBackpropDtype == ge::DT_FLOAT && filterDtype == ge::DT_FLOAT && yDtype == ge::DT_FLOAT;
    flags.int8flag = outputBackpropDtype == ge::DT_INT8 && filterDtype == ge::DT_INT8 &&
                     (yDtype == ge::DT_FLOAT16 || yDtype == ge::DT_INT8);
    flags.a16w8flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_INT8 &&
                      (yDtype == ge::DT_INT8 || yDtype == ge::DT_FLOAT16);
    flags.f16int8flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_FLOAT16 && yDtype == ge::DT_INT8;
    return flags;
}

bool Conv3DDXV2InnerProductTiling::CheckDtypeFormatAttrs(size_t aMatrixesIndex, size_t bMatrixesIndex, bool hif8flag,
                                                         bool fp8e4m3flag) const
{
    const auto out_backprop_desc = context_->GetInputDesc(aMatrixesIndex);
    const auto filter_desc = context_->GetInputDesc(bMatrixesIndex);
    const auto y_desc = context_->GetOutputDesc(Y_INDEX);
    bool isFormatNotDn = runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
                         runInfo_.yFormat != ge::FORMAT_NCDHW;

    OP_TILING_CHECK(
        (hif8flag || fp8e4m3flag) && isFormatNotDn,
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            opName_, "out_backprop, filter and y",
            (ge::TypeUtils::FormatToSerialString(runInfo_.outBackpropFormat) + ", " +
             ge::TypeUtils::FormatToSerialString(runInfo_.filterFormat) + " and " +
             ge::TypeUtils::FormatToSerialString(runInfo_.yFormat))
                .c_str(),
            ("The formats of out_backprop, filter and y must be NCDHW, when the current output_backprop_dtype is " +
             ge::TypeUtils::DataTypeToSerialString(out_backprop_desc->GetDataType()) + ", filter_dtype is " +
             ge::TypeUtils::DataTypeToSerialString(filter_desc->GetDataType()) + ", y_dtype is " +
             ge::TypeUtils::DataTypeToSerialString(y_desc->GetDataType()))
                .c_str()),
        return false);

    return true;
}

bool Conv3DDXV2InnerProductTiling::AnalyzeDtype() const
{
    size_t inputSizeIndex = INPUT_SIZE_INDEX;
    size_t outputBackpropIndex = OUTPUT_BP_INDEX;
    size_t filterIndex = FILTER_INDEX;

    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
        opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        outputBackpropIndex = FILTER_INDEX;
        filterIndex = OUTPUT_BP_INDEX;
    }
    OP_TILING_CHECK(
        context_->GetInputDesc(outputBackpropIndex) == nullptr || context_->GetInputDesc(filterIndex) == nullptr ||
            context_->GetOutputDesc(Y_INDEX) == nullptr || context_->GetInputDesc(inputSizeIndex) == nullptr,
        CUBE_INNER_ERR_REPORT(opName_, "failed to get out_backprop/filter/y/input_size tensor desc from context"),
        return false);

    ge::DataType outputBackpropDtype = context_->GetInputDesc(outputBackpropIndex)->GetDataType();
    ge::DataType filterDtype = context_->GetInputDesc(filterIndex)->GetDataType();
    ge::DataType inputSizeDtype = context_->GetInputDesc(inputSizeIndex)->GetDataType();
    ge::DataType yDtype = context_->GetOutputDesc(Y_INDEX)->GetDataType();

    DtypeFlags flags = ComputeDtypeFlags(outputBackpropDtype, filterDtype, yDtype);
    if (IsSocVersionFuse(context_)) {
        OP_TILING_CHECK(!AnalyzeFuseDtype(flags, outputBackpropDtype, filterDtype, yDtype),
                        CUBE_INNER_ERR_REPORT(opName_, "check dtype failed!"), return false);
    } else {
        OP_TILING_CHECK(!flags.hif8flag && !flags.fp8e4m3flag && !flags.bf16flag && !flags.f16flag && !flags.f32flag &&
                            !flags.int8flag,
                        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                            opName_, "out_backprop, filter and y",
                            (ge::TypeUtils::DataTypeToSerialString(outputBackpropDtype) + ", " +
                             ge::TypeUtils::DataTypeToSerialString(filterDtype) + " and " +
                             ge::TypeUtils::DataTypeToSerialString(yDtype))
                                .c_str(),
                            "The dtypes of out_backprop, filter and y must be within the range {DT_HIFLOAT8, "
                            "DT_FLOAT8_E4M3FN, DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT8}"),
                        return false);
    }

    OP_TILING_CHECK(
        (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
         opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) &&
            inputSizeDtype != ge::DT_INT32 && inputSizeDtype != ge::DT_INT64,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "input_size",
                                              ge::TypeUtils::DataTypeToSerialString(inputSizeDtype).c_str(),
                                              "The dtype of input_size must be within the range {DT_INT32, DT_INT64}"),
        return false);
    if (!CheckDtypeFormatAttrs(outputBackpropIndex, filterIndex, flags.hif8flag, flags.fp8e4m3flag)) {
        return false;
    }
    return true;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::GetShapeAttrsInfo()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }

    if (GetPublicShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tilingRunInfo_.m0 = BLOCK_CUBE;
    tilingRunInfo_.n0 = BLOCK_CUBE;
    tilingRunInfo_.k0 = static_cast<uint32_t>(blockSize_);
    tilingRunInfo_.mValue = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w,
                                                 static_cast<uint64_t>(tilingRunInfo_.m0));
    tilingRunInfo_.nValue = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                 static_cast<uint64_t>(tilingRunInfo_.n0));
    tilingRunInfo_.kValue = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * runInfo_.dedy_cout1_g *
                            tilingRunInfo_.k0; // kernel_d是单独的循环，不算在L0的K值上
    tilingRunInfo_.lenHkWkC0 = runInfo_.kernel_h * runInfo_.kernel_w * tilingRunInfo_.k0;
    if (GetLargeHkWkTilingMode() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    SetGroupConvMode(tilingData_);

    tilingRunInfo_.enableC04Flag = CheckC04Enable();
    if (tilingRunInfo_.enableC04Flag) {
        tilingRunInfo_.kValue = Ops::Base::CeilAlign(
            static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * C04_COUT_SIZE,
            static_cast<uint64_t>(tilingRunInfo_.k0));
        tilingRunInfo_.lenHkWkC0 = tilingRunInfo_.kValue;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::GetShapeAttrsInfoBase()
{
    opName_ = context_->GetNodeName();
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }
    if (SetCoreMemSizeInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(!GetShapeFormatInfo(), CUBE_INNER_ERR_REPORT(opName_, "fail to shape format info"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!AnalyzeDtype(), CUBE_INNER_ERR_REPORT(opName_, "fail to analyze context info"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2InnerProductTiling::SetGroupConvMode(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    if (dxt.get_enlarge() == 1) {
        groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    } else {
        groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
    }
}

uint64_t Conv3DDXV2InnerProductTiling::GetCVRation()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    uint64_t aivCoreCount = ascendcPlatform.GetCoreNumAiv();
    uint64_t aicCoreCount = static_cast<uint64_t>(context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->core_num);
    if (aicCoreCount && (aivCoreCount >= aicCoreCount)) {
        return aivCoreCount / aicCoreCount;
    }
    return 2; // v100, v120 C:V=1:2
}

bool Conv3DDXV2InnerProductTiling::NeedVectorCore()
{
    if (groupConvMode_ == TILING_GROUP_MODE_ENLARGE || kernelSplitMode_ != 0 || loadB1Condition_ == ENABLE_C04 ||
        tilingRunInfo_.enableVecTransFlag || runInfo_.initOutputFlag == 1 || tilingRunInfo_.useUbAccumForSplitK == 1) {
        return true;
    }

    return false;
}

bool Conv3DDXV2InnerProductTiling::CheckVectorCoreNum()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510) {
        return true;
    }

    // 如果tiling策略不需要用到V核，直接返回true
    if (!NeedVectorCore()) {
        return true;
    }

    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(opName_, "platformInfoPtr is null"), return false);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t aivCoreCount = ascendcPlatform.GetCoreNumAiv();
    uint64_t aicCoreCount = ascendcPlatform.GetCoreNumAic();
    if (aicCoreCount == 0) {
        OP_LOGE(opName_, "CheckVectorCoreNum failed, aicCoreCount is 0");
        return false;
    }
    if (aivCoreCount < aicCoreCount * AIC_AIV_RATIO_1_2) {
        OP_LOGE(opName_, "CheckVectorCoreNum failed, aivCoreCount[%lu] and aicCoreCount[%lu] ratio is less than 2:1",
                aivCoreCount, aicCoreCount);
        return false;
    }
    return true;
}

bool Conv3DDXV2InnerProductTiling::CheckC04Enable()
{
    if (runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
        runInfo_.yFormat != ge::FORMAT_NCDHW || tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK ||
        static_cast<int32_t>(dtypeByteL0b_) != ge::GetSizeByDataType(ge::DT_BF16) ||
        static_cast<uint32_t>(runInfo_.dedy_cout) > C04_COUT_SIZE ||
        (runInfo_.kernel_h == 1 && runInfo_.kernel_w == 1) || runInfo_.stride_h != 1 || runInfo_.stride_w != 1 ||
        runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1 || (runInfo_.dedy_h == 1 && runInfo_.dedy_w == 1) ||
        groupConvMode_ == TILING_GROUP_MODE_ENLARGE) { // 先不让 ASKJ_float16_net_ID_0001 走进来
        return false;
    }

    int64_t c04HalfUbSize = (platformInfo_.ub_size - VECTOR_REG_WIDTH - (VECTOR_REG_WIDTH >> 3) - ONE_BLOCK_SIZE) >> 1;
    int64_t minNdUbSize = static_cast<int64_t>(C04_COUT_SIZE) * BLOCK_CUBE * runInfo_.kernel_d * runInfo_.kernel_h *
                          runInfo_.kernel_w * dtypeByteL0b_;
    int64_t minNzUbSize = Ops::Base::CeilAlign(
                              static_cast<int64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * C04_COUT_SIZE,
                              static_cast<int64_t>(blockSize_)) *
                          BLOCK_CUBE * dtypeByteL0b_;
    if (minNdUbSize > c04HalfUbSize || minNzUbSize > c04HalfUbSize) {
        return false;
    }

    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    if (bpPadRight < 0 || runInfo_.backprop_pad_l < 0) {
        return false;
    }

    OP_LOGD(opName_, "Enable c04 optimization");
    return true;
}

bool Conv3DDXV2InnerProductTiling::IsCapable()
{
    selectedPath_ = InnerProductPath::NORMAL;
    cachedPolyphasePlan_ = {};
    cachedOneDimPlan_ = {};
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return false;
    }

    // Fast paths must be claimed before consulting the knowledge repository.
    // The complete plan is cached here; the later serialization hook never
    // searches again and therefore cannot turn a successful claim into a
    // GRAPH_FAILED fallback.
    if (IsPolyphaseCapable()) {
        selectedPath_ = InnerProductPath::POLYPHASE;
        return true;
    }
    if (IsOneDimCapable()) {
        selectedPath_ = InnerProductPath::ONE_DIM_W;
        return true;
    }

    if (Conv3DDXV2InnerProductTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }

    return true;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::DoOpTiling()
{
    // Embedded paths are fully planned in IsCapable(); there is no second
    // search in this hook.  Normal InnerProduct has historically been a
    // no-op here and keeps that behavior.
    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2InnerProductTiling::CheckVecTrans16bitPlus(const CoreTilingParams& coreParams,
                                                          const L0TilingParams& l0Params)
{
    // 16bit暂时只支持Dk>1且Din>1
    if (runInfo_.kernel_d <= 1 || runInfo_.dedx_d <= 1) {
        return false;
    }
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t cubeTotalCnt = static_cast<uint64_t>(runInfo_.batch_n) *
                            Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d), coreParams.singleCoreDin) *
                            Ops::Base::CeilDiv(hwI, coreParams.singleCoreM) *
                            Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    cubeTotalCnt = std::min(cubeTotalCnt, static_cast<uint64_t>(coreNum_));
    uint64_t filterCubeLoadRepeats = static_cast<uint64_t>(runInfo_.batch_n) * // 基本块tiling每个核固定只分一个batch
                                     Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_d),
                                                        static_cast<uint64_t>(coreParams.singleCoreDin)) *
                                     Ops::Base::CeilDiv(hwI, coreParams.singleCoreM);
    if (filterCubeLoadRepeats < cubeTotalCnt) { // 经验公式，B矩阵重复加载的次数越多回本的概率越大
        return false;
    }
    uint64_t cntCoutCin1 = static_cast<uint64_t>(runInfo_.dedy_cout) *
                           Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin),
                                              static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t vecLoopTime = Ops::Base::CeilDiv(cntCoutCin1, static_cast<uint64_t>(coreNum_) * GetCVRation());
    bool isVecLoopTimeSatisfy = vecLoopTime <= 1U; // 此时前置transpose的开销基本被scalar掩盖
    if (!isVecLoopTimeSatisfy && !(Ops::Base::CeilDiv(filterCubeLoadRepeats, cubeTotalCnt) > 1) &&
        !(l0Params.baseM * NUM_FIVE <=
          l0Params
              .baseN)) { // NUM_FIVE = 5: 经验值，此时LoadToB1是主要矛盾。该经验值来自于实测，精确值需要后续做理论建模
        return false;
    }
    return true;
}

bool Conv3DDXV2InnerProductTiling::CheckVecTransEnable(const CoreTilingParams& coreParams,
                                                       const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    if ((unlikely(runInfo_.groups) > 1) || (runInfo_.filterFormat != ge::FORMAT_NCDHW) ||
        (runInfo_.dedx_cin > MAX_UINT16)) { // cin太大会导致超datacopy指令限制
        return false;
    }
    if (tilingRunInfo_.enableC04Flag || tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK) {
        return false; // 与C04特性及切hkwk互斥
    }

    if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_BF16)) {
        if (!CheckVecTrans16bitPlus(coreParams, l0Params)) {
            return false;
        }
    }
    // Dk=Hk=Wk=1时走特定的优化分支
    uint64_t kernelDHW = static_cast<uint64_t>(runInfo_.kernel_d) * runInfo_.kernel_h * runInfo_.kernel_w;
    if (kernelDHW == ONE_U64) {
        return false;
    }
    bool cinSizeFlag = runInfo_.dedx_cin == 16 || runInfo_.dedx_cin >= 32; // 16和32均为经验值
    if (!cinSizeFlag) {
        return false; // cin太小没有必要前置transpose
    }
    if (runInfo_.dedx_cin <= runInfo_.kernel_h * runInfo_.kernel_w) {
        return false; // DN2NZ的效率判定条件
    }
    // 当前UB vecin、vecout上需要完整加载Cin0*Dk*Hk*Wk, Cin0即n0固定是16, 8bit时则为32
    uint64_t vecUseSize = tilingRunInfo_.n0 * runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w *
                          dtypeByteL0b_ * TWO;
    if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_HIFLOAT8)) {
        return vecUseSize * TWO <= platformInfo_.ub_size; // 8bit时cin0会变成32，因此n需要再乘2
    }
    if (vecUseSize > platformInfo_.ub_size) {
        return false;
    }

    // 核内切K，一轮任务内多次LoadToB1
    bool isMultiLoadToB1 = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(l1Params.stepKb) *
                                                                         static_cast<uint64_t>(l0Params.baseK)) > 1 ||
                           (runInfo_.kernel_d > 1 && runInfo_.dedx_d > 1);
    // 正常数据类型，baseM>=512时MMAD基本能掩盖MTE2
    bool isMmadCoverMte2 = l0Params.baseM >= BASIC_BLOCK_SIZE_512;
    if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_BF16) && runInfo_.kernel_h <= NUM_THREE &&
        runInfo_.kernel_w <= NUM_THREE) { // NUM_THREE = 3: loadToB1的效率与kernel大小有关
        // 16bit的loadToB1不需要transpose，MTE2带宽压力相对较小，实测baseM>=384时MMAD基本能掩盖MTE2
        isMmadCoverMte2 = l0Params.baseM >= (BASIC_BLOCK_SIZE_256 + BASIC_BLOCK_SIZE_128);
    }
    if (static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT) && !runInfo_.hf32_flag) {
        // fp32 Cube计算慢8倍，baseM阈值取256。
        isMmadCoverMte2 = l0Params.baseM >= BASIC_BLOCK_SIZE_256;
    }
    if (isMultiLoadToB1 && isMmadCoverMte2) {
        return false;
    }

    return true;
}

uint32_t Conv3DDXV2InnerProductTiling::GetLoadB1Condition()
{
    if (tilingRunInfo_.enableC04Flag) {
        return ENABLE_C04;
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK) {
        return ENABLE_TILING_HK; // 表示load2b1时只加载wk
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        return ENABLE_TILING_HK_WK; // 表示load2b1时hk wk均不加载，每次只加载hkwk=1的数据
    } else if (tilingRunInfo_.enableSmallKernel) {
        return ENABLE_SMALL_KERNEL;
    }
    return 0;
}

uint32_t Conv3DDXV2InnerProductTiling::GetLoadB2Condition(const L1TilingParams& l1Params,
                                                          const L0TilingParams& l0Params)
{
    if (IsSocVersionFuse(context_) && runInfo_.filterFormat == ge::FORMAT_FRACTAL_Z && runInfo_.groups == 1) {
        return B2_NO_TRANSPOSE_NO_REVERSE; // fractal_z格式不转置不逆序，通过fussion pass做
    }

    a1DbFlag_ = l1Params.al1Pbuffer == DB_ON;
    b1DbFlag_ = l1Params.bl1Pbuffer == DB_ON;
    if (tilingRunInfo_.enableC04Flag) {
        return B2_NO_TRANSPOSE_NO_REVERSE; // 功能约束, 不转置不逆序
    }

    if (runInfo_.filterFormat == ge::FORMAT_DHWCN) {
        return B2_REVERSE_ONLY; // DHWCN只逆序不转置
    }

    if (groupConvMode_ == TILING_GROUP_MODE_ENLARGE || tilingRunInfo_.enableVecTransFlag ||
        static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_FLOAT) ||
        static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_HIFLOAT8)) {
        return B2_REVERSE_ONLY; // 功能约束, 只逆序不转置
    }

    return GetLoadB2ConditionByFormatAndKernel(l0Params);
}

uint32_t Conv3DDXV2InnerProductTiling::GetLoadB2ConditionByFormatAndKernel(const L0TilingParams& l0Params)
{
    uint32_t kernelHW = runInfo_.kernel_h * runInfo_.kernel_w;
    uint64_t kernelDHW = static_cast<uint64_t>(runInfo_.kernel_d) * kernelHW;
    if (kernelDHW == ONE_U64 && tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK &&
        groupConvMode_ == TILING_GROUP_MODE_ORIGIN) {
        return B2_TRANSPOSE_ONLY; // kernel为1, 不需要逆序，DHWCN除外
    }

    if (runInfo_.filterFormat == ge::FORMAT_NDHWC && l0Params.baseN >= kernelHW) {
        return B2_REVERSE_ONLY; // 性能优化分支，加快格式转换效率
    } else if (runInfo_.filterFormat == ge::FORMAT_NCDHW && kernelDHW * runInfo_.dedx_cin * dtypeByteL0b_ <= BYTE_64) {
        return B2_REVERSE_ONLY; // 性能优化分支，加快逆序效率
    } else {
        return B2_TRANSPOSE_AND_REVERSE;
    }
}

void Conv3DDXV2InnerProductTiling::SetTilingCondition(const CoreTilingParams& coreParams,
                                                      const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    tilingRunInfo_.enableVecTransFlag = CheckVecTransEnable(coreParams, l1Params, l0Params);
    loadB1Condition_ = GetLoadB1Condition();
    loadB2Condition_ = GetLoadB2Condition(l1Params, l0Params);
}

void Conv3DDXV2InnerProductTiling::SetCommonTilingData(const CoreTilingParams& coreParams,
                                                       const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    optiling::Conv3DBackpropInputArch35TilingData& dxt = tilingData_;
    // singleCore
    dxt.set_singleCoreBatch(1);
    dxt.set_singleCoreGroup(1);
    dxt.set_singleCoreDin(coreParams.singleCoreDin);

    dxt.set_singleCoreM(coreParams.singleCoreM);
    dxt.set_singleCoreCout(coreParams.singleCoreCout);
    dxt.set_singleCoreCin(coreParams.singleCoreCin);
    dxt.set_singleIterateDk(runInfo_.kernel_d);

    dxt.set_baseM(l0Params.baseM);
    dxt.set_baseK(l0Params.baseK);
    dxt.set_baseN(l0Params.baseN);
    dxt.set_stepKa(l1Params.stepKa);
    dxt.set_stepKb(l1Params.stepKb);

    dxt.set_al0Pbuffer(l0Params.al0Pbuffer); // 默认开
    dxt.set_bl0Pbuffer(l0Params.bl0Pbuffer); // 默认开
    dxt.set_cl0Pbuffer(l0Params.cl0Pbuffer);
    dxt.set_al1Pbuffer(l1Params.al1Pbuffer);
    dxt.set_bl1Pbuffer(l1Params.bl1Pbuffer);
    dxt.set_iterateOrder(l1Params.iterateOrder);
    dxt.set_enableVecTrans(tilingRunInfo_.enableVecTransFlag);
    dxt.set_enableFullLoad(tilingRunInfo_.enableFullLoadTiling);
    if (tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK || runInfo_.stride_d > runInfo_.kernel_d) {
        dxt.set_initOutputFlag(runInfo_.initOutputFlag);
    }
    dxt.set_isBiasFullLoad(l1Params.isBiasFullLoad);
}

void Conv3DDXV2InnerProductTiling::SetTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                                 const L0TilingParams& l0Params)
{
    SetCommonTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_kSCoutFullLoad(0);
    tilingData_.set_kSUseWorkSpace(0);

    tilingData_.set_enableSplitK(tilingRunInfo_.enableSplitK);
    tilingData_.set_kSegment(tilingRunInfo_.kSegment);
    tilingData_.set_kSegmentTail(tilingRunInfo_.kSegmentTail);
    tilingData_.set_kValueSegment(tilingRunInfo_.kValueSegment);
    tilingData_.set_useUbAccumForSplitK(tilingRunInfo_.useUbAccumForSplitK);

    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t totalCnt = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                        Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d), coreParams.singleCoreDin) *
                        Ops::Base::CeilDiv(hwI, coreParams.singleCoreM) *
                        Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    if (tilingRunInfo_.enableVecTransFlag) {
        uint64_t cntCoutCin1 = static_cast<uint64_t>(runInfo_.dedy_cout) *
                               Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin),
                                                  static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t tmpCnt = Ops::Base::CeilDiv(cntCoutCin1, GetCVRation()); // v100, v120 C:V=1:2
        totalCnt = std::max(totalCnt, tmpCnt); // vector需要的aiCoreNum和cube需要的aiCoreNum不一定一样，取大值
    }
    tilingData_.set_coreNum(std::min(totalCnt, static_cast<uint64_t>(coreNum_)));
}

bool Conv3DDXV2InnerProductTiling::GetTilingFromRepo()
{
    std::shared_ptr<tuningtiling::TuningTilingDef> tuningTiling = GetKnowledgeTiling();
    if (tuningTiling == nullptr) {
        return false;
    }

    auto tunerTiling = std::static_pointer_cast<tuningtiling::Conv3DBackpropInputTunerTiling>(tuningTiling);
    if (tunerTiling == nullptr) {
        return false;
    }

    TranslateRunInfoData();
    TranslateTilingData(tunerTiling);
    TranslateTilingRunInfo(tunerTiling);
    if (tilingData_.get_enlarge() == 1) {
        groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    } else {
        groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
    }
    return true;
}

std::shared_ptr<tuningtiling::TuningTilingDef> Conv3DDXV2InnerProductTiling::GetKnowledgeTiling()
{
    std::shared_ptr<void> inputArgs = nullptr;
    std::size_t inputArgsSize = 0;
    if (!GetTilingInputArgs(inputArgs, inputArgsSize)) {
        return nullptr;
    }

    std::shared_ptr<tuningtiling::TuningTilingDef> tuningTiling = nullptr;
    auto compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    OP_TILING_CHECK(compileInfo == nullptr, CUBE_INNER_ERR_REPORT("Conv3DBackpropInputV2", "compileInfo is null"),
                    return nullptr);
    const std::string& socVersion = compileInfo->soc_version;
    const std::string& socVersionFuse = "FUSE";

    OP_LOGD(context_, "socVersion = %s, coreNum_ = %d", socVersion.c_str(), coreNum_);
    uint32_t ret = -1;
    if (IsSocVersionFuse(context_)) {
        ret = Ops::NN::QueryBank(inputArgs.get(), inputArgsSize, "ExtendConvTranspose", socVersionFuse, coreNum_,
                                 tuningTiling);
    } else {
        ret = Ops::NN::QueryBank(inputArgs.get(), inputArgsSize, "Conv3DBackpropInputV2", socVersion, coreNum_,
                                 tuningTiling);
    }
    if (ret != 0) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: get tiling from knowledge_tiling failed, ret = %d.", ret);
        return nullptr;
    }
    if (tuningTiling == nullptr) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: get tiling from knowledge_tiling failed, tuningTiling is null.");
        return nullptr;
    }

    return tuningTiling;
}

bool Conv3DDXV2InnerProductTiling::GetTilingInputArgs(std::shared_ptr<void>& inputArgs, std::size_t& inputArgsSize)
{
    std::shared_ptr<tuningtiling::Conv3DBackpropInputArgs> conv3DBackpropInput = nullptr;
    try {
        conv3DBackpropInput = std::make_shared<tuningtiling::Conv3DBackpropInputArgs>();
    } catch (const std::bad_alloc& e) {
        OP_LOGD(context_, "Failed to allocate memory for Conv3DBackpropInputArgs, error: %s", e.what());
        return false;
    }

    conv3DBackpropInput->batch_n = runInfo_.batch_n;
    conv3DBackpropInput->groups = runInfo_.groups;
    conv3DBackpropInput->dedx_d = runInfo_.dedx_d;
    conv3DBackpropInput->dedx_cin = runInfo_.dedx_cin;
    conv3DBackpropInput->dedx_h = runInfo_.dedx_h;
    conv3DBackpropInput->dedx_w = runInfo_.dedx_w;
    conv3DBackpropInput->dedy_d = runInfo_.dedy_d;
    conv3DBackpropInput->dedy_cout = runInfo_.dedy_cout;
    conv3DBackpropInput->dedy_h = runInfo_.dedy_h;
    conv3DBackpropInput->dedy_w = runInfo_.dedy_w;
    conv3DBackpropInput->kernel_d = runInfo_.kernel_d;
    conv3DBackpropInput->kernel_h = runInfo_.kernel_h;
    conv3DBackpropInput->kernel_w = runInfo_.kernel_w;
    conv3DBackpropInput->stride_d = runInfo_.stride_d;
    conv3DBackpropInput->stride_h = runInfo_.stride_h;
    conv3DBackpropInput->stride_w = runInfo_.stride_w;
    conv3DBackpropInput->pad_h = runInfo_.pad_h;
    conv3DBackpropInput->pad_t = runInfo_.pad_t;
    conv3DBackpropInput->pad_u = runInfo_.pad_u;
    conv3DBackpropInput->pad_d = runInfo_.pad_d;
    conv3DBackpropInput->pad_l = runInfo_.pad_l;
    conv3DBackpropInput->pad_r = runInfo_.pad_r;
    conv3DBackpropInput->dilation_d = runInfo_.dilation_d;
    conv3DBackpropInput->dilation_h = runInfo_.dilation_h;
    conv3DBackpropInput->dilation_w = runInfo_.dilation_w;
    conv3DBackpropInput->backprop_pad_h = runInfo_.backprop_pad_h;
    conv3DBackpropInput->backprop_pad_t = runInfo_.backprop_pad_t;
    conv3DBackpropInput->backprop_pad_u = runInfo_.backprop_pad_u;
    conv3DBackpropInput->backprop_pad_d = runInfo_.backprop_pad_d;
    conv3DBackpropInput->backprop_pad_l = runInfo_.backprop_pad_l;
    conv3DBackpropInput->backprop_pad_r = runInfo_.backprop_pad_r;
    conv3DBackpropInput->hf32_flag = runInfo_.hf32_flag;
    conv3DBackpropInput->a_dtype_bytes = runInfo_.a_dtype_bytes;
    conv3DBackpropInput->b_dtype_bytes = runInfo_.b_dtype_bytes;
    conv3DBackpropInput->c_dtype_bytes = runInfo_.c_dtype_bytes;
    conv3DBackpropInput->outBackpropFormat = runInfo_.outBackpropFormat;
    conv3DBackpropInput->filterFormat = runInfo_.filterFormat;
    conv3DBackpropInput->yFormat = runInfo_.yFormat;

    inputArgs = conv3DBackpropInput;
    inputArgsSize = sizeof(tuningtiling::Conv3DBackpropInputArgs);

    return true;
}

void Conv3DDXV2InnerProductTiling::TranslateRunInfoData()
{
    auto& dxt = tilingData_;
    dxt.set_hf32Flag(runInfo_.hf32_flag);
    dxt.set_batch(runInfo_.batch_n);
    dxt.set_cin(runInfo_.dedx_cin);
    dxt.set_cout(runInfo_.dedy_cout);
    dxt.set_dout(runInfo_.dedy_d);
    dxt.set_ho(runInfo_.dedy_h);
    dxt.set_wo(runInfo_.dedy_w);
    dxt.set_di(runInfo_.dedx_d);
    dxt.set_hi(runInfo_.dedx_h);
    dxt.set_wi(runInfo_.dedx_w);
    dxt.set_dk(runInfo_.kernel_d);
    dxt.set_hk(runInfo_.kernel_h);
    dxt.set_wk(runInfo_.kernel_w);
    dxt.set_group(runInfo_.real_g);
    dxt.set_oriGroup(runInfo_.groups);
    dxt.set_strideD(runInfo_.stride_d);
    dxt.set_strideH(runInfo_.stride_h);
    dxt.set_strideW(runInfo_.stride_w);
    dxt.set_padFront(runInfo_.pad_h);
    dxt.set_padBack(runInfo_.pad_t);
    dxt.set_padUp(runInfo_.pad_u);
    dxt.set_padDown(runInfo_.pad_d);
    dxt.set_padLeft(runInfo_.pad_l);
    dxt.set_padRight(runInfo_.pad_r);
    dxt.set_dilationD(runInfo_.dilation_d);
    dxt.set_dilationH(runInfo_.dilation_h);
    dxt.set_dilationW(runInfo_.dilation_w);
}

void Conv3DDXV2InnerProductTiling::TranslateTilingData(
    std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling)
{
    auto& dxt = tilingData_;
    dxt.set_al0Pbuffer(tunerTiling->al0Pbuffer);
    dxt.set_bl0Pbuffer(tunerTiling->bl0Pbuffer);
    dxt.set_cl0Pbuffer(tunerTiling->cl0Pbuffer);
    dxt.set_al1Pbuffer(tunerTiling->al1Pbuffer);
    dxt.set_bl1Pbuffer(tunerTiling->bl1Pbuffer);
    dxt.set_iterateOrder(tunerTiling->iterateOrder);
    dxt.set_c0(tunerTiling->c0);
    dxt.set_c0BitsA(tunerTiling->c0BitsA);
    dxt.set_c0BitsB(tunerTiling->c0BitsB);
    dxt.set_enlarge(tunerTiling->enlarge);
    dxt.set_initOutputFlag(tunerTiling->initOutputFlag);
    dxt.set_isBiasFullLoad(tunerTiling->isBiasFullLoad);
    dxt.set_enableVecTrans(tunerTiling->enableVecTrans);
    dxt.set_enableFullLoad(tunerTiling->enableFullLoad);
    dxt.set_quantMode0(tunerTiling->quantMode0);
    dxt.set_cinG(tunerTiling->cinG);
    dxt.set_coutG(tunerTiling->coutG);
    dxt.set_cout1(tunerTiling->cout1);
    dxt.set_cin1(tunerTiling->cin1);
    dxt.set_cout1G(tunerTiling->cout1G);
    dxt.set_cin1G(tunerTiling->cin1G);
    dxt.set_backpropPadTail(tunerTiling->backpropPadTail);
    dxt.set_backpropPadUp(tunerTiling->backpropPadUp);
    dxt.set_backpropPadDown(tunerTiling->backpropPadDown);
    dxt.set_backpropPadLeft(tunerTiling->backpropPadLeft);
    dxt.set_backpropPadRight(tunerTiling->backpropPadRight);
    dxt.set_singleCoreGroup(tunerTiling->singleCoreGroup);
    dxt.set_singleCoreCout(tunerTiling->singleCoreCout);
    dxt.set_singleCoreCin(tunerTiling->singleCoreCin);
    dxt.set_singleCoreDin(tunerTiling->singleCoreDin);
    dxt.set_baseM(tunerTiling->baseM);
    dxt.set_baseK(tunerTiling->baseK);
    dxt.set_baseN(tunerTiling->baseN);
    dxt.set_stepKa(tunerTiling->stepKa);
    dxt.set_stepKb(tunerTiling->stepKb);
    dxt.set_singleIterateDk(tunerTiling->singleIterateDk);
    dxt.set_singleCoreBatch(tunerTiling->singleCoreBatch);
    dxt.set_singleCoreM(tunerTiling->singleCoreM);
    dxt.set_enRelu0(tunerTiling->enRelu0);
    dxt.set_kSegment(tunerTiling->kSegment);
    dxt.set_kSegmentTail(tunerTiling->kSegmentTail);
    dxt.set_kValueSegment(tunerTiling->kValueSegment);
    dxt.set_enableSplitK(tunerTiling->enableSplitK);
    dxt.set_useUbAccumForSplitK(tunerTiling->useUbAccumForSplitK);
    tilingData_.set_coreNum(tunerTiling->coreNum);
    tilingData_.set_kSCoutFullLoad(tunerTiling->kSCoutFullLoad);
    tilingData_.set_kSUseWorkSpace(tunerTiling->kSUseWorkSpace);
}

void Conv3DDXV2InnerProductTiling::TranslateTilingRunInfo(
    std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling)
{
    loadB1Condition_ = tunerTiling->loadB1Condition;
    loadB2Condition_ = tunerTiling->loadB2Condition;
    kernelSplitMode_ = tunerTiling->kernelSplitMode;
    tilingRunInfo_.enableC04Flag = tunerTiling->enableC04Flag;
    tilingRunInfo_.enableFullLoadTiling = tunerTiling->enableFullLoadTiling;
    tilingRunInfo_.enableVecTransFlag = tunerTiling->enableVecTransFlag;
    tilingRunInfo_.enableSplitKernelFlag = tunerTiling->enableSplitKernelFlag;
    tilingRunInfo_.tilingHkWkMode = tunerTiling->tilingHkWkMode;
    tilingRunInfo_.enableSplitK = tunerTiling->enableSplitK;
    tilingRunInfo_.useUbAccumForSplitK = tunerTiling->useUbAccumForSplitK;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable inneProduct tiling");
    if (selectedPath_ == InnerProductPath::POLYPHASE) {
        return DoPolyphaseLibApiTiling();
    }
    if (selectedPath_ == InnerProductPath::ONE_DIM_W) {
        return DoOneDimLibApiTiling();
    }
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: InnerProduct get tiling from knowledge_tiling success.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    // 计算K轴分段大小实现Cout轴切分，判断是否需要切分
    if (CalcKSegment() == ge::GRAPH_SUCCESS && tilingRunInfo_.enableSplitK) {
        OP_LOGD(opName_, "Enable Split K.");
    }

    // 更新并设置L0基本块
    L0TilingParams l0Params;
    InitBaseMNK(l0Params);

    // 核间默认不切K，只设置MN方向分核
    L1TilingParams l1Params;
    if (!InitL1Params(l1Params, l0Params)) {
        return ge::GRAPH_FAILED;
    }

    // 设置MN和循环轴的核间切分策略，只允许调小baseMN
    CoreTilingParams coreParams;
    SetSingleCoreInfo(coreParams, l0Params);

    // 更新并设置K方向的L1载入策略
    CalStepK(l1Params, l0Params);

    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params); // L1合法性兜底, 兜底也不行就报错
        if (IsL1ParamsValid(l1Params, l0Params)) {
            SetSingleCoreInfo(coreParams, l0Params); // 重新设置核间切分数据
        } else {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
    }

    SetTilingCondition(coreParams, l1Params, l0Params);
    if (!CheckVectorCoreNum()) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "check vector coreNum failed.");
        return ge::GRAPH_FAILED;
    }
    SetTilingData(coreParams, l1Params, l0Params);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::GetWorkspaceSize()
{
    if (selectedPath_ == InnerProductPath::POLYPHASE) {
        return GetPolyphaseWorkspaceSize();
    }
    if (selectedPath_ == InnerProductPath::ONE_DIM_W) {
        size_t* workspaces = context_->GetWorkspaceSizes(1);
        if (workspaces == nullptr) {
            return ge::GRAPH_FAILED;
        }
        workspaces[0] = static_cast<size_t>(WORKSIZE);
        return ge::GRAPH_SUCCESS;
    }
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    // 框架预留16M
    workspaces[0] = static_cast<size_t>(WORKSIZE);
    // 前置transpose暂时与 kernel拆分、splitK 互斥
    if (tilingRunInfo_.enableVecTransFlag) {
        uint64_t usrSpaceSizeForVecTrans = static_cast<uint64_t>(runInfo_.dedy_cout) * runInfo_.kernel_d *
                                           runInfo_.kernel_h * runInfo_.kernel_w *
                                           Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin),
                                                                static_cast<uint64_t>(tilingRunInfo_.n0)) *
                                           dtypeByteL0b_; // n0即Cin0
        workspaces[0] += usrSpaceSizeForVecTrans;
        OP_LOGD(opName_, "Enable vector transpose weight matrix before cube, usrSpaceSize = %ld",
                usrSpaceSizeForVecTrans);
    }

    // splitK非fp32场景需要额外workspace存储fp32中间结果
    // workspace: singleCoreDin * singleCoreCin * singleCoreM * sizeof(float)
    // 每个AICore block独立slice, 故需要乘以AICore数量
    if (tilingRunInfo_.enableSplitK && tilingRunInfo_.useUbAccumForSplitK) {
        uint64_t singleCoreDin = static_cast<uint64_t>(SINGLE_CORE_DIN_SIZE);
        uint64_t singleCoreCin = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin),
                                                      static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t singleCoreM = Ops::Base::CeilAlign(
            static_cast<uint64_t>(runInfo_.dedx_h) * static_cast<uint64_t>(runInfo_.dedx_w),
            static_cast<uint64_t>(tilingRunInfo_.m0));
        uint64_t singleCoreUsrSpaceSize = singleCoreDin * singleCoreCin * singleCoreM * sizeof(float);
        uint64_t usrSpaceSizeForSplitK = tilingData_.get_coreNum() * singleCoreUsrSpaceSize;
        workspaces[0] += usrSpaceSizeForSplitK;
        OP_LOGD(opName_, "SplitK non-fp32 workspace size = %ld", usrSpaceSizeForSplitK);
    }

    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DDXV2InnerProductTiling::GetTilingKey() const
{
    const uint64_t tilingKey = GET_TPL_TILING_KEY(loadB2Condition_, 0, groupConvMode_, true, loadB1Condition_);
    OP_LOGD(context_->GetNodeName(), "loadB2Condition_, loadB1Condition_, kernelSplitMode_ is: [%u, %u, %u]",
            loadB2Condition_, loadB1Condition_, kernelSplitMode_);
    return tilingKey;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::PostTiling()
{
    const size_t tilingDataSize = tilingData_.GetDataSize();
    OP_LOGD(opName_, "final tiling data size: %zu", tilingDataSize);

    OP_TILING_CHECK(tilingDataSize % sizeof(uint64_t) != 0,
                    CUBE_INNER_ERR_REPORT(opName_, "tiling data size[%zu] not aligned to 8", tilingDataSize),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingDataSize > context_->GetRawTilingData()->GetCapacity(),
                    CUBE_INNER_ERR_REPORT(opName_, "tiling data size[%zu] exceeds capacity[%zu]", tilingDataSize,
                                          context_->GetRawTilingData()->GetCapacity()),
                    return ge::GRAPH_FAILED);
    uint32_t dstStride = tilingData_.get_baseM() / blockSize_; // 为load3d的dstStride做截断保护
    OP_TILING_CHECK(dstStride > MAX_UINT16, CUBE_INNER_ERR_REPORT(opName_, "dstStride > MAX_UINT16"),
                    return ge::GRAPH_FAILED);
    context_->SetBlockDim(tilingData_.get_coreNum());
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    // kernel使用CrossCoreSetFlag接口的模式0，建议开启batchmode模式，使算子独占全部所需核资源，否则多流场景可能导致死锁
    context_->SetScheduleMode(1);

    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2InnerProductTiling::IsHkWkAligned(const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    bool isAL1Aligned = (l1Params.stepKa * l0Params.baseK) % tilingRunInfo_.lenHkWkC0 == 0U;
    bool isBL1Aligned = (l1Params.stepKb * l0Params.baseK) % tilingRunInfo_.lenHkWkC0 == 0U;
    bool isHkWkAligned = (l1Params.stepKa * l0Params.baseK >= tilingRunInfo_.kValue || isAL1Aligned) &&
                         (l1Params.stepKb * l0Params.baseK >= tilingRunInfo_.kValue || isBL1Aligned);
    if (!isHkWkAligned) {
        return false;
    }

    return true;
}

void Conv3DDXV2InnerProductTiling::CalcBL1Size(const L1TilingParams& l1Params, const L0TilingParams& l0Params,
                                               uint64_t& bL1Size)
{
    uint64_t kBl1Size = l1Params.stepKb * l0Params.baseK;
    uint64_t copyLine = 0;
    if (kBl1Size % tilingRunInfo_.lenHkWkC0 == 0U || tilingRunInfo_.lenHkWkC0 % kBl1Size == 0U) {
        copyLine = Ops::Base::CeilDiv(kBl1Size, tilingRunInfo_.lenHkWkC0);
    } else if (kBl1Size > tilingRunInfo_.lenHkWkC0) {
        copyLine = kBl1Size / tilingRunInfo_.lenHkWkC0 + TWO;
    } else {
        copyLine = TWO;
    }

    bL1Size = l1Params.bl1Pbuffer * dtypeByteL0b_ * l0Params.baseN * copyLine * tilingRunInfo_.lenHkWkC0;
}

bool Conv3DDXV2InnerProductTiling::IsL1ParamsValid(const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    if (!IsHkWkAligned(l1Params, l0Params)) {
        return false;
    }

    uint64_t bL1Size = 0;
    CalcBL1Size(l1Params, l0Params, bL1Size);
    uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK) {
        kernelHW = runInfo_.kernel_w;
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        kernelHW = ONE_U64;
    }
    bool isL1SplitHk = tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK;
    uint64_t coutNum = std::max(l1Params.stepKa * l0Params.baseK / kernelHW, ONE_U64);
    uint64_t a1PixelNum = static_cast<uint64_t>(CalFmapH(l0Params.baseM, isL1SplitHk)) * runInfo_.dedy_w *
                          runInfo_.stride_w * coutNum;
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        a1PixelNum = BASIC_BLOCK_SIZE_256 *
                     coutNum; // 切hkwk时, 无需加载完整wo, 且此时最大baseM为256,切hk时，wi=1特殊场景
    }
    uint64_t aL1Size = a1PixelNum * dtypeByteL0a_ * l1Params.al1Pbuffer;

    uint64_t biasSize = 0;
    uint64_t scaleSize = 0;
    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * l0Params.baseN * vectorScaleCount;
    }
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                         ge::GetSizeByDataType(ge::DT_INT32) :
                                         ge::GetSizeByDataType(ge::DT_FLOAT);
        // biasL1 size 需按 64B 对齐：kernel 侧 InitBiasTque 按 64B 分配（L1→BT DataCopy 按 64B 粒度）。
        biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * l0Params.baseN, BYTE_64);
    }
    // 移除 IsSocVersionFuse 条件，统一在所有场景下计算
    return aL1Size + bL1Size + biasSize + scaleSize < platformInfo_.l1_size;
}

void Conv3DDXV2InnerProductTiling::CloseL0PingPong(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_OFF;
}

void Conv3DDXV2InnerProductTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    l0Params.cl0Pbuffer = DB_OFF;
    if (IsSocVersionFuse(context_)) {
        CloseL0PingPong(l0Params); // 耦合架构scalar bound严重，pingpong性能无收益，关闭pingpong可以掩盖scalar时间
    }

    // Kernel大于1时格式转换Bound, baseM大，baseN小, 方便掩盖右矩阵转换
    // Kernel为1时带宽需求高使用计算访存比最高的256*256基本块
    uint32_t bestBaseM = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseN = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseK = BASIC_BLOCK_SIZE_128 / dtypeByteL0b_;
    if (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w > 1 &&
        (tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK ||
         (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w > 1))) {
        // 切hk时，wi=1特殊场景
        bestBaseM = BASIC_BLOCK_SIZE_512;
        bestBaseN = BASIC_BLOCK_SIZE_128;
        bestBaseK = BASIC_BLOCK_SIZE_64 / dtypeByteL0b_;
    }
    l0Params.baseM = bestBaseM;
    l0Params.baseN = bestBaseN;
    l0Params.baseK = bestBaseK;

    // HKWK=3,BaseM=512，totalCnt在coreNum10-45倍之间调整为256
    uint64_t hwi = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t mCnt = Ops::Base::CeilDiv(hwi, static_cast<uint64_t>(l0Params.baseM));
    uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
    uint64_t totalCnt = static_cast<uint64_t>(runInfo_.real_g) * batchDepth * mCnt * nCnt;
    uint64_t alignedWiAl1 = std::max(static_cast<uint64_t>(l0Params.baseM) / runInfo_.dedx_w, ONE_U64) *
                            runInfo_.dedx_w;
    if (runInfo_.kernel_h == ENABLE_TILING_HK_WK && runInfo_.kernel_w == ENABLE_TILING_HK_WK &&
        l0Params.baseM == BASIC_BLOCK_SIZE_512 && l0Params.baseK <= BASIC_BLOCK_SIZE_16 &&
        totalCnt >= coreNum_ * TOTAL_CNT_LOWER_RATIO && totalCnt <= coreNum_ * TOTAL_CNT_UPPER_RATIO) {
        if ((opType_ != optiling::OpTypeV2::kConv3DTransposeV2 && opType_ != optiling::OpTypeV2::kExtendConvTranspose &&
             opType_ != optiling::OpTypeV2::kExtendConvTransposeV2) &&
            hwi >= BASIC_BLOCK_SIZE_512 &&
            (alignedWiAl1 * mCnt < tilingRunInfo_.mValue || alignedWiAl1 >= BASIC_BLOCK_SIZE_512)) {
            l0Params.baseM = BASIC_BLOCK_SIZE_256;
            OP_LOGD(opName_, "Special adjust: totalCnt=%lu, baseM=%u, alignedWiAl1=%u", totalCnt, l0Params.baseM,
                    alignedWiAl1);
        }
    }

    AdjustBaseMNK(l0Params, tilingRunInfo_);
    AdjustBaseKForSplitK(l0Params, tilingRunInfo_);
}

uint32_t Conv3DDXV2InnerProductTiling::CalculateMaxBaseM(uint32_t baseN)
{
    if (IsSocVersionFuse(context_) && tilingRunInfo_.enableSplitKernelFlag) {
        return Ops::Base::CeilDiv(USE_UB_SIZE, baseN);
    }
    return baseN <= tilingRunInfo_.n0 ? BASIC_BLOCK_SIZE_512 : MAX_BASE_MN;
}

void Conv3DDXV2InnerProductTiling::AdjustBaseMWhenSmallN(uint32_t& baseM, uint32_t baseN,
                                                         const L0TilingParams& l0Params,
                                                         const TilingRunInfo& tilingRunInfo)
{
    uint32_t l0cMaxNum = platformInfo_.l0_c_size / l0Params.cl0Pbuffer / ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t alignedMValue = Ops::Base::CeilAlign(tilingRunInfo.mValue, static_cast<uint64_t>(tilingRunInfo_.m0));
    uint32_t maxBaseM = CalculateMaxBaseM(baseN);
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    int64_t bpPadDown = runInfo_.dedx_h - (static_cast<int64_t>(runInfo_.dedy_h - 1) * runInfo_.stride_h + 1) +
                        (runInfo_.kernel_h - 1) * runInfo_.dilation_h - runInfo_.backprop_pad_u;
    if ((runInfo_.backprop_pad_l > PAD_DIM_UP || runInfo_.backprop_pad_u > PAD_DIM_UP || bpPadRight > PAD_DIM_UP ||
         bpPadDown > PAD_DIM_UP) &&
        maxBaseM > BASIC_BLOCK_SIZE_512) {
        maxBaseM = BASIC_BLOCK_SIZE_512;
    }
    uint32_t mL0cMax = ONE_U32;
    if (baseN > 0 && tilingRunInfo_.n0 > 0) {
        mL0cMax = std::max(l0cMaxNum / baseN / tilingRunInfo_.n0, ONE_U32) * tilingRunInfo_.n0;
    }
    baseM = std::min(maxBaseM, mL0cMax);
    baseM = std::min(static_cast<uint64_t>(baseM), alignedMValue);
}

void Conv3DDXV2InnerProductTiling::AdjustBaseNWhenSmallM(uint32_t& baseN, uint32_t baseM,
                                                         const L0TilingParams& l0Params,
                                                         const TilingRunInfo& tilingRunInfo)
{
    uint32_t l0cMaxNum = platformInfo_.l0_c_size / l0Params.cl0Pbuffer / ge::GetSizeByDataType(ge::DT_FLOAT);
    uint32_t nL0cMax = ONE_U32;
    if (baseM > 0 && tilingRunInfo_.m0 > 0) {
        nL0cMax = std::max(l0cMaxNum / baseM / tilingRunInfo_.m0, ONE_U32) * tilingRunInfo_.m0;
    }
    baseN = std::min(MAX_BASE_MN, nL0cMax);
    baseN = std::min(static_cast<uint64_t>(baseN), tilingRunInfo.nValue);
}

uint32_t Conv3DDXV2InnerProductTiling::CalculateOptimalBaseK(uint32_t baseM, uint32_t baseN,
                                                             const L0TilingParams& l0Params,
                                                             const TilingRunInfo& tilingRunInfo)
{
    // only support al0Pbuffer == bl0Pbuffer = 2
    uint32_t l0abMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    uint32_t maxBaseK = std::max(l0abMaxNum / std::max(baseM, baseN) / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0;
    maxBaseK = std::min(static_cast<uint64_t>(maxBaseK), tilingRunInfo.kValue);

    uint32_t baseK = maxBaseK < l0Params.baseK ? maxBaseK : l0Params.baseK;

    // 优先采用大于1个分形且满足KHW搬运对齐的baseK
    while (maxBaseK > static_cast<uint32_t>(tilingRunInfo_.k0)) {
        if (runInfo_.kernel_w > ONE_S32 && maxBaseK % (runInfo_.kernel_w * tilingRunInfo_.k0) == 0U) {
            baseK = maxBaseK;
            break;
        }
        if (runInfo_.kernel_h > ONE_S32 && maxBaseK % (runInfo_.kernel_h * tilingRunInfo_.k0) == 0U) {
            baseK = maxBaseK;
            break;
        }
        if (tilingRunInfo.lenHkWkC0 > 0 && maxBaseK > 0) {
            if (maxBaseK % tilingRunInfo.lenHkWkC0 == 0U || tilingRunInfo.lenHkWkC0 % maxBaseK == 0U) {
                baseK = maxBaseK;
                break;
            }
        }
        maxBaseK = std::max(maxBaseK - tilingRunInfo_.k0, static_cast<uint32_t>(tilingRunInfo_.k0));
    }

    return baseK;
}

void Conv3DDXV2InnerProductTiling::UpdateL0CBufferMode(L0TilingParams& l0Params)
{
    if (l0Params.baseM * l0Params.baseN * ge::GetSizeByDataType(ge::DT_FLOAT) * DB_ON <= platformInfo_.l0_c_size) {
        l0Params.cl0Pbuffer = DB_ON;
    } else {
        l0Params.cl0Pbuffer = DB_OFF;
    }
}

void Conv3DDXV2InnerProductTiling::AdjustBaseMNCommon(L0TilingParams& l0Params, const TilingRunInfo& tilingRunInfo,
                                                      uint32_t& baseM, uint32_t& baseN, uint32_t& baseK)
{
    // 重新检查L0约束，确保baseM/baseN仍然合法
    uint32_t maxL0ABaseM = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.al0Pbuffer * dtypeByteL0a_);
    baseM = std::min(baseM, maxL0ABaseM); // L0A_SIZE的上界保护
    uint64_t alingedMValue = Ops::Base::CeilAlign(tilingRunInfo.mValue, static_cast<uint64_t>(tilingRunInfo_.m0));
    // K对齐约束大，优先做调整, 从最优基本块往下找到能满足搬运对齐的块
    baseN = std::min(static_cast<uint64_t>(baseN), tilingRunInfo.nValue);
    baseM = std::min(static_cast<uint64_t>(baseM), alingedMValue);
    baseK = std::min(static_cast<uint64_t>(baseK), tilingRunInfo.kValue);

    // N和K方向如果都比较小，M方向优化满足搬运对齐，而且做边界保护
    if (baseN < l0Params.baseN) {
        AdjustBaseMWhenSmallN(baseM, baseN, l0Params, tilingRunInfo);
    }

    // M和K方向如果都比较小，N方向优化满足搬运对齐，而且做边界保护
    if (baseM < l0Params.baseM) {
        AdjustBaseNWhenSmallM(baseN, baseM, l0Params, tilingRunInfo);
    }
}

void Conv3DDXV2InnerProductTiling::AdjustBaseKForSplitK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo)
{
    // 如果未启用SplitK，则直接返回
    if (!tilingRunInfo_.enableSplitK) {
        return;
    }

    uint32_t baseM = l0Params.baseM;
    uint32_t baseN = l0Params.baseN;
    uint32_t baseK = l0Params.baseK;

    if (baseK > tilingRunInfo_.kValueSegment) {
        // kValueSegment是k0对齐的
        baseK = tilingRunInfo_.kValueSegment;
    } else if (l0Params.baseK > tilingRunInfo_.lenHkWkC0 && l0Params.baseK % tilingRunInfo_.lenHkWkC0 != 0) {
        // 对于只切Cout需要baseK是hkWkK0的倍数，直接对齐到最近的大小
        baseK = Ops::Base::CeilAlign(l0Params.baseK, static_cast<uint32_t>(tilingRunInfo_.lenHkWkC0));
    }
    // 确保baseK不小于k0
    baseK = std::max(baseK, tilingRunInfo_.k0);

    // 重新调整baseM/baseN大小
    AdjustBaseMNCommon(l0Params, tilingRunInfo, baseM, baseN, baseK);

    l0Params.baseM = baseM;
    l0Params.baseN = baseN;
    l0Params.baseK = baseK;

    UpdateL0CBufferMode(l0Params);

    OP_LOGD(opName_, "Split K AdjustBaseMNK: after baseM=%u, baseN=%u, baseK=%u", l0Params.baseM, l0Params.baseN,
            l0Params.baseK);
}

void Conv3DDXV2InnerProductTiling::AdjustBaseMNK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo)
{
    uint32_t baseM = l0Params.baseM;
    uint32_t baseN = l0Params.baseN;
    uint32_t baseK = l0Params.baseK;

    AdjustBaseMNCommon(l0Params, tilingRunInfo, baseM, baseN, baseK);

    baseK = CalculateOptimalBaseK(baseM, baseN, l0Params, tilingRunInfo);

    l0Params.baseM = baseM;
    l0Params.baseN = baseN;
    l0Params.baseK = baseK;

    UpdateL0CBufferMode(l0Params);
}

bool Conv3DDXV2InnerProductTiling::UpdateIsBiasFullLoad(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                     ge::GetSizeByDataType(ge::DT_INT32) :
                                     ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t biasSize = l0Params.baseN * dtypeByteBtBuffer;
    if (biasSize > BT_BUFFER_SIZE) {
        l1Params.isBiasFullLoad = 0U;
        OP_LOGD(opName_, "biasSize: %lu, BT_BUFFER_SIZE: %lu, isBiasFullLoad: false", biasSize, BT_BUFFER_SIZE);
        if (hasBiasFlag_ && context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch == NpuArch::DAV_3510) {
            OP_LOGE(opName_, "bias size exceeds BT buffer limit, not support");
            return false;
        }
    } else {
        l1Params.isBiasFullLoad = 1U;
        OP_LOGD(opName_, "biasSize: %lu, BT_BUFFER_SIZE: %lu, isBiasFullLoad: true", biasSize, BT_BUFFER_SIZE);
    }
    return true;
}

bool Conv3DDXV2InnerProductTiling::InitL1Params(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    l1Params.iterateOrder = 1U; // 默认orderN, 暂无左矩阵全载逻辑
    return UpdateIsBiasFullLoad(l1Params, l0Params);
}

static inline uint32_t GetMaxDivisor(uint32_t a, uint32_t b, uint32_t step)
{
    while (b >= step) {
        if (a % b == 0U) {
            return b;
        }
        b -= step;
    }
    return 0;
}

void Conv3DDXV2InnerProductTiling::AlignCout1(uint32_t& cout1A, uint32_t& cout1B, bool adaptFP32)
{
    if (cout1A == cout1B) {
        return;
    } else if (cout1B > cout1A) {
        cout1A = GetMaxDivisor(cout1B, cout1A, ONE_U32);
        return;
    }

    if (!adaptFP32) {
        cout1B = GetMaxDivisor(cout1A, cout1B, ONE_U32);
        return;
    }

    uint32_t tempCout1A = cout1A;
    while (tempCout1A % cout1B > 0U) {
        tempCout1A--;
    }
    uint64_t cout1AB = static_cast<uint64_t>(tempCout1A) * cout1B;
    uint32_t step = BLOCK_CUBE / tilingRunInfo_.k0;
    uint32_t tempCout1B = GetMaxDivisor(cout1A, cout1B, step);
    if (tempCout1B == 0U) {
        cout1A = tempCout1A;
        return;
    }

    uint64_t cout1ABSmallerB = static_cast<uint64_t>(tempCout1B) * cout1A;
    if (cout1ABSmallerB > cout1AB) {
        cout1B = tempCout1B;
    } else {
        cout1A = tempCout1A;
    }
}

void Conv3DDXV2InnerProductTiling::EqualL1MatchStepMNKCore(L1TilingParams& l1Params, const L0TilingParams& l0Params,
                                                           uint64_t curHiWiSize, bool isNeedShrinkStepKa)
{
    uint64_t baseNHkWkC0Size = tilingRunInfo_.lenHkWkC0 * l0Params.baseN * dtypeByteL0b_;
    uint64_t l1BSize = platformInfo_.l1_size / TWO / l1Params.bl1Pbuffer;
    uint64_t l1ASize = platformInfo_.l1_size / TWO / l1Params.al1Pbuffer;

    // fp32场景下Cout0为16，c0为8，而tiling中的Cout1是以C0对其，因此需保证加载的cout1要为2的倍数
    uint32_t cout1B1 = std::max(ONE_U64, l1BSize / baseNHkWkC0Size);
    uint32_t cout1A1 = std::max(ONE_U64, l1ASize / curHiWiSize);
    if (cout1A1 >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1A1 = runInfo_.dedy_cout1_g;
    }
    if (cout1A1 * l1Params.al1Pbuffer >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1A1 = Ops::Base::CeilDiv(runInfo_.dedy_cout1_g, static_cast<int32_t>(l1Params.al1Pbuffer));
    } // 负载均衡，防止AL1 Ping启动过慢
    if (isNeedShrinkStepKa && cout1A1 != ONE_U32) {
        uint32_t minCoutA1 = l0Params.baseK / tilingRunInfo_.k0;
        if (cout1A1 > minCoutA1) {
            cout1A1 = (cout1A1 / minCoutA1) * minCoutA1;
        }
    }

    if (cout1B1 >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1B1 = runInfo_.dedy_cout1_g;
    }
    if (cout1B1 * l1Params.bl1Pbuffer >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1B1 = Ops::Base::CeilDiv(runInfo_.dedy_cout1_g, static_cast<int32_t>(l1Params.bl1Pbuffer));
    } // 负载均衡，防止BL1 Ping启动过慢
    AlignCout1(cout1A1, cout1B1, false);

    uint32_t stepKa = std::max(ONE_U64, Ops::Base::CeilDiv(static_cast<uint64_t>(cout1A1) * tilingRunInfo_.lenHkWkC0,
                                                           static_cast<uint64_t>(l0Params.baseK)));
    stepKa = std::min(stepKa, UINT16_MAX / l0Params.baseK);
    uint32_t stepKb = std::max(ONE_U64, Ops::Base::CeilDiv(static_cast<uint64_t>(cout1B1) * tilingRunInfo_.lenHkWkC0,
                                                           static_cast<uint64_t>(l0Params.baseK)));
    if (stepKa > stepKb) {
        stepKa = Ops::Base::FloorAlign(stepKa, stepKb);
    } else {
        stepKb = Ops::Base::FloorAlign(stepKb, stepKa);
    }
    l1Params.stepKa = stepKa;
    l1Params.stepKb = stepKb;
    // fp32场景下需单独适配，以符合fp32场景要求
}

void Conv3DDXV2InnerProductTiling::EqualL1MatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    bool isL1SplitHk = tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK;
    uint32_t hoCal = CalFmapH(l0Params.baseM, isL1SplitHk); // 此处默认stepM=1
    uint64_t curHiWiSize = static_cast<uint64_t>(dtypeByteL0a_) * hoCal * runInfo_.dedy_w * runInfo_.stride_w *
                           tilingRunInfo_.m0;
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK ||
        (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w == 1)) {
        curHiWiSize = static_cast<uint64_t>(dtypeByteL0a_) *
                      BASIC_BLOCK_SIZE_256; // 切hkwk时, 无需加载完整wo, 且此时最大baseM为256
    }

    EqualL1MatchStepMNKCore(l1Params, l0Params, curHiWiSize);
}

void Conv3DDXV2InnerProductTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    l1Params.al1Pbuffer = DB_ON;
    l1Params.bl1Pbuffer = DB_ON;

    L1TilingParams params1 = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, 1, 1, l1Params.iterateOrder};
    EqualL1MatchStepMNK(params1, l0Params);

    L1TilingParams params2 = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, 1, 1, l1Params.iterateOrder};
    LadderMatchStepMNK(params2, l0Params);

    // 优选基本块个数多的，载入一次尽可能多算
    if (IsL1ParamsValid(params1, l0Params) && (params1.stepKa + params1.stepKb > params2.stepKa + params2.stepKb)) {
        l1Params.stepKa = params1.stepKa;
        l1Params.stepKb = params1.stepKb;
    } else {
        l1Params.stepKa = params2.stepKa;
        l1Params.stepKb = params2.stepKb;
    }
}

void Conv3DDXV2InnerProductTiling::LadderMatchStepKWithFullLoad(L1TilingParams& l1Params,
                                                                const L0TilingParams& l0Params)
{
    uint32_t stepKb = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(l0Params.baseK));
    uint32_t stepKa = stepKb;
    while (stepKa > ONE_U32) {
        L1TilingParams params = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, stepKa, stepKb, l1Params.iterateOrder};
        if (IsL1ParamsValid(params, l0Params) && stepKb % stepKa == 0U) {
            break;
        }
        --stepKa;
    }
    l1Params.stepKa = stepKa;
    l1Params.stepKb = stepKb;
    // 待kernel支持不对齐, 对齐HkWkC0的策略如果找不到，预期要按照再找一次
}

void Conv3DDXV2InnerProductTiling::LadderMatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    uint32_t maxKL1 = static_cast<uint32_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedy_cout1_g), static_cast<uint64_t>(l1Params.al1Pbuffer)) *
        tilingRunInfo_.lenHkWkC0);
    maxKL1 = std::min(maxKL1, Ops::Base::CeilDiv(static_cast<uint32_t>(platformInfo_.l1_size) / dtypeByteL0a_,
                                                 l0Params.baseN * l1Params.al1Pbuffer));
    uint32_t stepKa = Ops::Base::CeilDiv(maxKL1, l0Params.baseK);
    uint32_t stepKb = stepKa;
    while (stepKa > ONE_U32 && stepKb > ONE_U32) {
        L1TilingParams params = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, stepKa, stepKb, l1Params.iterateOrder};
        if (IsL1ParamsValid(params, l0Params)) {
            break;
        }
        --stepKa;
        --stepKb;
    }
    l1Params.stepKa = stepKa;
    l1Params.stepKb = stepKb;
    // 待kernel支持不对齐, 对齐HkWkC0的策略如果找不到，预期要按照再找一次
}

bool Conv3DDXV2InnerProductTiling::ShrinkBaseK(L1TilingParams& l1Params, L0TilingParams& l0Params,
                                               const uint32_t maxBaseK)
{
    uint32_t baseKOri = l0Params.baseK;
    uint32_t baseKStart = maxBaseK;

    while (baseKStart > static_cast<uint32_t>(tilingRunInfo_.k0)) {
        baseKStart = std::max(baseKStart - tilingRunInfo_.k0, static_cast<uint32_t>(tilingRunInfo_.k0));
        l0Params.baseK = baseKStart;

        LadderMatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }
        EqualL1MatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }
    }
    l0Params.baseK = baseKOri;
    return false;
}

bool Conv3DDXV2InnerProductTiling::ShrinkBaseMN(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    uint32_t baseMOri = l0Params.baseM;
    uint32_t baseNOri = l0Params.baseN;
    uint32_t baseMStart = l0Params.baseM;
    uint32_t baseNStart = l0Params.baseN;
    l0Params.baseK = tilingRunInfo_.k0; // 先将basek降到最小, 找到能够小于L1 Size的baseM和baseN

    uint32_t minBaseM = std::max(static_cast<uint32_t>(runInfo_.dedx_w), static_cast<uint32_t>(tilingRunInfo_.m0));
    while (baseMStart > minBaseM || baseNStart > static_cast<uint32_t>(tilingRunInfo_.m0)) {
        if (baseMStart > minBaseM && baseMStart > baseNStart) {
            baseMStart = std::max(baseMStart - tilingRunInfo_.m0, static_cast<uint32_t>(tilingRunInfo_.m0));
        } else {
            baseNStart = std::max(baseNStart - tilingRunInfo_.n0, static_cast<uint32_t>(tilingRunInfo_.n0));
        }
        l0Params.baseM = baseMStart;
        l0Params.baseN = baseNStart;

        LadderMatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }

        EqualL1MatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }
    }
    l0Params.baseM = baseMOri;
    l0Params.baseN = baseNOri;
    return false;
}

void Conv3DDXV2InnerProductTiling::ShrinkBasicBlock(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    // 合法性保护主要从减少基本块层大小来入手, L1跟着基本块适应
    uint32_t baseMOri = l0Params.baseM;
    uint32_t baseNOri = l0Params.baseN;
    uint32_t baseKOri = l0Params.baseK;

    // 有K减K，没K减MN
    if (ShrinkBaseK(l1Params, l0Params, l0Params.baseK)) {
        return;
    }

    if (ShrinkBaseMN(l1Params, l0Params)) {
        // MN合法了，适当回调K
        uint32_t l0MaxKNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_ /
                             std::max(l0Params.baseM, l0Params.baseN);
        uint32_t maxBaseK = std::min(
            static_cast<uint64_t>(std::max(l0MaxKNum / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0),
            tilingRunInfo_.kValue);
        if (maxBaseK == l0Params.baseK) {
            return; // 当前basek已经最大，无需回调
        }
        if (ShrinkBaseK(l1Params, l0Params, maxBaseK)) {
            return;
        }
    }

    l0Params.baseM = baseMOri;
    l0Params.baseN = baseNOri;
    l0Params.baseK = baseKOri;
}

void Conv3DDXV2InnerProductTiling::LegalProtection(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    // L1合法，直接结束
    if (IsL1ParamsValid(l1Params, l0Params)) {
        return;
    }

    // 减小基本块，L1合法，直接结束
    ShrinkBasicBlock(l1Params, l0Params);
    if (IsL1ParamsValid(l1Params, l0Params)) {
        return;
    }

    // 从右往左依次关闭DB，再次尝试
    if (l1Params.al1Pbuffer == DB_ON && l1Params.bl1Pbuffer == DB_ON) {
        l1Params.bl1Pbuffer = DB_OFF;
        LegalProtection(l1Params, l0Params);
    }

    if (l1Params.al1Pbuffer == DB_ON && l1Params.bl1Pbuffer == DB_OFF) {
        l1Params.al1Pbuffer = DB_OFF;
        l1Params.bl1Pbuffer = DB_ON;
        LegalProtection(l1Params, l0Params);
    }

    if (l1Params.al1Pbuffer == DB_OFF && l1Params.bl1Pbuffer == DB_ON) {
        l1Params.bl1Pbuffer = DB_OFF;
        LegalProtection(l1Params, l0Params);
    }
}

void Conv3DDXV2InnerProductTiling::SetSingleCoreInfoCore(CoreTilingParams& coreParams, L0TilingParams& l0Params,
                                                         uint64_t hwI, uint32_t kernelDHW, uint64_t kSCnt)
{
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t groupCnt = static_cast<uint64_t>(runInfo_.real_g);
    uint64_t mCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(l0Params.baseM));
    uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
    uint64_t totalCnt = batchDepth * groupCnt * mCnt * nCnt * kSCnt;

    // 负载均衡微调场景一：分不满核或者分核时是核数因子，防止沿着N方向做顺序分核有AIC永远分到尾块
    // 负载均衡微调场景一：baseN大于最优基本块说明m很小，防止baseN膨胀后核间严重不均衡
    // 举例1:N=192,baseN=128会有一半核分尾块; 举例2:M=128,N=512,baseN=1280会严重不均衡
    if ((totalCnt <= static_cast<uint64_t>(coreNum_)) || nCnt % coreNum_ == 0U || coreNum_ % nCnt == 0U ||
        (kernelDHW == 1 && l0Params.baseN > BASIC_BLOCK_SIZE_256) ||
        (kernelDHW > 1 && l0Params.baseN > BASIC_BLOCK_SIZE_128)) {
        l0Params.baseN = Ops::Base::CeilAlign(tilingRunInfo_.nValue / nCnt, static_cast<uint64_t>(tilingRunInfo_.n0));
    }
    coreParams.singleCoreCin = l0Params.baseN;

    // 分不满核时直接均分, 能分满且大于等于最优基本块时，做负载均衡的微调
    coreParams.singleCoreM = l0Params.baseM;
    if (totalCnt <= static_cast<uint64_t>(coreNum_)) {
        coreParams.singleCoreM = Ops::Base::CeilAlign(hwI / mCnt, static_cast<uint64_t>(runInfo_.dedx_w));
    } else if ((kernelDHW == 1 && l0Params.baseM >= BASIC_BLOCK_SIZE_256) ||
               (kernelDHW > 1 && l0Params.baseM >= BASIC_BLOCK_SIZE_512)) {
        uint64_t alignedWiAl1 = std::max(coreParams.singleCoreM / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
        if (alignedWiAl1 * mCnt >= tilingRunInfo_.mValue) {
            coreParams.singleCoreM = alignedWiAl1;
        }
    }

    if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) { // 超过256时，切hkwk或导致load3d pad上限超过255，超出指令范围
        coreParams.singleCoreM = runInfo_.dedx_w;
        l0Params.baseM = std::min(l0Params.baseM, BASIC_BLOCK_SIZE_256);
    }
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w == 1) { // 切hk且wi=1特殊场景
        l0Params.baseM = std::min(l0Params.baseM, BASIC_BLOCK_SIZE_256);
    }

    if (coreParams.singleCoreM < l0Params.baseM) {
        l0Params.baseM = Ops::Base::CeilAlign(coreParams.singleCoreM, static_cast<uint64_t>(tilingRunInfo_.m0));
    }
}

void Conv3DDXV2InnerProductTiling::SetSingleCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    // 内积模板不切K，stepM和stepN固定为1
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreCout = runInfo_.dedy_cout_g;
    if (tilingRunInfo_.enableC04Flag) {
        coreParams.singleCoreCout = C04_COUT_SIZE;
    }

    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint32_t kernelDHW = static_cast<uint32_t>(runInfo_.kernel_d) * runInfo_.kernel_h * runInfo_.kernel_w;
    uint64_t kSCnt = ONE_U64; // 1 : 非kernel拆分不需要kernel拆分循环
    SetSingleCoreInfoCore(coreParams, l0Params, hwI, kernelDHW, kSCnt);
}

void Conv3DDXV2InnerProductTiling::SetRunInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    // shape
    SetRunBaseShapeInfoTiling(dxt);
    dxt.set_enlarge(runInfo_.enlarge);
    dxt.set_group(runInfo_.real_g);
    dxt.set_oriGroup(runInfo_.groups);
    dxt.set_strideH(runInfo_.stride_h);
    dxt.set_strideW(runInfo_.stride_w);
    dxt.set_strideD(runInfo_.stride_d);
    dxt.set_padFront(runInfo_.pad_h);
    dxt.set_padBack(runInfo_.pad_t);
    dxt.set_padUp(runInfo_.pad_u);
    dxt.set_padDown(runInfo_.pad_d);
    dxt.set_padLeft(runInfo_.pad_l);
    dxt.set_padRight(runInfo_.pad_r);
    SetBackpropPadInfo(dxt);

    dxt.set_dilationH(runInfo_.dilation_h);
    dxt.set_dilationW(runInfo_.dilation_w);
    dxt.set_dilationD(runInfo_.dilation_d);
    dxt.set_hf32Flag(runInfo_.hf32_flag);
    dxt.set_initOutputFlag(runInfo_.initOutputFlag);
    dxt.set_isBiasFullLoad(isBiasFullLoad_);
    dxt.set_singleIterateDk(singleIterateDk_);
    dxt.set_enRelu0(runInfo_.enRelu0);
    dxt.set_enRelu1(runInfo_.enRelu1);
    dxt.set_quantMode0(runInfo_.quantMode0);
    dxt.set_quantMode1(runInfo_.quantMode1);
    dxt.set_offsetX(runInfo_.offsetX);
    dxt.set_fixedShiftVal(runInfo_.fixedShiftVal);
}

void Conv3DDXV2InnerProductTiling::SetRunBaseShapeInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    dxt.set_batch(runInfo_.batch_n);
    dxt.set_cin(runInfo_.dedx_cin);
    dxt.set_cout(runInfo_.dedy_cout);
    dxt.set_cinG(runInfo_.dedx_cin_g);
    dxt.set_coutG(runInfo_.dedy_cout_g);
    dxt.set_cin1(runInfo_.dedx_cin1);
    dxt.set_cout1(runInfo_.dedy_cout1);
    dxt.set_cin1G(runInfo_.dedx_cin1_g);
    dxt.set_cout1G(runInfo_.dedy_cout1_g);
    dxt.set_c0(blockSize_);

    if (dtypeByteL0a_ == BIT8_DATA_SIZE) {
        dxt.set_c0BitsA(F8_C0_BITS);
    } else if (dtypeByteL0a_ == FP32_DATA_SIZE) {
        dxt.set_c0BitsA(F32_C0_BITS);
    } else {
        dxt.set_c0BitsA(F16_C0_BITS);
    }

    if (dtypeByteL0b_ == BIT8_DATA_SIZE) {
        dxt.set_c0BitsB(F8_C0_BITS);
    } else if (dtypeByteL0b_ == FP32_DATA_SIZE) {
        dxt.set_c0BitsB(F32_C0_BITS);
    } else {
        dxt.set_c0BitsB(F16_C0_BITS);
    }

    dxt.set_ho(runInfo_.dedy_h);
    dxt.set_wo(runInfo_.dedy_w);
    dxt.set_dout(runInfo_.dedy_d);
    dxt.set_di(runInfo_.dedx_d);
    dxt.set_hi(runInfo_.dedx_h);
    dxt.set_wi(runInfo_.dedx_w);
    dxt.set_hk(runInfo_.kernel_h);
    dxt.set_wk(runInfo_.kernel_w);
    dxt.set_dk(runInfo_.kernel_d);
    dxt.set_khDilation((runInfo_.kernel_h - 1) * runInfo_.dilation_h + 1);
    dxt.set_kwDilation((runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1);
    dxt.set_hoExpand((runInfo_.dedy_h - 1) * runInfo_.stride_h + 1);
    dxt.set_woExpand((runInfo_.dedy_w - 1) * runInfo_.stride_w + 1);
    dxt.set_dkHkWk(static_cast<uint64_t>(runInfo_.kernel_d) * runInfo_.kernel_h * runInfo_.kernel_w);
    dxt.set_hkWk(static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w);
}

void Conv3DDXV2InnerProductTiling::SetBackpropPadInfo(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    int64_t bpPadTail = runInfo_.dedx_d - (static_cast<int64_t>(runInfo_.dedy_d - 1) * runInfo_.stride_d + 1) +
                        (runInfo_.kernel_d - 1) * runInfo_.dilation_d - runInfo_.backprop_pad_h;
    if (bpPadTail < PAD_DIM_LOW || bpPadTail > PAD_DIM_UP) {
        dxt.set_backpropPadTail(runInfo_.backprop_pad_t);
    } else {
        dxt.set_backpropPadTail(static_cast<uint32_t>(bpPadTail));
    }
    OP_LOGD(opName_, "backprop tail pad: %ld, origin backprop_pad_t: %d", bpPadTail, runInfo_.backprop_pad_t);

    dxt.set_backpropPadUp(runInfo_.backprop_pad_u);
    dxt.set_backpropPadDown(runInfo_.backprop_pad_d);
    OP_LOGD(opName_, "backprop down pad: %ld", runInfo_.backprop_pad_d);

    dxt.set_backpropPadLeft(runInfo_.backprop_pad_l);
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    if (bpPadRight > PAD_DIM_UP) {
        dxt.set_backpropPadRight(runInfo_.backprop_pad_r);
    } else {
        dxt.set_backpropPadRight(static_cast<int32_t>(bpPadRight));
    }

    OP_LOGD(opName_, "backprop right pad: %ld, origin backprop_pad_r: %d", bpPadRight, runInfo_.backprop_pad_r);
}

bool Conv3DDXV2InnerProductTiling::PrintInputsAttrs(optiling::Conv3DBackpropInputArch35TilingData& tiling)
{
    const auto op_name = context_->GetNodeName();
    size_t weight_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 ||
                           opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                           opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) ?
                              TRANSPOSE_FILTER_INDEX :
                              FILTER_INDEX; // dx filter idx 1 | transpose filter idx 2
    size_t dedy_x_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 ||
                           opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                           opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) ?
                              TRANSPOSE_X_INDEX :
                              OUTPUT_BP_INDEX; // dx dedy idx 2 | transpose x idx 1
    auto inputSizeInfo = GetTensorInfo(context_, INPUT_SIZE_INDEX, true, kInputSizeDim); // input_size dim=1
    auto weightInfo = GetTensorInfo(context_, weight_index, true, kConv3DbpDim);
    auto dedyInfo = GetTensorInfo(context_, dedy_x_index, true, kConv3DbpDim);
    auto outputInfo = GetTensorInfo(context_, Y_INDEX, false, kConv3DbpDim);
    auto biasShape = context_->GetOptionalInputShape(BAIS_INDEX);
    TensorInfo biasInfo;
    if (biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0) {
        biasInfo = GetTensorInfo(context_, BAIS_INDEX, true, 1);
    }
    OP_LOGD(
        op_name,
        "input_size shape: %s, format: %s, dtype: %s; filter shape: %s, format: %s, dtype: %s; out_backprop/x shape: "
        "%s, format: %s, dtype: %s; y shape: %s, format: %s, dtype: %s; bias shape: %s, format: %s, dtype: %s;",
        DebugString(inputSizeInfo.shape).c_str(), ge::TypeUtils::FormatToSerialString(inputSizeInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(inputSizeInfo.dtype).c_str(), DebugString(weightInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(weightInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(weightInfo.dtype).c_str(), DebugString(dedyInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(dedyInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(dedyInfo.dtype).c_str(), DebugString(outputInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(outputInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(outputInfo.dtype).c_str(), DebugString(biasInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(biasInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(biasInfo.dtype).c_str());

    PrintOpAttrs(op_name, tiling);

    return true;
}

void Conv3DDXV2InnerProductTiling::PrintOpAttrs(const std::string& opName,
                                                optiling::Conv3DBackpropInputArch35TilingData& tiling)
{
    auto stridesShape = GetAttrVector(context_, strideIndex, kConv3DbpDim, "strides");
    // pads打印需要修改，可能从padding获取
    std::vector<int64_t> padsShape{tiling.get_padFront(), tiling.get_padBack(), tiling.get_padUp(),
                                   tiling.get_padDown(),  tiling.get_padLeft(), tiling.get_padRight()};
    auto dilationsShape = GetAttrVector(context_, dilationIndex, kConv3DbpDim, "dilations");
    auto attrs = context_->GetAttrs();
    const auto groups = attrs->GetAttrPointer<int64_t>(groupIndex);
    size_t enable_hf32_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 ||
                                opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                                opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) ?
                                   TRANSPOSE_ENABLE_HF32_INDEX :
                                   ENABLE_HF32_INDEX; // dx hf32 idx 5 | transpose hf32 idx 7
    const auto enableHf32 = attrs->GetAttrPointer<bool>(enable_hf32_index);
    OP_CHECK_IF(groups == nullptr, CUBE_INNER_ERR_REPORT(opName, "get groups from context fail."), return);
    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) {
        auto output_paddingShape = GetAttrVector(context_, OUTPUT_PADDING_INDEX, kConv3DbpDim, "output_padding");
        const auto offset = attrs->GetAttrPointer<int64_t>(OFFSET_X_INDEX);
        OP_LOGD(
            opName,
            "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, enable_hf32: %d, output_padding: %s, offset_x: %ld",
            DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(),
            *groups, *enableHf32, DebugString(output_paddingShape).c_str(), *offset);
    } else if (opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
               opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        auto output_paddingShape = GetAttrVector(context_, OUTPUT_PADDING_INDEX, kConv3DbpDim, "output_padding");
        const auto offset = attrs->GetAttrPointer<int64_t>(OFFSET_X_INDEX);
        const auto fusion_mode = attrs->GetAttrPointer<int64_t>(K_FUSION_MODE_CONV3D_TRANSPOSE_IDX);
        const auto y_quant_mode = attrs->GetAttrPointer<int64_t>(K_Y_QUANT_MODE_CONV3D_TRANSPOSE_IDX);
        OP_LOGD(opName,
                "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, output_padding: %s, offset_x: %ld, "
                "fusion_mode: %s, y_quant_mode: %s",
                DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(),
                *groups, DebugString(output_paddingShape).c_str(), *offset, std::to_string(*fusion_mode).c_str(),
                std::to_string(*y_quant_mode).c_str());
    } else {
        OP_LOGD(opName, "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, enable_hf32: %d.",
                DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(),
                *groups, *enableHf32);
    }
}

void Conv3DDXV2InnerProductTiling::PrintTilingData()
{
    optiling::Conv3DBackpropInputArch35TilingData& tiling = tilingData_;
    std::stringstream ss;
    // 删除shape stride dilation 相关打印 pads下移
    ss << " coreNum: " << tilingData_.get_coreNum() << " al0Pbuffer: " << static_cast<uint32_t>(tiling.get_al0Pbuffer())
       << " bl0Pbuffer: " << static_cast<uint32_t>(tiling.get_bl0Pbuffer())
       << " cl0Pbuffer: " << static_cast<uint32_t>(tiling.get_cl0Pbuffer())
       << " al1Pbuffer: " << static_cast<uint32_t>(tiling.get_al1Pbuffer())
       << " bl1Pbuffer: " << static_cast<uint32_t>(tiling.get_bl1Pbuffer())
       << " iterateOrder: " << static_cast<uint32_t>(tiling.get_iterateOrder())
       << " c0: " << static_cast<uint32_t>(tiling.get_c0())
       << " c0BitsA: " << static_cast<uint32_t>(tiling.get_c0BitsA())
       << " c0BitsB: " << static_cast<uint32_t>(tiling.get_c0BitsB())
       << " enlarge: " << static_cast<uint32_t>(tiling.get_enlarge())
       << " hf32Flag: " << static_cast<uint32_t>(tiling.get_hf32Flag())
       << " initOutputFlag: " << static_cast<uint32_t>(tiling.get_initOutputFlag())
       << " isBiasFullLoad: " << static_cast<uint32_t>(tiling.get_isBiasFullLoad()) << " cinG: " << tiling.get_cinG()
       << " coutG: " << tiling.get_coutG() << " cout1: " << tiling.get_cout1() << " cin1: " << tiling.get_cin1()
       << " cout1G: " << tiling.get_cout1G() << " cin1G: " << tiling.get_cin1G() << " group: " << tiling.get_group()
       << " oriGroup: " << tiling.get_oriGroup() << " backpropPadTail: " << tiling.get_backpropPadTail()
       << " backpropPadUp: " << tiling.get_backpropPadUp() << " backpropPadDown: " << tiling.get_backpropPadDown()
       << " backpropPadLeft: " << tiling.get_backpropPadLeft() << " backpropPadRight: " << tiling.get_backpropPadRight()
       << " singleCoreGroup: " << tiling.get_singleCoreGroup() << " singleCoreCout: " << tiling.get_singleCoreCout()
       << " singleCoreCin: " << tiling.get_singleCoreCin() << " singleCoreDin: " << tiling.get_singleCoreDin()
       << " baseM: " << tiling.get_baseM() << " baseK: " << tiling.get_baseK() << " baseN: " << tiling.get_baseN()
       << " stepKa: " << tiling.get_stepKa() << " stepKb: " << tiling.get_stepKb()
       << " singleIterateDk: " << tiling.get_singleIterateDk() << " singleCoreBatch: " << tiling.get_singleCoreBatch()
       << " singleCoreM: " << tiling.get_singleCoreM()
       << " enableVecTrans: " << static_cast<uint32_t>(tiling.get_enableVecTrans())
       << " kSCoutFullLoad: " << tiling.get_kSCoutFullLoad() << " kSUseWorkSpace: " << tiling.get_kSUseWorkSpace()
       << " enableFullLoad: " << static_cast<uint32_t>(tiling.get_enableFullLoad())
       << " enableSplitK: " << static_cast<uint32_t>(tiling.get_enableSplitK())
       << " useUbAccumForSplitK: " << static_cast<uint32_t>(tiling.get_useUbAccumForSplitK())
       << " kSegment: " << tiling.get_kSegment() << " kSegmentTail: " << tiling.get_kSegmentTail()
       << " kValueSegment: " << tiling.get_kValueSegment();
    OP_LOGD(opName_, "api tiling: %s", ss.str().c_str());
    PrintInputsAttrs(tiling);
}

void Conv3DDXV2InnerProductTiling::PrintRunInfoData()
{
    std::stringstream ss;
    ss << "batch_n: " << runInfo_.batch_n << " groups: " << runInfo_.groups << " real_g: " << runInfo_.real_g
       << " dedx_cin: " << runInfo_.dedx_cin << " dedx_cin_g: " << runInfo_.dedx_cin_g
       << " dedx_cin1: " << runInfo_.dedx_cin1 << " dedx_cin1_g: " << runInfo_.dedx_cin1_g
       << " dedy_cout: " << runInfo_.dedy_cout << " dedy_cout_g: " << runInfo_.dedy_cout_g
       << " dedy_cout1: " << runInfo_.dedy_cout1 << " dedy_cout1_g: " << runInfo_.dedy_cout1_g
       << " dedx_d: " << runInfo_.dedx_d << " dedx_h: " << runInfo_.dedx_h << " dedx_w: " << runInfo_.dedx_w
       << " dedy_d: " << runInfo_.dedy_d << " dedy_h: " << runInfo_.dedy_h << " dedy_w: " << runInfo_.dedy_w
       << " kernel_d: " << runInfo_.kernel_d << " kernel_h: " << runInfo_.kernel_h << " kernel_w: " << runInfo_.kernel_w
       << " stride_d: " << runInfo_.stride_d << " stride_h: " << runInfo_.stride_h << " stride_w: " << runInfo_.stride_w
       << " pad_t: " << runInfo_.pad_t << " pad_h: " << runInfo_.pad_h << " pad_u:" << runInfo_.pad_u
       << " pad_d:" << runInfo_.pad_d << " pad_l:" << runInfo_.pad_l << " pad_r:" << runInfo_.pad_r
       << " backprop_pad_t:" << runInfo_.backprop_pad_t << " backprop_pad_h:" << runInfo_.backprop_pad_h
       << " backprop_pad_u:" << runInfo_.backprop_pad_u << " backprop_pad_d:" << runInfo_.backprop_pad_d
       << " backprop_pad_l:" << runInfo_.backprop_pad_l << " backprop_pad_r:" << runInfo_.backprop_pad_r
       << " dilation_d:" << runInfo_.dilation_d << " dilation_h:" << runInfo_.dilation_h
       << " dilation_w:" << runInfo_.dilation_w << " enlarge: " << runInfo_.enlarge
       << " hf32_flag: " << runInfo_.hf32_flag << " a_dtype_bytes:" << runInfo_.a_dtype_bytes
       << " b_dtype_bytes: " << runInfo_.b_dtype_bytes << " c_dtype_bytes: " << runInfo_.c_dtype_bytes
       << " initOutputFlag: " << runInfo_.initOutputFlag << " enRelu0: " << static_cast<uint32_t>(runInfo_.enRelu0)
       << " enRelu1: " << static_cast<uint32_t>(runInfo_.enRelu1)
       << " quantMode0: " << static_cast<uint32_t>(runInfo_.quantMode0)
       << " quantMode1: " << static_cast<uint32_t>(runInfo_.quantMode1)
       << " hasDualOutput: " << static_cast<uint32_t>(hasDualOutput_)
       << " offsetX: " << static_cast<int32_t>(runInfo_.offsetX)
       << " fixedShiftVal: " << static_cast<uint32_t>(runInfo_.fixedShiftVal)
       << " outBackpropFormat: " << static_cast<uint32_t>(runInfo_.outBackpropFormat)
       << " filterFormat: " << static_cast<uint32_t>(runInfo_.filterFormat)
       << " yFormat: " << static_cast<uint32_t>(runInfo_.yFormat)
       << " offsetX: " << static_cast<uint32_t>(runInfo_.offsetX)
       << " fixedShiftVal: " << static_cast<uint32_t>(runInfo_.fixedShiftVal);
    OP_LOGD(opName_, "runInfo Data: %s", ss.str().c_str());
}

void Conv3DDXV2InnerProductTiling::PrintTilingRunInfo()
{
    std::stringstream ss;
    ss << "enableC04Flag: " << tilingRunInfo_.enableC04Flag
       << " enableFullLoadTiling: " << tilingRunInfo_.enableFullLoadTiling
       << " enableVecTransFlag: " << tilingRunInfo_.enableVecTransFlag
       << " enableSplitKernelFlag: " << tilingRunInfo_.enableSplitKernelFlag
       << " tilingHkWkMode: " << static_cast<uint32_t>(tilingRunInfo_.tilingHkWkMode);
    OP_LOGD(opName_, "TilingRunInfo: %s", ss.str().c_str());
}

void Conv3DDXV2InnerProductTiling::PrintTilingSummary()
{
    PrintRunInfoData();
    PrintTilingRunInfo();
    PrintTilingData();
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2InnerProductTiling, 101);

namespace InnerProductFastPathDetail {

constexpr uint64_t kN0 = 16U;
constexpr uint64_t kL1Safety = 16U * 1024U;
constexpr uint64_t kBlock = 32U;
constexpr uint64_t kL0Align = 512U;
constexpr uint64_t kL0CAlign = 1024U;
constexpr uint64_t kBiasAlign = 64U;
constexpr uint64_t kMmadMax = 4095U;
constexpr uint64_t kVectorRegBytes = 256U;
constexpr uint64_t kConfiguredCoreLimit = 28U;
constexpr uint64_t kWorkspaceAlign = 512U;

struct PolyphasePlatformInfo {
    uint32_t aicoreNum = 0U;
    uint64_t l1Bytes = 0U;
    uint64_t l0ABytes = 0U;
    uint64_t l0BBytes = 0U;
    uint64_t l0CBytes = 0U;
    uint64_t ubBytes = 0U;
    uint64_t btBytes = 0U;
    uint64_t vectorRegBytes = 0U;
};

struct PolyphaseInput {
    uint32_t batch = 0U;
    uint32_t xChannels = 0U;
    uint32_t xD = 0U;
    uint32_t xH = 0U;
    uint32_t xW = 0U;
    uint32_t filterOutChannels = 0U;
    uint32_t filterInChannelsPerGroup = 0U;
    uint32_t kernelD = 0U;
    uint32_t kernelH = 0U;
    uint32_t kernelW = 0U;
    uint32_t yChannels = 0U;
    uint32_t yD = 0U;
    uint32_t yH = 0U;
    uint32_t yW = 0U;
    uint32_t groups = 0U;
    uint32_t strideD = 0U;
    uint32_t strideH = 0U;
    uint32_t strideW = 0U;
    uint32_t padFront = 0U;
    uint32_t padBack = 0U;
    uint32_t padUp = 0U;
    uint32_t padDown = 0U;
    uint32_t padLeft = 0U;
    uint32_t padRight = 0U;
    uint32_t dilationD = 0U;
    uint32_t dilationH = 0U;
    uint32_t dilationW = 0U;
    uint32_t outputPaddingD = 0U;
    uint32_t outputPaddingH = 0U;
    uint32_t outputPaddingW = 0U;
    uint32_t aicoreNum = 0U;
    bool hasBias = false;
    PolyphasePlatformInfo platform{};
};

using PolyphasePlan = Ops::NN::Conv::InnerProductPolyphasePlan;

constexpr uint8_t kPolyphaseAllPhaseB1 = Conv3DInnerProductWTileContract::kAllPhaseB1;
constexpr uint8_t kPolyphaseOnePhaseB1 = Conv3DInnerProductWTileContract::kOnePhaseB1;
constexpr uint8_t kPolyphaseAbiVersion = Conv3DInnerProductWTileContract::kAbiVersion;
constexpr uint8_t kPolyphaseBranchPreserve = Conv3DInnerProductWTileContract::kBranchS2Preserve;
constexpr uint8_t kPolyphaseBranchDenseNzIngress = Conv3DInnerProductWTileContract::kBranchDenseNzIngress;
constexpr uint8_t kPolyphasePostBias = Conv3DInnerProductWTileContract::kPostBias;
constexpr uint64_t kPolyphaseVectorBf16 = kVectorRegBytes / sizeof(uint16_t);

bool Add(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool Add(std::initializer_list<uint64_t> values, uint64_t& out)
{
    out = 0U;
    for (const uint64_t value : values) {
        if (!Add(out, value, out)) {
            return false;
        }
    }
    return true;
}

bool Mul(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0U && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool Mul(std::initializer_list<uint64_t> values, uint64_t& out)
{
    out = 1U;
    for (const uint64_t value : values) {
        if (!Mul(out, value, out)) {
            return false;
        }
    }
    return true;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0U ? 0U : value / divisor + static_cast<uint64_t>(value % divisor != 0U);
}

bool Align(uint64_t value, uint64_t alignment, uint64_t& out)
{
    if (alignment == 0U) {
        return false;
    }
    const uint64_t remainder = value % alignment;
    if (remainder == 0U) {
        out = value;
        return true;
    }
    return Add(value, alignment - remainder, out);
}

uint64_t FloorAlign(uint64_t value, uint64_t alignment)
{
    return alignment == 0U ? 0U : value / alignment * alignment;
}

bool ToU32(uint64_t value, uint32_t& out)
{
    if (value > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool ValidatePlatformInfo(const PolyphasePlatformInfo& platform)
{
    return platform.aicoreNum > 0U && platform.aicoreNum <= kConfiguredCoreLimit &&
           platform.l1Bytes > kL1Safety && platform.l0ABytes >= kL0Align &&
           platform.l0BBytes >= kL0Align && platform.l0CBytes >= kL0CAlign &&
           platform.ubBytes >= kBlock && platform.btBytes >= kBiasAlign &&
           platform.vectorRegBytes == kVectorRegBytes;
}

bool CheckedOutputChannels(uint64_t filterInChannelsPerGroup, uint64_t groups, uint32_t& outputChannels)
{
    uint64_t product = 0U;
    outputChannels = 0U;
    return filterInChannelsPerGroup != 0U && groups != 0U &&
           Mul(filterInChannelsPerGroup, groups, product) && ToU32(product, outputChannels) &&
           outputChannels != 0U;
}

bool CheckedOutputWidth(uint64_t xWidth, uint64_t strideWidth, uint64_t kernelWidth,
                        uint32_t& outputWidth)
{
    uint64_t expanded = 0U;
    outputWidth = 0U;
    return xWidth != 0U && strideWidth != 0U && kernelWidth != 0U &&
           Mul(xWidth - 1U, strideWidth, expanded) && Add(expanded, kernelWidth, expanded) &&
           ToU32(expanded, outputWidth) && outputWidth != 0U;
}

bool ValidateInput(const PolyphaseInput& in)
{
    if (in.batch != 1U || in.xChannels == 0U || in.xD != 1U || in.xH != 1U || in.xW == 0U ||
        in.filterOutChannels == 0U || in.filterInChannelsPerGroup == 0U || in.kernelD != 1U ||
        in.kernelH != 1U || in.kernelW == 0U || in.kernelW > 255U || in.yChannels == 0U ||
        in.yD != 1U || in.yH != 1U || in.yW == 0U || in.groups == 0U || in.aicoreNum == 0U ||
        in.aicoreNum > kConfiguredCoreLimit || in.aicoreNum > in.platform.aicoreNum ||
        in.strideD != 1U || in.strideH != 1U || in.strideW == 0U || in.strideW > 63U ||
        in.padFront != 0U || in.padBack != 0U || in.padUp != 0U || in.padDown != 0U ||
        in.padLeft != 0U || in.padRight != 0U || in.dilationD != 1U || in.dilationH != 1U ||
        in.dilationW != 1U || in.outputPaddingD != 0U || in.outputPaddingH != 0U ||
        in.outputPaddingW != 0U || !ValidatePlatformInfo(in.platform)) {
        return false;
    }
    uint32_t channels = 0U;
    uint32_t width = 0U;
    return in.xChannels == in.filterOutChannels && in.xChannels % in.groups == 0U &&
           CheckedOutputChannels(in.filterInChannelsPerGroup, in.groups, channels) &&
           channels == in.yChannels &&
           CheckedOutputWidth(in.xW, in.strideW, in.kernelW, width) && width == in.yW;
}

bool IsPolyphaseContract(const PolyphaseInput& in)
{
    if (in.batch != 1U || in.kernelW <= 1U || in.strideW < 2U || in.strideW > 5U ||
        in.kernelW % in.strideW != 0U || in.groups == 0U || in.yChannels == 0U) {
        return false;
    }
    const bool denseBias = in.hasBias && in.groups == 1U;
    const bool depthwiseNoBias = !in.hasBias && in.groups == in.xChannels &&
                                 in.groups == in.yChannels;
    if (!denseBias && !depthwiseNoBias) {
        return false;
    }
    const uint64_t q = in.kernelW / in.strideW;
    uint64_t j = 0U;
    uint64_t expectedWidth = 0U;
    return q != 0U && Add(in.xW, q - 1U, j) && Mul(j, in.strideW, expectedWidth) &&
           expectedWidth == in.yW;
}

bool IsDenseNzIngressVfShape(const PolyphaseInput& in)
{
    const uint64_t q = in.strideW == 0U ? 0U : in.kernelW / in.strideW;
    return in.hasBias && in.groups == 1U && (in.strideW == 2U || in.strideW == 3U) && q == 2U &&
           in.xChannels % kN0 == 0U && in.xChannels <= 384U;
}

bool PolyphaseAiv0Bytes(uint64_t stride, uint64_t mAlign, bool postBias,
                        bool sharedBiasScratch, uint64_t ubBytes, uint64_t& bytes)
{
    bytes = 0U;
    uint64_t slotElements = 0U;
    uint64_t rowStride = 0U;
    uint64_t rowAlign = 0U;
    uint64_t indexElements = 0U;
    uint64_t bankElements = 0U;
    uint64_t byteCount = 0U;
    if (!Mul(kN0, mAlign, slotElements) || !Mul(stride, mAlign, rowStride)) {
        return false;
    }
    if (sharedBiasScratch && stride == 2U) {
        rowAlign = rowStride;
    } else if (!Align(rowStride, kPolyphaseVectorBf16, rowAlign)) {
        return false;
    }
    indexElements = stride == 2U ? 0U : rowAlign;
    if (postBias) {
        uint64_t sourceBytes = 0U;
        uint64_t castBytes = 0U;
        uint64_t transformBytes = 0U;
        uint64_t indexBytes = 0U;
        if (!Mul({stride, slotElements, sizeof(float)}, sourceBytes) ||
            !Mul({kN0, rowAlign, sizeof(uint16_t)}, transformBytes)) {
            return false;
        }
        if (!sharedBiasScratch) {
            uint64_t indexBothBytes = 0U;
            if (!Mul({stride, slotElements, sizeof(uint16_t)}, castBytes) ||
                !Mul(indexElements, sizeof(uint16_t), indexBytes) ||
                !Add({sourceBytes, castBytes, transformBytes}, bankElements) ||
                !Align(bankElements, kBlock, bankElements) || !Mul(bankElements, 2U, byteCount) ||
                !Mul(indexBytes, 2U, indexBothBytes) || !Add(byteCount, indexBothBytes, byteCount)) {
                return false;
            }
        } else {
            uint64_t scratchBytes = 0U;
            uint64_t indexScratchElements = 0U;
            if (!Align(rowAlign, 64U, indexScratchElements) ||
                !Mul(indexScratchElements, sizeof(uint32_t), indexBytes) ||
                !Add({sourceBytes, transformBytes}, bankElements) ||
                !Align(bankElements, kBlock, bankElements) || !Mul(bankElements, 2U, byteCount) ||
                !Add(kBiasAlign, indexBytes, scratchBytes) ||
                !Align(scratchBytes, kBlock, scratchBytes) || !Add(byteCount, scratchBytes, byteCount)) {
                return false;
            }
        }
    } else {
        if (!Mul(stride, slotElements, bankElements) || !Mul(kN0, rowAlign, rowStride) ||
            !Add({bankElements, rowStride, indexElements}, bankElements) ||
            !Mul({bankElements, sizeof(uint16_t), 2U}, byteCount)) {
            return false;
        }
    }
    if (byteCount > ubBytes) {
        return false;
    }
    bytes = byteCount;
    return true;
}

bool SolvePolyphasePlan(const PolyphaseInput& in, uint32_t cores, PolyphasePlan& plan)
{
    plan = {};
    const bool depthwise = !in.hasBias && in.groups == in.xChannels &&
                           in.groups == in.yChannels;
    const uint64_t stride = in.strideW;
    const uint64_t q = in.kernelW / stride;
    uint64_t j = 0U;
    uint64_t alignedCout = 0U;
    uint64_t kCompact = 0U;
    uint64_t phaseB1Bytes = 0U;
    uint64_t aiv1Bytes = 0U;
    uint64_t nDim = 0U;
    uint64_t biasRaw = 0U;
    uint64_t biasBytes = 0U;
    uint64_t qBlock = 0U;
    if (!Add(in.xW, q - 1U, j) || !Mul(q, kN0, qBlock) ||
        !Align(depthwise ? kN0 : in.xChannels, kN0, alignedCout) ||
        !Mul(alignedCout, q, kCompact) ||
        !Mul({kN0, kCompact, sizeof(uint16_t)}, phaseB1Bytes) ||
        !Add({phaseB1Bytes, phaseB1Bytes, kVectorRegBytes}, aiv1Bytes) ||
        !Mul(in.hasBias ? kN0 : 0U, sizeof(float), biasRaw) ||
        !Align(biasRaw, kBiasAlign, biasBytes) || q == 0U || qBlock == 0U || kCompact == 0U ||
        kCompact > kMmadMax || kCompact > std::numeric_limits<uint16_t>::max() ||
        alignedCout / kN0 > std::numeric_limits<uint8_t>::max() ||
        aiv1Bytes > in.platform.ubBytes || biasBytes > in.platform.btBytes) {
        return false;
    }
    nDim = CeilDiv(depthwise ? in.groups : in.yChannels, kN0);
    if (nDim == 0U) {
        return false;
    }

    bool found = false;
    std::array<uint64_t, 12> bestScore{};
    constexpr std::array<uint64_t, 16> kBaseMCandidates = {
        256U, 240U, 224U, 208U, 192U, 176U, 160U, 144U,
        128U, 112U, 96U, 80U, 64U, 48U, 32U, 16U};
    constexpr std::array<uint8_t, 2> kModes = {kPolyphaseAllPhaseB1, kPolyphaseOnePhaseB1};
    for (const uint8_t mode : kModes) {
        uint64_t residentB1Bytes = 0U;
        const uint64_t b1Banks = mode == kPolyphaseAllPhaseB1 ? stride : 1U;
        if (!Mul({2U, phaseB1Bytes, b1Banks}, residentB1Bytes)) {
            continue;
        }
        for (const uint64_t baseM : kBaseMCandidates) {
            uint64_t denomA = 0U;
            uint64_t denomB = 0U;
            if (!Mul({2U, baseM, sizeof(uint16_t)}, denomA) ||
                !Mul({2U, kN0, sizeof(uint16_t)}, denomB) || denomA == 0U || denomB == 0U) {
                continue;
            }
            const uint64_t maxBaseKByA = FloorAlign(in.platform.l0ABytes / denomA, qBlock);
            const uint64_t maxBaseKByB = FloorAlign(in.platform.l0BBytes / denomB, qBlock);
            const uint64_t maxBaseK = std::min({kCompact, maxBaseKByA, maxBaseKByB, kMmadMax});
            if (maxBaseK < qBlock) {
                continue;
            }
            for (uint64_t baseK = qBlock; baseK <= maxBaseK; baseK += qBlock) {
                uint64_t l0aRaw = 0U;
                uint64_t l0bRaw = 0U;
                uint64_t l0aBytes = 0U;
                uint64_t l0bBytes = 0U;
                uint64_t l0cRaw = 0U;
                uint64_t l0cBytes = 0U;
                if (!Mul({baseM, baseK, sizeof(uint16_t)}, l0aRaw) ||
                    !Mul({kN0, baseK, sizeof(uint16_t)}, l0bRaw) ||
                    !Mul({baseM, kN0, sizeof(float)}, l0cRaw) ||
                    !Align(l0aRaw, kL0Align, l0aBytes) || !Align(l0bRaw, kL0Align, l0bBytes) ||
                    !Align(l0cRaw, kL0CAlign, l0cBytes) || !Mul(l0aBytes, 2U, l0aBytes) ||
                    !Mul(l0bBytes, 2U, l0bBytes) || l0aBytes > in.platform.l0ABytes ||
                    l0bBytes > in.platform.l0BBytes || l0cBytes > in.platform.l0CBytes) {
                    continue;
                }
                uint64_t maxStripe = 0U;
                if (!Align(j, baseM, maxStripe)) {
                    continue;
                }
                for (uint64_t stripe = baseM; stripe <= maxStripe; stripe += baseM) {
                    uint64_t stripeAlign = 0U;
                    uint64_t a1W = 0U;
                    uint64_t a1Raw = 0U;
                    uint64_t a1Bytes = 0U;
                    uint64_t l1Bytes = 0U;
                    uint64_t outputM = 0U;
                    uint64_t aiv0Bytes = 0U;
                    if (!Align(stripe, kN0, stripeAlign) || !Add(stripeAlign, q - 1U, a1W) ||
                        !Mul({alignedCout, a1W, sizeof(uint16_t)}, a1Raw) ||
                        !Align(a1Raw, kBlock, a1Bytes) ||
                        !Add({a1Bytes, residentB1Bytes, biasBytes, kL1Safety}, l1Bytes) ||
                        !Mul(1U, mode == kPolyphaseAllPhaseB1 ? baseM : stripeAlign, outputM) ||
                        !PolyphaseAiv0Bytes(stride, outputM, in.hasBias,
                                             IsDenseNzIngressVfShape(in), in.platform.ubBytes, aiv0Bytes) ||
                        a1W > std::numeric_limits<uint16_t>::max() || l1Bytes > in.platform.l1Bytes) {
                        continue;
                    }
                    uint64_t rowAlign = 0U;
                    uint64_t rowStride = 0U;
                    uint64_t maxGatherIndex = 0U;
                    if (!Mul(stride, outputM, rowStride) ||
                        !Align(rowStride, kPolyphaseVectorBf16, rowAlign) ||
                        !Mul(stride, kN0, maxGatherIndex) || !Mul(maxGatherIndex, outputM, maxGatherIndex) ||
                        (!IsDenseNzIngressVfShape(in) &&
                         (rowAlign > std::numeric_limits<uint16_t>::max() ||
                          maxGatherIndex > std::numeric_limits<uint16_t>::max())) ||
                        (IsDenseNzIngressVfShape(in) &&
                         maxGatherIndex > std::numeric_limits<uint32_t>::max())) {
                        continue;
                    }
                    const uint64_t mDim = CeilDiv(j, stripe);
                    uint64_t workItems = 0U;
                    if (!Mul(nDim, mDim, workItems) || workItems == 0U ||
                        workItems > std::numeric_limits<uint32_t>::max()) {
                        continue;
                    }
                    const uint64_t usedCoreNum = std::min<uint64_t>(workItems, cores);
                    if (usedCoreNum == 0U) {
                        continue;
                    }
                    const uint64_t waves = CeilDiv(workItems, cores);
                    uint64_t waveSlots = 0U;
                    uint64_t underfill = 0U;
                    if (!Mul(waves, cores, waveSlots) || waveSlots < workItems) {
                        continue;
                    }
                    underfill = waveSlots - workItems;
                    uint64_t filterFactor = 0U;
                    uint64_t filterTransformBytes = 0U;
                    if (!Mul(depthwise ? kN0 : in.xChannels, q, filterFactor) ||
                        !Mul({workItems, stride, filterFactor, sizeof(uint16_t)}, filterTransformBytes)) {
                        continue;
                    }
                    uint64_t aBytes = 0U;
                    uint64_t overlapBytes = 0U;
                    if (!Mul({workItems, alignedCout, stripe + q - 1U, sizeof(uint16_t)}, aBytes) ||
                        !Mul({workItems, alignedCout, q - 1U, sizeof(uint16_t)}, overlapBytes)) {
                        continue;
                    }
                    const uint64_t nTail = nDim * kN0 - (depthwise ? in.groups : in.yChannels);
                    const uint64_t jTail = mDim * stripe - j;
                    const uint64_t kSteps = CeilDiv(kCompact, baseK);
                    uint64_t innerTiles = 0U;
                    uint64_t innerOps = 0U;
                    uint64_t trafficOps = 0U;
                    if (!Mul(workItems, CeilDiv(stripe, baseM), innerTiles) ||
                        !Mul({innerTiles, stride, kSteps}, innerOps) ||
                        !Mul(innerTiles, stride, trafficOps)) {
                        continue;
                    }
                    const std::array<uint64_t, 12> score = depthwise
                        ? std::array<uint64_t, 12>{
                              waves, underfill, innerOps, trafficOps, filterTransformBytes,
                              aBytes, overlapBytes, nTail, jTail,
                              static_cast<uint64_t>(mode == kPolyphaseOnePhaseB1),
                              std::numeric_limits<uint64_t>::max() - baseK,
                              std::numeric_limits<uint64_t>::max() - baseM}
                        : std::array<uint64_t, 12>{
                              waves, underfill, filterTransformBytes, aBytes, overlapBytes,
                              nTail, jTail, innerOps, trafficOps,
                              static_cast<uint64_t>(mode == kPolyphaseOnePhaseB1),
                              std::numeric_limits<uint64_t>::max() - baseK,
                              std::numeric_limits<uint64_t>::max() - baseM};
                    if (!found || score < bestScore) {
                        found = true;
                        bestScore = score;
                        plan.baseM = baseM;
                        plan.baseK = baseK;
                        plan.singleCoreM = stripe;
                        plan.nDim = nDim;
                        plan.mDim = mDim;
                        plan.workItems = workItems;
                        plan.usedCoreNum = usedCoreNum;
                        plan.kCompact = kCompact;
                        plan.residencyMode = mode;
                        plan.depthwise = depthwise;
                    }
                }
            }
        }
    }
    return found;
}

bool BuildInput(const Ops::NN::Conv::Conv3dBpInputV2RunInfo& runInfo, bool hasBias,
                const PolyphasePlatformInfo& platform, PolyphaseInput& in)
{
    in = {};
    if (runInfo.batch_n <= 0 || runInfo.groups <= 0 || runInfo.dedx_cin <= 0 ||
        runInfo.dedy_cout <= 0 || runInfo.dedx_cin % runInfo.groups != 0 ||
        runInfo.dedy_cout % runInfo.groups != 0 || runInfo.dedx_d <= 0 || runInfo.dedx_h <= 0 ||
        runInfo.dedx_w <= 0 || runInfo.dedy_d <= 0 || runInfo.dedy_h <= 0 || runInfo.dedy_w <= 0 ||
        runInfo.kernel_d <= 0 || runInfo.kernel_h <= 0 || runInfo.kernel_w <= 0 ||
        runInfo.stride_d <= 0 || runInfo.stride_h <= 0 || runInfo.stride_w <= 0 ||
        runInfo.dilation_d <= 0 || runInfo.dilation_h <= 0 || runInfo.dilation_w <= 0 ||
        runInfo.pad_h != 0 || runInfo.pad_t != 0) {
        return false;
    }
    in.batch = static_cast<uint32_t>(runInfo.batch_n);
    // SetRunInfoToV2 names transpose's input tensor dedy and output tensor
    // dedx.  The direct Round6 input uses x=dedy and y=dedx.
    in.xChannels = static_cast<uint32_t>(runInfo.dedy_cout);
    in.xD = static_cast<uint32_t>(runInfo.dedy_d);
    in.xH = static_cast<uint32_t>(runInfo.dedy_h);
    in.xW = static_cast<uint32_t>(runInfo.dedy_w);
    in.filterOutChannels = in.xChannels;
    in.filterInChannelsPerGroup = static_cast<uint32_t>(runInfo.dedx_cin / runInfo.groups);
    in.kernelD = static_cast<uint32_t>(runInfo.kernel_d);
    in.kernelH = static_cast<uint32_t>(runInfo.kernel_h);
    in.kernelW = static_cast<uint32_t>(runInfo.kernel_w);
    in.yChannels = static_cast<uint32_t>(runInfo.dedx_cin);
    in.yD = static_cast<uint32_t>(runInfo.dedx_d);
    in.yH = static_cast<uint32_t>(runInfo.dedx_h);
    in.yW = static_cast<uint32_t>(runInfo.dedx_w);
    in.groups = static_cast<uint32_t>(runInfo.groups);
    in.strideD = static_cast<uint32_t>(runInfo.stride_d);
    in.strideH = static_cast<uint32_t>(runInfo.stride_h);
    in.strideW = static_cast<uint32_t>(runInfo.stride_w);
    in.padFront = 0U;
    in.padBack = 0U;
    in.padUp = static_cast<uint32_t>(runInfo.pad_u);
    in.padDown = static_cast<uint32_t>(runInfo.pad_d);
    in.padLeft = static_cast<uint32_t>(runInfo.pad_l);
    in.padRight = static_cast<uint32_t>(runInfo.pad_r);
    in.dilationD = static_cast<uint32_t>(runInfo.dilation_d);
    in.dilationH = static_cast<uint32_t>(runInfo.dilation_h);
    in.dilationW = static_cast<uint32_t>(runInfo.dilation_w);
    in.aicoreNum = platform.aicoreNum;
    in.hasBias = hasBias;
    in.platform = platform;
    return true;
}

bool BuildPlatform(const Ops::NN::Conv::Conv3DBackpropV2CompileInfo* compileInfo,
                   const Ops::NN::Conv::PlatformInfo& native, int32_t coreNum,
                   PolyphasePlatformInfo& platform)
{
    platform = {};
    if (compileInfo == nullptr || coreNum <= 0) {
        return false;
    }
    platform.aicoreNum = static_cast<uint32_t>(std::min<int32_t>(coreNum, static_cast<int32_t>(kConfiguredCoreLimit)));
    platform.l1Bytes = native.l1_size;
    platform.l0ABytes = native.l0_ab_size;
    platform.l0BBytes = native.l0_ab_size;
    platform.l0CBytes = native.l0_c_size;
    platform.ubBytes = native.ub_size;
    platform.btBytes = compileInfo->bt_size;
    platform.vectorRegBytes = kVectorRegBytes;
    return ValidatePlatformInfo(platform);
}

bool ApplyPolyphase(const PolyphaseInput& in, const PolyphasePlan& plan,
                    optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    uint32_t used = 0U;
    uint32_t mDim = 0U;
    uint32_t nDim = 0U;
    uint32_t baseM = 0U;
    uint32_t baseK = 0U;
    if (!ToU32(plan.usedCoreNum, used) || !ToU32(plan.mDim, mDim) ||
        !ToU32(plan.nDim, nDim) || !ToU32(plan.baseM, baseM) || !ToU32(plan.baseK, baseK) ||
        used == 0U || mDim == 0U || nDim == 0U || baseM == 0U || baseK == 0U) {
        return false;
    }
    const uint32_t q = static_cast<uint32_t>(in.kernelW / in.strideW);
    const uint32_t cinG = in.yChannels / in.groups;
    const uint32_t coutG = in.xChannels / in.groups;
    const uint64_t kSegment = CeilDiv(plan.kCompact, plan.baseK);
    const uint64_t kSegmentTail = plan.kCompact - (kSegment - 1U) * plan.baseK;
    if (kSegment == 0U || kSegmentTail == 0U || plan.kCompact == 0U) {
        return false;
    }

    dxt.set_batchDim(1U);
    dxt.set_groupDim(1U);
    dxt.set_mDim(mDim);
    dxt.set_kDim(1U);
    dxt.set_nDim(nDim);
    dxt.set_dDim(1U);
    dxt.set_coreNum(used);
    dxt.set_al0Pbuffer(2U);
    dxt.set_bl0Pbuffer(2U);
    dxt.set_cl0Pbuffer(1U);
    dxt.set_al1Pbuffer(1U);
    dxt.set_bl1Pbuffer(2U);
    dxt.set_iterateOrder(1U);
    dxt.set_c0(16U);
    dxt.set_c0BitsA(4U);
    dxt.set_c0BitsB(4U);
    dxt.set_enlarge(plan.depthwise ? 16U : 1U);
    dxt.set_hf32Flag(0U);
    dxt.set_initOutputFlag(0U);
    dxt.set_isBiasFullLoad(in.hasBias ? 1U : 0U);
    dxt.set_enableVecTrans(1U);
    dxt.set_enableFullLoad(plan.residencyMode);
    dxt.set_quantMode0(0U);
    dxt.set_quantMode1(0U);
    dxt.set_batch(in.batch);
    dxt.set_cin(in.yChannels);
    dxt.set_cout(in.xChannels);
    dxt.set_cinG(cinG);
    dxt.set_coutG(coutG);
    dxt.set_cin1(static_cast<uint32_t>(CeilDiv(in.yChannels, kN0)));
    dxt.set_cout1(static_cast<uint32_t>(CeilDiv(in.xChannels, kN0)));
    dxt.set_cin1G(static_cast<uint32_t>(CeilDiv(cinG, kN0)));
    dxt.set_cout1G(static_cast<uint32_t>(CeilDiv(coutG, kN0)));
    dxt.set_dout(1U);
    dxt.set_ho(1U);
    dxt.set_wo(in.xW);
    dxt.set_di(1U);
    dxt.set_hi(1U);
    dxt.set_wi(in.yW);
    dxt.set_dk(1U);
    dxt.set_hk(1U);
    dxt.set_wk(in.kernelW);
    dxt.set_group(in.groups);
    dxt.set_oriGroup(in.groups);
    dxt.set_strideD(1U);
    dxt.set_strideH(1U);
    dxt.set_strideW(in.strideW);
    dxt.set_padFront(0U);
    dxt.set_padBack(0U);
    dxt.set_padUp(0U);
    dxt.set_padDown(0U);
    dxt.set_padLeft(0U);
    dxt.set_padRight(0U);
    dxt.set_backpropPadTail(0);
    dxt.set_backpropPadUp(0);
    dxt.set_backpropPadDown(0);
    // The native backprop-padding ABI carries the effective kernel halo, not
    // the compact phase count.  Keep this at Kw-1 to match the frozen
    // Populate() prefix; kwDilation below is the separate compact-q field.
    dxt.set_backpropPadLeft(static_cast<int32_t>(in.kernelW - 1U));
    dxt.set_backpropPadRight(static_cast<int32_t>(in.kernelW - 1U));
    dxt.set_dilationD(1U);
    dxt.set_dilationH(1U);
    dxt.set_dilationW(1U);
    dxt.set_singleCoreGroup(plan.depthwise ? 16U : 1U);
    dxt.set_singleCoreCout(plan.depthwise ? 16U : in.xChannels);
    dxt.set_singleCoreCin(16U);
    dxt.set_singleCoreDin(1U);
    dxt.set_baseM(baseM);
    dxt.set_baseK(baseK);
    dxt.set_baseN(16U);
    dxt.set_stepKa(q);
    dxt.set_stepKb(in.strideW);
    dxt.set_singleIterateDk(1U);
    dxt.set_singleCoreBatch(1U);
    dxt.set_singleCoreM(plan.singleCoreM);
    dxt.set_enRelu0(0U);
    dxt.set_enRelu1(0U);
    dxt.set_kSegment(kSegment);
    dxt.set_kSegmentTail(kSegmentTail);
    dxt.set_kValueSegment(plan.kCompact);
    dxt.set_enableSplitK(false);
    dxt.set_useUbAccumForSplitK(false);
    dxt.set_offsetX(0);
    dxt.set_kSCoutFullLoad(0U);
    dxt.set_kSUseWorkSpace(0U);
    dxt.set_khDilation(1U);
    dxt.set_kwDilation(q);
    dxt.set_hoExpand(1U);
    dxt.set_woExpand(in.xW);
    dxt.set_dkHkWk(q);
    dxt.set_hkWk(q);
    dxt.set_fixedShiftVal(0U);

    uint8_t reserved[8] = {};
    reserved[0] = kPolyphaseAbiVersion;
    reserved[1] = IsDenseNzIngressVfShape(in) ? kPolyphaseBranchDenseNzIngress : kPolyphaseBranchPreserve;
    reserved[2] = 2U;
    reserved[3] = in.hasBias ? kPolyphasePostBias : 0U;
    dxt.set_reserved(reserved);
    return true;
}

bool BuildPlannerInput(const Ops::NN::Conv::Conv3dBpInputV2RunInfo& runInfo,
                       bool hasBias, const PolyphasePlatformInfo& platform,
                       PolyphaseInput& input)
{
    return BuildInput(runInfo, hasBias, platform, input) && ValidateInput(input) &&
           IsPolyphaseContract(input);
}

} // namespace InnerProductFastPathDetail


bool Conv3DDXV2InnerProductTiling::HasSupportedOneDimContract() const
{
    const auto* xDesc = context_->GetInputDesc(TRANSPOSE_X_INDEX);
    const auto* filterDesc = context_->GetInputDesc(TRANSPOSE_FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr) {
        return false;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType filterDtype = filterDesc->GetDataType();
    const ge::DataType yDtype = yDesc->GetDataType();
    const bool isFp32 = xDtype == ge::DT_FLOAT;
    const bool isFp16 = xDtype == ge::DT_FLOAT16;
    const bool isBf16 = xDtype == ge::DT_BF16;
    const bool isHiFloat8 = xDtype == ge::DT_HIFLOAT8;
    const bool isFloat8E4M3 = xDtype == ge::DT_FLOAT8_E4M3FN;
    if (xDtype != filterDtype || xDtype != yDtype ||
        !(isFp32 || isFp16 || isBf16 || isHiFloat8 || isFloat8E4M3)) {
        return false;
    }

    // 本模板没有切换 Cube HF32 模式，开启 HF32 的 FP32 用例继续交给通用模板处理。
    if (isFp32 && runInfo_.hf32_flag) {
        return false;
    }

    const bool isNcdhwIo = runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW;
    const bool isNdhwcIo = runInfo_.outBackpropFormat == ge::FORMAT_NDHWC && runInfo_.yFormat == ge::FORMAT_NDHWC;
    const bool isSupportedFilterFormat = runInfo_.filterFormat == ge::FORMAT_NCDHW ||
                                         runInfo_.filterFormat == ge::FORMAT_NDHWC ||
                                         runInfo_.filterFormat == ge::FORMAT_DHWCN;
    if ((!isNcdhwIo && !isNdhwcIo) || !isSupportedFilterFormat) {
        return false;
    }

    // 当前 Ascend 950 二进制只为 8 bit 浮点提供 NCDHW 组合，禁止选择未生成的格式实例。
    if ((isHiFloat8 || isFloat8E4M3) && (!isNcdhwIo || runInfo_.filterFormat != ge::FORMAT_NCDHW)) {
        return false;
    }
    if (isNdhwcIo && runInfo_.groups != 1) {
        return false;
    }
    if (runInfo_.quantMode0 != static_cast<uint8_t>(QuantMode::NO_QUANT) ||
        runInfo_.quantMode1 != static_cast<uint8_t>(QuantMode::NO_QUANT) || runInfo_.offsetX != 0) {
        return false;
    }
    return HasLegacyContract() || HasDenseFullKBiasContract();
}

bool Conv3DDXV2InnerProductTiling::HasLegacyContract() const
{
    // 既有分支只处理 group/no-bias 小通道场景，其准入范围保持不变。
    if (hasBiasFlag_) {
        return false;
    }
    if (runInfo_.batch_n <= 0 || runInfo_.groups <= 0 || runInfo_.real_g != runInfo_.groups ||
        runInfo_.enlarge != 1 || groupConvMode_ != TILING_GROUP_MODE_ORIGIN) {
        return false;
    }
    if (runInfo_.dedx_d != 1 || runInfo_.dedx_h != 1 || runInfo_.dedy_d != 1 || runInfo_.dedy_h != 1 ||
        runInfo_.kernel_d != 1 || runInfo_.kernel_h != 1 || runInfo_.stride_d != 1 || runInfo_.stride_h != 1 ||
        runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.pad_h != 0 || runInfo_.pad_t != 0 ||
        runInfo_.pad_u != 0 || runInfo_.pad_d != 0) {
        return false;
    }
    if (runInfo_.dedx_w <= 0 || runInfo_.dedy_w <= 0 || runInfo_.kernel_w <= 1 || runInfo_.stride_w <= 0 ||
        runInfo_.dilation_w <= 0 || runInfo_.dedx_cin_g <= 0 || runInfo_.dedy_cout_g <= 0 ||
        runInfo_.dedx_cin_g > static_cast<int32_t>(N0) || runInfo_.dedy_cout_g > blockSize_) {
        return false;
    }
    if (blockSize_ != 8 && blockSize_ != 16 && blockSize_ != 32) {
        return false;
    }
    if (runInfo_.kernel_w > static_cast<int32_t>(UINT8_MAX_VALUE) ||
        runInfo_.dilation_w > static_cast<int32_t>(UINT8_MAX_VALUE) ||
        runInfo_.stride_w > static_cast<int32_t>(UINT16_MAX_VALUE) ||
        runInfo_.dedy_w > static_cast<int32_t>(UINT16_MAX_VALUE)) {
        return false;
    }

    const int64_t effectiveW = static_cast<int64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1;
    const int64_t expectedWi = static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + effectiveW -
                               runInfo_.pad_l - runInfo_.pad_r;
    return expectedWi == runInfo_.dedx_w;
}

bool Conv3DDXV2InnerProductTiling::HasDenseFullKBiasContract() const
{
    // 新分支严格限定为 BF16、NCDHW、group=1、FP32 bias 的一维反卷积，其他组合回退原模板链。
    const auto* xDesc = context_->GetInputDesc(TRANSPOSE_X_INDEX);
    const auto* filterDesc = context_->GetInputDesc(TRANSPOSE_FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    const auto* biasDesc = context_->GetOptionalInputDesc(BAIS_INDEX);
    if (!hasBiasFlag_ || xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr || biasDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_BF16 || filterDesc->GetDataType() != ge::DT_BF16 ||
        yDesc->GetDataType() != ge::DT_BF16 || biasDesc->GetDataType() != ge::DT_FLOAT ||
        runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
        runInfo_.yFormat != ge::FORMAT_NCDHW) {
        return false;
    }
    if (runInfo_.batch_n <= 0 || runInfo_.groups != 1 || runInfo_.real_g != 1 || runInfo_.enlarge != 1 ||
        groupConvMode_ != TILING_GROUP_MODE_ORIGIN || runInfo_.dedx_cin_g != runInfo_.dedx_cin ||
        runInfo_.dedy_cout_g != runInfo_.dedy_cout) {
        return false;
    }
    if (runInfo_.dedx_d != 1 || runInfo_.dedx_h != 1 || runInfo_.dedy_d != 1 || runInfo_.dedy_h != 1 ||
        runInfo_.kernel_d != 1 || runInfo_.kernel_h != 1 || runInfo_.stride_d != 1 || runInfo_.stride_h != 1 ||
        runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1 || runInfo_.pad_h != 0 ||
        runInfo_.pad_t != 0 || runInfo_.pad_u != 0 || runInfo_.pad_d != 0 || runInfo_.pad_l != 0 ||
        runInfo_.pad_r != 0) {
        return false;
    }
    if (runInfo_.dedx_w <= 0 || runInfo_.dedy_w <= 0 || runInfo_.kernel_w <= 1 ||
        runInfo_.kernel_w > static_cast<int32_t>(UINT8_MAX_VALUE) || runInfo_.stride_w <= 0 ||
        runInfo_.stride_w > static_cast<int32_t>(UINT16_MAX_VALUE) || runInfo_.dedx_cin <= 0 ||
        runInfo_.dedy_cout <= 0 || blockSize_ != 16) {
        return false;
    }

    const auto* biasShape = context_->GetOptionalInputShape(BAIS_INDEX);
    if (biasShape == nullptr || biasShape->GetStorageShape().GetShapeSize() != runInfo_.dedx_cin) {
        return false;
    }
    const int64_t expectedWi = static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + runInfo_.kernel_w;
    return expectedWi == runInfo_.dedx_w;
}

bool Conv3DDXV2InnerProductTiling::SolveDenseFullKPlan(InnerProductDenseFullKPlan& plan) const
{
    plan = {};
    // The embedded branch must make the core limit part of the search domain.
    // Applying the cap only while serializing would allow the search to select
    // a different wave/tail shape than the launched tiling.
    const uint64_t fastCoreNum =
        std::min<uint64_t>(static_cast<uint64_t>(std::max(coreNum_, 1)), InnerProductFastPathDetail::kConfiguredCoreLimit);
    if (fastCoreNum == 0U) {
        return false;
    }
    const uint64_t cin = static_cast<uint64_t>(runInfo_.dedx_cin);
    const uint64_t cout = static_cast<uint64_t>(runInfo_.dedy_cout);
    const uint64_t outputW = static_cast<uint64_t>(runInfo_.dedx_w);
    const uint64_t kernelW = static_cast<uint64_t>(runInfo_.kernel_w);
    uint64_t fullCout = 0;
    uint64_t fullK = 0;
    uint64_t maxOutputW = 0;
    if (!InnerProductFastPathDetail::Align(cout, N0, fullCout) ||
        !InnerProductFastPathDetail::Mul(fullCout, kernelW, fullK) ||
        !InnerProductFastPathDetail::Align(outputW, M0, maxOutputW)) {
        return false;
    }
    // K 维由完整 Cout 与 Wk 展平得到；FullK 全程不再切分，避免 split-K workspace 和二次归并。
    if (fullK == 0 || fullK > MMAD_FIELD_MAX || fullCout / N0 > UINT8_MAX_VALUE) {
        return false;
    }

    uint64_t maxInputC = 0;
    if (!InnerProductFastPathDetail::Align(cin, N0, maxInputC)) {
        return false;
    }
    const uint64_t maxM = std::min(MAX_BASE_M, maxOutputW);
    const uint64_t maxN = std::min(MAX_BASE_N, maxInputC);
    bool found = false;
    std::array<uint64_t, 7> bestScore{};
    // 在 L1/L0/BT 和 MMAD 字段约束内枚举 N、M、Wtile，优先减少波次和核间尾块浪费。
    for (uint64_t baseN = N0; baseN <= maxN; baseN += N0) {
        uint64_t kernelBaseN = 0;
        if (!InnerProductFastPathDetail::Mul(kernelW, baseN, kernelBaseN) || kernelBaseN > UINT16_MAX_VALUE) {
            break;
        }
        const uint64_t nCnt = FastPathCeilDiv(cin, baseN);
        uint64_t b1RawBytes = 0;
        uint64_t b1Bytes = 0;
        uint64_t l0bRawBytes = 0;
        uint64_t l0bBytes = 0;
        uint64_t biasRawBytes = 0;
        uint64_t biasL1Bytes = 0;
        if (!InnerProductFastPathDetail::Mul({fullK, baseN, dtypeByteL0b_}, b1RawBytes) ||
            !InnerProductFastPathDetail::Align(b1RawBytes, BLOCK_BYTES, b1Bytes) ||
            !InnerProductFastPathDetail::Mul({fullK, baseN, dtypeByteL0b_}, l0bRawBytes) ||
            !InnerProductFastPathDetail::Align(l0bRawBytes, L0_AB_ALIGN_BYTES, l0bBytes) ||
            !InnerProductFastPathDetail::Mul(baseN, sizeof(float), biasRawBytes) ||
            !InnerProductFastPathDetail::Align(biasRawBytes, BIAS_L1_ALIGN_BYTES, biasL1Bytes)) {
            continue;
        }
        if (l0bBytes > platformInfo_.l0_ab_size || biasL1Bytes > BT_BUFFER_BYTES) {
            continue;
        }
        for (uint64_t baseM = M0; baseM <= maxM; baseM += M0) {
            uint64_t l0aRawBytes = 0;
            uint64_t l0aBytes = 0;
            uint64_t l0cRawBytes = 0;
            uint64_t l0cBankBytes = 0;
            uint64_t doubleL0cBytes = 0;
            if (!InnerProductFastPathDetail::Mul({baseM, fullK, dtypeByteL0a_}, l0aRawBytes) ||
                !InnerProductFastPathDetail::Align(l0aRawBytes, L0_AB_ALIGN_BYTES, l0aBytes) ||
                !InnerProductFastPathDetail::Mul({baseM, baseN, sizeof(float)}, l0cRawBytes) ||
                !InnerProductFastPathDetail::Align(l0cRawBytes, L0_C_ALIGN_BYTES, l0cBankBytes) ||
                !InnerProductFastPathDetail::Mul(2U, l0cBankBytes, doubleL0cBytes)) {
                continue;
            }
            if (baseM > MMAD_FIELD_MAX || baseN > MMAD_FIELD_MAX || l0aBytes > platformInfo_.l0_ab_size ||
                doubleL0cBytes > platformInfo_.l0_c_size) {
                continue;
            }
            uint64_t maxW = 0;
            if (!InnerProductFastPathDetail::Align(outputW, baseM, maxW)) {
                continue;
            }
            for (uint64_t wL1Tile = baseM; wL1Tile <= maxW; wL1Tile += baseM) {
                uint64_t localA1W = 0;
                if (!InnerProductFastPathDetail::Add(wL1Tile, kernelW - 1U, localA1W)) {
                    break;
                }
                if (localA1W > UINT16_MAX_VALUE) {
                    break;
                }
                const uint64_t wCnt = FastPathCeilDiv(outputW, wL1Tile);
                uint64_t workItems = 0;
                if (!InnerProductFastPathDetail::Mul({static_cast<uint64_t>(runInfo_.batch_n), nCnt, wCnt},
                                                     workItems) ||
                    workItems == 0 || workItems > std::numeric_limits<uint32_t>::max()) {
                    continue;
                }
                uint64_t a1RawBytes = 0;
                uint64_t a1Bytes = 0;
                if (!InnerProductFastPathDetail::Mul({localA1W, fullCout, dtypeByteL0a_}, a1RawBytes) ||
                    !InnerProductFastPathDetail::Align(a1RawBytes, BLOCK_BYTES, a1Bytes)) {
                    continue;
                }
                uint8_t a1Pbuffer = 1;
                uint64_t a1B1Bytes = 0;
                uint64_t singleBufferBiasOffset = 0;
                uint64_t singleBufferEnd = 0;
                if (!InnerProductFastPathDetail::Add(a1Bytes, b1Bytes, a1B1Bytes) ||
                    !InnerProductFastPathDetail::Align(a1B1Bytes, BIAS_L1_ALIGN_BYTES, singleBufferBiasOffset) ||
                    !InnerProductFastPathDetail::Add({singleBufferBiasOffset, biasL1Bytes, L1_SAFETY_BYTES},
                                                     singleBufferEnd) ||
                    singleBufferEnd > platformInfo_.l1_size) {
                    continue;
                }
                // 只有任务数超过一波且 L1 容量允许时才启用双 A1，避免无收益的容量占用。
                if (workItems > fastCoreNum) {
                    uint64_t doubleA1Bytes = 0;
                    uint64_t doubleA1B1Bytes = 0;
                    uint64_t doubleBufferBiasOffset = 0;
                    uint64_t doubleBufferEnd = 0;
                    if (InnerProductFastPathDetail::Mul(2U, a1Bytes, doubleA1Bytes) &&
                        InnerProductFastPathDetail::Add(doubleA1Bytes, b1Bytes, doubleA1B1Bytes) &&
                        InnerProductFastPathDetail::Align(doubleA1B1Bytes, BIAS_L1_ALIGN_BYTES,
                                                          doubleBufferBiasOffset) &&
                        InnerProductFastPathDetail::Add(
                            {doubleBufferBiasOffset, biasL1Bytes, L1_SAFETY_BYTES}, doubleBufferEnd) &&
                        doubleBufferEnd <= platformInfo_.l1_size) {
                        a1Pbuffer = static_cast<uint8_t>(A1_BUFFER_COUNT);
                    }
                }

                const uint64_t usedCoreNum = std::min(workItems, fastCoreNum);
                const uint64_t waves = FastPathCeilDiv(workItems, fastCoreNum);
                const uint64_t tailWaste = waves * fastCoreNum - workItems;
                uint64_t innerCount = 0;
                uint64_t a1B1Sum = 0;
                uint64_t repeatedBytes = 0;
                uint64_t volume = 0;
                if (!InnerProductFastPathDetail::Mul(workItems, FastPathCeilDiv(wL1Tile, baseM), innerCount) ||
                    !InnerProductFastPathDetail::Add(a1Bytes, b1Bytes, a1B1Sum) ||
                    !InnerProductFastPathDetail::Mul(workItems, a1B1Sum, repeatedBytes) ||
                    !InnerProductFastPathDetail::Mul(wL1Tile, baseN, volume) ||
                    a1Bytes / BLOCK_BYTES > UINT16_MAX_VALUE || b1Bytes / BLOCK_BYTES > UINT16_MAX_VALUE) {
                    continue;
                }
                const std::array<uint64_t, 7> score = {
                    waves, tailWaste, innerCount, repeatedBytes, static_cast<uint64_t>(2 - a1Pbuffer),
                    std::numeric_limits<uint64_t>::max() - volume, workItems};
                if (!found || score < bestScore) {
                    found = true;
                    bestScore = score;
                    plan.baseM = baseM;
                    plan.baseN = baseN;
                    plan.wL1Tile = wL1Tile;
                    plan.workItems = workItems;
                    plan.usedCoreNum = usedCoreNum;
                    plan.a1Bytes = a1Bytes;
                    plan.b1Bytes = b1Bytes;
                    plan.l0aBytes = l0aBytes;
                    plan.l0bBytes = l0bBytes;
                    plan.l0cBankBytes = l0cBankBytes;
                    plan.biasL1Bytes = biasL1Bytes;
                    plan.a1Pbuffer = a1Pbuffer;
                }
            }
        }
    }
    return found;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::SetDenseFullKTiling(const InnerProductDenseFullKPlan& plan)
{
    // 与既有 1D W-tile 共用 tiling key/ABI，通过 isBiasFullLoad 和资源字段区分 dense FullK 子分支。
    const uint64_t alignedCout = FastPathAlignUp(static_cast<uint64_t>(runInfo_.dedy_cout), N0);
    const uint64_t fullK = alignedCout * static_cast<uint64_t>(runInfo_.kernel_w);

    CoreTilingParams coreParams;
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreM = plan.wL1Tile;
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout);
    coreParams.singleCoreCin = static_cast<uint32_t>(plan.baseN);

    L0TilingParams l0Params;
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_ON;
    l0Params.baseM = static_cast<uint32_t>(plan.baseM);
    l0Params.baseK = static_cast<uint32_t>(fullK);
    l0Params.baseN = static_cast<uint32_t>(plan.baseN);
    l0Params.singleCoreCin = static_cast<uint32_t>(plan.baseN);

    L1TilingParams l1Params;
    l1Params.al1Pbuffer = plan.a1Pbuffer;
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = 1;
    l1Params.stepKb = 1;
    l1Params.iterateOrder = 0;
    l1Params.isBiasFullLoad = 1;

    runInfo_.initOutputFlag = 0;
    tilingRunInfo_.enableVecTransFlag = false;
    tilingRunInfo_.enableFullLoadTiling = false;
    tilingRunInfo_.enableSplitKernelFlag = false;
    tilingRunInfo_.enableSplitK = false;
    tilingRunInfo_.useUbAccumForSplitK = false;
    loadB1Condition_ = ENABLE_1D_W_TILE;
    loadB2Condition_ = REVERSE_ONLY;
    kernelSplitMode_ = NO_SPLIT_KERNEL;
    groupConvMode_ = TILING_GROUP_MODE_ORIGIN;

    coreNum_ = std::min<int32_t>(std::max(coreNum_, 1), static_cast<int32_t>(InnerProductFastPathDetail::kConfiguredCoreLimit));
    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_initOutputFlag(0);
    tilingData_.set_isBiasFullLoad(1);
    if (tilingData_.get_coreNum() != plan.usedCoreNum) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opName_,
            "Enable dense FullK 1D W tile: Wtile=%lu, baseM=%lu, baseN=%lu, fullK=%lu, workItems=%lu, "
            "coreNum=%lu, A1=%lu x %u, B1=%lu, biasL1=%lu, L0A=%lu, L0B=%lu, L0C=%lu x 2",
            plan.wL1Tile, plan.baseM, plan.baseN, fullK, plan.workItems, plan.usedCoreNum, plan.a1Bytes,
            plan.a1Pbuffer, plan.b1Bytes, plan.biasL1Bytes, plan.l0aBytes, plan.l0bBytes, plan.l0cBankBytes);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}




bool Conv3DDXV2InnerProductTiling::BuildOneDimPlan(InnerProductOneDimPlan& plan) const
{
    plan = {};
    // The shared InnerProduct owner is also registered for BPIv2.  Embedded
    // selectors belong exclusively to the existing Conv3DTransposeV2
    // priority-101 adapter; BPIv2 must retain its original knowledge-tiling
    // route and key space.
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2) {
        return false;
    }
    const auto* compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    if (compileInfo == nullptr || compileInfo->npuArch != NpuArch::DAV_3510 || !HasSupportedOneDimContract()) {
        return false;
    }
    if (HasDenseFullKBiasContract()) {
        plan.denseFullK = true;
        return SolveDenseFullKPlan(plan.dense);
    }

    // Keep all products in the capability probe checked.  The normal parser
    // rejects most malformed dimensions, but a selector shadow can be called
    // with a partially populated context; an unchecked intermediate here
    // could wrap and accidentally claim the fast selector.
    uint64_t alignedCin = 0;
    uint64_t alignedCout = 0;
    uint64_t alignedOutputW = 0;
    uint64_t effectiveWMinusOne = 0;
    uint64_t effectiveW = 0;
    if (!InnerProductFastPathDetail::Align(static_cast<uint64_t>(runInfo_.dedx_cin_g), N0, alignedCin) ||
        !InnerProductFastPathDetail::Align(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                           static_cast<uint64_t>(blockSize_), alignedCout) ||
        !InnerProductFastPathDetail::Mul(static_cast<uint64_t>(runInfo_.kernel_w - 1),
                                         static_cast<uint64_t>(runInfo_.dilation_w), effectiveWMinusOne) ||
        !InnerProductFastPathDetail::Add(effectiveWMinusOne, 1U, effectiveW) ||
        !InnerProductFastPathDetail::Align(static_cast<uint64_t>(runInfo_.dedx_w), M0, alignedOutputW)) {
        return false;
    }

    uint64_t wholeA1W = 0;
    uint64_t wholeA1Bytes = 0;
    uint64_t fullB1Bytes = 0;
    if (!InnerProductFastPathDetail::Add(alignedOutputW, effectiveWMinusOne, wholeA1W) ||
        !InnerProductFastPathDetail::Mul({wholeA1W, alignedCout, dtypeByteL0a_}, wholeA1Bytes) ||
        !InnerProductFastPathDetail::Mul(
            {alignedCin, alignedCout, static_cast<uint64_t>(runInfo_.kernel_w), dtypeByteL0b_}, fullB1Bytes)) {
        return false;
    }
    uint64_t residentBytes = 0;
    if (!InnerProductFastPathDetail::Add({wholeA1Bytes, fullB1Bytes, L1_SAFETY_BYTES}, residentBytes)) {
        return false;
    }
    if (residentBytes <= platformInfo_.l1_size) {
        return false;
    }

    uint64_t fullK = 0;
    uint64_t b1Bytes = 0;
    uint64_t l0bBytes = 0;
    uint64_t kernelCin = 0;
    if (!InnerProductFastPathDetail::Mul(alignedCout, static_cast<uint64_t>(runInfo_.kernel_w), fullK) ||
        !InnerProductFastPathDetail::Mul({alignedCin, fullK, dtypeByteL0b_}, b1Bytes) ||
        !InnerProductFastPathDetail::Mul({alignedCin, fullK, dtypeByteL0b_}, l0bBytes) ||
        !InnerProductFastPathDetail::Mul(static_cast<uint64_t>(runInfo_.kernel_w), alignedCin, kernelCin) ||
        fullK == 0 || fullK > UINT16_MAX_VALUE || l0bBytes > platformInfo_.l0_ab_size ||
        kernelCin > UINT16_MAX_VALUE) {
        return false;
    }

    uint64_t l0aPerM = 0;
    uint64_t l0cPerM = 0;
    if (!InnerProductFastPathDetail::Mul(fullK, dtypeByteL0a_, l0aPerM) ||
        !InnerProductFastPathDetail::Mul(alignedCin, sizeof(float), l0cPerM) || l0aPerM == 0 || l0cPerM == 0) {
        return false;
    }
    const uint64_t maxMByL0A = platformInfo_.l0_ab_size / l0aPerM;
    const uint64_t maxMByL0C = platformInfo_.l0_c_size / l0cPerM;
    const uint64_t baseM = FastPathFloorAlign(
        std::min({MAX_BASE_M, static_cast<uint64_t>(runInfo_.dedx_w), maxMByL0A, maxMByL0C, UINT16_MAX_VALUE}), M0);
    uint64_t baseL0aBytes = 0;
    uint64_t baseL0cBytes = 0;
    if (!InnerProductFastPathDetail::Mul({baseM, fullK, dtypeByteL0a_}, baseL0aBytes) ||
        !InnerProductFastPathDetail::Mul({baseM, alignedCin, sizeof(float)}, baseL0cBytes) || baseM < M0 ||
        baseL0aBytes > platformInfo_.l0_ab_size || baseL0cBytes > platformInfo_.l0_c_size) {
        return false;
    }

    uint64_t spatialBytes = 0;
    uint64_t l1WithoutA1 = 0;
    if (!InnerProductFastPathDetail::Mul(alignedCout, dtypeByteL0a_, spatialBytes) || spatialBytes == 0 ||
        !InnerProductFastPathDetail::Add(fullB1Bytes, L1_SAFETY_BYTES, l1WithoutA1) ||
        platformInfo_.l1_size <= l1WithoutA1 || effectiveW == 0) {
        return false;
    }
    uint64_t a1SlotBytes = 0;
    if (!InnerProductFastPathDetail::Mul(A1_BUFFER_COUNT, spatialBytes, a1SlotBytes) || a1SlotBytes == 0 ||
        effectiveW <= effectiveWMinusOne || effectiveW > UINT16_MAX_VALUE) {
        return false;
    }
    const uint64_t a1SpatialCapacity =
        (platformInfo_.l1_size - fullB1Bytes - L1_SAFETY_BYTES) / a1SlotBytes;
    if (a1SpatialCapacity <= effectiveWMinusOne) {
        return false;
    }
    const uint64_t maxWByA1Field = UINT16_MAX_VALUE - (effectiveW - 1);
    const uint64_t maxWTile = FastPathFloorAlign(
        std::min(a1SpatialCapacity - (effectiveW - 1), maxWByA1Field), baseM);
    if (maxWTile < baseM) {
        return false;
    }
    const uint64_t minimumTileCount = FastPathCeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), maxWTile);
    uint64_t batchGroup = 0;
    if (!InnerProductFastPathDetail::Mul(static_cast<uint64_t>(runInfo_.batch_n),
                                         static_cast<uint64_t>(runInfo_.real_g), batchGroup)) {
        return false;
    }
    const uint64_t fastCoreNum = std::min<uint64_t>(static_cast<uint64_t>(std::max(coreNum_, 1)), 28U);
    if (batchGroup == 0 || fastCoreNum == 0) {
        return false;
    }
    const uint64_t tileCountForCores = FastPathCeilDiv(fastCoreNum, batchGroup);
    const uint64_t maximumUsefulTileCount = FastPathCeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), baseM);
    const uint64_t targetTileCount = std::min(maximumUsefulTileCount, std::max(minimumTileCount, tileCountForCores));
    if (targetTileCount == 0) {
        return false;
    }
    const uint64_t balancedW = FastPathCeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), targetTileCount);
    uint64_t wL1Tile = 0;
    if (!InnerProductFastPathDetail::Align(balancedW, baseM, wL1Tile)) {
        return false;
    }
    const uint64_t wTileCount = FastPathCeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), wL1Tile);
    uint64_t a1W = 0;
    uint64_t a1Bytes = 0;
    uint64_t workItems = 0;
    if (!InnerProductFastPathDetail::Add(wL1Tile, effectiveWMinusOne, a1W) ||
        !InnerProductFastPathDetail::Mul({a1W, alignedCout, dtypeByteL0a_}, a1Bytes) ||
        !InnerProductFastPathDetail::Mul({batchGroup, wTileCount}, workItems)) {
        return false;
    }
    const uint64_t usedCoreNum = std::min(workItems, fastCoreNum);
    uint64_t doubleA1Bytes = 0;
    uint64_t l1FastBytes = 0;
    if (!InnerProductFastPathDetail::Mul(A1_BUFFER_COUNT, a1Bytes, doubleA1Bytes) ||
        !InnerProductFastPathDetail::Add(doubleA1Bytes, b1Bytes, l1FastBytes) || wL1Tile > UINT16_MAX_VALUE ||
        a1W > UINT16_MAX_VALUE || usedCoreNum == 0 || workItems > std::numeric_limits<uint32_t>::max() ||
        a1Bytes / BLOCK_BYTES > UINT16_MAX_VALUE || b1Bytes / BLOCK_BYTES > UINT16_MAX_VALUE ||
        l1FastBytes > platformInfo_.l1_size || baseL0aBytes > platformInfo_.l0_ab_size ||
        l0bBytes > platformInfo_.l0_ab_size || baseL0cBytes > platformInfo_.l0_c_size) {
        return false;
    }
    plan.alignedCin = alignedCin;
    plan.alignedCout = alignedCout;
    plan.effectiveW = effectiveW;
    plan.fullK = fullK;
    plan.baseM = baseM;
    plan.wL1Tile = wL1Tile;
    plan.wTileCount = wTileCount;
    plan.a1Bytes = a1Bytes;
    plan.l0aBytes = baseL0aBytes;
    plan.l0bBytes = l0bBytes;
    plan.l0cBytes = baseL0cBytes;
    plan.b1Bytes = b1Bytes;
    plan.workItems = workItems;
    plan.usedCoreNum = usedCoreNum;
    return true;
}

bool Conv3DDXV2InnerProductTiling::IsOneDimCapable()
{
    return BuildOneDimPlan(cachedOneDimPlan_);
}

ge::graphStatus Conv3DDXV2InnerProductTiling::SetLegacyTiling(const InnerProductOneDimPlan& plan)
{
    if (plan.baseM == 0 || plan.fullK == 0 || plan.wL1Tile == 0 || plan.usedCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    // The fast search is capped before launch; SetTilingData() uses coreNum_
    // for the same partition calculation, so apply the identical cap here.
    coreNum_ = std::min<int32_t>(std::max(coreNum_, 1), 28);
    CoreTilingParams coreParams;
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreM = plan.wL1Tile;
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout_g);
    coreParams.singleCoreCin = plan.alignedCin;

    L0TilingParams l0Params;
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_OFF;
    l0Params.baseM = static_cast<uint32_t>(plan.baseM);
    l0Params.baseK = static_cast<uint32_t>(plan.fullK);
    l0Params.baseN = static_cast<uint32_t>(plan.alignedCin);
    l0Params.singleCoreCin = static_cast<uint32_t>(plan.alignedCin);

    L1TilingParams l1Params;
    l1Params.al1Pbuffer = static_cast<uint8_t>(A1_BUFFER_COUNT);
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = 1;
    l1Params.stepKb = 1;
    l1Params.iterateOrder = 0;
    l1Params.isBiasFullLoad = 0;

    runInfo_.initOutputFlag = 0;
    tilingRunInfo_.enableVecTransFlag = false;
    tilingRunInfo_.enableFullLoadTiling = false;
    tilingRunInfo_.enableSplitKernelFlag = false;
    tilingRunInfo_.enableSplitK = false;
    tilingRunInfo_.useUbAccumForSplitK = false;
    loadB1Condition_ = ENABLE_1D_W_TILE;
    loadB2Condition_ = REVERSE_ONLY;
    kernelSplitMode_ = NO_SPLIT_KERNEL;
    groupConvMode_ = TILING_GROUP_MODE_ORIGIN;

    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_initOutputFlag(0);
    if (tilingData_.get_coreNum() != plan.usedCoreNum) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(opName_,
            "Enable 1D W tile: Wtile=%lu, tileCount=%lu, halo=%lu, baseM=%lu, fullK=%lu, workItems=%lu, "
            "coreNum=%lu, A1=%lu, B1=%lu, L0A=%lu, L0B=%lu, L0C=%lu",
            plan.wL1Tile, plan.wTileCount, plan.effectiveW - 1, plan.baseM, plan.fullK, plan.workItems,
            plan.usedCoreNum, plan.a1Bytes, plan.b1Bytes, plan.l0aBytes, plan.l0bBytes, plan.l0cBytes);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::DoOneDimLibApiTiling()
{
    if (cachedOneDimPlan_.denseFullK) {
        return SetDenseFullKTiling(cachedOneDimPlan_.dense);
    }
    return SetLegacyTiling(cachedOneDimPlan_);
}

bool Conv3DDXV2InnerProductTiling::BuildPolyphasePlan(InnerProductPolyphasePlan& plan) const
{
    plan = {};
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2) {
        return false;
    }
    const auto* compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    if (compileInfo == nullptr || compileInfo->npuArch != NpuArch::DAV_3510) {
        return false;
    }
    const auto* xDesc = context_->GetInputDesc(TRANSPOSE_X_INDEX);
    const auto* filterDesc = context_->GetInputDesc(TRANSPOSE_FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_BF16 || filterDesc->GetDataType() != ge::DT_BF16 ||
        yDesc->GetDataType() != ge::DT_BF16 || runInfo_.outBackpropFormat != ge::FORMAT_NCDHW ||
        runInfo_.filterFormat != ge::FORMAT_NCDHW || runInfo_.yFormat != ge::FORMAT_NCDHW ||
        runInfo_.quantMode0 != static_cast<uint8_t>(QuantMode::NO_QUANT) ||
        runInfo_.quantMode1 != static_cast<uint8_t>(QuantMode::NO_QUANT) || runInfo_.offsetX != 0 ||
        runInfo_.enRelu0 != 0 || runInfo_.enRelu1 != 0 || runInfo_.hf32_flag != 0) {
        return false;
    }
    const auto* biasDesc = context_->GetOptionalInputDesc(BAIS_INDEX);
    if (hasBiasFlag_ && (biasDesc == nullptr || biasDesc->GetDataType() != ge::DT_FLOAT)) {
        return false;
    }
    if (hasBiasFlag_) {
        const auto* biasShape = context_->GetOptionalInputShape(BAIS_INDEX);
        if (biasShape == nullptr ||
            biasShape->GetStorageShape().GetShapeSize() != static_cast<int64_t>(runInfo_.dedx_cin)) {
            return false;
        }
    }
    InnerProductFastPathDetail::PolyphasePlatformInfo platform{};
    if (!InnerProductFastPathDetail::BuildPlatform(compileInfo, platformInfo_, coreNum_, platform)) {
        return false;
    }
    InnerProductFastPathDetail::PolyphaseInput input{};
    if (!InnerProductFastPathDetail::BuildPlannerInput(runInfo_, hasBiasFlag_, platform, input)) {
        return false;
    }
    InnerProductFastPathDetail::PolyphasePlan solved{};
    if (!InnerProductFastPathDetail::SolvePolyphasePlan(input, platform.aicoreNum, solved)) {
        return false;
    }
    plan = solved;
    return true;
}

bool Conv3DDXV2InnerProductTiling::IsPolyphaseCapable()
{
    return BuildPolyphasePlan(cachedPolyphasePlan_);
}

ge::graphStatus Conv3DDXV2InnerProductTiling::DoPolyphaseLibApiTiling()
{
    const auto* compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    InnerProductFastPathDetail::PolyphasePlatformInfo platform{};
    InnerProductFastPathDetail::PolyphaseInput input{};
    if (!InnerProductFastPathDetail::BuildPlatform(compileInfo, platformInfo_, coreNum_, platform) ||
        !InnerProductFastPathDetail::BuildPlannerInput(runInfo_, hasBiasFlag_, platform, input) ||
        !InnerProductFastPathDetail::ApplyPolyphase(input, cachedPolyphasePlan_, tilingData_)) {
        return ge::GRAPH_PARAM_INVALID;
    }
    loadB2Condition_ = Conv3DInnerProductWTileContract::kLoadB2;
    kernelSplitMode_ = Conv3DInnerProductWTileContract::kKernelSplit;
    groupConvMode_ = Conv3DInnerProductWTileContract::kGroupMode;
    loadB1Condition_ = Conv3DInnerProductWTileContract::kLoadB1;
    tilingRunInfo_.enableVecTransFlag = true;
    tilingRunInfo_.enableFullLoadTiling =
        cachedPolyphasePlan_.residencyMode == Conv3DInnerProductWTileContract::kAllPhaseB1;
    tilingRunInfo_.enableSplitKernelFlag = false;
    tilingRunInfo_.enableSplitK = false;
    tilingRunInfo_.useUbAccumForSplitK = false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::GetPolyphaseWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 512U;
    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2InnerProductTiling::IsEmbeddedFastPathClaimed() const
{
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2) {
        return false;
    }
    InnerProductPolyphasePlan polyphase{};
    if (BuildPolyphasePlan(polyphase)) {
        return true;
    }
    InnerProductOneDimPlan oneDim{};
    return BuildOneDimPlan(oneDim);
}

} // namespace Conv
} // namespace NN
} // namespace Ops
