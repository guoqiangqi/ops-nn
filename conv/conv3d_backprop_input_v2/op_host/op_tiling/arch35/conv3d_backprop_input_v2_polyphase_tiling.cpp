/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_polyphase_tiling.cpp
 * \brief Polyphase entry tiling.
 */

#include "conv3d_backprop_input_v2_polyphase_tiling_common.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "op_host/tiling_templates_registry.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Polyphase {

bool IsPolyphaseInput(const gert::TilingContext* context, optiling::OpTypeV2 opType, const Conv3dBpInputV2RunInfo& run)
{
    if (run.dedy_d != 1 || run.dedy_h != 1 || run.dedx_d != 1 || run.dedx_h != 1 || run.kernel_d != 1 ||
        run.kernel_h != 1 || run.stride_d != 1 || run.stride_h != 1 || run.dilation_d != 1 || run.dilation_h != 1 ||
        run.pad_h != 0 || run.pad_t != 0 || run.pad_u != 0 || run.pad_d != 0 || run.pad_l < 0 || run.pad_r < 0 ||
        run.outBackpropFormat != ge::FORMAT_NCDHW || run.filterFormat != ge::FORMAT_NCDHW ||
        run.yFormat != ge::FORMAT_NCDHW || run.hf32_flag != 0 || run.enRelu0 != 0U || run.enRelu1 != 0U ||
        run.quantMode0 != 0U || run.quantMode1 != 0U || run.offsetX != 0 || run.fixedShiftVal != 0U) {
        return false;
    }
    const bool isDx = opType == optiling::OpTypeV2::kConv3DBackpropInputV2;
    const auto* yDesc = context->GetOutputDesc(0U);
    return (isDx || opType == optiling::OpTypeV2::kConv3DTransposeV2) && yDesc != nullptr &&
           yDesc->GetDataType() == ge::DT_BF16;
}

Resources GetResources(gert::TilingContext* context, const PlatformInfo& platform)
{
    auto* platformInfo = context == nullptr ? nullptr : context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return {};
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint64_t aicCores = ascendcPlatform.GetCoreNumAic();
    const uint64_t aivCores = ascendcPlatform.GetCoreNumAiv();
    if (aicCores == 0U || aivCores / aicCores < AIV_PER_AIC) {
        return {};
    }
    return {aicCores, platform.l1_size, platform.l0_ab_size, platform.l0_ab_size, platform.l0_c_size, platform.ub_size};
}

bool HasZeroTransposeOutputPadding(const gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* padding = attrs == nullptr ?
                              nullptr :
                              attrs->GetAttrPointer<gert::ContinuousVector>(TRANSPOSE_OUTPUT_PADDING_INDEX);
    if (padding == nullptr || padding->GetSize() != CONV_DIMENSIONS || padding->GetData() == nullptr) {
        return false;
    }
    const auto* values = static_cast<const int64_t*>(padding->GetData());
    for (size_t dim = 0U; dim < CONV_DIMENSIONS; ++dim) {
        if (values[dim] != 0) {
            return false;
        }
    }
    return true;
}

bool PlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, const Plan& plan)
{
    if (plan.segmentedDense) {
        return DenseSegmentedPlanContract(run, bias, resources, plan);
    }
    if (plan.segmentedDepthwise) {
        return SegmentedPlanContract(run, bias, resources, plan);
    }
    const bool dense = !IsDepthwise(run);
    const uint64_t work = plan.mode == Mode::DIRECT_DENSE ? DirectDenseTasks(run, plan.mDim, plan.nDim, plan.enlarge) :
                                                            static_cast<uint64_t>(run.batch_n) * plan.mDim * plan.nDim;
    if (plan.baseM == 0U || plan.baseN == 0U || plan.baseK == 0U || plan.singleCoreM == 0U || plan.mDim == 0U ||
        plan.nDim == 0U || plan.coreNum == 0U || plan.fullK == 0U || plan.kSegments == 0U || plan.kTail == 0U ||
        plan.kTail > plan.baseK || plan.coreNum > work || plan.coreNum > resources.cores ||
        static_cast<uint64_t>(plan.kSegments - 1U) * plan.baseK + plan.kTail != plan.fullK) {
        return false;
    }
    if (plan.mode == Mode::DIRECT_DENSE) {
        return dense && !plan.persistL0 && run.groups > 0 && run.dedy_cout % run.groups == 0 &&
               run.dedx_cin % run.groups == 0 &&
               plan.fullK == Ops::Base::CeilAlign<uint64_t>(
                                 static_cast<uint64_t>(run.dedy_cout / run.groups) * plan.enlarge, CUBE_BLOCK) &&
               work != 0U && plan.channels != 0U && plan.ka != 0U && plan.kb != 0U &&
               (plan.enlarge == 1U || DirectDenseGroupsFit(run, resources, plan));
    }
    return (!plan.persistL0 || (!bias && !dense && plan.residency == ALL_PHASES)) &&
           (dense ? run.groups == 1 : IsDepthwise(run));
}

void SetEnlargedGroup(const Conv3dBpInputV2RunInfo& run, const Plan& plan,
                      optiling::Conv3DBackpropInputArch35TilingData& data)
{
    if (plan.enlarge > 1U) {
        const uint64_t ci = static_cast<uint64_t>(run.dedy_cout / run.groups) * plan.enlarge;
        const uint64_t co = static_cast<uint64_t>(run.dedx_cin / run.groups) * plan.enlarge;
        data.set_group(Ops::Base::CeilDiv<uint64_t>(run.groups, plan.enlarge));
        data.set_cinG(co);
        data.set_coutG(ci);
        data.set_cin1G(Ops::Base::CeilDiv<uint64_t>(co, CUBE_BLOCK));
        data.set_cout1G(Ops::Base::CeilDiv<uint64_t>(ci, CUBE_BLOCK));
    }
}

struct SerializedDimensions {
    uint64_t q;
    uint64_t baseN;
    uint64_t singleCoreCout;
    uint64_t singleCoreCin;
    uint64_t stepKa;
    uint64_t stepKb;
    uint64_t woExpand;
    uint64_t al1;
    uint64_t bl1;
};

bool PrepareSerialization(const Conv3dBpInputV2RunInfo& run, const Plan& plan, SerializedDimensions& dimensions,
                          optiling::Conv3DBackpropInputArch35TilingData& data)
{
    const bool directDense = plan.mode == Mode::DIRECT_DENSE;
    const bool dense = !IsDepthwise(run);
    dimensions.q = (plan.segmentedDepthwise || plan.segmentedDense) ? plan.ka : run.kernel_w / run.stride_w;
    dimensions.baseN = plan.baseN;
    dimensions.singleCoreCout = dense ? run.dedy_cout : CUBE_BLOCK;
    dimensions.singleCoreCin = dimensions.baseN;
    dimensions.stepKa = dimensions.q;
    dimensions.stepKb = run.stride_w;
    dimensions.woExpand = run.dedy_w;
    dimensions.al1 = 1U;
    dimensions.bl1 = DOUBLE_BUFFER;
    if (plan.segmentedDense) {
        dimensions.singleCoreCout = plan.channels;
    }
    if (directDense) {
        dimensions.singleCoreCout = plan.ka;
        dimensions.singleCoreCin = plan.channels;
        dimensions.stepKa = plan.ka / plan.baseK;
        dimensions.stepKb = plan.kb / plan.baseK;
        dimensions.woExpand = plan.baseM;
        dimensions.al1 = (plan.residency & A_FULL) != 0U ? 1U : DOUBLE_BUFFER;
        dimensions.bl1 = (plan.residency & B_FULL) != 0U ? 1U : DOUBLE_BUFFER;
        SetEnlargedGroup(run, plan, data);
    }
    const uint64_t values[] = {dimensions.baseN,         plan.fullK,        dimensions.singleCoreCout,
                               dimensions.singleCoreCin, dimensions.stepKa, dimensions.stepKb,
                               dimensions.woExpand,      dimensions.al1,    dimensions.bl1};
    if (std::any_of(std::begin(values), std::end(values), [](uint64_t value) { return value > UINT32_MAX; })) {
        return false;
    }
    return true;
}

void SetCoreTiling(const Conv3dBpInputV2RunInfo& run, bool bias, const Plan& plan,
                   const SerializedDimensions& dimensions, optiling::Conv3DBackpropInputArch35TilingData& data)
{
    const bool directDense = plan.mode == Mode::DIRECT_DENSE;
    const bool dense = !IsDepthwise(run);
    data.set_batchDim(run.batch_n);
    data.set_groupDim(directDense ? Ops::Base::CeilDiv<uint64_t>(run.groups, plan.enlarge) : 1U);
    data.set_mDim(plan.mDim);
    data.set_kDim(1U);
    data.set_nDim(plan.nDim);
    data.set_dDim(plan.phaseGroups);
    data.set_coreNum(plan.coreNum);
    data.set_al0Pbuffer(DOUBLE_BUFFER);
    data.set_bl0Pbuffer(DOUBLE_BUFFER);
    data.set_cl0Pbuffer(1U);
    data.set_al1Pbuffer(dimensions.al1);
    data.set_bl1Pbuffer(dimensions.bl1);
    data.set_iterateOrder(1U);
    data.set_c0(CUBE_BLOCK);
    data.set_c0BitsA(C0_BITS);
    data.set_c0BitsB(C0_BITS);
    data.set_enlarge(directDense ? plan.enlarge : (!dense ? CUBE_BLOCK : 1U));
    data.set_hf32Flag(0U);
    data.set_initOutputFlag(0U);
    data.set_isBiasFullLoad(bias ? 1U : 0U);
    data.set_enableVecTrans(0U);
    data.set_enableFullLoad(plan.residency);
    data.set_quantMode0(0U);
    data.set_singleCoreGroup(plan.segmentedDense || plan.phaseGroups > 1U ? plan.phaseWidth :
                                                                            (dense ? 1U : CUBE_BLOCK));
}

void SetComputeTiling(const Conv3dBpInputV2RunInfo& run, const Plan& plan, const SerializedDimensions& dimensions,
                      optiling::Conv3DBackpropInputArch35TilingData& data)
{
    const bool directDense = plan.mode == Mode::DIRECT_DENSE;
    data.set_singleCoreCout(dimensions.singleCoreCout);
    data.set_singleCoreCin(dimensions.singleCoreCin);
    data.set_singleCoreDin(1U);
    data.set_baseM(plan.baseM);
    data.set_baseK(plan.baseK);
    data.set_baseN(dimensions.baseN);
    data.set_stepKa(dimensions.stepKa);
    data.set_stepKb(dimensions.stepKb);
    data.set_singleIterateDk(1U);
    data.set_singleCoreBatch(1U);
    data.set_singleCoreM(plan.singleCoreM);
    data.set_enRelu0(0U);
    data.set_kSegment(plan.kSegments);
    data.set_kSegmentTail(plan.kTail);
    data.set_kValueSegment(plan.fullK);
    data.set_enableSplitK(false);
    data.set_useUbAccumForSplitK(false);
    data.set_offsetX(0);
    data.set_kSCoutFullLoad(0U);
    data.set_kSUseWorkSpace(0U);
    data.set_khDilation(1U);
    data.set_kwDilation(directDense ? run.dilation_w : dimensions.q);
    data.set_hoExpand(1U);
    data.set_woExpand(dimensions.woExpand);
    data.set_dkHkWk(directDense ? run.kernel_w : dimensions.q);
    data.set_hkWk(directDense ? run.kernel_w : dimensions.q);
}

void SetFeatureTiling(const Conv3dBpInputV2RunInfo& run, const Plan& plan, const SerializedDimensions& dimensions,
                      optiling::Conv3DBackpropInputArch35TilingData& data)
{
    data.set_fixedShiftVal(0U);
    data.set_dualOutput(0U);
    data.set_enRelu1(0U);
    data.set_quantMode1(0U);
    data.set_loadB1FractalZ(0U);
    data.set_enableLocalW(0U);
}

void SetProtocolFlags(const Conv3dBpInputV2RunInfo& run, bool bias, const Plan& plan,
                      optiling::Conv3DBackpropInputArch35TilingData& data)
{
    const bool directDense = plan.mode == Mode::DIRECT_DENSE;
    const bool dense = !IsDepthwise(run);
    const bool dualAiv = directDense && DirectDenseTasks(run, plan.mDim, plan.nDim, plan.enlarge) <= plan.coreNum;
    uint8_t reserved[PROTOCOL_SIZE]{};
    reserved[VERSION_INDEX] = VERSION;
    reserved[MODE_INDEX] = static_cast<uint8_t>(plan.mode);
    reserved[RESIDENCY_INDEX] = plan.residency;
    reserved[FLAGS_INDEX] = static_cast<uint8_t>(
        (bias ? BIAS_FLAG : 0U) | (dense ? DENSE_FLAG : 0U) | (plan.persistL0 ? PERSIST_L0_FLAG : 0U) |
        (dualAiv ? DUAL_AIV_FLAG : 0U) | (plan.segmentedDepthwise ? SEGMENTED_DEPTHWISE_FLAG : 0U) |
        (plan.segmentedDepthwise && plan.phaseGroups > 1U ? SEGMENTED_PARALLEL_FLAG : 0U) |
        (plan.segmentedDense ? SEGMENTED_DENSE_FLAG : 0U));
    data.set_reserved(reserved);
}

bool Serialize(const Conv3dBpInputV2RunInfo& run, bool bias, const Plan& plan,
               optiling::Conv3DBackpropInputArch35TilingData& data)
{
    SerializedDimensions dimensions{};
    if (!PrepareSerialization(run, plan, dimensions, data)) {
        return false;
    }
    SetCoreTiling(run, bias, plan, dimensions, data);
    SetComputeTiling(run, plan, dimensions, data);
    SetFeatureTiling(run, plan, dimensions, data);
    SetProtocolFlags(run, bias, plan, data);
    return true;
}

bool BuildDepthwisePlan(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    const bool strictDepthwise = IsStrictDepthwise(run, bias);
    if (strictDepthwise && BuildOriginal(run, resources, false, plan)) {
        plan.mode = Mode::PHASED;
    } else {
        return false;
    }
    return true;
}

bool BuildTransposeDepthwisePlan(const gert::TilingContext* context, const Conv3dBpInputV2RunInfo& run, bool bias,
                                 const Resources& resources, Plan& plan)
{
    const bool strictDepthwise = IsStrictDepthwise(run, bias);
    if (!HasZeroTransposeOutputPadding(context)) {
        return false;
    }
    if (strictDepthwise && BuildTransposeOnePhase(run, resources, false, plan)) {
        plan.mode = Mode::PHASED;
    } else if (BuildSegmentedDepthwise(run, bias, resources, plan)) {
        plan.mode = Mode::PHASED;
    } else {
        return false;
    }
    return true;
}

bool BuildTransposeDensePlan(const gert::TilingContext* context, const Conv3dBpInputV2RunInfo& run, bool bias,
                             const Resources& resources, Plan& plan)
{
    const bool strictDense = IsStrictDense(run);
    Plan direct{};
    const bool directBuilt = BuildDirectDense(run, resources, direct);
    if (directBuilt) {
        RefineDirectDenseGroups(run, bias, resources, direct);
    }
    const uint64_t tasks = DirectDenseTasks(run, direct.mDim, direct.nDim, direct.enlarge);
    const bool singleWave = directBuilt && tasks <= direct.coreNum;
    const bool boundedDirect = !bias && strictDense &&
                               static_cast<uint64_t>(run.dedy_cout) >= BOUNDED_DIRECT_CHANNEL_BLOCKS * CUBE_BLOCK &&
                               static_cast<uint64_t>(run.dedx_w) <= BOUNDED_DIRECT_OUTPUT_WIDTH;
    const bool extended = run.batch_n > 1 || run.groups > 1;
    const bool admitted = directBuilt && (extended || AdmitDirectDenseMultiWave(run) || boundedDirect);
    if (directBuilt && (admitted || (singleWave && (!strictDense || !bias)))) {
        plan = direct;
        plan.mode = Mode::DIRECT_DENSE;
    } else if (strictDense && bias && HasZeroTransposeOutputPadding(context) &&
               BuildTransposeOnePhase(run, resources, true, plan)) {
        plan.mode = Mode::PHASED;
    } else if (HasZeroTransposeOutputPadding(context) && BuildSegmentedDense(run, bias, resources, plan)) {
        plan.mode = Mode::PHASED;
    } else {
        return false;
    }
    return true;
}

bool SelectPlan(const gert::TilingContext* context, optiling::OpTypeV2 opType, const Conv3dBpInputV2RunInfo& run,
                bool bias, const Resources& resources, Plan& plan)
{
    const bool transpose = opType == optiling::OpTypeV2::kConv3DTransposeV2;
    if (IsDepthwise(run)) {
        return transpose ? BuildTransposeDepthwisePlan(context, run, bias, resources, plan) :
                           BuildDepthwisePlan(run, bias, resources, plan);
    }
    if (transpose) {
        return BuildTransposeDensePlan(context, run, bias, resources, plan);
    }
    if (IsStrictDense(run) && BuildOriginal(run, resources, true, plan)) {
        plan.mode = Mode::PHASED;
        return true;
    }
    return false;
}

} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops

namespace Ops {
namespace NN {
namespace Conv {

using namespace Polyphase;

Conv3DBackpropInputV2PolyphaseTiling::Conv3DBackpropInputV2PolyphaseTiling(gert::TilingContext* context,
                                                                           optiling::OpTypeV2 opType)
    : Conv3DDXV2InnerProductTiling(context)
{
    opType_ = opType;
}

bool Conv3DBackpropInputV2PolyphaseTiling::MultiplySmallShapeValue(uint64_t factor, uint64_t& value)
{
    if (factor == 0U || value > UINT64_MAX / factor) {
        return false;
    }
    value *= factor;
    return true;
}

bool Conv3DBackpropInputV2PolyphaseTiling::PreferSmallShape(uint32_t singleCoreM) const
{
    constexpr uint64_t DIRECT_SCAN_COST_NUMERATOR = 2U;
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2 || runInfo_.dilation_w != 1 || runInfo_.kernel_w <= 1 ||
        runInfo_.stride_w <= 0 || runInfo_.dedx_w < runInfo_.stride_w || singleCoreM < runInfo_.stride_w ||
        runInfo_.kernel_w >= runInfo_.stride_w || !HasZeroTransposeOutputPadding(context_) ||
        runInfo_.dedy_cout1_g <= 0 || runInfo_.kernel_h <= 0 || runInfo_.dedy_w <= 0 || blockSize_ <= 0) {
        return false;
    }
    const uint64_t strideW = static_cast<uint64_t>(runInfo_.stride_w);
    const uint64_t kernelW = static_cast<uint64_t>(runInfo_.kernel_w);
    if (DIRECT_SCAN_COST_NUMERATOR * (strideW - kernelW) <= kernelW + 1U) {
        return false;
    }
    uint64_t fullB = blockSize_;
    uint64_t minA = blockSize_;
    return MultiplySmallShapeValue(runInfo_.dedy_cout1_g, fullB) && MultiplySmallShapeValue(runInfo_.kernel_h, fullB) &&
           MultiplySmallShapeValue(kernelW, fullB) && MultiplySmallShapeValue(tilingRunInfo_.nValue, fullB) &&
           MultiplySmallShapeValue(dtypeByteL0b_, fullB) && MultiplySmallShapeValue(runInfo_.dedy_w, minA) &&
           MultiplySmallShapeValue(strideW, minA) && MultiplySmallShapeValue(dtypeByteL0a_, minA) &&
           fullB <= platformInfo_.l1_size && minA <= platformInfo_.l1_size - fullB;
}

bool Conv3DBackpropInputV2PolyphaseTiling::PreferLegacy(const Polyphase::Plan& plan, uint64_t cores) const
{
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2 || runInfo_.dilation_w != 1 ||
        !HasZeroTransposeOutputPadding(context_) || tilingRunInfo_.tilingHkWkMode != LEGACY_FULL_KERNEL_MODE ||
        runInfo_.batch_n <= 0 || runInfo_.groups <= 0 || runInfo_.dedy_cout <= 0 || runInfo_.dedx_cin <= 0 ||
        runInfo_.dedy_cout1_g <= 0 || runInfo_.kernel_w <= 0 || runInfo_.stride_w <= 0 || runInfo_.dedy_w <= 0 ||
        runInfo_.dedx_w <= 0 || blockSize_ <= 0) {
        return false;
    }
    const LegacyPreference preference = GetLegacyPreference(runInfo_, plan, cores);
    if (preference == LegacyPreference::NONE) {
        return false;
    }
    const uint64_t columns = preference == LegacyPreference::TILED_FILTER ?
                                 std::min<uint64_t>(tilingRunInfo_.nValue, CUBE_BLOCK) :
                                 tilingRunInfo_.nValue;
    uint64_t filterBytes = blockSize_;
    uint64_t inputBytes = blockSize_;
    return MultiplySmallShapeValue(runInfo_.dedy_cout1_g, filterBytes) &&
           MultiplySmallShapeValue(runInfo_.kernel_w, filterBytes) && MultiplySmallShapeValue(columns, filterBytes) &&
           MultiplySmallShapeValue(dtypeByteL0b_, filterBytes) &&
           MultiplySmallShapeValue(runInfo_.dedy_w, inputBytes) &&
           MultiplySmallShapeValue(runInfo_.stride_w, inputBytes) &&
           MultiplySmallShapeValue(dtypeByteL0a_, inputBytes) && filterBytes <= platformInfo_.l1_size &&
           inputBytes <= platformInfo_.l1_size - filterBytes;
}

bool Conv3DBackpropInputV2PolyphaseTiling::BuildPlan()
{
    const auto* compile = context_ == nullptr ? nullptr : context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    if (compile == nullptr || compile->npuArch != NpuArch::DAV_3510 || !IsPolyphaseInput(context_, opType_, runInfo_)) {
        return false;
    }
    const Resources resources = GetResources(context_, platformInfo_);
    if (resources.cores == 0U) {
        return false;
    }
    Plan plan{};

    if (!SelectPlan(context_, opType_, runInfo_, hasBiasFlag_, resources, plan)) {
        return false;
    }
    if (!PlanContract(runInfo_, hasBiasFlag_, resources, plan)) {
        return false;
    }
    // Matches the existing inner-product TILING_HK_WK mode: a full row exceeds L1.
    constexpr uint8_t LOCAL_W_INITIAL_HK_WK = 2U;
    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 && hasBiasFlag_ && IsStrictDense(runInfo_) &&
        runInfo_.dedy_cout <= MAX_CHANNELS && runInfo_.dedx_cin <= MAX_CHANNELS && plan.mode == Mode::PHASED &&
        plan.residency == ONE_PHASE && !plan.segmentedDense && !plan.segmentedDepthwise &&
        tilingRunInfo_.tilingHkWkMode == LOCAL_W_INITIAL_HK_WK && IsJointLocalWSplitCapable()) {
        OP_LOGW(context_->GetNodeName(), "Polyphase declined: ONE_PHASE dense row exceeds L1 and localW is capable");
        return false;
    }
    if (plan.mode == Mode::DIRECT_DENSE && PreferSmallShape(plan.singleCoreM)) {
        OP_LOGW(context_->GetNodeName(), "Polyphase declined: sparse DIRECT fits SmallShape L1 budget");
        return false;
    }
    if (PreferLegacy(plan, resources.cores)) {
        OP_LOGW(context_->GetNodeName(), "Polyphase declined: legacy work and L1 admission");
        return false;
    }
    if (!Serialize(runInfo_, hasBiasFlag_, plan, tilingData_)) {
        return false;
    }
    loadB2Condition_ = TPL_TRANSPOSE_AND_REVERSE;
    kernelSplitMode_ = TPL_NO_SPLIT_KERNEL;
    groupConvMode_ = TPL_GROUP_MODE_ORIGIN;
    loadB1Condition_ = TPL_POLYPHASE;
    return true;
}

bool Conv3DBackpropInputV2PolyphaseTiling::IsCapable() { return BuildPlan(); }

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t Conv3DBackpropInputV2PolyphaseTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(loadB2Condition_, kernelSplitMode_, groupConvMode_, true, loadB1Condition_);
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DBackpropInputV2PolyphaseTiling, TILING_PRIORITY);

} // namespace Conv
} // namespace NN
} // namespace Ops
