/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H

#include "../conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <util/math_util.h>

namespace Ops {
namespace NN {
namespace Conv {

namespace Polyphase {
struct Plan;
}

class Conv3DBackpropInputV2PolyphaseTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit Conv3DBackpropInputV2PolyphaseTiling(
        gert::TilingContext* context, optiling::OpTypeV2 opType = optiling::OpTypeV2::kConv3DBackpropInputV2);
    ~Conv3DBackpropInputV2PolyphaseTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;

private:
    bool PreferLegacy(const Polyphase::Plan& plan, uint64_t cores) const;
    bool BuildPlan();
    bool PreferSmallShape(uint32_t singleCoreM) const;
    bool FitsSmallShape(uint64_t columns) const
    {
        uint64_t filterBytes = blockSize_;
        uint64_t inputBytes = blockSize_;
        const uint64_t l1Size = platformInfo_.l1_size;
        for (uint64_t factor : {static_cast<uint64_t>(runInfo_.dedy_cout1_g), static_cast<uint64_t>(runInfo_.kernel_w),
                                columns, static_cast<uint64_t>(dtypeByteL0b_)}) {
            if (filterBytes > l1Size / factor) {
                return false;
            }
            filterBytes *= factor;
        }
        for (uint64_t factor : {static_cast<uint64_t>(runInfo_.dedy_w), static_cast<uint64_t>(runInfo_.stride_w),
                                static_cast<uint64_t>(dtypeByteL0a_)}) {
            if (inputBytes > (l1Size - filterBytes) / factor) {
                return false;
            }
            inputBytes *= factor;
        }
        return true;
    }
};

namespace Polyphase {

constexpr uint32_t MAX_MMAD_K = 4095U;
constexpr uint8_t SINGLE_PHASE_B1 = 2U;
constexpr uint32_t FILTER_PACK_BUFFERS = 2U;
constexpr uint32_t MAX_CHANNELS = 768U;
constexpr uint32_t A_FULL = 1U;
constexpr uint32_t B_FULL = 2U;
constexpr uint32_t AB_FULL = A_FULL | B_FULL;

enum class Mode : uint8_t { PHASED = 0, DIRECT_DENSE = 1 };
enum class Strategy : uint8_t { ONE_PHASE, SERIAL_DEPTHWISE, PARALLEL_DEPTHWISE, DENSE_SEGMENTED };

struct Resources {
    uint64_t cores = 0U;
    uint64_t l1 = 0U;
    uint64_t l0a = 0U;
    uint64_t l0b = 0U;
    uint64_t l0c = 0U;
    uint64_t ub = 0U;
    uint64_t dataBytes = 0U;
    uint64_t accBytes = 0U;
    uint64_t vectorRatio = 0U;
};

struct Plan {
    Mode mode = Mode::PHASED;
    uint32_t baseM = 0U;
    uint32_t baseN = BASIC_BLOCK_SIZE_16;
    uint32_t baseK = 0U;
    uint32_t singleCoreM = 0U;
    uint32_t mDim = 0U;
    uint32_t nDim = 0U;
    uint32_t coreNum = 0U;
    uint32_t fullK = 0U;
    uint32_t kSegments = 0U;
    uint32_t kTail = 0U;
    uint32_t channels = 0U;
    uint32_t ka = 0U;
    uint32_t kb = 0U;
    uint32_t enlarge = 1U;
    uint8_t residency = 0U;
    bool segmentedDepthwise = false;
    uint32_t phaseGroups = 1U;
    uint32_t phaseWidth = 0U;
    bool segmentedDense = false;
    bool bulkFilter = false;
};

inline bool SetSegments(uint64_t fullK, uint64_t baseK, Plan& plan)
{
    if (fullK == 0U || baseK == 0U || fullK > UINT32_MAX || baseK > UINT32_MAX) {
        return false;
    }
    plan.fullK = static_cast<uint32_t>(fullK);
    plan.kSegments = Ops::Base::CeilDiv(fullK, baseK);
    plan.kTail = fullK - (plan.kSegments - 1U) * baseK;
    return true;
}

inline bool IsDepthwise(const Conv3dBpInputV2RunInfo& runInfo)
{
    return runInfo.groups == runInfo.dedy_cout && runInfo.groups == runInfo.dedx_cin;
}

inline bool IsPolyphaseInput(const gert::TilingContext* context, const Conv3dBpInputV2RunInfo& runInfo)
{
    const auto* compile = context->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    if (compile->npuArch != NpuArch::DAV_3510) {
        return false;
    }
    if (runInfo.dedy_d != 1 || runInfo.dedy_h != 1 || runInfo.dedx_d != 1 || runInfo.dedx_h != 1 ||
        runInfo.kernel_d != 1 || runInfo.kernel_h != 1 || runInfo.stride_d != 1 || runInfo.stride_h != 1 ||
        runInfo.dilation_d != 1 || runInfo.dilation_h != 1 || runInfo.pad_h != 0 || runInfo.pad_t != 0 ||
        runInfo.pad_u != 0 || runInfo.pad_d != 0 || runInfo.pad_l < 0 || runInfo.pad_r < 0 ||
        runInfo.outBackpropFormat != ge::FORMAT_NCDHW || runInfo.filterFormat != ge::FORMAT_NCDHW ||
        runInfo.yFormat != ge::FORMAT_NCDHW || runInfo.hf32_flag != 0 || runInfo.enRelu0 != 0U ||
        runInfo.enRelu1 != 0U || runInfo.quantMode0 != 0U || runInfo.quantMode1 != 0U || runInfo.offsetX != 0 ||
        runInfo.fixedShiftVal != 0U) {
        return false;
    }
    const auto* yDesc = context->GetOutputDesc(0U);
    if (yDesc->GetDataType() != ge::DT_BF16 && yDesc->GetDataType() != ge::DT_FLOAT16) {
        return false;
    }
    constexpr uint32_t vectorRatio = 2U;
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCoreNumAiv() != vectorRatio * platform.GetCoreNumAic()) {
        OP_LOGD(context->GetNodeName(), "Polyphase requires a 1:2 AIC/AIV core ratio");
        return false;
    }
    return true;
}

bool BuildPhased(const Conv3dBpInputV2RunInfo& runInfo, const Resources& resources, bool dense, bool transpose,
                 Plan& plan);
uint64_t DirectTasks(const Conv3dBpInputV2RunInfo& runInfo, uint64_t mDim, uint64_t nDim, uint64_t enlarge = 1U);
bool BuildDirect(const Conv3dBpInputV2RunInfo& runInfo, const Resources& resources, Plan& plan);
void EnlargeGroups(const Conv3dBpInputV2RunInfo& runInfo, bool bias, const Resources& resources, Plan& plan);
bool DirectGroupFits(const Conv3dBpInputV2RunInfo& runInfo, const Resources& resources, const Plan& plan);
bool AdmitDirectMultiWave(const Conv3dBpInputV2RunInfo& runInfo);
bool BuildSegmentedDepthwise(const Conv3dBpInputV2RunInfo& runInfo, bool bias, const Resources& resources, Plan& plan);
bool BuildSegmentedDense(const Conv3dBpInputV2RunInfo& runInfo, bool bias, const Resources& resources, Plan& plan);

inline bool AdmitTransposePerformance(const Conv3dBpInputV2RunInfo& runInfo, const Plan& plan, uint64_t cores)
{
    constexpr uint64_t fewTaps = 2U;
    constexpr uint64_t amortizedTaps = 4U;
    constexpr uint64_t smallRows = 2U * BASIC_BLOCK_SIZE_16;
    constexpr uint64_t fanoutChannels = 8U * BASIC_BLOCK_SIZE_16;
    constexpr uint64_t maxShortFanout = 4U;
    constexpr uint64_t phasePackBudget = BASIC_BLOCK_SIZE_16 * smallRows;
    constexpr uint64_t smallRowKSegments = 4U;
    const uint64_t ci = static_cast<uint64_t>(runInfo.dedy_cout / runInfo.groups);
    const uint64_t co = static_cast<uint64_t>(runInfo.dedx_cin / runInfo.groups);
    const uint64_t taps = Ops::Base::CeilDiv<uint64_t>(runInfo.kernel_w, runInfo.stride_w);
    const uint64_t tasks = plan.mode == Mode::DIRECT_DENSE ?
                               DirectTasks(runInfo, plan.mDim, plan.nDim, plan.enlarge) :
                               static_cast<uint64_t>(runInfo.batch_n) * plan.mDim * plan.nDim * plan.phaseGroups;
    const bool multipleWaves = tasks > cores;
    if (plan.mode != Mode::DIRECT_DENSE) {
        return plan.segmentedDepthwise ?
                   (taps >= amortizedTaps || (plan.phaseGroups > 1U && taps > fewTaps) ||
                    (runInfo.stride_w < smallRows && runInfo.dedy_w >= BASIC_BLOCK_SIZE_16 &&
                     (plan.baseM > smallRows || !multipleWaves))) :
                   (plan.segmentedDense || IsDepthwise(runInfo) ||
                    static_cast<uint64_t>(runInfo.dedy_cout) * runInfo.kernel_w <= phasePackBudget);
    }
    if (plan.enlarge > 1U) {
        return !multipleWaves && (plan.enlarge < BASIC_BLOCK_SIZE_16 / 2U || runInfo.batch_n == 1 ||
                                  runInfo.stride_w == 1 || runInfo.kernel_w == runInfo.stride_w);
    }
    const bool shortFanout = co >= fanoutChannels && runInfo.dedy_w < BASIC_BLOCK_SIZE_16 &&
                             (co > maxShortFanout * ci || multipleWaves);
    const bool smallWork = (runInfo.stride_w > 1 && runInfo.kernel_w <= runInfo.stride_w &&
                            runInfo.dedx_w < BASIC_BLOCK_SIZE_16) ||
                           (ci <= BASIC_BLOCK_SIZE_16 && co <= smallRows && multipleWaves) ||
                           (plan.baseM <= smallRows && plan.kSegments > smallRowKSegments);
    const bool sparseSetup = ci < BASIC_BLOCK_SIZE_16 && co < BASIC_BLOCK_SIZE_16 &&
                             runInfo.stride_w >= BASIC_BLOCK_SIZE_16 && plan.baseM <= smallRows &&
                             taps <= amortizedTaps;
    return !(taps <= fewTaps && (shortFanout || smallWork)) && !sparseSetup;
}
} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
