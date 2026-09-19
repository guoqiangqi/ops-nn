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

#include <cstdint>

#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_common.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_input_context_utils.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/conv3d_backprop_input_v2_tiling_data_arch35.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_polyphase_contract.h"
#include "op_host/tiling_base.h"

namespace Ops {
namespace NN {
namespace Conv {

enum class PolyphaseKind : uint8_t {
    DEPTHWISE = Conv3DPolyphaseContract::kBranchS2Preserve,
    DENSE_BIAS = Conv3DPolyphaseContract::kBranchDenseNzIngress,
};

constexpr uint8_t POLYPHASE_ALL_PHASE = Conv3DPolyphaseContract::kAllPhaseB1;
constexpr uint8_t POLYPHASE_ONE_PHASE = Conv3DPolyphaseContract::kOnePhaseB1;

struct PolyphaseCapacityUsage {
    uint64_t l1Bytes = 0U;
    uint64_t l0ABytes = 0U;
    uint64_t l0BBytes = 0U;
    uint64_t l0CBytes = 0U;
    uint64_t ubBytes = 0U;
};

struct PolyphaseShapeSnapshot {
    uint32_t rank = 0U;
    int64_t dims[5] = {};
};

struct PolyphaseNormalizedInput {
    Conv3dBpInputV2RunInfo runInfo{};
    ge::DataType xDtype = ge::DT_UNDEFINED;
    ge::DataType filterDtype = ge::DT_UNDEFINED;
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ge::DataType biasDtype = ge::DT_UNDEFINED;
    ge::Format xStorageFormat = ge::FORMAT_RESERVED;
    ge::Format filterStorageFormat = ge::FORMAT_RESERVED;
    ge::Format yStorageFormat = ge::FORMAT_RESERVED;
    ge::Format biasStorageFormat = ge::FORMAT_RESERVED;
    ge::Format xOriginFormat = ge::FORMAT_RESERVED;
    ge::Format filterOriginFormat = ge::FORMAT_RESERVED;
    ge::Format yOriginFormat = ge::FORMAT_RESERVED;
    ge::Format biasOriginFormat = ge::FORMAT_RESERVED;
    PolyphaseShapeSnapshot xStorageShape{};
    PolyphaseShapeSnapshot filterStorageShape{};
    PolyphaseShapeSnapshot yStorageShape{};
    PolyphaseShapeSnapshot xOriginShape{};
    PolyphaseShapeSnapshot filterOriginShape{};
    PolyphaseShapeSnapshot yOriginShape{};
    PolyphaseShapeSnapshot biasStorageShape{};
    PolyphaseShapeSnapshot biasOriginShape{};
    int64_t outputPadding[5] = {};
    int64_t offsetX = 0;
    bool hasBias = false;
    bool hasOffsetW = false;
    bool enableHf32 = false;
};

struct PolyphasePlatformSnapshot {
    uint32_t compileAicNum = 0U;
    uint32_t aicNum = 0U;
    uint32_t aivNum = 0U;
    uint64_t l1Bytes = 0U;
    uint64_t l0ABytes = 0U;
    uint64_t l0BBytes = 0U;
    uint64_t l0CBytes = 0U;
    uint64_t ubBytes = 0U;
    uint64_t dataBlockBytes = 0U;
    uint64_t vectorRegBytes = 0U;
    uint64_t workspaceBytes = 0U;
    NpuArch npuArch = static_cast<NpuArch>(0U);
};

struct PolyphasePlan {
    uint32_t baseM = 0U;
    uint32_t baseK = 0U;
    uint32_t singleCoreM = 0U;
    uint32_t nDim = 0U;
    uint32_t mDim = 0U;
    uint32_t coreNum = 0U;
    uint8_t residencyMode = 0U;
    uint8_t branch = 0U;
    uint8_t layoutVersion = 0U;
    uint32_t fullK = 0U;
    uint32_t kSegment = 0U;
    uint32_t kSegmentTail = 0U;
    uint32_t channelTile = 0U;
    bool coarseFilterMode = false;
    PolyphaseCapacityUsage usage{};
    Conv3DPolyphaseContract::PolyphaseMemoryLayout memoryLayout{};
};

struct PolyphaseSearchStats {
    uint64_t candidateGroups = 0U;
    uint64_t monotonicProbes = 0U;
    uint64_t monotonicProbeLimit = 0U;
    uint64_t linearCandidates = 0U;
    uint64_t linearCandidateLimit = 0U;
    uint64_t residencyCandidates[2] = {};
};

bool TryBuildPolyphasePlan(const PolyphaseNormalizedInput& input,
                           const PolyphasePlatformSnapshot& platform,
                           PolyphasePlan& plan,
                           PolyphaseSearchStats* stats = nullptr);

bool TryBuildPolyphasePlanExhaustive(const PolyphaseNormalizedInput& input,
                                     const PolyphasePlatformSnapshot& platform,
                                     PolyphasePlan& plan,
                                     PolyphaseSearchStats* stats = nullptr);

bool IsPolyphaseInputSupported(const PolyphaseNormalizedInput& input,
                               const PolyphasePlatformSnapshot& platform,
                               PolyphaseKind kind);

bool TryBuildPolyphasePlan(const PolyphaseNormalizedInput& input,
                           const PolyphasePlatformSnapshot& platform,
                           PolyphaseKind kind, PolyphasePlan& plan);

bool SerializePolyphaseTilingData(const PolyphaseNormalizedInput& input, PolyphaseKind kind,
                                  const PolyphasePlan& plan,
                                  optiling::Conv3DBackpropInputArch35TilingData& data);

bool GetPolyphaseCapacityUsage(const PolyphaseNormalizedInput& input,
                               const PolyphasePlatformSnapshot& platform,
                               PolyphaseKind kind, uint32_t baseM, uint32_t channelTile,
                               uint32_t singleCoreM, uint8_t residencyMode,
                               PolyphaseCapacityUsage& usage);

class Conv3DBackpropInputV2PolyphaseTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    Conv3DBackpropInputV2PolyphaseTiling(gert::TilingContext* context, optiling::OpTypeV2 opType,
                                        uint8_t requiredBranch);
    ~Conv3DBackpropInputV2PolyphaseTiling() override = default;

    void Reset(gert::TilingContext* context) override;

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    void ResetState();

    optiling::OpTypeV2 opType_;
    uint8_t requiredBranch_ = 0U;
    PolyphaseNormalizedInput normalizedInput_{};
    PolyphasePlatformSnapshot platformSnapshot_{};
    PolyphasePlan cachedPlan_{};
    optiling::Conv3DBackpropInputArch35TilingData tilingData_{};
    bool planValid_ = false;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
