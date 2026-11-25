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
 * \file dynamic_gru_v2_hidden_v2_tiling.cpp
 * \brief Tiling of DynamicGRUV2HiddenV2.
 */

#include <cstring>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "error_util.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/shape_util.h"
#include "dynamic_gru_v2_hidden_v2_tiling.h"
#include "../op_kernel/dynamic_gru_v2_hidden_v2_tiling_data.h"

namespace optiling {
namespace {
constexpr int64_t GRU_GATE_NUM = 3;
constexpr int64_t ALIGN_FP32 = 8;
constexpr int64_t ALIGN_FP16 = 16;
constexpr int64_t UB_RESERVE_BYTES = 16 * 1024;
constexpr int64_t DEFAULT_UB_BYTES = 192 * 1024;

ge::graphStatus ReportFail(const char* opName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

int64_t AlignUp(int64_t v, int64_t a)
{
    return (v + a - 1) / a * a;
}
} // namespace

class DynamicGruV2HiddenV2Tiling {
public:
    explicit DynamicGruV2HiddenV2Tiling(gert::TilingContext* context) : context_(context) {}

    ge::graphStatus Run()
    {
        const char* nodeName = context_->GetNodeName();
        if (nodeName == nullptr) {
            nodeName = "DynamicGruV2HiddenV2";
        }
        nodeName_ = nodeName;

        auto xw = context_->GetInputShape(0);
        OP_CHECK_IF(xw == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x_weight_input"), return ge::GRAPH_FAILED);
        auto wh = context_->GetInputShape(1);
        OP_CHECK_IF(wh == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "weight_hidden"), return ge::GRAPH_FAILED);

        auto xwShape = xw->GetStorageShape();
        auto whShape = wh->GetStorageShape();
        OP_CHECK_IF(xwShape.GetDimNum() != 3,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(xwShape),
                                                          "x_weight_input must be 3D [T, B, 3H]."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(whShape.GetDimNum() != 2,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "weight_hidden", Ops::Base::ToString(whShape),
                                                          "weight_hidden must be 2D [H, 3H]."),
                    return ge::GRAPH_FAILED);

        tiling_.timeStep = xwShape.GetDim(0);
        tiling_.batch = xwShape.GetDim(1);
        tiling_.hiddenSize = xwShape.GetDim(2) / GRU_GATE_NUM;
        OP_CHECK_IF(xwShape.GetDim(2) % GRU_GATE_NUM != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(xwShape),
                                                          "the last dimension of x_weight_input must be 3*H."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(whShape.GetDim(0) != tiling_.hiddenSize || whShape.GetDim(1) != 3 * tiling_.hiddenSize,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "weight_hidden", Ops::Base::ToString(whShape),
                                                          "weight_hidden must be [H, 3H]."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(tiling_.batch <= 0 || tiling_.timeStep <= 0 || tiling_.hiddenSize <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(xwShape),
                                                          "T, B and H must be positive."),
                    return ge::GRAPH_FAILED);

        if (CheckAttrs() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (CheckOptionalInputs() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        auto platformInfo = context_->GetPlatformInfo();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
        int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
        if (aivNum <= 0) {
            aivNum = 1;
        }
        uint64_t ubSize = DEFAULT_UB_BYTES;
        platformInfo->GetLocalMemSize(fe::LocalMemType::UB, ubSize);
        int64_t ubBytes = static_cast<int64_t>(ubSize);

        tiling_.usedCoreNum = tiling_.batch < aivNum ? tiling_.batch : aivNum;
        tiling_.rowsPerCore = (tiling_.batch + tiling_.usedCoreNum - 1) / tiling_.usedCoreNum;

        int64_t hp = AlignUp(tiling_.hiddenSize, ALIGN_FP32);
        // 每行常驻：xw/gates/tmp 各 3*HP 个 float；h0/h1/r/z/n/mask/nTmp 各 HP 个 float
        int64_t perRowBytes = (3 * 3 * hp + 7 * hp) * static_cast<int64_t>(sizeof(float));
        // 与行数无关的固定缓冲：wRow/bias 各 3*HP 个 float；halfTmp 为 AlignUp(3*HP,16) 个 half
        int64_t fixedBytes = (2 * 3 * hp) * static_cast<int64_t>(sizeof(float)) +
                             AlignUp(3 * hp, ALIGN_FP16) * static_cast<int64_t>(sizeof(short));
        int64_t budget = ubBytes - UB_RESERVE_BYTES - fixedBytes;
        OP_CHECK_IF(budget <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(xwShape),
                                                          "H is too large: fixed UB buffers exceed the budget."),
                    return ge::GRAPH_FAILED);
        int64_t maxTileRows = budget / perRowBytes;
        OP_CHECK_IF(maxTileRows < 1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(xwShape),
                                                          "H is too large: one tile row exceeds the UB budget."),
                    return ge::GRAPH_FAILED);
        tiling_.tileRows = tiling_.rowsPerCore < maxTileRows ? tiling_.rowsPerCore : maxTileRows;
        tiling_.tileChunks = (tiling_.rowsPerCore + tiling_.tileRows - 1) / tiling_.tileRows;

        auto tilingData = context_->GetTilingData<DynamicGruV2HiddenV2TilingData>();
        OP_CHECK_IF(tilingData == nullptr, ReportFail(nodeName, "GetTilingData returned nullptr."),
                    return ge::GRAPH_FAILED);
        if (memset_s(tilingData, sizeof(DynamicGruV2HiddenV2TilingData), 0, sizeof(DynamicGruV2HiddenV2TilingData)) !=
            EOK) {
            return ReportFail(nodeName, "failed to clear tiling data.");
        }
        *tilingData = tiling_;

        OP_LOGI(nodeName,
                "DynamicGruV2HiddenV2 tiling: aivNum=%ld usedCore=%ld rowsPerCore=%ld tileRows=%ld T=%ld B=%ld H=%ld",
                aivNum, tiling_.usedCoreNum, tiling_.rowsPerCore, tiling_.tileRows, tiling_.timeStep, tiling_.batch,
                tiling_.hiddenSize);
        context_->SetBlockDim(static_cast<uint32_t>(tiling_.usedCoreNum));
        // 单 kernel、无 key 分支：固定 tiling key
        context_->SetTilingKey(0);
        auto ascendcInfo = platform_ascendc::PlatformAscendC(platformInfo);
        size_t sysWorkspaceSize = static_cast<size_t>(ascendcInfo.GetLibApiWorkSpaceSize());
        size_t* workspaceSize = context_->GetWorkspaceSizes(1);
        OP_CHECK_IF(workspaceSize == nullptr, ReportFail(nodeName, "workspace size list is null."),
                    return ge::GRAPH_FAILED);
        *workspaceSize = sysWorkspaceSize;
        return ge::GRAPH_SUCCESS;
    }

private:
    ge::graphStatus CheckAttrs()
    {
        auto attrs = context_->GetAttrs();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);

        const char* direction = attrs->GetAttrPointer<char>(0);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, direction);
        if (std::strcmp(direction, "UNIDIRECTIONAL") == 0) {
            tiling_.direction = 0;
        } else if (std::strcmp(direction, "REDIRECTIONAL") == 0) {
            tiling_.direction = 1;
        } else {
            return ReportFail(nodeName_,
                              "direction only supports UNIDIRECTIONAL/REDIRECTIONAL in this AscendC implementation "
                              "(BIDIRECTIONAL must be split into two invocations).");
        }

        const int64_t* cellDepth = attrs->GetAttrPointer<int64_t>(1);
        if (cellDepth != nullptr && *cellDepth != 1) {
            return ReportFail(nodeName_, "cell_depth must be 1.");
        }
        const float* keepProb = attrs->GetAttrPointer<float>(2);
        if (keepProb != nullptr && *keepProb != 1.0f) {
            return ReportFail(nodeName_, "keep_prob must be 1.0.");
        }
        const float* cellClip = attrs->GetAttrPointer<float>(3);
        if (cellClip != nullptr && *cellClip != -1.0f) {
            return ReportFail(nodeName_, "cell_clip must be -1.0.");
        }
        const int64_t* numProj = attrs->GetAttrPointer<int64_t>(4);
        if (numProj != nullptr && *numProj != 0) {
            return ReportFail(nodeName_, "num_proj must be 0.");
        }
        const bool* timeMajor = attrs->GetAttrPointer<bool>(5);
        if (timeMajor != nullptr && !*timeMajor) {
            return ReportFail(nodeName_, "time_major must be true.");
        }
        const char* activation = attrs->GetAttrPointer<char>(6);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, activation);
        if (std::strcmp(activation, "tanh") != 0) {
            return ReportFail(nodeName_, "activation only supports tanh.");
        }
        const char* gateOrder = attrs->GetAttrPointer<char>(7);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, gateOrder);
        if (std::strcmp(gateOrder, "zrh") == 0) {
            tiling_.gateZ = 0;
            tiling_.gateR = 1;
            tiling_.gateN = 2;
        } else if (std::strcmp(gateOrder, "rzh") == 0) {
            tiling_.gateR = 0;
            tiling_.gateZ = 1;
            tiling_.gateN = 2;
        } else {
            return ReportFail(nodeName_, "gate_order only supports zrh/rzh.");
        }
        const bool* resetAfter = attrs->GetAttrPointer<bool>(8);
        if (resetAfter != nullptr && !*resetAfter) {
            return ReportFail(nodeName_, "reset_after must be true.");
        }
        const bool* isTraining = attrs->GetAttrPointer<bool>(9);
        tiling_.isTraining = (isTraining != nullptr && *isTraining) ? 1 : 0;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckOptionalInputs()
    {
        const int64_t h3 = 3 * tiling_.hiddenSize;
        auto bias = context_->GetOptionalInputShape(2);
        tiling_.hasBias = bias != nullptr ? 1 : 0;
        if (bias != nullptr) {
            auto biasShape = bias->GetStorageShape();
            OP_CHECK_IF(biasShape.GetDimNum() != 1 || biasShape.GetDim(0) != h3,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName_, "bias_hidden",
                                                              Ops::Base::ToString(biasShape),
                                                              "bias_hidden must be 1D [3H]."),
                        return ge::GRAPH_FAILED);
        }

        auto seq = context_->GetOptionalInputShape(3);
        tiling_.hasSeq = 0;
        tiling_.seqIsMask = 0;
        if (seq != nullptr) {
            auto seqDesc = context_->GetOptionalInputDesc(3);
            OP_CHECK_IF(seqDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName_, "seq_length"),
                        return ge::GRAPH_FAILED);
            auto seqShape = seq->GetStorageShape();
            if (seqDesc->GetDataType() == ge::DT_INT32) {
                OP_CHECK_IF(seqShape.GetDimNum() != 1 || seqShape.GetDim(0) < tiling_.batch,
                            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                                nodeName_, "seq_length", Ops::Base::ToString(seqShape),
                                "an int32 seq_length must be 1D with at least B elements."),
                            return ge::GRAPH_FAILED);
                tiling_.hasSeq = 1;
            } else if (seqDesc->GetDataType() == ge::DT_FLOAT16) {
                OP_CHECK_IF(seqShape.GetDimNum() != 3 || seqShape.GetDim(0) != tiling_.timeStep ||
                                seqShape.GetDim(1) != tiling_.batch || seqShape.GetDim(2) != tiling_.hiddenSize,
                            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                                nodeName_, "seq_length", Ops::Base::ToString(seqShape),
                                "a float16 seq_length mask must be [T, B, H]."),
                            return ge::GRAPH_FAILED);
                tiling_.hasSeq = 1;
                tiling_.seqIsMask = 1;
            } else {
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    nodeName_, "seq_length",
                    std::to_string(static_cast<int32_t>(seqDesc->GetDataType())).c_str(),
                    "seq_length only supports INT32 or FLOAT16.");
                return ge::GRAPH_FAILED;
            }
        }

        auto initH = context_->GetOptionalInputShape(4);
        tiling_.hasInit = initH != nullptr ? 1 : 0;
        if (initH != nullptr) {
            auto initShape = initH->GetStorageShape();
            const bool is3D = initShape.GetDimNum() == 3 && initShape.GetDim(0) == 1 &&
                              initShape.GetDim(1) == tiling_.batch && initShape.GetDim(2) == tiling_.hiddenSize;
            const bool is2D = initShape.GetDimNum() == 2 && initShape.GetDim(0) == tiling_.batch &&
                              initShape.GetDim(1) == tiling_.hiddenSize;
            OP_CHECK_IF(!is3D && !is2D,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName_, "init_h", Ops::Base::ToString(initShape),
                                                              "init_h must be [1, B, H] or [B, H]."),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    gert::TilingContext* context_{nullptr};
    const char* nodeName_{"DynamicGruV2HiddenV2"};
    DynamicGruV2HiddenV2TilingData tiling_{};
};

ge::graphStatus TilingForDynamicGruV2HiddenV2(gert::TilingContext* context)
{
    DynamicGruV2HiddenV2Tiling tiling(context);
    return tiling.Run();
}

ge::graphStatus TilingPrepareForDynamicGruV2HiddenV2(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DynamicGruV2HiddenV2).Tiling(TilingForDynamicGruV2HiddenV2)
    .TilingParse<DynamicGruV2HiddenV2CompileInfo>(TilingPrepareForDynamicGruV2HiddenV2);
} // namespace optiling
