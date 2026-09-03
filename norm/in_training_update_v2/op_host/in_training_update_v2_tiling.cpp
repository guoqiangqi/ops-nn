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
 * \file in_training_update_v2_tiling.cpp
 * \brief INTrainingUpdateV2 Host Tiling（Ascend950 / arch35，迭代二：四模板全量整合）。
 *
 * 链路（DESIGN §3.4）：shape → 左补维 → 逐轴 flag → 同 flag 合轴 → stride → route →
 * 逐输入 copyMode → UB 容量（六组基线，DC-18）→ UB 切分 → 多核（每流 streamFormer/
 * activeBlocks/streamTail，DC-13）→ TilingData 唯一恢复（DC-07）。
 *
 * 错误类别（spec error_codes）：optional 半组 → null_input；空/零维/非法 rank/format/
 * 统计 shape 不符/仿射广播不兼容 → shape_mismatch；dtype 组合非法 → dtype_not_supported。
 * 迭代二在同一组 4 个 TilingKey 下承接 OPTIONAL_MODE=0/1/2/3 与 FLOAT16/FLOAT32 全量
 * 组合（迭代一的 [NotImplemented-Iter1] 设计性拦截已按 PLAN 迭代二验收移除）。
 */

#include <algorithm>
#include <string>
#include "in_training_update_v2_tiling.h"

using namespace ge;
using namespace Ops::Base;

namespace optiling {
namespace {
constexpr uint64_t ITUV2_F32_BYTES = 4;
constexpr uint64_t ITUV2_F16_BYTES = 2;

std::string Ituv2DimsToStr(const int64_t* dims, uint32_t rank)
{
    std::string s = "[";
    for (uint32_t i = 0; i < rank; ++i) {
        if (i != 0) {
            s += ",";
        }
        s += std::to_string(dims[i]);
    }
    s += "]";
    return s;
}

// 实际输入集合（声明序；optional 以 GetOptionalInputShape 非 null 判定存在）
struct Ituv2InputBundle {
    bool present[ITUV2_INPUT_NUM] = {false};
    ge::DataType dtype[ITUV2_INPUT_NUM] = {ge::DT_UNDEFINED};
    int64_t dims[ITUV2_INPUT_NUM][ITUV2_MAX_RANK] = {{0}};
    uint32_t rank[ITUV2_INPUT_NUM] = {0};
    uint32_t activeMask = 0;
};

ge::graphStatus Ituv2CollectInputs(gert::TilingContext* context, Ituv2InputBundle& in)
{
    for (uint32_t i = 0; i < ITUV2_INPUT_NUM; ++i) {
        const gert::StorageShape* shapePtr = nullptr;
        if (i <= ITUV2_IDX_SQUARE_SUM) {
            shapePtr = context->GetInputShape(i);
        } else {
            // optional 缺失判定必须使用 GetOptionalInputShape（GetOptionalInputDesc 恒非 null）
            shapePtr = context->GetOptionalInputShape(i);
        }
        if (shapePtr == nullptr) {
            if (i <= ITUV2_IDX_SQUARE_SUM) {
                OP_LOGE(context->GetNodeName(), "[null_input] required input index %u is missing.", i);
                return ge::GRAPH_FAILED;
            }
            in.present[i] = false;
            continue;
        }
        in.present[i] = true;
        in.activeMask |= (1U << i);
        const gert::Shape& shape = shapePtr->GetStorageShape();
        in.rank[i] = static_cast<uint32_t>(shape.GetDimNum());
        for (uint32_t a = 0; a < in.rank[i] && a < ITUV2_MAX_RANK; ++a) {
            in.dims[i][a] = shape.GetDim(a);
        }
        // desc 必须用 IR 索引语义的 Required/Optional 变体读取：GetInputDesc(index) 按
        // 实例化后的 packed 列表索引，optional 半组缺省（如仅提供 beta：IR=4 而 packed=3）
        // 会取到 nullptr，使配对检查前以 "desc is nullptr" 失败（违反 DC-03 错误类别）。
        const auto* desc = (i <= ITUV2_IDX_SQUARE_SUM) ? context->GetRequiredInputDesc(i) :
                                                         context->GetOptionalInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        in.dtype[i] = desc->GetDataType();
    }
    return ge::GRAPH_SUCCESS;
}

// ── 契约校验 ─────────────────────────────────────────────────────────────
// 1) optional 半组 → null_input（不归类为 shape 错误）
ge::graphStatus Ituv2CheckPairing(gert::TilingContext* context, const Ituv2InputBundle& in)
{
    if (in.present[ITUV2_IDX_GAMMA] != in.present[ITUV2_IDX_BETA]) {
        OP_LOGE(context->GetNodeName(),
                "[null_input] gamma and beta must be provided together or both absent (gamma=%s, beta=%s).",
                in.present[ITUV2_IDX_GAMMA] ? "present" : "absent", in.present[ITUV2_IDX_BETA] ? "present" : "absent");
        return ge::GRAPH_FAILED;
    }
    if (in.present[ITUV2_IDX_MEAN] != in.present[ITUV2_IDX_VARIANCE]) {
        OP_LOGE(context->GetNodeName(),
                "[null_input] mean and variance must be provided together or both absent (mean=%s, variance=%s).",
                in.present[ITUV2_IDX_MEAN] ? "present" : "absent",
                in.present[ITUV2_IDX_VARIANCE] ? "present" : "absent");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 2) dtype 组合 → dtype_not_supported
ge::graphStatus Ituv2CheckDtype(gert::TilingContext* context, const Ituv2InputBundle& in)
{
    const ge::DataType xDtype = in.dtype[ITUV2_IDX_X];
    if (xDtype != ge::DT_FLOAT && xDtype != ge::DT_FLOAT16) {
        OP_LOGE(context->GetNodeName(), "[dtype_not_supported] input x dtype %s is not FLOAT/FLOAT16.",
                ge::TypeUtils::DataTypeToSerialString(xDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    static const char* statNames[6] = {"sum", "square_sum", "gamma", "beta", "mean", "variance"};
    for (uint32_t i = ITUV2_IDX_SUM; i < ITUV2_INPUT_NUM; ++i) {
        if (!in.present[i]) {
            continue;
        }
        if (in.dtype[i] != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "[dtype_not_supported] optional/required input %s dtype %s is not FLOAT.",
                    statNames[i - 1], ge::TypeUtils::DataTypeToSerialString(in.dtype[i]).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    const auto* yDesc = context->GetOutputDesc(ITUV2_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    if (yDesc->GetDataType() != xDtype) {
        OP_LOGE(context->GetNodeName(), "[dtype_not_supported] output y dtype %s != x dtype %s.",
                ge::TypeUtils::DataTypeToSerialString(yDesc->GetDataType()).c_str(),
                ge::TypeUtils::DataTypeToSerialString(xDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    for (uint32_t o = ITUV2_IDX_BATCH_MEAN; o <= ITUV2_IDX_BATCH_VARIANCE; ++o) {
        const auto* oDesc = context->GetOutputDesc(o);
        OP_CHECK_NULL_WITH_CONTEXT(context, oDesc);
        if (oDesc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "[dtype_not_supported] statistics output dtype %s is not FLOAT.",
                    ge::TypeUtils::DataTypeToSerialString(oDesc->GetDataType()).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 3) shape/format → shape_mismatch；同时解析 N/C/R 与 formatId
struct Ituv2Layout {
    uint32_t formatId = 0;
    uint32_t channelAxis = 1;
    uint32_t spatialAxes[3] = {2, 3, 4};
    uint32_t spatialCount = 2;
    int64_t n = 0;
    int64_t c = 0;
    int64_t r = 0; // 空间元素数
};

ge::graphStatus Ituv2CheckLayout(gert::TilingContext* context, const Ituv2InputBundle& in, Ituv2Layout& layout,
                                 ge::Format xFormat)
{
    const uint32_t xRank = in.rank[ITUV2_IDX_X];
    // rank ∈ {4,5}
    if (xRank != 4 && xRank != 5) {
        OP_LOGE(context->GetNodeName(), "[shape_mismatch] rank of x is %u, only rank 4/5 are supported.", xRank);
        return ge::GRAPH_FAILED;
    }
    // format ∈ 四种公共组合，且 rank 匹配
    if (xFormat == ge::FORMAT_NCHW && xRank == 4) {
        layout.formatId = ITUV2_FORMAT_NCHW;
        layout.channelAxis = 1;
        layout.spatialAxes[0] = 2;
        layout.spatialAxes[1] = 3;
        layout.spatialCount = 2;
    } else if (xFormat == ge::FORMAT_NHWC && xRank == 4) {
        layout.formatId = ITUV2_FORMAT_NHWC;
        layout.channelAxis = 3;
        layout.spatialAxes[0] = 1;
        layout.spatialAxes[1] = 2;
        layout.spatialCount = 2;
    } else if (xFormat == ge::FORMAT_NCDHW && xRank == 5) {
        layout.formatId = ITUV2_FORMAT_NCDHW;
        layout.channelAxis = 1;
        layout.spatialAxes[0] = 2;
        layout.spatialAxes[1] = 3;
        layout.spatialAxes[2] = 4;
        layout.spatialCount = 3;
    } else if (xFormat == ge::FORMAT_NDHWC && xRank == 5) {
        layout.formatId = ITUV2_FORMAT_NDHWC;
        layout.channelAxis = 4;
        layout.spatialAxes[0] = 1;
        layout.spatialAxes[1] = 2;
        layout.spatialAxes[2] = 3;
        layout.spatialCount = 3;
    } else {
        OP_LOGE(context->GetNodeName(),
                "[shape_mismatch] format %s with rank %u is not one of NCHW/NHWC(4D), NCDHW/NDHWC(5D).",
                ge::TypeUtils::FormatToSerialString(xFormat).c_str(), xRank);
        return ge::GRAPH_FAILED;
    }
    // x 维度全为正
    for (uint32_t a = 0; a < xRank; ++a) {
        if (in.dims[ITUV2_IDX_X][a] <= 0) {
            OP_LOGE(context->GetNodeName(),
                    "[shape_mismatch] x shape %s has non-positive dim %ld (empty/zero-dim tensor is illegal).",
                    Ituv2DimsToStr(in.dims[ITUV2_IDX_X], xRank).c_str(), static_cast<long>(in.dims[ITUV2_IDX_X][a]));
            return ge::GRAPH_FAILED;
        }
    }
    layout.n = in.dims[ITUV2_IDX_X][0];
    layout.c = in.dims[ITUV2_IDX_X][layout.channelAxis];
    layout.r = 1;
    for (uint32_t k = 0; k < layout.spatialCount; ++k) {
        layout.r *= in.dims[ITUV2_IDX_X][layout.spatialAxes[k]];
    }
    if (layout.n <= 0 || layout.c <= 0 || layout.r <= 0) {
        OP_LOGE(context->GetNodeName(), "[shape_mismatch] N=%ld C=%ld R=%ld must all be positive.",
                static_cast<long>(layout.n), static_cast<long>(layout.c), static_cast<long>(layout.r));
        return ge::GRAPH_FAILED;
    }

    // 统计/仿射/状态输入：同 rank、全正维、逐轴 ∈ {1, xdim}，且符合 T(F)/A(F,B)
    static const char* names[ITUV2_INPUT_NUM] = {"x", "sum", "square_sum", "gamma", "beta", "mean", "variance"};
    for (uint32_t i = ITUV2_IDX_SUM; i < ITUV2_INPUT_NUM; ++i) {
        if (!in.present[i]) {
            continue;
        }
        const bool isAffine = (i == ITUV2_IDX_GAMMA || i == ITUV2_IDX_BETA);
        if (in.rank[i] != xRank) {
            OP_LOGE(context->GetNodeName(), "[shape_mismatch] rank of %s is %u, must equal rank of x (%u).", names[i],
                    in.rank[i], xRank);
            return ge::GRAPH_FAILED;
        }
        for (uint32_t a = 0; a < xRank; ++a) {
            if (in.dims[i][a] <= 0) {
                OP_LOGE(context->GetNodeName(), "[shape_mismatch] %s shape %s has non-positive dim %ld.", names[i],
                        Ituv2DimsToStr(in.dims[i], xRank).c_str(), static_cast<long>(in.dims[i][a]));
                return ge::GRAPH_FAILED;
            }
            if (in.dims[i][a] != 1 && in.dims[i][a] != in.dims[ITUV2_IDX_X][a]) {
                OP_LOGE(context->GetNodeName(),
                        "[shape_mismatch] dim %u of %s is %ld, must be 1 (broadcast) or equal to x dim %ld.", a,
                        names[i], static_cast<long>(in.dims[i][a]), static_cast<long>(in.dims[ITUV2_IDX_X][a]));
                return ge::GRAPH_FAILED;
            }
        }
        // N 轴：统计/状态必须等于 N；仿射允许 1（沿 N 广播）或 N
        const int64_t dim0 = in.dims[i][0];
        if (isAffine) {
            if (dim0 != 1 && dim0 != layout.n) {
                OP_LOGE(context->GetNodeName(),
                        "[shape_mismatch] batch dim of %s is %ld, must be 1 or N=%ld (incompatible broadcast).",
                        names[i], static_cast<long>(dim0), static_cast<long>(layout.n));
                return ge::GRAPH_FAILED;
            }
        } else if (dim0 != layout.n) {
            OP_LOGE(context->GetNodeName(), "[shape_mismatch] batch dim of %s is %ld, must equal N=%ld (T(F)).",
                    names[i], static_cast<long>(dim0), static_cast<long>(layout.n));
            return ge::GRAPH_FAILED;
        }
        // C 轴必须等于 C；空间轴必须为 1
        if (in.dims[i][layout.channelAxis] != layout.c) {
            OP_LOGE(context->GetNodeName(), "[shape_mismatch] channel dim of %s is %ld, must equal C=%ld.", names[i],
                    static_cast<long>(in.dims[i][layout.channelAxis]), static_cast<long>(layout.c));
            return ge::GRAPH_FAILED;
        }
        for (uint32_t k = 0; k < layout.spatialCount; ++k) {
            const uint32_t a = layout.spatialAxes[k];
            if (in.dims[i][a] != 1) {
                OP_LOGE(context->GetNodeName(),
                        "[shape_mismatch] spatial dim %u of %s is %ld, must be 1 (stats keep N/C only).", a, names[i],
                        static_cast<long>(in.dims[i][a]));
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ── 左补维 → 逐轴 flag → 同 flag 合轴 → stride ───────────────────────────
// flag 位仅在真实广播轴置位（输入维为 1 且输出维 > 1）；输出维为 1 的退化轴不置位，
// 从而 R=1 合法退化 shape（x 与 sum 同 shape）合轴后 shapeLen==1 命中 SCH_ONE_DIM。
// 合轴仅在原始逻辑 rank 的有效轴上执行（左补维只用于 raw*Dims 序列化），且只有完整
// flag 相同的相邻轴才合并（DC-05）。
void Ituv2MergeAxes(const Ituv2InputBundle& in, uint32_t xRank, Ituv2MergedInfo& merged)
{
    uint32_t flags[ITUV2_MAX_RANK] = {0};
    for (uint32_t a = 0; a < xRank; ++a) {
        uint32_t flag = 0;
        for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
            if (!in.present[j]) {
                continue;
            }
            if (in.dims[j][a] == 1 && in.dims[ITUV2_IDX_X][a] > 1) {
                flag |= (1U << j);
            }
        }
        flags[a] = flag;
    }
    // 左补维后（rank4 → [1,d0,d1,d2,d3]）的 flag 仅用于 trace 序列化
    for (uint32_t k = 0; k < ITUV2_MAX_RANK; ++k) {
        merged.axisFlags[k] = (k == 0 && xRank == 4) ? 0 : flags[k - (ITUV2_MAX_RANK - xRank)];
    }

    // 单趟合并相邻同 flag 轴（合并轴的 flag 与成员一致，可直接比较 flags[a]==flags[a-1]）
    uint64_t mOut[ITUV2_MAX_RANK];
    uint64_t mIn[ITUV2_INPUT_NUM][ITUV2_MAX_RANK];
    mOut[0] = in.dims[ITUV2_IDX_X][0];
    for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
        mIn[j][0] = in.present[j] ? in.dims[j][0] : 1;
    }
    uint32_t m = 1;
    for (uint32_t a = 1; a < xRank; ++a) {
        if (flags[a] == flags[a - 1]) {
            mOut[m - 1] *= in.dims[ITUV2_IDX_X][a];
            for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
                mIn[j][m - 1] *= in.present[j] ? in.dims[j][a] : 1;
            }
        } else {
            mOut[m] = in.dims[ITUV2_IDX_X][a];
            for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
                mIn[j][m] = in.present[j] ? in.dims[j][a] : 1;
            }
            ++m;
        }
    }
    merged.shapeLen = m;
    for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
        merged.outputDims[a] = (a < m) ? mOut[a] : 1;
    }
    for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
        for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
            merged.inputDims[j][a] = (a < m) ? mIn[j][a] : 1;
        }
    }

    // 输出 stride：连续右侧维度积
    uint64_t stride = 1;
    for (int64_t a = static_cast<int64_t>(m) - 1; a >= 0; --a) {
        merged.outputStrides[a] = stride;
        stride *= merged.outputDims[a];
    }
    // 输入 stride：广播轴（源维 1 且输出维 > 1）置 0，否则为源自身右侧维度积
    for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
        if (!in.present[j]) {
            for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
                merged.inputStrides[j][a] = 0;
            }
            continue;
        }
        uint64_t srcCount = 1;
        for (int64_t a = static_cast<int64_t>(m) - 1; a >= 0; --a) {
            const bool bcast = (merged.inputDims[j][a] == 1 && merged.outputDims[a] > 1);
            merged.inputStrides[j][a] = bcast ? 0 : srcCount;
            srcCount *= merged.inputDims[j][a];
        }
    }
}

// ── UB 切分（DC-12：OneDim 128B / 多维 256B 对齐；tail 用有效长度）────────
Ituv2Split Ituv2ComputeSplit(const Ituv2MergedInfo& merged, uint64_t maxElemNum, bool oneDim)
{
    Ituv2Split s;
    if (oneDim) {
        const uint64_t dimLength = merged.outputDims[0];
        s.ubSplitAxis = 0;
        s.curProduct = 1;
        s.ubFormer = maxElemNum;
        s.ubOuter = CeilDiv(dimLength, maxElemNum);
        s.ubTail = dimLength - (s.ubOuter - 1) * s.ubFormer;
        s.fusedProduct = s.ubOuter;
        return s;
    }
    uint64_t curProduct = 1;
    bool allFit = true;
    s.ubSplitAxis = 0;
    for (int64_t i = static_cast<int64_t>(merged.shapeLen) - 1; i >= 0; --i) {
        curProduct *= merged.outputDims[i];
        if (curProduct > maxElemNum) {
            s.ubSplitAxis = static_cast<uint64_t>(i);
            curProduct /= merged.outputDims[i];
            allFit = false;
            break;
        }
    }
    if (allFit) {
        // 全部轴可容纳时固定在最外轴切分（唯一切分定义）
        s.ubSplitAxis = 0;
        curProduct /= merged.outputDims[0];
    }
    s.curProduct = curProduct;
    s.ubFormer = maxElemNum / curProduct; // ≥ 1（切分轴内层积 ≤ maxElemNum）
    const uint64_t splitDim = merged.outputDims[s.ubSplitAxis];
    s.ubOuter = CeilDiv(splitDim, s.ubFormer);
    s.ubTail = splitDim - (s.ubOuter - 1) * s.ubFormer;
    uint64_t outerProduct = 1;
    for (uint64_t a = 0; a < s.ubSplitAxis; ++a) {
        outerProduct *= merged.outputDims[a];
    }
    s.fusedProduct = s.ubOuter * outerProduct;
    return s;
}

// 每流独立 former/activeBlocks/tail（DC-13）
struct Ituv2StreamPlan {
    uint64_t taskCount = 0;
    uint64_t streamFormer = 0;
    uint64_t activeBlocks = 0;
    uint64_t streamTail = 0;
};

Ituv2StreamPlan Ituv2PlanStream(uint64_t taskCount, uint64_t blockDim)
{
    Ituv2StreamPlan p;
    p.taskCount = taskCount;
    if (taskCount == 0 || blockDim == 0) {
        return p;
    }
    const uint64_t effDim = (blockDim > taskCount) ? taskCount : blockDim;
    p.streamFormer = CeilDiv(taskCount, effDim);
    p.activeBlocks = CeilDiv(taskCount, p.streamFormer);
    p.streamTail = taskCount - (p.activeBlocks - 1) * p.streamFormer;
    return p;
}
} // namespace

// ═══════════════════════════ TilingFunc ═══════════════════════════
static ge::graphStatus Tiling4INTrainingUpdateV2(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4INTrainingUpdateV2 enter.");
    // ---- 平台参数（仅 Host 查询；不写死核数或 UB）----
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t coreNum = static_cast<uint64_t>(ascendcPlatform.GetCoreNumAiv());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(coreNum == 0 || ubSize == 0,
                OP_LOGE(context->GetNodeName(), "invalid platform info: coreNum=%lu ubSize=%lu", coreNum, ubSize),
                return ge::GRAPH_FAILED);
    const uint32_t vregBytes = Ops::Base::GetVRegSize(context);                 // 256
    const uint32_t cacheLineBytes = Ops::Base::GetSectorCacheLineSize(context); // 128
    const uint32_t nddmaDcacheBytes = Ops::Base::GetNddmaDcacheSize(context);   // 8192

    // ---- 属性（默认值与 canndev REG_OP 一致）----
    float momentum = 0.1f;
    float epsilon = 1.0e-5f;
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* momentumPtr = attrs->GetAttrPointer<float>(0);
    const float* epsilonPtr = attrs->GetAttrPointer<float>(1);
    if (momentumPtr != nullptr) {
        momentum = *momentumPtr;
    }
    if (epsilonPtr != nullptr) {
        epsilon = *epsilonPtr;
    }

    // ---- 输入收集 + 契约校验 ----
    Ituv2InputBundle in;
    OP_CHECK_IF(Ituv2CollectInputs(context, in) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "collect inputs failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(Ituv2CheckPairing(context, in) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "optional pairing check failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(Ituv2CheckDtype(context, in) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "dtype check failed"), return ge::GRAPH_FAILED);
    const auto* xDesc = context->GetInputDesc(ITUV2_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    Ituv2Layout layout;
    OP_CHECK_IF(Ituv2CheckLayout(context, in, layout, xDesc->GetFormat().GetStorageFormat()) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "layout/shape check failed"), return ge::GRAPH_FAILED);

    // ---- optionalMode（0..3，唯一 TilingKey 维度）----
    const bool affinePresent = in.present[ITUV2_IDX_GAMMA] && in.present[ITUV2_IDX_BETA];
    const bool runningStatePresent = in.present[ITUV2_IDX_MEAN] && in.present[ITUV2_IDX_VARIANCE];
    const uint32_t optionalMode = (affinePresent ? 1U : 0U) + (runningStatePresent ? 2U : 0U);

    // ---- 左补维 → 逐轴 flag → 同 flag 合轴 → stride ----
    const uint32_t xRank = in.rank[ITUV2_IDX_X];
    Ituv2MergedInfo merged;
    Ituv2MergeAxes(in, xRank, merged);

    // ---- 逐输入 route / copyMode（DC-06）----
    const bool oneDim = (merged.shapeLen == 1);
    uint32_t copyMode[ITUV2_AUX_NUM] = {ITUV2_COPY_UNUSED, ITUV2_COPY_UNUSED, ITUV2_COPY_UNUSED, ITUV2_COPY_UNUSED};
    uint32_t schMode;
    if (oneDim) {
        schMode = ITUV2_SCH_ONE_DIM;
    } else {
        schMode = ITUV2_SCH_MULTI_NDDMA;
    }
    bool anyDynamic = false;
    for (uint32_t auxIdx = 0; auxIdx < ITUV2_AUX_NUM; ++auxIdx) {
        const uint32_t slot = ITUV2_INPUT_SUM + auxIdx;
        if (!in.present[slot]) {
            copyMode[auxIdx] = ITUV2_COPY_UNUSED;
            continue;
        }
        if (oneDim) {
            copyMode[auxIdx] = (merged.inputDims[slot][0] == 1) ? ITUV2_COPY_SCALAR : ITUV2_COPY_LINEAR;
            continue;
        }
        bool hasBroadcast = false;
        bool nLast = false;
        for (uint32_t a = 0; a < merged.shapeLen; ++a) {
            if (merged.inputDims[slot][a] == 1 && merged.outputDims[a] > 1) {
                hasBroadcast = true;
            }
        }
        if (!hasBroadcast) {
            copyMode[auxIdx] = ITUV2_COPY_LINEAR;
            continue;
        }
        // NLast：NHWC/NDHWC 且最内轴源 stride 非 0、至少一个非最内轴源 stride 为 0
        if (layout.formatId == ITUV2_FORMAT_NHWC || layout.formatId == ITUV2_FORMAT_NDHWC) {
            const uint32_t last = merged.shapeLen - 1;
            if (merged.inputStrides[slot][last] != 0) {
                for (uint32_t a = 0; a < last; ++a) {
                    if (merged.inputStrides[slot][a] == 0) {
                        nLast = true;
                        break;
                    }
                }
            }
        }
        const uint64_t tailBytes = merged.outputDims[merged.shapeLen - 1] * ITUV2_F32_BYTES;
        if (nLast && tailBytes >= nddmaDcacheBytes / 2) { // dcache/2 = 4096B 阈值（DC-08）
            copyMode[auxIdx] = ITUV2_COPY_DYNAMIC_UB;
            anyDynamic = true;
        } else {
            copyMode[auxIdx] = ITUV2_COPY_NDDMA;
        }
    }
    if (!oneDim && anyDynamic) {
        schMode = ITUV2_SCH_MULTI_DYNAMIC;
    }

    // ---- UB 容量（六组基线公式，DC-18）----
    // OneDim/NDDMA: 4E*sizeof(T)+12E+4096；dynamic 另有 auxSrc: +4E。
    // x/y 元素宽度随 DTYPE_X 取 fp16=2/fp32=4；辅助输入恒 FP32。
    // 对齐元素粒度：OneDim 128B、多维 256B（除以最小 dtype 宽度）。
    // 六组基线：OneDim 8896/12480、NDDMA 8896/12416、dynamic 7744/10368。
    const uint64_t elemBytes = (in.dtype[ITUV2_IDX_X] == ge::DT_FLOAT16) ? ITUV2_F16_BYTES : ITUV2_F32_BYTES;
    const uint32_t auxCount = 3 + ((schMode == ITUV2_SCH_MULTI_DYNAMIC) ? 1 : 0);
    const uint64_t bytesPerElem = 4 * elemBytes + auxCount * ITUV2_F32_BYTES; // 28 或 32
    const uint64_t alignBytes = oneDim ? cacheLineBytes : vregBytes;          // 128 / 256
    const uint64_t alignElems = alignBytes / elemBytes;                       // 32 / 64
    const uint64_t budget = (ubSize > ITUV2_UB_RESERVE_BYTES) ? (ubSize - ITUV2_UB_RESERVE_BYTES) : 0;
    // DYNAMIC_UB_BRC 预留 Broadcast 内部栈头空间：Broadcast 家族经 PopStackBuffer 从
    // TPipe 队列区之后的 UB 尾部获取栈缓冲；若 InitBuffer 顶格占满（32E+4096==ubSize），
    // 栈区长度为 0，实测 kernel 挂起（device op timeout / EZ9999）。故 dynamic 路径在
    // 容量公式外预留栈头空间并缩小 E（总占用仍满足 DC-18 的 ≤253952 上限；
    // 基线 (Dynamic,F32,7808,253952,余0) 需按本实证修订，见 issues 记录）。
    constexpr uint64_t ITUV2_DYNAMIC_STACK_HEADROOM = 1024;
    OP_CHECK_IF(schMode == ITUV2_SCH_MULTI_DYNAMIC && budget < ITUV2_DYNAMIC_STACK_HEADROOM + bytesPerElem,
                OP_LOGE(context->GetNodeName(), "UB budget %lu too small for dynamic broadcast path", budget),
                return ge::GRAPH_FAILED);
    const uint64_t effBudget = (schMode == ITUV2_SCH_MULTI_DYNAMIC) ? (budget - ITUV2_DYNAMIC_STACK_HEADROOM) : budget;
    OP_CHECK_IF(budget < bytesPerElem, OP_LOGE(context->GetNodeName(), "UB budget %lu too small", budget),
                return ge::GRAPH_FAILED);
    uint64_t maxElemNum = FloorAlign(effBudget / bytesPerElem, alignElems);
    OP_CHECK_IF(maxElemNum == 0, OP_LOGE(context->GetNodeName(), "maxElemNum underflows to 0"),
                return ge::GRAPH_FAILED);
    const uint64_t totalUbBytes = maxElemNum * bytesPerElem + ITUV2_UB_RESERVE_BYTES;
    OP_CHECK_IF(totalUbBytes > ubSize,
                OP_LOGE(context->GetNodeName(), "UB budget overflow: %lu > %lu", totalUbBytes, ubSize),
                return ge::GRAPH_FAILED);
    // 按基线容量执行（§3.4 利用率有界回缩为性能项，不改变数学/精度/内存契约）

    // ---- UB 切分 + 多核 ----
    const Ituv2Split split = Ituv2ComputeSplit(merged, maxElemNum, oneDim);
    OP_CHECK_IF(split.ubFormer == 0 || split.ubTail == 0,
                OP_LOGE(context->GetNodeName(), "invalid split: former=%lu tail=%lu", split.ubFormer, split.ubTail),
                return ge::GRAPH_FAILED);
    // stats tile：输出 staging 复用 y 槽位（[batch_mean|batch_variance] 各 statsTile 个 float，
    // 2*statsTile*4B <= E*sizeof(T)）；fp32 为 E/2、fp16 为 E/4。向下对齐到 VF 64 lane：
    // Kernel 侧 StatsComputeB 以 varOffset(=statsTile) 起做整 VL LoadAlign，statsTile 必须
    // 为 64 的倍数，否则读端越过 staging 末尾（mask 兜底无功能影响，但依赖 TPipe 池连续性）。
    constexpr uint64_t ITUV2_VF_FP32_LANES = 64;
    const uint64_t statsTile = FloorAlign((maxElemNum * elemBytes / ITUV2_F32_BYTES) / 2, ITUV2_VF_FP32_LANES);
    OP_CHECK_IF(statsTile == 0, OP_LOGE(context->GetNodeName(), "statsTile underflows to 0"), return ge::GRAPH_FAILED);
    const uint64_t statsElements = static_cast<uint64_t>(layout.n) * static_cast<uint64_t>(layout.c);
    const uint64_t statsTaskCount = CeilDiv(statsElements, statsTile);
    const uint64_t yTaskCount = oneDim ? split.ubOuter : split.fusedProduct;
    OP_CHECK_IF(yTaskCount == 0, OP_LOGE(context->GetNodeName(), "yTaskCount is 0"), return ge::GRAPH_FAILED);
    uint64_t blockDim = std::max<uint64_t>(1, std::min<uint64_t>(coreNum, std::max(yTaskCount, statsTaskCount)));
    const Ituv2StreamPlan yPlan = Ituv2PlanStream(yTaskCount, blockDim);
    const Ituv2StreamPlan statsPlan = Ituv2PlanStream(statsTaskCount, blockDim);

    // ---- TilingData 填充（Kernel 无需重判策略，DC-07）----
    INTrainingUpdateV2TilingData* td = context->GetTilingData<INTrainingUpdateV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(INTrainingUpdateV2TilingData), 0, sizeof(INTrainingUpdateV2TilingData)) != EOK,
                OP_LOGE(context->GetNodeName(), "memset tiling data failed"), return ge::GRAPH_FAILED);
    td->optionalMode = optionalMode;
    td->schMode = schMode;
    td->rank = xRank;
    td->shapeLen = merged.shapeLen;
    td->formatId = layout.formatId;
    td->activeInputMask = in.activeMask;
    td->scalarFlag = 0;
    if (oneDim) {
        for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
            if (in.present[j] && merged.inputDims[j][0] == 1) {
                td->scalarFlag |= (1U << j);
            }
        }
    }
    for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
        td->axisFlags[a] = merged.axisFlags[a];
    }
    for (uint32_t auxIdx = 0; auxIdx < ITUV2_AUX_NUM; ++auxIdx) {
        td->copyMode[auxIdx] = copyMode[auxIdx];
        td->copyRank[auxIdx] = merged.shapeLen;
    }
    td->n = static_cast<uint64_t>(layout.n);
    td->c = static_cast<uint64_t>(layout.c);
    td->spatialElements = static_cast<uint64_t>(layout.r);
    td->statsElements = statsElements;
    td->totalYElements = static_cast<uint64_t>(layout.n) * static_cast<uint64_t>(layout.c) *
                         static_cast<uint64_t>(layout.r);
    td->rF32 = static_cast<float>(layout.r);
    // 与 spec golden 逐位对齐：spec.yaml 公式为 r - np.float32(1.0)，即在 float32 域执行减法，
    // 故此处保持 static_cast<float>(r) - 1.0f（R>2^24 时与整数域 R-1 后转换相差 ≤1 ulp，以 spec 为准）。
    td->rMinusOneF32 = static_cast<float>(layout.r) - 1.0f;
    td->epsilonF32 = epsilon;
    td->momentumF32 = momentum;
    td->historyWeightF32 = 1.0f - momentum;
    td->isROne = (layout.r == 1) ? 1U : 0U;

    // 五维原始 shape（4D 左补 1）
    const uint32_t pad = ITUV2_MAX_RANK - xRank;
    for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
        td->rawOutputDims[a] = (a < pad) ? 1 : in.dims[ITUV2_IDX_X][a - pad];
    }
    for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
        for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
            td->rawInputDims[j][a] = (a < pad) ? 1 :
                                                 ((in.present[j] && (a - pad) < in.rank[j]) ? in.dims[j][a - pad] : 1);
        }
    }
    // 合轴结果
    for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
        td->outputDims[a] = merged.outputDims[a];
        td->outputStrides[a] = merged.outputStrides[a];
    }
    for (uint32_t j = 0; j < ITUV2_INPUT_NUM; ++j) {
        for (uint32_t a = 0; a < ITUV2_MAX_RANK; ++a) {
            td->inputDims[j][a] = merged.inputDims[j][a];
            td->inputStrides[j][a] = merged.inputStrides[j][a];
        }
    }
    // 每输入 tile shape（逻辑外→内；动态 UB 直接使用；NDDMA 用其目标 shape 生成 loop）
    for (uint32_t auxIdx = 0; auxIdx < ITUV2_AUX_NUM; ++auxIdx) {
        const uint32_t slot = ITUV2_INPUT_SUM + auxIdx;
        const uint64_t former[2] = {split.ubFormer, split.ubTail};
        for (uint32_t v = 0; v < 2; ++v) { // 0=former, 1=tail
            const uint64_t splitVal = former[v];
            uint64_t srcElems = 1;
            for (uint32_t k = 0; k < ITUV2_MAX_RANK; ++k) {
                uint32_t dstDim = 1;
                uint32_t srcDim = 1;
                if (k < merged.shapeLen) {
                    if (oneDim) {
                        dstDim = static_cast<uint32_t>(splitVal);
                        srcDim = (merged.inputDims[slot][k] == 1) ? 1 : static_cast<uint32_t>(splitVal);
                    } else if (k < split.ubSplitAxis) {
                        dstDim = 1; // 切分轴外层在单 tile 内固定为 1
                        srcDim = 1;
                    } else if (k == split.ubSplitAxis) {
                        dstDim = static_cast<uint32_t>(splitVal);
                        srcDim = (merged.inputDims[slot][k] == 1 && merged.outputDims[k] > 1) ?
                                     1 :
                                     static_cast<uint32_t>(splitVal);
                    } else {
                        dstDim = static_cast<uint32_t>(merged.outputDims[k]);
                        srcDim = (merged.inputDims[slot][k] == 1 && merged.outputDims[k] > 1) ?
                                     1 :
                                     static_cast<uint32_t>(merged.inputDims[slot][k]);
                    }
                }
                if (v == 0) {
                    td->dstShapeFormer[auxIdx][k] = dstDim;
                    td->srcShapeFormer[auxIdx][k] = srcDim;
                } else {
                    td->dstShapeTail[auxIdx][k] = dstDim;
                    td->srcShapeTail[auxIdx][k] = srcDim;
                }
                srcElems *= srcDim;
            }
            if (v == 0) {
                td->sourceElementsFormer[auxIdx] = srcElems;
            } else {
                td->sourceElementsTail[auxIdx] = srcElems;
            }
        }
    }
    td->maxElemNum = maxElemNum;
    td->ubSplitAxis = split.ubSplitAxis;
    td->curProduct = split.curProduct;
    td->ubFormer = split.ubFormer;
    td->ubOuter = split.ubOuter;
    td->ubTail = split.ubTail;
    td->yTaskCount = yPlan.taskCount;
    td->yStreamFormer = yPlan.streamFormer;
    td->yActiveBlocks = yPlan.activeBlocks;
    td->yStreamTail = yPlan.streamTail;
    td->statsTile = statsTile;
    td->statsTaskCount = statsPlan.taskCount;
    td->statsStreamFormer = statsPlan.streamFormer;
    td->statsActiveBlocks = statsPlan.activeBlocks;
    td->statsStreamTail = statsPlan.streamTail;
    td->ubSizeBytes = ubSize;
    td->vregBytes = vregBytes;
    td->cacheLineBytes = cacheLineBytes;
    td->nddmaDcacheBytes = nddmaDcacheBytes;
    td->tileAlignBytes = alignBytes;
    td->launchBlockNum = blockDim;
    td->workspaceBytes = ITUV2_WORKSPACE_BYTES;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(ITUV2_WORKSPACE_BYTES);
    ASCENDC_TPL_SEL_PARAM(context, optionalMode);

    // ---- 完整 trace（DC-14：shape→flag→合轴→route→tile/offset）----
    OP_LOGI(
        context->GetNodeName(),
        "Ituv2 tiling: mode=%u sch=%u fmt=%u rank=%u xdt=%s | N=%lu C=%lu R=%lu | merged len=%u "
        "dims=[%lu,%lu,%lu,%lu,%lu] "
        "xStrides=[%lu,%lu,%lu,%lu,%lu] sumStrides=[%lu,%lu,%lu,%lu,%lu] flags=[%u,%u,%u,%u,%u] scalar=0x%x | "
        "copy=[%u,%u,%u,%u] | E=%lu bytesPerElem=%lu totalUb=%lu align=%lu split(axis=%lu curProd=%lu former=%lu "
        "outer=%lu tail=%lu) | yTasks=%lu(%lu/%lu/%lu) statsTasks=%lu tile=%lu(%lu/%lu/%lu) blockDim=%lu ws=0",
        optionalMode, schMode, layout.formatId, xRank,
        ge::TypeUtils::DataTypeToSerialString(in.dtype[ITUV2_IDX_X]).c_str(), static_cast<unsigned long>(layout.n),
        static_cast<unsigned long>(layout.c), static_cast<unsigned long>(layout.r), merged.shapeLen,
        static_cast<unsigned long>(merged.outputDims[0]), static_cast<unsigned long>(merged.outputDims[1]),
        static_cast<unsigned long>(merged.outputDims[2]), static_cast<unsigned long>(merged.outputDims[3]),
        static_cast<unsigned long>(merged.outputDims[4]), static_cast<unsigned long>(merged.outputStrides[0]),
        static_cast<unsigned long>(merged.outputStrides[1]), static_cast<unsigned long>(merged.outputStrides[2]),
        static_cast<unsigned long>(merged.outputStrides[3]), static_cast<unsigned long>(merged.outputStrides[4]),
        static_cast<unsigned long>(merged.inputStrides[1][0]), static_cast<unsigned long>(merged.inputStrides[1][1]),
        static_cast<unsigned long>(merged.inputStrides[1][2]), static_cast<unsigned long>(merged.inputStrides[1][3]),
        static_cast<unsigned long>(merged.inputStrides[1][4]), merged.axisFlags[0], merged.axisFlags[1],
        merged.axisFlags[2], merged.axisFlags[3], merged.axisFlags[4], td->scalarFlag, copyMode[0], copyMode[1],
        copyMode[2], copyMode[3], static_cast<unsigned long>(maxElemNum), static_cast<unsigned long>(bytesPerElem),
        static_cast<unsigned long>(totalUbBytes), static_cast<unsigned long>(alignBytes),
        static_cast<unsigned long>(split.ubSplitAxis), static_cast<unsigned long>(split.curProduct),
        static_cast<unsigned long>(split.ubFormer), static_cast<unsigned long>(split.ubOuter),
        static_cast<unsigned long>(split.ubTail), static_cast<unsigned long>(yPlan.taskCount),
        static_cast<unsigned long>(yPlan.streamFormer), static_cast<unsigned long>(yPlan.activeBlocks),
        static_cast<unsigned long>(yPlan.streamTail), static_cast<unsigned long>(statsPlan.taskCount),
        static_cast<unsigned long>(statsTile), static_cast<unsigned long>(statsPlan.streamFormer),
        static_cast<unsigned long>(statsPlan.activeBlocks), static_cast<unsigned long>(statsPlan.streamTail),
        static_cast<unsigned long>(blockDim));
    OP_LOGD(context->GetNodeName(), "Tiling4INTrainingUpdateV2 exit.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4INTrainingUpdateV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingUpdateV2)
    .Tiling(Tiling4INTrainingUpdateV2)
    .TilingParse<INTrainingUpdateV2CompileInfo>(TilingPrepare4INTrainingUpdateV2);

} // namespace optiling
