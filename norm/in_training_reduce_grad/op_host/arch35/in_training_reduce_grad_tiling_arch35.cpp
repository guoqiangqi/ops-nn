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
 * \file in_training_reduce_grad_tiling_arch35.cpp
 * \brief INTrainingReduceGrad 算子 Tiling 实现（arch35 架构）
 *
 * 实现 Host 侧 Tiling 方案：
 *   Step 1: 读取平台信息（coreNum, ubSize）
 *   Step 2: 读取输入 shape（7 输入 + 1 输出）
 *   Step 3: 校验 format（仅 NCHW / NHWC，输入与输出一致）
 *   Step 4: 校验 dtype（dy/x fp16|fp32 且一致，variance/mean/res_gamma/res_beta/gamma fp32，pd_x 与 dy 一致）
 *   Step 5: 校验 shape（dy==x, variance 空间维=1, rank==4, N/C维匹配dy）
 *   Step 6: 空 tensor 短路（任一维为 0 → 设置 EMPTY tiling key，BlockDim=1，直接返回空输出）
 *   Step 7: PadAndSqueeze + FindSplitAxis + MultiCoreSplit + FillTilingData
 *   Step 8: SetBlockDim + ASCENDC_TPL_SEL_PARAM(RANK_4, NOT_EMPTY)
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/in_training_reduce_grad_tiling_data.h"
#include "../../op_kernel/arch35/in_training_reduce_grad_tiling_key.h"
#include "in_training_reduce_grad_tiling_arch35.h"

#include <algorithm>
#include <sstream>
#include <vector>

namespace optiling {

using Ops::Base::CeilDiv;

static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i)
            oss << arr[i] << ",";
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

static const char* kInputNames[MAX_INPUT_SLOTS] = {"dy", "x", "variance", "mean", "res_gamma", "res_beta", "gamma"};

static std::string DtypeToStr(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT16:
            return "float16";
        case ge::DT_FLOAT:
            return "float32";
        default:
            return "dtype_" + std::to_string(static_cast<int32_t>(dt));
    }
}

static std::string FormatToStr(ge::Format fmt)
{
    switch (fmt) {
        case ge::FORMAT_NCHW:
            return "FORMAT_NCHW";
        case ge::FORMAT_NHWC:
            return "FORMAT_NHWC";
        default:
            return "FORMAT_" + std::to_string(static_cast<int>(fmt));
    }
}

static std::string ShapeToStr(const std::vector<int64_t>& shape)
{
    return Arr2String(shape.data(), static_cast<int64_t>(shape.size()));
}

static std::string RankDimToStr(int64_t rank) { return std::to_string(rank) + "D"; }

namespace in_training_reduce_grad {

static bool CheckGroupDim(const std::vector<std::vector<int64_t>>& group, int64_t dimIdx, const char* tag, int64_t& ref)
{
    for (size_t i = 0; i < group.size(); i++) {
        int64_t v = group[i][dimIdx];
        if (v == 1) {
            continue;
        }
        if (ref == -1) {
            ref = v;
        } else if (v != ref) {
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                "INTrainingReduceGrad", std::string(tag) + "[" + std::to_string(i) + "]", RankDimToStr(dimIdx),
                "size " + std::to_string(v) + " broadcast incompatible with reference size " + std::to_string(ref));
            return false;
        }
    }
    return true;
}

static bool CheckBroadcastShape(const std::vector<std::vector<int64_t>>& paddedIn,
                                const std::vector<std::vector<int64_t>>& paddedOut, int64_t maxRank)
{
    for (int64_t d = 0; d < maxRank; d++) {
        int64_t ref = -1;
        if (!CheckGroupDim(paddedIn, d, "input", ref)) {
            return false;
        }
        if (!CheckGroupDim(paddedOut, d, "output", ref)) {
            return false;
        }
    }
    return true;
}

static std::vector<std::vector<int64_t>> PadFront(const std::vector<std::vector<int64_t>>& shapes, int64_t maxRank)
{
    std::vector<std::vector<int64_t>> out(shapes.size());
    for (size_t i = 0; i < shapes.size(); i++) {
        out[i].assign(maxRank - static_cast<int64_t>(shapes[i].size()), 1);
        out[i].insert(out[i].end(), shapes[i].begin(), shapes[i].end());
    }
    return out;
}

static bool SqueezeDim(const std::vector<std::vector<int64_t>>& paddedIn,
                       const std::vector<std::vector<int64_t>>& paddedOut, int64_t dimIdx,
                       std::vector<int64_t>& maxBroShape, std::vector<std::vector<int64_t>>& normalInputShapes,
                       std::vector<std::vector<int64_t>>& normalOutputShapes)
{
    bool allOne = true;
    int64_t maxDim = 0;
    for (auto& s : paddedIn) {
        if (s[dimIdx] != 1) {
            allOne = false;
        }
        maxDim = std::max(maxDim, s[dimIdx]);
    }
    for (auto& s : paddedOut) {
        if (s[dimIdx] != 1) {
            allOne = false;
        }
        maxDim = std::max(maxDim, s[dimIdx]);
    }
    if (allOne) {
        return false;
    }
    maxBroShape.push_back(maxDim);
    for (size_t i = 0; i < paddedIn.size(); i++)
        normalInputShapes[i].push_back(paddedIn[i][dimIdx]);
    for (size_t i = 0; i < paddedOut.size(); i++)
        normalOutputShapes[i].push_back(paddedOut[i][dimIdx]);
    return true;
}

bool PadAndSqueeze(const std::vector<std::vector<int64_t>>& inputShapes,
                   const std::vector<std::vector<int64_t>>& outputShapes, std::vector<int64_t>& maxBroShape,
                   std::vector<std::vector<int64_t>>& normalInputShapes,
                   std::vector<std::vector<int64_t>>& normalOutputShapes)
{
    int64_t numInputs = static_cast<int64_t>(inputShapes.size());
    int64_t numOutputs = static_cast<int64_t>(outputShapes.size());
    int64_t maxRank = 0;
    for (auto& s : inputShapes)
        maxRank = std::max(maxRank, static_cast<int64_t>(s.size()));
    for (auto& s : outputShapes)
        maxRank = std::max(maxRank, static_cast<int64_t>(s.size()));
    auto paddedIn = PadFront(inputShapes, maxRank);
    auto paddedOut = PadFront(outputShapes, maxRank);
    if (!CheckBroadcastShape(paddedIn, paddedOut, maxRank)) {
        return false;
    }
    maxBroShape.clear();
    normalInputShapes.assign(numInputs, std::vector<int64_t>());
    normalOutputShapes.assign(numOutputs, std::vector<int64_t>());
    for (int64_t d = 0; d < maxRank; d++)
        SqueezeDim(paddedIn, paddedOut, d, maxBroShape, normalInputShapes, normalOutputShapes);
    if (maxBroShape.empty()) {
        maxBroShape.push_back(1);
        for (int64_t i = 0; i < numInputs; i++)
            normalInputShapes[i].push_back(1);
        for (int64_t i = 0; i < numOutputs; i++)
            normalOutputShapes[i].push_back(1);
    }
    return true;
}

bool FindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t ubPerCore, int64_t physNodes, SplitResult& out)
{
    if (physNodes <= 0) {
        OP_LOGE("FindSplitAxis", "physNodes(%ld) must be > 0", physNodes);
        return false;
    }
    int64_t perBufBytes = (ubPerCore / physNodes) & ~(ALIGN_BYTES - 1);
    int64_t perBufElems = perBufBytes / FLOAT_SIZE;
    int64_t rank = static_cast<int64_t>(maxBroShape.size());
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (maxBroShape[k] * inner > perBufElems) {
            out.aI = perBufElems / inner;
            if (out.aI < 1) {
                out.aI = 1;
            }
            out.aO = (maxBroShape[k] + out.aI - 1) / out.aI;
            int64_t rem = maxBroShape[k] % out.aI;
            out.aITail = (rem == 0) ? out.aI : rem;
            out.axis = k;
            return true;
        }
        if (k == 0) {
            out.axis = 0;
            out.aI = maxBroShape[0];
            out.aO = 1;
            out.aITail = maxBroShape[0];
            return true;
        }
        inner *= maxBroShape[k];
    }
    return true;
}

bool MultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit, int64_t maxCores,
                    MultiCoreResult& out)
{
    int64_t k = ubSplit.axis, outerProd = 1;
    for (int64_t j = 0; j < k; j++)
        outerProd *= maxBroShape[j];
    out.totalTiles = outerProd * ubSplit.aO;
    out.numCores = (out.totalTiles < maxCores) ? out.totalTiles : maxCores;
    if (out.numCores < 1) {
        out.numCores = 1;
    }
    out.tilesMain = out.totalTiles / out.numCores;
    out.coresTail = out.totalTiles % out.numCores;
    return true;
}

bool PrecomputeStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides)
{
    int64_t rank = static_cast<int64_t>(s.size());
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            strides[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++)
            prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

} // namespace in_training_reduce_grad

class INTrainingReduceGradTiling {
public:
    explicit INTrainingReduceGradTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

    ge::graphStatus RunTiling()
    {
        if (ReadPlatform() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (ReadShapes() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (ValidateFormat() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (ValidateDtype() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (ValidateShape() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        if (IsEmptyTensor()) {
            OP_LOGI(ctx_->GetNodeName(), "empty tensor detected (some dim is 0), return empty output directly");
            ctx_->SetBlockDim(1);
            ASCENDC_TPL_SEL_PARAM(ctx_, IN_TRAINING_REDUCE_GRAD_RANK_4, IN_TRAINING_REDUCE_GRAD_EMPTY);
            return ge::GRAPH_SUCCESS;
        }

        int64_t dyRank = static_cast<int64_t>(rawInputShapes_[0].size());
        int64_t num = ComputeNumElements(dyRank);
        auto ret = DoTilingAndSet<RANK_4>(num);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ASCENDC_TPL_SEL_PARAM(ctx_, IN_TRAINING_REDUCE_GRAD_RANK_4, IN_TRAINING_REDUCE_GRAD_NOT_EMPTY);
        return ge::GRAPH_SUCCESS;
    }

private:
    ge::graphStatus ReadPlatform()
    {
        fe::PlatFormInfos* platformInfo = ctx_->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, platformInfo);
        auto ap = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum_ = ap.GetCoreNumAiv();
        ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ReadShapes()
    {
        auto readInto = [&](const gert::StorageShape* shape, std::vector<std::vector<int64_t>>& dst) {
            std::vector<int64_t> dims;
            gert::Shape s = shape->GetStorageShape();
            for (size_t d = 0; d < s.GetDimNum(); ++d)
                dims.push_back(s.GetDim(d));
            dst.push_back(dims);
        };
        for (int i = 0; i < MAX_INPUT_SLOTS; i++) {
            auto shape = ctx_->GetInputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
            readInto(shape, rawInputShapes_);
        }
        for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
            auto shape = ctx_->GetOutputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
            readInto(shape, rawOutputShapes_);
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ValidateFormat()
    {
        auto dyDesc = ctx_->GetInputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, dyDesc);
        ge::Format dyFmt = dyDesc->GetFormat().GetStorageFormat();

        if (dyFmt != ge::FORMAT_NCHW && dyFmt != ge::FORMAT_NHWC) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT(ctx_->GetNodeName(), "dy", FormatToStr(dyFmt), "FORMAT_NCHW/FORMAT_NHWC");
            return ge::GRAPH_FAILED;
        }

        for (int i = 1; i < MAX_INPUT_SLOTS; i++) {
            auto desc = ctx_->GetInputDesc(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, desc);
            ge::Format iFmt = desc->GetFormat().GetStorageFormat();
            if (iFmt != dyFmt) {
                OP_LOGE_WITH_INVALID_INPUT_FORMAT(ctx_->GetNodeName(), kInputNames[i], FormatToStr(iFmt),
                                                  FormatToStr(dyFmt));
                return ge::GRAPH_FAILED;
            }
        }

        auto pdxDesc = ctx_->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, pdxDesc);
        ge::Format pdxFmt = pdxDesc->GetFormat().GetStorageFormat();
        if (pdxFmt != dyFmt) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT(ctx_->GetNodeName(), "pd_x", FormatToStr(pdxFmt), FormatToStr(dyFmt));
            return ge::GRAPH_FAILED;
        }

        format_ = (dyFmt == ge::FORMAT_NCHW) ? FORMAT_NCHW_VAL : FORMAT_NHWC_VAL;
        OP_LOGI(ctx_->GetNodeName(), "Format validated: %s (id=%d)", (format_ == FORMAT_NCHW_VAL) ? "NCHW" : "NHWC",
                static_cast<int>(dyFmt));
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ValidateDtype()
    {
        auto dyDesc = ctx_->GetInputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, dyDesc);
        ge::DataType dyDtype = dyDesc->GetDataType();
        if (dyDtype != ge::DT_FLOAT16 && dyDtype != ge::DT_FLOAT) {
            OP_LOGE_WITH_INVALID_INPUT_DTYPE(ctx_->GetNodeName(), "dy", DtypeToStr(dyDtype), "float16/float32");
            return ge::GRAPH_FAILED;
        }
        auto xDesc = ctx_->GetInputDesc(1);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, xDesc);
        if (xDesc->GetDataType() != dyDtype) {
            OP_LOGE_WITH_INVALID_INPUT_DTYPE(ctx_->GetNodeName(), "x", DtypeToStr(xDesc->GetDataType()),
                                             DtypeToStr(dyDtype));
            return ge::GRAPH_FAILED;
        }
        for (int i = 2; i < MAX_INPUT_SLOTS; i++) {
            auto desc = ctx_->GetInputDesc(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, desc);
            if (desc->GetDataType() != ge::DT_FLOAT) {
                OP_LOGE_WITH_INVALID_INPUT_DTYPE(ctx_->GetNodeName(), kInputNames[i], DtypeToStr(desc->GetDataType()),
                                                 "float32");
                return ge::GRAPH_FAILED;
            }
        }
        auto pdxDesc = ctx_->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, pdxDesc);
        if (pdxDesc->GetDataType() != dyDtype) {
            OP_LOGE_WITH_INVALID_INPUT_DTYPE(ctx_->GetNodeName(), "pd_x", DtypeToStr(pdxDesc->GetDataType()),
                                             DtypeToStr(dyDtype));
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ValidateShape()
    {
        auto& dy = rawInputShapes_[0];
        auto& x = rawInputShapes_[1];
        int64_t dyRank = static_cast<int64_t>(dy.size());

        if (dyRank != RANK_4) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(ctx_->GetNodeName(), "dy", RankDimToStr(dyRank), "4D");
            return ge::GRAPH_FAILED;
        }

        if (dy != x) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), "dy/x", ShapeToStr(dy) + "/" + ShapeToStr(x),
                                                   "dy shape must equal x shape");
            return ge::GRAPH_FAILED;
        }

        auto& varShape = rawInputShapes_[2];
        if (static_cast<int64_t>(varShape.size()) != dyRank) {
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                ctx_->GetNodeName(), "variance/dy",
                RankDimToStr(static_cast<int64_t>(varShape.size())) + "/" + RankDimToStr(dyRank),
                "variance rank must equal dy rank");
            return ge::GRAPH_FAILED;
        }
        for (int i = 2; i < MAX_INPUT_SLOTS; i++) {
            if (rawInputShapes_[i] != varShape) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), std::string("variance/") + kInputNames[i],
                                                       ShapeToStr(varShape) + "/" + ShapeToStr(rawInputShapes_[i]),
                                                       "all channel tensors must share the same shape");
                return ge::GRAPH_FAILED;
            }
        }

        if (format_ == FORMAT_NCHW_VAL) {
            if (varShape[2] != 1 || varShape[3] != 1) {
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    ctx_->GetNodeName(), "variance",
                    "[" + std::to_string(varShape[2]) + "," + std::to_string(varShape[3]) + "]", "[1,1]");
                return ge::GRAPH_FAILED;
            }
            if (varShape[0] != dy[0] || varShape[1] != dy[1]) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), "variance/dy",
                                                       "[" + std::to_string(varShape[0]) + "," +
                                                           std::to_string(varShape[1]) + "]/[" + std::to_string(dy[0]) +
                                                           "," + std::to_string(dy[1]) + "]",
                                                       "NCHW: variance N,C must match dy");
                return ge::GRAPH_FAILED;
            }
        } else {
            if (varShape[1] != 1 || varShape[2] != 1) {
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    ctx_->GetNodeName(), "variance",
                    "[" + std::to_string(varShape[1]) + "," + std::to_string(varShape[2]) + "]", "[1,1]");
                return ge::GRAPH_FAILED;
            }
            if (varShape[0] != dy[0] || varShape[3] != dy[3]) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), "variance/dy",
                                                       "[" + std::to_string(varShape[0]) + "," +
                                                           std::to_string(varShape[3]) + "]/[" + std::to_string(dy[0]) +
                                                           "," + std::to_string(dy[3]) + "]",
                                                       "NHWC: variance N,C must match dy");
                return ge::GRAPH_FAILED;
            }
        }

        return ge::GRAPH_SUCCESS;
    }

    // 空 tensor 判定：dy 任一维为 0（x/variance 等 shape 已在 ValidateShape 中校验一致）
    bool IsEmptyTensor() const
    {
        for (int64_t d : rawInputShapes_[0]) {
            if (d == 0) {
                return true;
            }
        }
        return false;
    }

    int64_t ComputeNumElements(int64_t dyRank)
    {
        auto& dy = rawInputShapes_[0];
        if (format_ == FORMAT_NCHW_VAL) {
            return dy[2] * dy[3];
        } else {
            return dy[1] * dy[2];
        }
    }

    template <int64_t R>
    void FillSlots(const std::vector<std::vector<int64_t>>& norm, const std::vector<std::vector<int64_t>>& normStrides,
                   int64_t num, int64_t maxSlots, int64_t delta, int64_t shapes[][R], int64_t strides[][R])
    {
        int64_t rank = R - delta;
        for (int64_t i = 0; i < num; i++) {
            for (int64_t d = 0; d < delta; d++) {
                shapes[i][d] = 1;
                strides[i][d] = 0;
            }
            for (int64_t d = 0; d < rank; d++) {
                shapes[i][d + delta] = norm[i][d];
                strides[i][d + delta] = normStrides[i][d];
            }
        }
        for (int64_t i = num; i < maxSlots; i++)
            for (int64_t d = 0; d < R; d++) {
                shapes[i][d] = 1;
                strides[i][d] = 0;
            }
    }

    template <int64_t R>
    ge::graphStatus DoTilingAndSet(int64_t num)
    {
        auto* tiling = ctx_->GetTilingData<INTrainingReduceGradTilingData<R>>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

        int64_t ubPerCore = static_cast<int64_t>(ubSize_);
        int64_t perBufBytes = (ubPerCore / PHYS_NODES) & ~(ALIGN_BYTES - 1);

        if (!in_training_reduce_grad::PadAndSqueeze(rawInputShapes_, rawOutputShapes_, maxBroShape_, normalInputShapes_,
                                                    normalOutputShapes_)) {
            OP_LOGE(ctx_->GetNodeName(), "PadAndSqueeze failed");
            return ge::GRAPH_FAILED;
        }
        rank_ = static_cast<int64_t>(maxBroShape_.size());
        if (rank_ > R) {
            OP_LOGE(ctx_->GetNodeName(), "effective rank(%ld) > template rank(%ld)", rank_, R);
            return ge::GRAPH_FAILED;
        }

        if (!in_training_reduce_grad::FindSplitAxis(maxBroShape_, ubPerCore, PHYS_NODES, tiling->split)) {
            OP_LOGE(ctx_->GetNodeName(), "FindSplitAxis failed");
            return ge::GRAPH_FAILED;
        }

        if (!in_training_reduce_grad::MultiCoreSplit(maxBroShape_, tiling->split, static_cast<int64_t>(coreNum_),
                                                     tiling->multicore)) {
            OP_LOGE(ctx_->GetNodeName(), "MultiCoreSplit failed");
            return ge::GRAPH_FAILED;
        }

        tiling->perBufBytes = perBufBytes;
        tiling->numElements = num;
        tiling->format = format_;

        int64_t numIn = static_cast<int64_t>(normalInputShapes_.size());
        int64_t numOut = static_cast<int64_t>(normalOutputShapes_.size());

        std::vector<std::vector<int64_t>> inStrides(numIn), outStrides(numOut);
        for (int64_t i = 0; i < numIn; i++)
            in_training_reduce_grad::PrecomputeStrides(normalInputShapes_[i], inStrides[i]);
        for (int64_t i = 0; i < numOut; i++)
            in_training_reduce_grad::PrecomputeStrides(normalOutputShapes_[i], outStrides[i]);

        tiling->rank = rank_;
        int64_t delta = R - rank_;

        for (int64_t d = 0; d < delta; d++)
            tiling->maxBroShape[d] = 1;
        for (int64_t d = 0; d < rank_; d++)
            tiling->maxBroShape[d + delta] = maxBroShape_[d];

        tiling->split.axis += delta;
        tiling->numInputs = numIn;
        tiling->numOutputs = numOut;

        FillSlots<R>(normalInputShapes_, inStrides, numIn, MAX_INPUT_SLOTS, delta, tiling->inputShapes,
                     tiling->inputStrides);
        FillSlots<R>(normalOutputShapes_, outStrides, numOut, MAX_OUTPUT_SLOTS, delta, tiling->outputShapes,
                     tiling->outputStrides);

        ctx_->SetBlockDim(tiling->multicore.numCores);

        OP_LOGI(ctx_->GetNodeName(),
                "TilingData: perBufBytes=%ld numElements=%ld rank=%ld->R=%d "
                "maxBroShape=%s "
                "split(axis=%ld aI=%ld aO=%ld aITail=%ld) "
                "multi(cores=%ld tiles=%ld main=%ld coreTail=%ld) numIn=%ld numOut=%ld",
                tiling->perBufBytes, tiling->numElements, rank_, static_cast<int32_t>(R),
                Arr2String(tiling->maxBroShape, R).c_str(), tiling->split.axis, tiling->split.aI, tiling->split.aO,
                tiling->split.aITail, tiling->multicore.numCores, tiling->multicore.totalTiles,
                tiling->multicore.tilesMain, tiling->multicore.coresTail, numIn, numOut);

        return ge::GRAPH_SUCCESS;
    }

    gert::TilingContext* ctx_;
    std::vector<std::vector<int64_t>> rawInputShapes_;
    std::vector<std::vector<int64_t>> rawOutputShapes_;
    std::vector<int64_t> maxBroShape_;
    std::vector<std::vector<int64_t>> normalInputShapes_;
    std::vector<std::vector<int64_t>> normalOutputShapes_;
    int64_t format_ = 0;
    int64_t rank_ = 0;
    uint64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
};

static ge::graphStatus TilingFuncINTrainingReduceGrad(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter INTrainingReduceGradTilingFunc");
    INTrainingReduceGradTiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForINTrainingReduceGrad(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<INTrainingReduceGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingReduceGrad)
    .Tiling(TilingFuncINTrainingReduceGrad)
    .TilingParse<INTrainingReduceGradCompileInfo>(TilingPrepareForINTrainingReduceGrad);

} // namespace optiling
