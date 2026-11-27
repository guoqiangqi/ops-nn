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
 * \file flat_quant_arch51_tiling.cpp
 * \brief FlatQuant arch51 tiling: per-token int8 quantization, x fp16 [K, M, N] with
 *        M/N multiples of 16 within [16, 128]; dispatched from flat_quant_tiling.cpp
 *        when npuArch == DAV_5162. Design: 5162_pr/flat_quant_5162/docs.
 */
#include "flat_quant_arch51_tiling.h"

#include <algorithm>
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "log/log.h"
#include "common/inc/op_host/op_const_def_nn.h"
#include "op_common/op_host/util/op_const_def.h"

namespace optiling {
namespace {
constexpr uint8_t INPUT_NUM = 3;
constexpr uint8_t IDX_0 = 0;
constexpr uint8_t IDX_1 = 1;
constexpr uint8_t IDX_2 = 2;
constexpr uint8_t IDX_3 = 3;
constexpr uint8_t DIM_3 = 3;
constexpr uint8_t DIM_2 = 2;
constexpr int32_t MIN_MN = 16;
constexpr int32_t MAX_MN = 128;
constexpr int32_t MAX_TOKENS = 262144;
constexpr int32_t FRAC = 16;
constexpr int32_t K_CHUNK_BIG = 32; // L0B chunk 32x128x2B = 8KB <= L0B/2
constexpr int32_t K_CHUNK_SMALL = 16;
constexpr float DST_TYPE_MAX = 127.0f;
constexpr float ZERO = 0.0f;
constexpr float ONE = 1.0f;
constexpr uint8_t WS_NUM = 1;

void ReportError(const char* reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {"FlatQuant", reason};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

class FlatQuantArch51Tiling {
public:
    explicit FlatQuantArch51Tiling(gert::TilingContext* context) : tilingContext_(context) {}
    ge::graphStatus Run();

private:
    bool ValidateInputs();
    bool ValidateShapes();
    ge::graphStatus SaveTilingData();

    gert::TilingContext* tilingContext_ = nullptr;
    gert::Shape xShape_;
    gert::Shape p1Shape_;
    gert::Shape p2Shape_;
    const float* clipRatio_ = nullptr;
    const float* dstTypeMax_ = nullptr;
    FlatQuantArch51TilingData tilingData_;
};

bool FlatQuantArch51Tiling::ValidateInputs()
{
    auto xTensor = tilingContext_->GetInputTensor(IDX_0);
    auto p1Tensor = tilingContext_->GetInputTensor(IDX_1);
    auto p2Tensor = tilingContext_->GetInputTensor(IDX_2);
    auto groupListTensor = tilingContext_->GetOptionalInputTensor(IDX_3);
    const gert::RuntimeAttrs* attrs = tilingContext_->GetAttrs();
    if (xTensor == nullptr || p1Tensor == nullptr || p2Tensor == nullptr || attrs == nullptr) {
        return false;
    }
    OP_CHECK_IF(groupListTensor != nullptr,
                ReportError("group_list is not supported on ascend5162; remove the group_list input"), return false);
    for (uint64_t i = 0; i < INPUT_NUM; i++) {
        auto desc = tilingContext_->GetInputDesc(i);
        OP_CHECK_IF(desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16,
                    ReportError("on ascend5162 x/kronecker_p1/kronecker_p2 must all be FLOAT16"), return false);
    }
    auto outDesc = tilingContext_->GetOutputDesc(IDX_0);
    auto scaleDesc = tilingContext_->GetOutputDesc(IDX_1);
    OP_CHECK_IF(outDesc == nullptr || outDesc->GetDataType() != ge::DT_INT8,
                ReportError("on ascend5162 the out dtype must be INT8"), return false);
    OP_CHECK_IF(scaleDesc == nullptr || scaleDesc->GetDataType() != ge::DT_FLOAT,
                ReportError("on ascend5162 the quant_scale dtype must be FLOAT"), return false);
    clipRatio_ = attrs->GetAttrPointer<float>(IDX_0);
    dstTypeMax_ = attrs->GetAttrPointer<float>(IDX_2);
    OP_CHECK_IF(
        clipRatio_ == nullptr || *clipRatio_ <= ZERO || *clipRatio_ > ONE,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(tilingContext_->GetNodeName(), "clip_ratio",
                                              clipRatio_ == nullptr ? "null" : std::to_string(*clipRatio_).c_str(),
                                              "the value of attr clip_ratio must be in the range (0, 1]"),
        return false);
    OP_CHECK_IF(dstTypeMax_ != nullptr && *dstTypeMax_ != ZERO && *dstTypeMax_ != DST_TYPE_MAX,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(tilingContext_->GetNodeName(), "dst_type_max",
                                                      std::to_string(*dstTypeMax_).c_str(),
                                                      "on ascend5162 dst_type_max must be 0 (default 127) or 127"),
                return false);
    return true;
}

bool FlatQuantArch51Tiling::ValidateShapes()
{
    auto xShape = tilingContext_->GetInputShape(IDX_0);
    auto p1Shape = tilingContext_->GetInputShape(IDX_1);
    auto p2Shape = tilingContext_->GetInputShape(IDX_2);
    if (xShape == nullptr || p1Shape == nullptr || p2Shape == nullptr) {
        return false;
    }
    xShape_ = xShape->GetOriginShape();
    p1Shape_ = p1Shape->GetOriginShape();
    p2Shape_ = p2Shape->GetOriginShape();
    OP_CHECK_IF(xShape_.GetDimNum() != DIM_3 || p1Shape_.GetDimNum() != DIM_2 || p2Shape_.GetDimNum() != DIM_2,
                ReportError("on ascend5162 x must be 3D and kronecker_p1/p2 must be 2D"), return false);
    int64_t k = xShape_.GetDim(IDX_0);
    int64_t m = xShape_.GetDim(IDX_1);
    int64_t n = xShape_.GetDim(IDX_2);
    OP_CHECK_IF(
        k <= 0 || k > MAX_TOKENS,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), "x", Ops::Base::ToString(xShape_).c_str(),
                                              "on ascend5162 dim0 (token count) must be in [1, 262144]"),
        return false);
    auto checkMN = [&](int64_t v) {
        OP_CHECK_IF(v < MIN_MN || v > MAX_MN || v % FRAC != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        tilingContext_->GetNodeName(), "x", Ops::Base::ToString(xShape_).c_str(),
                        "on ascend5162 dim1/dim2 of x must be multiples of 16 within [16, 128]"),
                    return false);
        return true;
    };
    if (!checkMN(m) || !checkMN(n)) {
        return false;
    }
    OP_CHECK_IF(p1Shape_.GetDim(IDX_0) != m || p1Shape_.GetDim(IDX_1) != m || p2Shape_.GetDim(IDX_0) != n ||
                    p2Shape_.GetDim(IDX_1) != n,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    tilingContext_->GetNodeName(), "kronecker_p1, kronecker_p2",
                    (Ops::Base::ToString(p1Shape_) + ", " + Ops::Base::ToString(p2Shape_)).c_str(),
                    "on ascend5162 kronecker_p1 must be [M, M] and kronecker_p2 must be [N, N]"),
                return false);
    return true;
}

ge::graphStatus FlatQuantArch51Tiling::SaveTilingData()
{
    auto compileInfo = tilingContext_->GetCompileInfo<FlatQuantCompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr || compileInfo->aicNum <= 0,
                ReportError("GetPlatformInfo: 5162 compile info is null or core num is invalid; "
                            "check the SoC-specific OPP package"),
                return ge::GRAPH_FAILED);
    int64_t k = xShape_.GetDim(IDX_0);
    int64_t m = xShape_.GetDim(IDX_1);
    int64_t n = xShape_.GetDim(IDX_2);
    int64_t coreNum = std::min(static_cast<int64_t>(compileInfo->aicNum), k);
    tilingData_.set_totalTokens(static_cast<uint64_t>(k));
    tilingData_.set_n1(static_cast<uint64_t>(m));
    tilingData_.set_n2(static_cast<uint64_t>(n));
    tilingData_.set_tokensPerCore(static_cast<uint64_t>((k + coreNum - 1) / coreNum));
    tilingData_.set_kChunk1((n % K_CHUNK_BIG == 0) ? K_CHUNK_BIG : K_CHUNK_SMALL);
    tilingData_.set_kChunk2((m % K_CHUNK_BIG == 0) ? K_CHUNK_BIG : K_CHUNK_SMALL);
    tilingData_.set_clipRatio(*clipRatio_);
    tilingData_.set_dstTypeMax(DST_TYPE_MAX);
    tilingData_.set_typeMaxOverClip(DST_TYPE_MAX / *clipRatio_);
    tilingData_.set_clipOverTypeMax(*clipRatio_ / DST_TYPE_MAX);

    tilingContext_->SetBlockDim(static_cast<uint32_t>(coreNum));
    // decode 极简路径：单 token 且 n1/n2 ≤ 32 ⇒ kc==n（两轮均单轮）、round1 单块、单 slice，
    // 走线性流水 kernel（flat_quant_decode.h）；其余形态走通用路径 key 7。
    const bool decode = (k == 1) && (m <= K_CHUNK_BIG) && (n <= K_CHUNK_BIG);
    tilingContext_->SetTilingKey(decode ? FLATQUANT_ARCH51_DECODE_KEY : FLATQUANT_ARCH51_TILING_KEY);
    size_t* workspaces = tilingContext_->GetWorkspaceSizes(WS_NUM);
    if (workspaces != nullptr) {
        workspaces[0] = 0; // single-core closed loop: no cross-core reduce, no atomics
    }
    auto* rawTiling = tilingContext_->GetRawTilingData();
    OP_CHECK_IF(rawTiling == nullptr || rawTiling->GetCapacity() < tilingData_.GetDataSize(),
                ReportError("raw tiling data buffer is null or too small for ascend5162"), return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlatQuantArch51Tiling::Run()
{
    if (!ValidateInputs()) {
        return ge::GRAPH_FAILED;
    }
    if (!ValidateShapes()) {
        return ge::GRAPH_FAILED;
    }
    return SaveTilingData();
}
} // namespace

ge::graphStatus RunFlatQuantArch51Tiling(gert::TilingContext* context)
{
    FlatQuantArch51Tiling tilingObject(context);
    return tilingObject.Run();
}
} // namespace optiling
