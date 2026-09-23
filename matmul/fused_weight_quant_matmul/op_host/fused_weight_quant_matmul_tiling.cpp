/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "log/log.h"
#include "../op_kernel/fused_weight_quant_matmul_tiling_data.h"

namespace optiling {
namespace {
using namespace FusedWeightQuantMatmul;
bool Mul(uint64_t a, uint64_t b, uint64_t& out)
{
    if (b != 0 && a > static_cast<uint64_t>(INT64_MAX) / b)
        return false;
    out = a * b;
    return true;
}
bool Positive(const gert::Shape& s)
{
    for (size_t i = 0; i < s.GetDimNum(); ++i)
        if (s.GetDim(i) <= 0)
            return false;
    return s.GetDimNum() != 0;
}
bool SharedVector(const gert::Shape& s, uint64_t n, bool scalar)
{
    return (s.GetDimNum() == 1 && s.GetDim(0) == static_cast<int64_t>(scalar ? 1 : n)) ||
           (s.GetDimNum() == 2 && s.GetDim(0) == 1 && s.GetDim(1) == static_cast<int64_t>(n));
}
ge::graphStatus Fail(gert::TilingContext* c, const char* reason)
{
    OP_LOGE(c->GetNodeName(), "FusedWeightQuantMatmul: %s", reason);
    return ge::GRAPH_FAILED;
}
ge::graphStatus Tiling(gert::TilingContext* c)
{
    if (!c || !c->GetAttrs() || !c->GetPlatformInfo())
        return ge::GRAPH_FAILED;
    auto platform = c->GetPlatformInfo();
    std::string intrinsic;
    bool target = platform->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_mmad", intrinsic) &&
                  intrinsic.find("s8s4") != std::string::npos;
    platform_ascendc::PlatformAscendC hw(platform);
#ifdef FWQM_ENABLE_950_TEST_CONFIG
    target = target || hw.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
#endif
    if (!target)
        return Fail(c, "requires DAV_RESV (Intrinsic_mmad s8s4 capability)");
    const auto a = c->GetInputShape(0), w = c->GetInputShape(1), scale = c->GetInputShape(2);
    auto attrs = c->GetAttrs();
    auto tx = attrs->GetAttrPointer<bool>(0), tw = attrs->GetAttrPointer<bool>(1);
    auto g = attrs->GetAttrPointer<int64_t>(2), dtype = attrs->GetAttrPointer<int64_t>(3);
    auto fused = attrs->GetAttrPointer<char>(4);
    if (!a || !w || !scale || !tx || !tw || !g || !dtype || !fused)
        return Fail(c, "missing required input/attribute");
    const auto& as = a->GetOriginShape();
    const auto& ws = w->GetOriginShape();
    const size_t ar = as.GetDimNum(), wr = ws.GetDimNum();
    if (ar < 2 || wr < 2 || std::max(ar, wr) - 2 > MAX_BATCH_RANK || !Positive(as) || !Positive(ws))
        return Fail(c, "runtime matrix dimensions must be positive and batch rank fit tiling ABI");
    TilingData t{};
    t.m = as.GetDim(ar - (*tx ? 1 : 2));
    t.k = as.GetDim(ar - (*tx ? 2 : 1));
    t.n = ws.GetDim(wr - (*tw ? 2 : 1));
    if (t.m > 128 || t.k != static_cast<uint64_t>(ws.GetDim(wr - (*tw ? 1 : 2))) || *g <= 0 ||
        static_cast<uint64_t>(*g) >= t.k)
        return Fail(c, "requires M<=128, equal K, and 0<G<K");
    t.groupSize = *g;
    t.groups = 1 + (t.k - 1) / t.groupSize;
    t.weightRows = ws.GetDim(wr - 2);
    t.weightCols = ws.GetDim(wr - 1);
    t.flags = (*tx ? TRANSPOSE_X : 0U) | (*tw ? TRANSPOSE_WEIGHT : 0U);
    if (std::strcmp(fused, "relu") == 0)
        t.flags |= RELU;
    else if (std::strcmp(fused, "") != 0)
        return Fail(c, "fused_op_type must be empty or relu");
    const ge::DataType expected[] = {ge::DT_FLOAT16, ge::DT_INT4,  ge::DT_FLOAT,  ge::DT_FLOAT,
                                     ge::DT_UINT64,  ge::DT_FLOAT, ge::DT_FLOAT16};
    for (size_t i = 0; i < 7; ++i) {
        auto d = i < 3 ? c->GetInputDesc(i) : c->GetOptionalInputDesc(i);
        if (!d) {
            if (i < 3)
                return Fail(c, "required descriptor absent");
            else
                continue;
        }
        if (d->GetDataType() != expected[i])
            return Fail(c, "unsupported input datatype");
        const auto fmt = d->GetStorageFormat();
        if (i == 1 && (fmt == ge::FORMAT_FRACTAL_NZ || fmt == ge::FORMAT_FRACTAL_NZ_C0_16))
            t.flags |= WEIGHT_NZ;
        else if (fmt != ge::FORMAT_ND)
            return Fail(c, "only weight may use FRACTAL_NZ");
    }
    const auto& ss = scale->GetOriginShape();
    if (ss.GetDimNum() != 2 || ss.GetDim(0) != static_cast<int64_t>(*tw ? t.n : t.groups) ||
        ss.GetDim(1) != static_cast<int64_t>(*tw ? t.groups : t.n))
        return Fail(c, "antiquant_scale shape mismatch");
    auto offset = c->GetOptionalInputShape(3);
    if (offset) {
        if (offset->GetOriginShape() != ss)
            return Fail(c, "antiquant_offset must match scale");
        t.flags |= HAS_OFFSET;
    }
    auto qs = c->GetOptionalInputShape(4), qo = c->GetOptionalInputShape(5), bias = c->GetOptionalInputShape(6);
    if (*dtype != -1 && *dtype != 1 && *dtype != 2)
        return Fail(c, "unsupported dtype attribute");
    if ((!qs && (*dtype == 2 || qo)) || (qs && *dtype == 1))
        return Fail(c, "output dtype and quant parameter mismatch");
    if (qs) {
        if (!SharedVector(qs->GetOriginShape(), t.n, true))
            return Fail(c, "quant_scale must be [1] or [1,N]");
        if (qs->GetOriginShape().GetDimNum() == 2 && t.n > UINT32_MAX)
            return Fail(c, "quant vector exceeds ABI index range");
        t.quantScaleSize = qs->GetOriginShape().GetDimNum() == 1 ? 1 : t.n;
        t.flags |= OUTPUT_INT8;
    }
    if (qo)
        return Fail(c, "quant_offset is reserved and must be absent; quant_scale packs offset");
    if (bias) {
        if (!SharedVector(bias->GetOriginShape(), t.n, false))
            return Fail(c, "bias must be [N] or [1,N]");
        t.flags |= HAS_BIAS;
    }
    auto yd = c->GetOutputDesc(0);
    if (!yd || yd->GetDataType() != (qs ? ge::DT_INT8 : ge::DT_FLOAT16) || yd->GetStorageFormat() != ge::FORMAT_ND)
        return Fail(c, "output descriptor mismatch");
    t.batchRank = std::max(ar, wr) - 2;
    t.batchCount = 1;
    uint64_t ax = 1, wx = 1;
    for (int i = static_cast<int>(t.batchRank) - 1; i >= 0; --i) {
        int ai = i - static_cast<int>(t.batchRank - (ar - 2));
        int wi = i - static_cast<int>(t.batchRank - (wr - 2));
        uint64_t ad = ai < 0 ? 1 : as.GetDim(ai), wd = wi < 0 ? 1 : ws.GetDim(wi);
        if (ad != wd && ad != 1 && wd != 1)
            return Fail(c, "batch axes do not broadcast");
        t.batchDims[i] = std::max(ad, wd);
        t.xBatchStrides[i] = ad == 1 ? 0 : ax;
        t.weightBatchStrides[i] = wd == 1 ? 0 : wx;
        if (!Mul(ax, ad, ax) || !Mul(wx, wd, wx) || !Mul(t.batchCount, t.batchDims[i], t.batchCount))
            return Fail(c, "batch size overflow");
    }
    auto ys = c->GetOutputShape(0);
    if (!ys || ys->GetOriginShape().GetDimNum() != t.batchRank + 2 ||
        ys->GetOriginShape().GetDim(t.batchRank) != static_cast<int64_t>(t.m) ||
        ys->GetOriginShape().GetDim(t.batchRank + 1) != static_cast<int64_t>(t.n))
        return Fail(c, "output shape mismatch");
    for (size_t i = 0; i < t.batchRank; ++i)
        if (ys->GetOriginShape().GetDim(i) != static_cast<int64_t>(t.batchDims[i]))
            return Fail(c, "output batch mismatch");
    if (a->GetStorageShape() != as || (!(t.flags & WEIGHT_NZ) && w->GetStorageShape() != ws))
        return Fail(c, "ND storage and logical shape must agree");
    uint64_t rows = t.weightRows, cols = t.weightCols;
    if (t.flags & WEIGHT_NZ) {
        rows = (rows + 15) / 16 * 16;
        cols = (cols + 15) / 16 * 16;
        const auto& storage = w->GetStorageShape();
        if (storage.GetDimNum() != wr + 2 || storage.GetDim(wr - 2) != static_cast<int64_t>(cols / 16) ||
            storage.GetDim(wr - 1) != static_cast<int64_t>(rows / 16) || storage.GetDim(wr) != 16 ||
            storage.GetDim(wr + 1) != 16)
            return Fail(c, "NZ must have [...,ceil(C/16),ceil(R/16),16,16] storage");
        for (size_t i = 0; i + 2 < wr; ++i)
            if (storage.GetDim(i) != ws.GetDim(i))
                return Fail(c, "NZ batch mismatch");
    }
    uint64_t total;
    if (!Mul(t.m, t.k, t.xMatrixStride) || !Mul(rows, cols, t.weightMatrixStride) || !Mul(t.xMatrixStride, ax, total) ||
        !Mul(t.weightMatrixStride, wx, total) || !Mul(t.m, t.n, total) || !Mul(total, t.batchCount, total))
        return Fail(c, "tensor element count overflow");
    // Match the actual DMA descriptor widths and stage-counter representation.
    if ((!*tx && t.k > UINT32_MAX) || (t.k - 1) / 128 + 1 > UINT32_MAX || t.n > UINT32_MAX / (qs ? 1U : 2U))
        return Fail(c, "matrix exceeds DMA stride/stage representation");
    if (!Mul(t.xMatrixStride, ax, total) || !Mul(total, 2, total) || !Mul(t.m, t.n, total) ||
        !Mul(total, t.batchCount, total) || !Mul(total, qs ? 1 : 2, total) || !Mul(t.groups, t.n, total) ||
        !Mul(total, 4, total) || (qs && !Mul(t.quantScaleSize, 8, total)))
        return Fail(c, "tensor byte count overflow");
    t.baseM = 32;
    t.baseN = 128;
    t.baseK = 128;
    uint64_t tiles;
    if (!Mul((t.m + 31) / 32, (t.n + 127) / 128, tiles) || !Mul(tiles, t.batchCount, tiles))
        return Fail(c, "tile count overflow");
    t.usedCoreNum = std::min<uint64_t>(16, std::min<uint64_t>(hw.GetCoreNumAic(), tiles));
    if (t.usedCoreNum == 0)
        return Fail(c, "platform has no AIC");
    auto raw = c->GetRawTilingData();
    auto workspace = c->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData())
        return Fail(c, "tiling data storage missing");
    if (raw->GetCapacity() < sizeof(t)) {
        OP_LOGE(c->GetNodeName(), "tiling capacity %zu is smaller than ABI %zu", raw->GetCapacity(), sizeof(t));
        return ge::GRAPH_FAILED;
    }
    if (!workspace)
        return Fail(c, "workspace descriptor missing");
    std::memcpy(raw->GetData(), &t, sizeof(t));
    raw->SetDataSize(sizeof(t));
    workspace[0] = 0;
    c->SetTilingKey(0);
    c->SetBlockDim(t.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}
} // namespace
struct CompileInfo {};
ge::graphStatus Parse(gert::TilingParseContext* context)
{
    // GE must use this operator's parser rather than the generic auto-tiling
    // parser. All resource and capability checks consume runtime PlatformInfo.
    return context != nullptr ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}
IMPL_OP_OPTILING(FusedWeightQuantMatmul).Tiling(Tiling).TilingParse<CompileInfo>(Parse);
} // namespace optiling
