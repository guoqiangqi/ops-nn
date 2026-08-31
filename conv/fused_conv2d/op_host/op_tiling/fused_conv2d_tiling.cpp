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
 * \file fused_conv2d_tiling.cpp
 * \brief tiling + shape inference for the fused conv1+conv2 operator
 */

#include "../fused_conv2d_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
// platform_ascendc.h only forward-declares NpuArch; soc_spec.h is where the
// enumerators live. Same include ops-nn's other arch-gated tilings use.
#include "platform/soc_spec.h"

namespace {
// Mirrors op_kernel/arch35/fused_conv2d_geometry.h. The kernel's L1 residency
// argument only closes for this shape, so tiling refuses everything else rather
// than emitting a kernel launch that would read out of bounds.
//     x    [1, 32, 288, 112] int8  -- conv1 3x3 s1 p1 -->
//     mid  [1, 64, 288, 112] int8  -- conv2 3x3 s2 p1 -->
//     y    [1, 96, 144,  56] fp16
// C0 is 32 for int8 (a C0 is always 32 BYTES on Ascend), so C1 = CI/C0 = 1 and
// x's dim 0 is 1*288*112 = 32,256. The two convolutions no longer share a K:
// K1 = C1*kh*kw*C0 = 1*9*32 = 288 and K2 = (Cout1/C0)*9*32 = 576.
constexpr int64_t C0 = 32;
constexpr int64_t CI = 32;
constexpr int64_t HI = 288;
constexpr int64_t WI = 112;
constexpr int64_t COUT1 = 64;
constexpr int64_t COUT2 = 96;
constexpr int64_t HO = 144; // conv2's output height, = the operator's Ho
constexpr int64_t WO = 56;
constexpr int64_t K1 = (CI / C0) * 3 * 3 * C0;    // 288
constexpr int64_t K2 = (COUT1 / C0) * 3 * 3 * C0; // 576
constexpr int64_t HB = 18;
constexpr int64_t NCHUNK = HO / HB; // 8
constexpr int64_t M_OUT = HO * WO;  // 8064
} // namespace

namespace optiling {

static ge::graphStatus TilingForFusedConv2d(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // MC62 / 5102 ONLY, checked at runtime.
    // The kernel is written against dav-510r2 and nothing else: int8 in, int32
    // accumulate, per-channel VREQ8 requant out. Its headers refuse to compile
    // for any other __NPU_ARCH__ (op_kernel/arch35/*.h) and fused_conv2d_def.cpp
    // registers exactly one config, "mc62". This is the runtime half of that
    // same statement -- if a graph somehow reaches this tiling on another part,
    // refuse here rather than emit a launch for a binary that does not exist.
    if (platform.GetCurNpuArch() != NpuArch::DAV_5102) {
        return ge::GRAPH_FAILED;
    }

    uint32_t aicNum = platform.GetCoreNumAic();
    if (aicNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // x is a flat NC1HWC0 buffer: [C1*Hi*Wi, C0].
    // Input order is PINNED (fused_conv2d_def.cpp):
    //   0 x, 1 filter1, 2 bias1, 3 scale1, 4 filter2, 5 bias2, 6 scale2.
    // scale1/scale2 were INSERTED after their biases, so filter2 moved 3 -> 4.
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* f1Shape = context->GetInputShape(1);
    const gert::StorageShape* b1Shape = context->GetInputShape(2);
    const gert::StorageShape* s1Shape = context->GetInputShape(3);
    const gert::StorageShape* f2Shape = context->GetInputShape(4);
    const gert::StorageShape* b2Shape = context->GetInputShape(5);
    const gert::StorageShape* s2Shape = context->GetInputShape(6);
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || f1Shape == nullptr || b1Shape == nullptr || s1Shape == nullptr || f2Shape == nullptr ||
        b2Shape == nullptr || s2Shape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto dimOr = [](const gert::StorageShape* s, size_t i) -> int64_t {
        return i < s->GetStorageShape().GetDimNum() ? s->GetStorageShape().GetDim(i) : -1;
    };

    // Refuse loudly. A fused operator that silently accepted a shape it cannot
    // serve would produce wrong numbers, which is far worse than not running.
    // The four 1-D tables (bias1, scale1, bias2, scale2) are all [Cout]. They
    // are checked here because a short scale table is the one shape error that
    // would NOT trap: the kernel copies a fixed Cout*8 B into L1 regardless.
    bool ok = dimOr(xShape, 0) == (CI / C0) * HI * WI && dimOr(xShape, 1) == C0 &&
              dimOr(f1Shape, 0) == COUT1 && dimOr(f1Shape, 1) == K1 &&
              dimOr(f2Shape, 0) == COUT2 && dimOr(f2Shape, 1) == K2 &&
              dimOr(b1Shape, 0) == COUT1 && dimOr(s1Shape, 0) == COUT1 &&
              dimOr(b2Shape, 0) == COUT2 && dimOr(s2Shape, 0) == COUT2 &&
              dimOr(yShape, 0) == M_OUT && dimOr(yShape, 1) == COUT2;
    if (!ok) {
        return ge::GRAPH_FAILED;
    }

    // One chunk is the indivisible unit of work; handing out ceil(24/cores)
    // per core is what the kernel's cLo/cHi assume.
    uint32_t blockDim = aicNum < NCHUNK ? aicNum : static_cast<uint32_t>(NCHUNK);
    uint32_t chunksPerCore = static_cast<uint32_t>((NCHUNK + blockDim - 1) / blockDim);
    // Trim cores that ceil() would leave with nothing to do.
    blockDim = static_cast<uint32_t>((NCHUNK + chunksPerCore - 1) / chunksPerCore);

    FusedConv2dTilingData tilingData;
    tilingData.set_cin(static_cast<uint32_t>(CI));
    tilingData.set_hin(static_cast<uint32_t>(HI));
    tilingData.set_win(static_cast<uint32_t>(WI));
    tilingData.set_cout1(static_cast<uint32_t>(COUT1));
    tilingData.set_cout2(static_cast<uint32_t>(COUT2));
    tilingData.set_ho2(static_cast<uint32_t>(HO));
    tilingData.set_wo2(static_cast<uint32_t>(WO));
    tilingData.set_chunkTotal(static_cast<uint32_t>(NCHUNK));
    tilingData.set_chunksPerCore(chunksPerCore);
    tilingData.set_blockDim(blockDim);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(16 * 1024 * 1024); // system workspace only

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForFusedConv2d(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedConv2d).Tiling(TilingForFusedConv2d).TilingParse<int>(TilingPrepareForFusedConv2d);
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForFusedConv2d(gert::InferShapeContext* context)
{
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(2);
    yShape->SetDim(0, M_OUT);
    yShape->SetDim(1, COUT2);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForFusedConv2d(gert::InferDataTypeContext* context)
{
    // y is the requantised int8 output, not fp32 -- see fused_conv2d_def.cpp.
    context->SetOutputDataType(0, ge::DT_FLOAT16); // CHANGED：y 改成 fp16
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedConv2d).InferShape(InferShapeForFusedConv2d).InferDataType(InferDataTypeForFusedConv2d);
} // namespace ops
