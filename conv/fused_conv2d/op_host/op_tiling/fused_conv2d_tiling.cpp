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

#include <cstring>
#include "../fused_conv2d_tiling.h"

// **和 kernel 共用同一份形状常量。**这里绝不再写一份同名的 —— 上一次各写一份
// 的结果是 host 说 8 个 chunk、kernel 按 24 个分带，输出只写了 1/3，上板才发现。
// 先例：conv3d_transpose_v2 的 tiling.cpp 也是这样 include op_kernel 下的头。
#include "../../op_kernel/fused_conv2d_shape.h"
// OP_LOGE 在这里（log.h:1077）。tiling 失败时把原因打出来，
// 否则调用方只看到 GRAPH_FAILED。
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
// platform_ascendc.h only forward-declares NpuArch; soc_spec.h is where the
// enumerators live. Same include ops-nn's other arch-gated tilings use.
#include "platform/soc_spec.h"

namespace {
// Mirrors op_kernel/arch35/fused_conv2d_geometry.h. The kernel's on-chip
// residency argument only closes for this shape, so tiling refuses everything
// else rather than emitting a launch that would read out of bounds.
//
//     x        [1, 32, 288, 112] fp16   NCHW 字节序
//     scale_x  [1]               fp32
//     filter1  [9, 4, 16, 32]    int8   [64, 32, 3, 3] 的 FRACTAL_Z
//     bias1    [64]              int32
//     scale1   [64]              uint64
//     filter2  [18, 6, 16, 32]   int8   [96, 64, 3, 3] 的 FRACTAL_Z
//     bias2    [96]              fp16
//     scale2   [96]              uint64
//     y        [1, 96, 144, 56]  fp16   NCHW 字节序
//
// FRACTAL_Z 的四个维度是 [Cin1*KH*KW, Cout1, 16, C0]，C0 = 32（int8）。摊平之后
// 和 kernel 在 L1 里要的 NZ 块逐字节相同，所以 GM->L1 是一条连续拷贝。
using FusedConv2dShape::C0;
using FusedConv2dShape::CI;
using FusedConv2dShape::HI;
using FusedConv2dShape::WI;
using FusedConv2dShape::COUT1;
using FusedConv2dShape::COUT2;
using FusedConv2dShape::HO2;
using FusedConv2dShape::WO2;
using FusedConv2dShape::FZ1_K;
using FusedConv2dShape::FZ1_N;
using FusedConv2dShape::FZ2_K;
using FusedConv2dShape::FZ2_N;
using FusedConv2dShape::NCHUNK;
using FusedConv2dShape::FIX_SHIFT_LEN_A16W16;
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

    // 走哪条通路由 x 的 dtype 决定。两条通路的 C0 不同（fp16 16 / int8 32），
    // 于是 FRACTAL_Z 的四个维度和 L1 占用都不一样 —— 下面的校验必须跟着走，
    // 不能再用共用头里那套 fp16 的别名。
    const auto* xDesc = context->GetInputDesc(0);
    if (xDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    if (xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }
    const bool isFp16 = (xDtype == ge::DT_FLOAT16);
    const int elemBytes = isFp16 ? 2 : 1;
    const int64_t c0 = isFp16 ? FusedConv2dShape::FmtF16::C0 : FusedConv2dShape::FmtS8::C0;
    const int64_t fz1k = isFp16 ? FusedConv2dShape::FmtF16::FZ1_K : FusedConv2dShape::FmtS8::FZ1_K;
    const int64_t fz1n = isFp16 ? FusedConv2dShape::FmtF16::FZ1_N : FusedConv2dShape::FmtS8::FZ1_N;
    const int64_t fz2k = isFp16 ? FusedConv2dShape::FmtF16::FZ2_K : FusedConv2dShape::FmtS8::FZ2_K;
    const int64_t fz2n = isFp16 ? FusedConv2dShape::FmtF16::FZ2_N : FusedConv2dShape::FmtS8::FZ2_N;

    // L1 装不装得下，在这里问平台，不要假定。
    //
    // 这个算子把 fm / mid / w1 / w2 / bias 全常驻 L1，地址表是编译期排死的
    // （geometry.h），总量就是 FusedConv2dShape::L1_USED_BYTES。以前这里不校验，
    // 结果是：按 1 MB 排的几何在只给 512 KB 的环境下，第一条越界的 GM->L1 直接报
    // MTE 指令异常（error code 179），8 个核整齐挂掉，什么有用信息都没有。
    // 现在在 tiling 阶段就拒掉，并把两个数都打出来。
    uint64_t l1Size = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    const int l1Used = FusedConv2dShape::L1UsedBytes(elemBytes);
    if (l1Size != 0 && static_cast<uint64_t>(l1Used) > l1Size) {
        OP_LOGE(context->GetNodeName(),
            "fused_conv2d: L1 fits not. HB=%d needs %d bytes "
            "(fm %d + mid %d + w1 %d + w2 %d + bias %d), platform L1 is only %lu bytes. "
            "Lower FC2D_HB (must divide HO2=%d) or check the platform config.",
            FusedConv2dShape::HB, FusedConv2dShape::L1_USED_BYTES, FusedConv2dShape::FM_L1_BYTES,
            FusedConv2dShape::MID_L1_BYTES, FusedConv2dShape::W1_L1_BYTES, FusedConv2dShape::W2_L1_BYTES,
            2 * FusedConv2dShape::B_L1_PAD, static_cast<unsigned long>(l1Size), FusedConv2dShape::HO2);
        return ge::GRAPH_FAILED;
    }

    // 输入顺序钉死（fused_conv2d_def.cpp）：
    //   0 x, 1 filter1, 2 bias1, 3 filter2, 4 bias2  ->  y
    // 三张量化表（scale_x / scale1 / scale2）在定点版里删掉了：fixpipe 的
    // deqScalar 恒为 FLOAT_ONE_FIXED_POINT，缩放全由 fixShiftVal 完成。
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* f1Shape = context->GetInputShape(1);
    // bias 是可选输入：缺省时 GetOptionalInputShape 返回 nullptr。
    const gert::StorageShape* b1Shape = context->GetOptionalInputShape(2);
    const gert::StorageShape* f2Shape = context->GetInputShape(3);
    const gert::StorageShape* b2Shape = context->GetOptionalInputShape(4);
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const bool hasBias1 = (b1Shape != nullptr);
    const bool hasBias2 = (b2Shape != nullptr);


    // 两个定点定标属性。越界就拒绝，不夹紧 —— 夹紧只会让结果差一个 2 的幂而不
    // 报错。照 CANN conv2d_v2 的 CheckFixedShiftValueLegal 同样处理。
    auto attrs = context->GetAttrs();
    // 属性对象本身必须在，但**不能**再要求「至少 2 个」—— 六个属性现在全是
    // OPTIONAL，一个都不传是合法的（int8 通路不用 fixed_shift，fp16 通路不用
    // quant_scale）。下面每个都按 GetAttrNum() 判在不在，缺省值各自处理。
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // fixed_shift 是可选的（int8 通路不用它），缺省取厂商工作点 42。
    // 给了就必须在范围内 —— 越界拒绝，不夹紧：夹紧只会让结果差一个 2 的幂而不
    // 报错，照 CANN conv2d_v2 的 CheckFixedShiftValueLegal 同样处理。
    const int64_t* fs1p = attrs->GetAttrNum() > 0 ? attrs->GetInt(0) : nullptr;
    const int64_t* fs2p = attrs->GetAttrNum() > 1 ? attrs->GetInt(1) : nullptr;
    const int64_t fs1v = (fs1p == nullptr) ? 42 : *fs1p;
    const int64_t fs2v = (fs2p == nullptr) ? 42 : *fs2p;
    if (fs1v < 0 || fs1v > FIX_SHIFT_LEN_A16W16 || fs2v < 0 || fs2v > FIX_SHIFT_LEN_A16W16) {
        return ge::GRAPH_FAILED;
    }
    // relu 是可选属性，缺省视为开。GetBool 在属性没给时返回 nullptr。
    const bool* r1 = attrs->GetAttrNum() > 2 ? attrs->GetBool(2) : nullptr;
    const bool* r2 = attrs->GetAttrNum() > 3 ? attrs->GetBool(3) : nullptr;
    const bool relu1 = (r1 == nullptr) ? true : *r1;
    const bool relu2 = (r2 == nullptr) ? true : *r2;
    // int8 通路的标量重量化系数。属性给的是真实的 float，这里打包成 deqScalar
    // 的位型（低 32 位就是那个 float 的位型）。缺省 1.0。
    const float* qs1 = attrs->GetAttrNum() > 4 ? attrs->GetFloat(4) : nullptr;
    const float* qs2 = attrs->GetAttrNum() > 5 ? attrs->GetFloat(5) : nullptr;
    auto packFloat = [](const float* v) -> uint32_t {
        const float f = (v == nullptr) ? 1.0f : *v;
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(f), "float 和 uint32 必须同宽");
        std::memcpy(&bits, &f, sizeof(bits));
        return bits;
    };

    auto dimOr = [](const gert::StorageShape* s, size_t i) -> int64_t {
        return i < s->GetStorageShape().GetDimNum() ? s->GetStorageShape().GetDim(i) : -1;
    };
    auto nDims = [](const gert::StorageShape* s) -> size_t { return s->GetStorageShape().GetDimNum(); };

    // Refuse loudly. A fused operator that silently accepted a shape it cannot
    // serve would produce wrong numbers, which is far worse than not running.
    // 四张 1-D 表（bias1/scale1 长 64、bias2/scale2 长 96）也在这里校验:表短了
    // 是唯一不会自行暴露的 shape 错误，因为 kernel 无论如何都搬固定的字节数。
    bool ok = nDims(xShape) == 4 && dimOr(xShape, 0) == 1 && dimOr(xShape, 1) == CI && dimOr(xShape, 2) == HI &&
              dimOr(xShape, 3) == WI &&
              nDims(f1Shape) == 4 && dimOr(f1Shape, 0) == fz1k && dimOr(f1Shape, 1) == fz1n &&
              dimOr(f1Shape, 2) == 16 && dimOr(f1Shape, 3) == c0 &&
              nDims(f2Shape) == 4 && dimOr(f2Shape, 0) == fz2k && dimOr(f2Shape, 1) == fz2n &&
              dimOr(f2Shape, 2) == 16 && dimOr(f2Shape, 3) == c0 &&
              (!hasBias1 || dimOr(b1Shape, 0) == COUT1) && (!hasBias2 || dimOr(b2Shape, 0) == COUT2) &&
              nDims(yShape) == 4 && dimOr(yShape, 0) == 1 && dimOr(yShape, 1) == COUT2 &&
              dimOr(yShape, 2) == HO2 && dimOr(yShape, 3) == WO2;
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
    tilingData.set_fixedShift1(static_cast<uint32_t>(fs1v));
    tilingData.set_fixedShift2(static_cast<uint32_t>(fs2v));
    tilingData.set_cin(static_cast<uint32_t>(CI));
    tilingData.set_hin(static_cast<uint32_t>(HI));
    tilingData.set_win(static_cast<uint32_t>(WI));
    tilingData.set_cout1(static_cast<uint32_t>(COUT1));
    tilingData.set_cout2(static_cast<uint32_t>(COUT2));
    tilingData.set_ho2(static_cast<uint32_t>(HO2));
    tilingData.set_wo2(static_cast<uint32_t>(WO2));
    tilingData.set_chunkTotal(static_cast<uint32_t>(NCHUNK));
    tilingData.set_chunksPerCore(chunksPerCore);
    tilingData.set_blockDim(blockDim);
    tilingData.set_hasBias1(hasBias1 ? 1U : 0U);
    tilingData.set_hasBias2(hasBias2 ? 1U : 0U);
    tilingData.set_relu1(relu1 ? 1U : 0U);
    tilingData.set_relu2(relu2 ? 1U : 0U);
    tilingData.set_quantScale1(packFloat(qs1));
    tilingData.set_quantScale2(packFloat(qs2));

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
    yShape->SetDimNum(4);
    yShape->SetDim(0, 1);
    yShape->SetDim(1, COUT2);
    yShape->SetDim(2, HO2);
    yShape->SetDim(3, WO2);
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
