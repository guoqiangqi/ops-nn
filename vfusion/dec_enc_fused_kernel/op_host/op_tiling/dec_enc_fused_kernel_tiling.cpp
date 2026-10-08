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
 * \file dec_enc_fused_kernel_tiling.cpp
 * \brief DecEncFusedKernel 的 tiling、形状拦截和 shape/dtype 推导
 *
 * ---------------------------------------------------------------------------
 * 这一版只服务一个形状，别的全部在这里拦掉
 * ---------------------------------------------------------------------------
 * 几何（UB 布局、分块表、参数分段）全是编译期常量，按
 * x[1, 4, 2160, 3840] fp32 定死。别的形状不是"慢一点"，是**算错** —— 分块号 t 的
 * 算式写死了 540 和 960，参数表的下标写死了 16 组，UB 预算写死了 4 个输入通道。
 *
 * 所以这里逐维、逐 dtype 校验，不合就 GRAPH_FAILED 并打一条带几何修订号的日志。
 * 让调用方在 tiling 期拿到干净的报错，远好过在运行期拿到错数或者越界读。
 *
 * 判据的唯一出处是 op_kernel/dec_enc_fused_kernel_shape.h —— 这里不自己写第二份
 * 常量。同仓 fused_conv2d 吃过这个亏：host 和 kernel 各推一份几何，结果 tiling 按
 * 一套分带、kernel 按另一套分带，输出只写了三分之一，上板才发现。
 */

#include "../dec_enc_fused_kernel_tiling.h"
#include "../../op_kernel/dec_enc_fused_kernel_shape.h"
#include "log/log.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
// platform_ascendc.h 只前向声明了 NpuArch，枚举值在 soc_spec.h 里。
#include "platform/soc_spec.h"

namespace {
namespace Shape = DecEncFusedKernelShape;

constexpr size_t INPUT_NUM = 9;

// 九个输入 + 一个输出的期望形状，顺序和 dec_enc_fused_kernel_def.cpp 的 ABI 一致。
// 维数不同的张量混在一张表里，所以用 {维数, 各维} 的形式。
struct ExpectedShape {
    const char* name;
    size_t dimNum;
    int64_t dim[5];
};

const ExpectedShape EXPECTED_INPUT[INPUT_NUM] = {
    {"x", 4, {Shape::BATCH, Shape::CIN, Shape::HIN, Shape::WIN, 0}},
    {"channel_scale", 4, {1, Shape::CIN, 1, 1, 0}},
    {"global_exponent", 4, {1, 1, 1, 1, 0}},
    {"global_bias", 4, {1, 1, 1, 1, 0}},
    {"channel_mix", 5, {1, Shape::CIN, Shape::CIN, 1, 1}},
    {"tile_scale", 4, {Shape::TILES, Shape::CIN, 1, 1, 0}},
    {"tile_exponent", 4, {Shape::TILES, 1, 1, 1, 0}},
    {"tile_bias", 4, {Shape::TILES, 1, 1, 1, 0}},
    {"tile_mix", 5, {Shape::TILES, Shape::CIN, Shape::CIN, 1, 1}},
};

const ExpectedShape EXPECTED_OUTPUT = {"y", 4, {Shape::BATCH, Shape::COUT, Shape::HIN, Shape::WIN, 0}};

bool ShapeMatches(const gert::StorageShape* actual, const ExpectedShape& expected)
{
    const gert::Shape& shape = actual->GetStorageShape();
    if (shape.GetDimNum() != expected.dimNum) {
        return false;
    }
    for (size_t i = 0; i < expected.dimNum; ++i) {
        if (shape.GetDim(i) != expected.dim[i]) {
            return false;
        }
    }
    return true;
}
} // namespace

namespace optiling {

static ge::graphStatus TilingForDecEncFusedKernel(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // MC62 / 5102 only，运行期再确认一次。
    // kernel 用的是 dav-510r2 的 regbase 向量通路，op def 也只注册了 "mc62" 这一个
    // 配置。万一有图绕到别的部件上跑到这里，在这里拒掉，而不是为一个不存在的二进制
    // 发起 launch。
    if (platform.GetCurNpuArch() != NpuArch::DAV_5102) {
        OP_LOGE(opName, "DecEncFusedKernel[%s]: 只支持 MC62 / 5102。", DEFK_GEOM_REV);
        return ge::GRAPH_FAILED;
    }

    const uint32_t aivNum = platform.GetCoreNumAiv();
    if (aivNum == 0) {
        OP_LOGE(opName, "DecEncFusedKernel[%s]: 平台报告 AIV 核数为 0。", DEFK_GEOM_REV);
        return ge::GRAPH_FAILED;
    }

    // ---- 逐维校验九个输入 ----
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const gert::StorageShape* actual = context->GetInputShape(i);
        if (actual == nullptr) {
            OP_LOGE(opName, "DecEncFusedKernel[%s]: 输入 %zu（%s）缺失。", DEFK_GEOM_REV, i, EXPECTED_INPUT[i].name);
            return ge::GRAPH_FAILED;
        }
        if (!ShapeMatches(actual, EXPECTED_INPUT[i])) {
            OP_LOGE(opName, "DecEncFusedKernel[%s]: 输入 %zu（%s）的形状服务不了 —— 这一版只支持 %s。", DEFK_GEOM_REV,
                    i, EXPECTED_INPUT[i].name, Shape::SupportedShapeText());
            return ge::GRAPH_FAILED;
        }
        const auto* desc = context->GetInputDesc(i);
        if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(opName, "DecEncFusedKernel[%s]: 输入 %zu（%s）的 dtype 服务不了 —— 这一版只支持 fp32。",
                    DEFK_GEOM_REV, i, EXPECTED_INPUT[i].name);
            return ge::GRAPH_FAILED;
        }
    }

    // ---- 校验输出 ----
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr || !ShapeMatches(yShape, EXPECTED_OUTPUT)) {
        OP_LOGE(opName, "DecEncFusedKernel[%s]: 输出 y 的形状服务不了 —— 这一版只支持 %s。", DEFK_GEOM_REV,
                Shape::SupportedShapeText());
        return ge::GRAPH_FAILED;
    }
    const auto* yDesc = context->GetOutputDesc(0);
    if (yDesc == nullptr || yDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE(opName, "DecEncFusedKernel[%s]: 输出 y 的 dtype 服务不了 —— 这一版只支持 fp32。", DEFK_GEOM_REV);
        return ge::GRAPH_FAILED;
    }

    // ---- 几何：从共用头算出来，不在这里另推一份 ----
    const int32_t rowsPerTile = Shape::PickRowsPerTile();
    if (rowsPerTile <= 0) {
        OP_LOGE(opName, "DecEncFusedKernel[%s]: UB 装不下任何合法分块高度。", DEFK_GEOM_REV);
        return ge::GRAPH_FAILED;
    }
    const Shape::Geometry geom = Shape::DeriveWithRows(rowsPerTile);
    if (geom.ubBytes > Shape::UB_BYTES) {
        OP_LOGE(opName, "DecEncFusedKernel[%s]: UB 预算 %d 超过 %d。", DEFK_GEOM_REV, geom.ubBytes, Shape::UB_BYTES);
        return ge::GRAPH_FAILED;
    }

    // ---- 分核：一个分块是不可再分的工作单元 ----
    const int32_t tileTotal = geom.tileTotal;
    uint32_t blockDim = aivNum < static_cast<uint32_t>(tileTotal) ? aivNum : static_cast<uint32_t>(tileTotal);
    uint32_t tilesPerCore = static_cast<uint32_t>((tileTotal + blockDim - 1) / blockDim);
    // ceil() 之后末尾可能有核分不到活，把它们裁掉 —— kernel 的 tileLo_/tileHi_ 就是
    // 按 tilesPerCore * blockIdx 这个约定算的。
    blockDim = static_cast<uint32_t>((tileTotal + tilesPerCore - 1) / tilesPerCore);

    DecEncFusedKernelTilingData tilingData;
    tilingData.set_rowsPerTile(static_cast<uint32_t>(geom.rowsPerTile));
    tilingData.set_colsPerTile(static_cast<uint32_t>(geom.colsPerTile));
    tilingData.set_tilesPerBlock(static_cast<uint32_t>(geom.tilesPerBlock));
    tilingData.set_tileTotal(static_cast<uint32_t>(geom.tileTotal));
    tilingData.set_chTileElems(static_cast<uint32_t>(geom.chTileElems));
    tilingData.set_tilesPerCore(tilesPerCore);
    tilingData.set_blockDim(blockDim);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 这个算子不用 workspace：八路全在 UB 里算完直接写 y。只留系统预留量。
    workspaces[0] = static_cast<size_t>(16 * 1024 * 1024);

    OP_LOGI(opName, "DecEncFusedKernel[%s]: rowsPerTile=%d tileTotal=%d tilesPerCore=%u blockDim=%u ub=%d/%d",
            DEFK_GEOM_REV, geom.rowsPerTile, geom.tileTotal, tilesPerCore, blockDim, geom.ubBytes, Shape::UB_BYTES);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForDecEncFusedKernel(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DecEncFusedKernel)
    .Tiling(TilingForDecEncFusedKernel)
    .TilingParse<int>(TilingPrepareForDecEncFusedKernel);
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForDecEncFusedKernel(gert::InferShapeContext* context)
{
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // y 的通道数是输入的 PATHS 倍：八路各占 CIN 个通道，空间尺寸不变。
    yShape->SetDimNum(4);
    yShape->SetDim(0, DecEncFusedKernelShape::BATCH);
    yShape->SetDim(1, DecEncFusedKernelShape::COUT);
    yShape->SetDim(2, DecEncFusedKernelShape::HIN);
    yShape->SetDim(3, DecEncFusedKernelShape::WIN);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDecEncFusedKernel(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DecEncFusedKernel)
    .InferShape(InferShapeForDecEncFusedKernel)
    .InferDataType(InferDataTypeForDecEncFusedKernel);
} // namespace ops
