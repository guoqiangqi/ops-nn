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
 * \file apply_adagrad_v2d_tiling_arch35.cpp
 * \brief ApplyAdagradV2D Host 侧 Tiling 计算（arch35 / DAV_3510）
 *
 * 迭代三 scope：全 dtype 支持（float32 + float16 + bfloat16）。
 * lr 缓存碰撞修复：将 lr==0 编码到 TilingKey（LR_ZERO bool 参数），
 *   使框架为 lr==0 和 lr!=0 维护独立的 TilingData 缓存条目。
 *
 * Tiling 计算流程（DESIGN.md §3.4）：
 *   1. 获取平台信息（ubSize, coreNum）
 *   2. 获取 shape/属性信息（dim0, dtype, lr, epsilon, updateSlots）
 *   3. 空 Tensor 短路
 *   4. 多核切分（blockFormer, blockNum）
 *   5. UB 切分（ubFormer, ubLoop*, ubTail*）
 *   6. 设置 TilingKey（dtype × updateSlots × lrZero = 12 组合）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include <set>
#include "../../op_kernel/arch35/apply_adagrad_v2d_tiling_data.h"
#include "../../op_kernel/arch35/apply_adagrad_v2d_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr int64_t MIN_TILING_BITS_SIZE_PER_CORE = 32768;  // 4KB in bits
constexpr int64_t ELEM_ALIGN_FACTOR = 512;                 // 多核切分元素对齐因子
constexpr int64_t ALIGN_256 = 256;                         // UB 对齐字节数

// FP32 直算分支：4 buffers（穿刺优化后，accum 在 VECOUT in-place）
// FP16/BF16 升精度分支：2 half queues + 2 FP32 buffers + 1 half 暂存

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

// 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取 shape 和属性信息
static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context,
    int64_t* dim0, ge::DataType* dataType,
    float* lr, float* epsilon, bool* updateSlots)
{
    // 获取 var shape（展平为 dim0）
    auto inputVar = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputVar);
    auto varShape = EnsureNotScalar(inputVar->GetStorageShape());
    *dim0 = varShape.GetShapeSize();

    // shape 一致性校验（var, accum, grad 三者 shape 必须一致）
    auto inputAccum = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputAccum);
    auto accumShape = EnsureNotScalar(inputAccum->GetStorageShape());

    auto inputGrad = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputGrad);
    auto gradShape = EnsureNotScalar(inputGrad->GetStorageShape());

    OP_CHECK_IF(
        varShape.GetShapeSize() != accumShape.GetShapeSize() ||
        varShape.GetShapeSize() != gradShape.GetShapeSize(),
        OP_LOGE(context, "ApplyAdagradV2D: input shape mismatch: var=%lld, accum=%lld, grad=%lld",
                varShape.GetShapeSize(), accumShape.GetShapeSize(), gradShape.GetShapeSize()),
        return ge::GRAPH_FAILED);

    // dtype 校验（迭代三支持 float32 + float16 + bfloat16）
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    *dataType = inputDesc->GetDataType();
    OP_CHECK_IF(supportedDtype.count(*dataType) == 0,
                OP_LOGE(context, "ApplyAdagradV2D: unsupported dtype"),
                return ge::GRAPH_FAILED);

    // 获取标量属性（GEIR 通路通过 GetAttrs() 按索引读取）
    // 属性索引顺序与 def.cpp 中 Attr() 声明顺序一致：lr(0), epsilon(1), update_slots(2)
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* lrPtr = attrs->GetFloat(0);
        if (lrPtr != nullptr) { *lr = *lrPtr; } else { *lr = 0.01f; }

        const float* epsPtr = attrs->GetFloat(1);
        if (epsPtr != nullptr) { *epsilon = *epsPtr; } else { *epsilon = 1.0e-10f; }

        const bool* usPtr = attrs->GetBool(2);
        if (usPtr != nullptr) { *updateSlots = *usPtr; } else { *updateSlots = true; }
    } else {
        // aclnn 通路或属性未设置时使用默认值
        *lr = 0.01f;
        *epsilon = 1.0e-10f;
        *updateSlots = true;
    }

    // P1-1: epsilon > 0 校验（防除零，spec.yaml 要求 epsilon 必须 > 0）
    OP_CHECK_IF(*epsilon <= 0.0f,
                OP_LOGE(context, "ApplyAdagradV2D: epsilon must be positive, got %f", *epsilon),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// workspace 声明
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// Tiling 分发入口
static ge::graphStatus ApplyAdagradV2DTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context, "Enter ApplyAdagradV2DTilingFunc");
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t availableCoreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, &ubSize, &availableCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. 获取 shape/属性信息
    int64_t dim0;
    ge::DataType dataType;
    float lr, epsilon;
    bool updateSlots;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, &dim0, &dataType, &lr, &epsilon, &updateSlots) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. Workspace 声明
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. 设置 TilingData
    ApplyAdagradV2DTilingData* tiling = context->GetTilingData<ApplyAdagradV2DTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ApplyAdagradV2DTilingData), 0, sizeof(ApplyAdagradV2DTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    // lr 零值判定（编码到 TilingKey，防 lr 缓存碰撞）
    bool lrZero = (lr == 0.0f);

    // 空 Tensor 短路
    if (dim0 == 0) {
        context->SetBlockDim(1);
        tiling->dim0 = 0;
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType),
                              static_cast<uint64_t>(updateSlots ? 1 : 0),
                              static_cast<uint64_t>(lrZero ? 1 : 0));
        return ge::GRAPH_SUCCESS;
    }

    // 5. 多核切分计算（DESIGN.md §3.4）
    int64_t elemBytes = (dataType == ge::DT_FLOAT) ? sizeof(float) : sizeof(uint16_t);
    int64_t minDtypeBits = elemBytes * 8;  // FP32=32, FP16=16
    int64_t coreNum = (dim0 * minDtypeBits + MIN_TILING_BITS_SIZE_PER_CORE - 1)
                      / MIN_TILING_BITS_SIZE_PER_CORE;
    coreNum = std::min(coreNum, availableCoreNum);

    int64_t blockFormer = CeilAlign(CeilDiv(dim0, coreNum), ELEM_ALIGN_FACTOR);
    int64_t blockNum = CeilDiv(dim0, blockFormer);

    // 6. UB 切分计算（DESIGN.md §3.4）
    // FP32 直算：4 buffers × 4B = 16 bytes/elem（穿刺优化 4-buffer 方案）
    // FP16/BF16 升精度：5 half/bf16 + 2 FP32 = 18 bytes/elem
    //   方案 B（精度优先）：所有中间计算（grad², accum+grad², sqrt, div）在 FP32 下完成
    //   5 half buffers: varHalfQueue + accumQueue + gradQueue + accumOutQueue + outVarHalfQueue
    //   2 FP32 buffers: bufAQueue + bufBQueue
    int64_t bufferDivisor;
    if (dataType == ge::DT_FLOAT) {
        bufferDivisor = 4 * sizeof(float);  // 16
    } else {
        // FP16/BF16: elemBytes=2, bufferDivisor = 5×2 + 2×4 = 18
        bufferDivisor = 5 * elemBytes + 2 * sizeof(float);
    }
    // P2-1: 预留 256B 安全余量，避免 InitBuffer 内部对齐开销导致 UB 溢出
    int64_t maxElemNum = (static_cast<int64_t>(ubSize) - ALIGN_256) / bufferDivisor;

    int64_t alignFactor = ALIGN_256 * 8 / minDtypeBits;
    // FP32: 256*8/32 = 64; FP16: 256*8/16 = 128
    int64_t ubFormer = (maxElemNum / alignFactor) * alignFactor;

    // 循环次数计算
    int64_t ubLoopOfFormerBlock = CeilDiv(blockFormer, ubFormer);
    int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;

    int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;
    int64_t ubLoopOfTailBlock = CeilDiv(blockTail, ubFormer);
    int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    // 7. 填充 TilingData
    tiling->dim0 = dim0;
    tiling->coreNum = static_cast<int32_t>(coreNum);
    tiling->blockFormer = blockFormer;
    tiling->blockNum = blockNum;
    tiling->ubFormer = ubFormer;
    tiling->ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tiling->ubTailOfFormerBlock = ubTailOfFormerBlock;
    tiling->ubLoopOfTailBlock = ubLoopOfTailBlock;
    tiling->ubTailOfTailBlock = ubTailOfTailBlock;
    tiling->lr = lr;
    tiling->epsilon = epsilon;
    tiling->updateSlots = updateSlots ? 1 : 0;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 8. 设置 TilingKey（编码 dtype + updateSlots + lrZero，防框架缓存复用）
    // lrZero 编码解决 lr 缓存碰撞问题：不同 lr 值（零/非零）产生不同 TilingKey，
    // 使框架为每种组合维护独立的 TilingData 缓存条目
    //
    // SEL_PARAM 参数顺序与 ARGS_DECL 声明顺序一致: (D_T_X, UPDATE_SLOTS, LR_ZERO)
    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    uint64_t usVal = static_cast<uint64_t>(updateSlots ? 1 : 0);
    uint64_t lrZeroVal = static_cast<uint64_t>(lrZero ? 1 : 0);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, usVal, lrZeroVal);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAdagradV2D([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ApplyAdagradV2DCompileInfo {};

// Tiling 注册入口
IMPL_OP_OPTILING(ApplyAdagradV2D)
    .Tiling(ApplyAdagradV2DTilingFunc)
    .TilingParse<ApplyAdagradV2DCompileInfo>(TilingParseForApplyAdagradV2D);

} // namespace optiling
