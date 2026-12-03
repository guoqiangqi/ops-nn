/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_tiling.cpp
 * \brief LRNGrad算子的tiling实现（AscendC形态）
 *
 * 本文件显式include PyPTO生成的头文件。enable_pypto_kernel(lrn_grad)在configure阶段
 * 生成 LrnGradTilingKey_tilingkey.h 与 LrnGradTiling_tiling.h（位于build目录
 * PYPTO_GEN_DIR），cmake通过 pypto_include_tiling_gen() 将该目录加入tiling目标的
 * include路径。host与kernel（op_kernel/lrn_grad.py）因此共享同一份tiling布局与
 * tiling key位分配，无需手写副本。
 *
 * 切分设计：一个task处理 CHANNEL_BLOCK 个输出通道 × VL 个空间位置（与kernel
 * 常量一致）；task按 (batch, 通道块, 空间块) 划分，核间按 task 轮转。
 * TilingKey选择覆盖运行时 depth_radius 的最小 RadiusCap 桶（决定编译期halo模板）。
 */

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
// PyPTO 生成的头文件（顺序：tilingkey在前，tiling在后），路径由 pypto_include_tiling_gen() 注入
#include "LrnGradTilingKey_tilingkey.h"
#include "LrnGradTiling_tiling.h"

namespace optiling {

// 向框架登记tiling data的布局与大小。字段与PyPTO生成的LrnGradTiling一一对应：
// n_total/channels/hw/radius（int64），alpha/beta/bias（float）。
BEGIN_TILING_DATA_DEF(LrnGradTilingData)
TILING_DATA_FIELD_DEF(int64_t, n_total)
TILING_DATA_FIELD_DEF(int64_t, channels)
TILING_DATA_FIELD_DEF(int64_t, hw)
TILING_DATA_FIELD_DEF(int64_t, radius)
TILING_DATA_FIELD_DEF(float, alpha)
TILING_DATA_FIELD_DEF(float, beta)
TILING_DATA_FIELD_DEF(float, bias)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(LRNGrad, LrnGradTilingData)

// 编译信息结构体（本算子无静态tiling信息）
struct LrnGradCompileInfo {};

// 与op_kernel/lrn_grad.py中的CHANNEL_BLOCK/VL一致
constexpr int64_t CHANNEL_BLOCK = 16;
constexpr int64_t VL = 64;
// 输入要求为4维（NCHW）
constexpr size_t DIMS_LIMIT = 4;
// kernel能力半径上限（与RADIUS_CAPS最后一个值一致）
constexpr int64_t MAX_RADIUS = 48;
// RadiusCap候选（与LrnGradTilingKey.RadiusCap的values一致）；packed key存候选下标
constexpr int64_t RADIUS_CAPS[] = {0, 2, 4, 8, 16, 32, 48};
constexpr size_t RADIUS_CAP_COUNT = sizeof(RADIUS_CAPS) / sizeof(RADIUS_CAPS[0]);

/*!
 * \brief 取覆盖运行时半径的最小RadiusCap桶下标
 */
static uint64_t PickRadiusCapIndex(int64_t radius)
{
    for (size_t i = 0; i < RADIUS_CAP_COUNT; i++) {
        if (radius <= RADIUS_CAPS[i]) {
            return static_cast<uint64_t>(i);
        }
    }
    return RADIUS_CAP_COUNT; // 超出上限，由调用方校验拦截
}

/*!
 * \brief 校验三个输入shape完全一致（NCHW rank-4）
 */
static ge::graphStatus CheckSameShape(gert::TilingContext* context, const gert::Shape& refShape)
{
    for (size_t idx = 1; idx < 3; idx++) { // x(1), y(2) 与 grads(0) 对齐
        auto input = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, input);
        const auto& shape = input->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != refShape.GetDimNum(),
                    OP_LOGE(context, "LRNGrad: input %zu dim = %zu, should equal grads dim = %zu", idx,
                            shape.GetDimNum(), refShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
        for (size_t i = 0; i < refShape.GetDimNum(); i++) {
            OP_CHECK_IF(shape.GetDim(i) != refShape.GetDim(i),
                        OP_LOGE(context, "LRNGrad: input %zu shape[%zu] = %ld, should equal grads shape[%zu] = %ld",
                                idx, i, shape.GetDim(i), i, refShape.GetDim(i)),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief LRNGrad算子的tiling入口
 */
static ge::graphStatus LrnGradTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息，确定可用的AI Core数量
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "LRNGrad: coreNum is 0"), return ge::GRAPH_FAILED);

    // 2、读取并校验属性（顺序与lrn_grad_def.cpp的Attr声明一致）
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* depthRadiusPtr = attrs->GetAttrPointer<int64_t>(0);
    const float* biasPtr = attrs->GetAttrPointer<float>(1);
    const float* alphaPtr = attrs->GetAttrPointer<float>(2);
    const float* betaPtr = attrs->GetAttrPointer<float>(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, depthRadiusPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, biasPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, alphaPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaPtr);
    int64_t radius = *depthRadiusPtr;
    float bias = *biasPtr;
    float alpha = *alphaPtr;
    float beta = *betaPtr;
    OP_CHECK_IF(radius < 0 || radius > MAX_RADIUS,
                OP_LOGE(context, "LRNGrad: depth_radius = %ld, should be in [0, %ld]", radius, MAX_RADIUS),
                return ge::GRAPH_FAILED);
    // D = bias + alpha*sum(x^2) >= bias > 0 是ln/exp数值稳定与无除零的前提，运行期强制
    OP_CHECK_IF(bias <= 0.0F, OP_LOGE(context, "LRNGrad: bias = %f, should be positive", bias),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(alpha <= 0.0F, OP_LOGE(context, "LRNGrad: alpha = %f, should be positive", alpha),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(beta <= 0.0F, OP_LOGE(context, "LRNGrad: beta = %f, should be positive", beta),
                return ge::GRAPH_FAILED);

    // 3、获取并校验shape（NCHW rank-4，三输入同形）
    auto inputGrads = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputGrads);
    const auto& shapeGrads = inputGrads->GetStorageShape();
    OP_CHECK_IF(shapeGrads.GetDimNum() != DIMS_LIMIT,
                OP_LOGE(context, "LRNGrad: grads dim = %zu, should be 4 (NCHW)", shapeGrads.GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckSameShape(context, shapeGrads) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "LRNGrad: inputs x/y must share the grads shape"),
                return ge::GRAPH_FAILED);
    int64_t nTotal = shapeGrads.GetDim(0);
    int64_t channels = shapeGrads.GetDim(1);
    int64_t hw = shapeGrads.GetDim(2) * shapeGrads.GetDim(3);
    OP_CHECK_IF(channels <= 0 || hw <= 0,
                OP_LOGE(context, "LRNGrad: C = %ld, H*W = %ld, should be positive", channels, hw),
                return ge::GRAPH_FAILED);

    // 4、设置workspace，本算子不需要额外workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    // 5、填充tiling data（与op_kernel/lrn_grad.py的LrnGradTiling布局一致）
    LrnGradTiling* tilingData = context->GetTilingData<LrnGradTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->n_total = nTotal;
    tilingData->channels = channels;
    tilingData->hw = hw;
    tilingData->radius = radius;
    tilingData->alpha = alpha;
    tilingData->beta = beta;
    tilingData->bias = bias;

    // 6、设置block dim与tiling key
    int64_t cBlocks = (channels + CHANNEL_BLOCK - 1) / CHANNEL_BLOCK;
    int64_t wBlocks = (hw + VL - 1) / VL;
    int64_t totalTasks = nTotal * cBlocks * wBlocks;
    // N为0（空输入）时totalTasks为0，至少1个block空转
    context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(coreNum, std::max<int64_t>(totalTasks, 1))));
    // TilingKey: RadiusCap候选下标，覆盖运行时radius的最小桶
    uint64_t capIndex = PickRadiusCapIndex(radius);
    OP_CHECK_IF(capIndex >= RADIUS_CAP_COUNT,
                OP_LOGE(context, "LRNGrad: radius = %ld exceeds max cap %ld", radius, MAX_RADIUS),
                return ge::GRAPH_FAILED);
    context->SetTilingKey(capIndex);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析LRNGrad算子的编译信息，本算子无静态tiling信息
 */
static ge::graphStatus TilingParseForLrnGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(LRNGrad)
    .Tiling(LrnGradTilingFunc)
    .TilingParse<LrnGradCompileInfo>(TilingParseForLrnGrad);
} // namespace optiling
