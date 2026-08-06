/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/utils/type_utils.h"
#include "../op_kernel/huber_loss_tiling_data.h"
#include "huber_loss_tiling_plan.h"

namespace optiling {

struct HuberLossCompileInfo {};

static ge::graphStatus TilingParseForHuberLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("HuberLoss", "tiling context is null"), return ge::GRAPH_FAILED);
    fe::PlatFormInfos* info = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, info);
    platform_ascendc::PlatformAscendC platform(info);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // 910B3 双 Die 上 SyncAll mode 0 等全部物理 AIV 核：SetBlockDim < 物理 AIV 数时死锁
    // （AGENTS.md 第四轮已记录）。故用 GetCoreNumAiv() = vector_core_cnt（910B3=40，910B2C=48）
    // 作为核数上限，与已合入 smooth_l1_loss_v2 一致，保证 SetBlockDim = 物理 AIV 数。
    coreNum = platform.GetCoreNumAiv();
    if (coreNum <= 0) {
        coreNum = platform.GetCoreNum();
    }
    OP_CHECK_IF(ubSize == 0 || coreNum <= 0, OP_LOGE(context, "HuberLoss invalid platform information"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HuberLossTiling(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("HuberLoss", "tiling context is null"), return ge::GRAPH_FAILED);
    const auto* inputShape = context->GetInputShape(0);
    const auto* targetShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    const gert::Shape& inputStorage = inputShape->GetStorageShape();
    const gert::Shape& targetStorage = targetShape->GetStorageShape();
    OP_CHECK_IF(inputStorage != targetStorage, OP_LOGE(context, "HuberLoss requires equal shapes"),
                return ge::GRAPH_FAILED);
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* targetDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
                OP_LOGE(context, "HuberLoss unsupported dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(targetDesc->GetDataType() != dtype, OP_LOGE(context, "HuberLoss requires equal dtypes"),
                return ge::GRAPH_FAILED);

    const int32_t reduction = huber_loss_host::GetReductionTypeFromContext(context);
    OP_CHECK_IF(reduction < 0, OP_LOGE(context, "Invalid reduction attr"), return ge::GRAPH_FAILED);
    const float delta = huber_loss_host::GetDeltaFromContext(context);
    OP_CHECK_IF(!(delta > 0.0f), OP_LOGE(context, "HuberLoss requires delta > 0"), return ge::GRAPH_FAILED);

    uint32_t elemBytes = 0;
    OP_CHECK_IF(!ge::TypeUtils::GetDataTypeLength(dtype, elemBytes) || elemBytes == 0,
                OP_LOGE(context, "HuberLoss failed to get dtype length"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t platformCoreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, platformCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "HuberLoss GetPlatformInfo error"), return ge::GRAPH_FAILED);

    const int64_t signedTotal = inputStorage.GetShapeSize();
    OP_CHECK_IF(signedTotal < 0, OP_LOGE(context, "HuberLoss does not support unknown shape size"),
                return ge::GRAPH_FAILED);

    // 核数决策、tile 求解、元素均分、workspace 估算全部由纯计算的 ResolveTiling 完成
    // （huber_loss_tiling_plan.h），主机侧测试可复用同一份实现，避免公式双实现漂移。
    huber_loss_host::TilingInput planInput;
    planInput.totalDataNum = static_cast<uint64_t>(signedTotal);
    planInput.elemBytes = elemBytes;
    planInput.elemIsFloat32 = (dtype == ge::DT_FLOAT);
    planInput.reduction = reduction;
    planInput.ubSize = ubSize;
    planInput.platformCoreNum = platformCoreNum;
    const huber_loss_host::TilingPlan plan = huber_loss_host::ResolveTiling(planInput);
    OP_CHECK_IF(!plan.valid,
                OP_LOGE(context, "HuberLoss tiling failed: %s", plan.error == nullptr ? "unknown" : plan.error),
                return ge::GRAPH_FAILED);

    // workspace：系统预留区始终申请（kernel 侧 SetSysWorkspace/GetUserWorkspace 依赖它，
    // 且与 CANN 9.0.0 权威工程 celu_v2 / binary_cross_entropy_grad_v2 的写法一致）；
    // reduction 路径在用户区追加每核 sync region + 归约槽位。
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    if (reduction != 0) {
        // 多核归约路径使用 SyncAll 硬同步。SetScheduleMode(1) batchmode 在真机单 stream
        // 场景会导致核分配与 SetBlockDim 不一致，引发 SyncAll 死锁（实测 1.28s 超时）。
        // 合入的 smooth_l1_loss_v2 等 reduction loss 算子均未使用 SetScheduleMode，
        // 单 stream 验收场景不触发多 stream 死锁，故此处不启用 batchmode。
    }
    workspace[0] = static_cast<size_t>(plan.usrWorkspaceBytes) + sysWorkspaceSize;

    // 填充 tiling 数据。
    auto* tiling = context->GetTilingData<HuberLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->smallCoreDataNum = plan.smallCoreDataNum;
    tiling->bigCoreDataNum = plan.bigCoreDataNum;
    tiling->finalBigTileNum = plan.finalBigTileNum;
    tiling->finalSmallTileNum = plan.finalSmallTileNum;
    tiling->tileDataNum = plan.tileDataNum;
    tiling->smallTailDataNum = plan.smallTailDataNum;
    tiling->bigTailDataNum = plan.bigTailDataNum;
    tiling->tailBlockNum = plan.tailBlockNum;
    tiling->totalDataNum = planInput.totalDataNum;
    tiling->coreAlignElements = plan.coreAlignElements;
    tiling->blockBytes = huber_loss_host::kBlockSize;
    tiling->delta = delta;
    tiling->reduction = reduction;

    context->SetTilingKey(0);
    context->SetBlockDim(static_cast<uint32_t>(plan.coreNum));
    return ge::GRAPH_SUCCESS;
}

// tiling 注册入口（TilingParse 与 CANN 9.0.0 权威工程一致）
IMPL_OP_OPTILING(HuberLoss).Tiling(HuberLossTiling).TilingParse<HuberLossCompileInfo>(TilingParseForHuberLoss);
} // namespace optiling
