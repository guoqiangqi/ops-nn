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
 * \file lamb_next_right_tiling_arch35.cpp
 * \brief lamb_next_right_tiling_arch35 source file
 */

#include "lamb_next_right_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "../../op_kernel/arch35/lamb_next_right_dag.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

constexpr static uint64_t LAMB_NEXT_RIGHT_TILING_PRIORITY = 0;
constexpr static int32_t INPUT_NUM = 6;
constexpr static int32_t OUTPUT_NUM = 2;

static ge::graphStatus TilingPrepareForLambNextRight(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<LambNextRightCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // 对齐 canndev TilingParse 同类实践（如 fused_cross_entropy_loss_with_max_sum）：平台参数写入编译信息前拦截异常 0
    // 值
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context->GetNodeName(), "Failed to get core num, coreNum is 0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context->GetNodeName(), "Failed to get ub size, ubSize is 0"),
                return ge::GRAPH_FAILED);
    compileInfoPtr->coreNum = coreNum;
    compileInfoPtr->ubSize = ubSize;
    return ge::GRAPH_SUCCESS;
}

// 本算子 TilingKey 声明集合（BRC_NDDMA_SCH_MODE_KEY_DECL）覆盖的合法 schMode；kernelType 固定
// KERNEL_TYPE_NDDMA，Host 侧推导只会产生该集合内的档位，此处对推导结果做白名单拦截，
// 防止未来调度策略变化产生非法 tilingKey 被按成功返回。
static bool IsValidSchModeForLambNextRight(uint64_t schMode)
{
    return schMode == 1 || schMode == 2 || schMode == 201 || schMode == 202 || schMode == 301 || schMode == 303 ||
           schMode == 304 || schMode == 305;
}

ge::graphStatus LambNextRightTiling::GetShapeAttrsInfo()
{
    // Reject FRACTAL_NZ when it reaches the kernel without a layout conversion.
    for (int32_t i = 0; i < INPUT_NUM; ++i) {
        auto desc = context_->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context_, desc);
        OP_CHECK_IF(desc->GetStorageFormat() == ge::FORMAT_FRACTAL_NZ,
                    OP_LOGE(context_->GetNodeName(), "input %d storage format FRACTAL_NZ is unsupported", i),
                    return ge::GRAPH_FAILED);
    }
    for (int32_t i = 0; i < OUTPUT_NUM; ++i) {
        auto desc = context_->GetOutputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context_, desc);
        OP_CHECK_IF(desc->GetStorageFormat() == ge::FORMAT_FRACTAL_NZ,
                    OP_LOGE(context_->GetNodeName(), "output %d storage format FRACTAL_NZ is unsupported", i),
                    return ge::GRAPH_FAILED);
    }

    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    if (input0DType != ge::DT_FLOAT16 && input0DType != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "input_square", Ops::Base::ToString(input0DType).c_str(),
                                  "fp16 or fp32");
        return ge::GRAPH_FAILED;
    }
    static const char* kInputNames[] = {"input_square", "input_mul2", "mul2_x", "mul3_x", "truediv1_recip", "add2_y"};
    static const char* kOutputNames[] = {"y1", "y2"};
    // 混合 dtype 图调用由 GE auto_cast 在 tiling 前统一到 input_square 的 dtype（图级校验已按
    // canndev 基线放开为逐输入域检查），本处一致性校验仅作为非图直调路径的防御：按单一 dtype
    // 模板分派前确认全部输入输出已统一，避免直调混合 dtype 被按 input_square 模板错误解读。
    for (int32_t inputIdx = 1; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = context_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
        auto curDtype = inputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kInputNames[inputIdx]) + " and " + kInputNames[0];
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                context_->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = context_->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
        auto curDtype = outputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kOutputNames[outputIdx]) + " and " + kInputNames[0];
            std::string incorrectDtypes = Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), paramNames.c_str(), incorrectDtypes.c_str(),
                                                   "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool LambNextRightTiling::IsCapable() { return true; }

ge::graphStatus LambNextRightTiling::DoOpTiling()
{
    // 空 tensor 应对(空进空出): 输出为空(0元素)时设 1 核(空转), 配合全0 tiling 数据(blockFormer=0)使 kernel 空转退出,
    // 直接成功。
    auto emptyTensorOutShape0 = context_->GetOutputShape(0);
    if (emptyTensorOutShape0 != nullptr && emptyTensorOutShape0->GetStorageShape().GetShapeSize() == 0) {
        auto emptyRawTiling = context_->GetRawTilingData();
        if (emptyRawTiling != nullptr && emptyRawTiling->GetData() != nullptr) {
            size_t emptyCap = emptyRawTiling->GetCapacity();
            uint8_t* emptyPtr = static_cast<uint8_t*>(emptyRawTiling->GetData());
            for (size_t emptyIdx = 0; emptyIdx < emptyCap; ++emptyIdx) {
                emptyPtr[emptyIdx] = 0;
            }
            emptyRawTiling->SetDataSize(emptyCap);
        }
        size_t* emptyWs = context_->GetWorkspaceSizes(1);
        if (emptyWs != nullptr) {
            emptyWs[0] = 0;
        }
        context_->SetBlockDim(1);
        tilingKey = GET_TPL_TILING_KEY(1); // schMode=1(已编译), 配合全0 tiling(blockFormer=0)空转
        return ge::GRAPH_SUCCESS;
    }
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    if (input0DType == ge::DT_FLOAT16) {
        BroadcastBaseTiling<LambNextRightOp::LambNextRightCompute<half, float>::OpDag> brcBaseTiling(
            context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!IsValidSchModeForLambNextRight(brcBaseTiling.GetSchMode()),
                    OP_LOGE(context_->GetNodeName(), "Unsupported broadcast schMode %lu for LambNextRight",
                            brcBaseTiling.GetSchMode()),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (input0DType == ge::DT_FLOAT) {
        BroadcastBaseTiling<LambNextRightOp::LambNextRightCompute<float, float>::OpDag> brcBaseTiling(
            context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!IsValidSchModeForLambNextRight(brcBaseTiling.GetSchMode()),
                    OP_LOGE(context_->GetNodeName(), "Unsupported broadcast schMode %lu for LambNextRight",
                            brcBaseTiling.GetSchMode()),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "input_square", Ops::Base::ToString(input0DType).c_str(),
                                  "fp16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LambNextRightTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t LambNextRightTiling::GetTilingKey() const { return tilingKey; }

ge::graphStatus LambNextRightTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus LambNextRightTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus LambNextRightTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus TilingForLambNextRight(gert::TilingContext* context)
{
    OP_LOGD("LambNextRightTiling", "Enter TilingForLambNextRight");
    if (context == nullptr) {
        OP_LOGE("LambNextRightTiling", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = static_cast<const LambNextRightCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    OP_LOGD(context, "Enter ascendc LambNextRightTiling");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(LambNextRight)
    .Tiling(TilingForLambNextRight)
    .TilingParse<LambNextRightCompileInfo>(TilingPrepareForLambNextRight);

REGISTER_OPS_TILING_TEMPLATE(LambNextRight, LambNextRightTiling, LAMB_NEXT_RIGHT_TILING_PRIORITY);
} // namespace optiling
