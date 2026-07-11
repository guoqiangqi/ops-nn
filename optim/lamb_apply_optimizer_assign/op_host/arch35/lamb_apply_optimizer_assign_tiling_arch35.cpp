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
 * \file lamb_apply_optimizer_assign_tiling_arch35.cpp
 * \brief lamb_apply_optimizer_assign_tiling_arch35 source file
 */

#include "lamb_apply_optimizer_assign_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include <string>
#include "../../op_kernel/arch35/lamb_apply_optimizer_assign_dag.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

constexpr static uint64_t LAMB_APPLY_OPTIMIZER_ASSIGN_TILING_PRIORITY = 0;
constexpr static int32_t INPUT_NUM = 12;
constexpr static int32_t OUTPUT_NUM = 3;

namespace {
// inputv、inputm 是 in-place 更新的动量输出(next_v/next_m 原地写回其输入 buffer),
// 内核按全广播网格计算并写回,故其形状必须 == 全广播网格。下列 helper 供 GetShapeAttrsInfo 校验用。
bool LambSameShape(const gert::Shape& a, const gert::Shape& b)
{
    if (a.GetDimNum() != b.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < a.GetDimNum(); i++) {
        if (a.GetDim(i) != b.GetDim(i)) {
            return false;
        }
    }
    return true;
}

// s 能否广播进 dst(右对齐:s 每维 == dst 对应维 或 == 1,且 s 的 rank 不超过 dst)
bool LambBroadcastsInto(const gert::Shape& s, const gert::Shape& dst)
{
    size_t sn = s.GetDimNum();
    size_t dn = dst.GetDimNum();
    if (sn > dn) {
        return false;
    }
    for (size_t i = 0; i < sn; i++) {
        int64_t sd = s.GetDim(sn - 1 - i);
        int64_t dd = dst.GetDim(dn - 1 - i);
        if (sd != dd && sd != 1) {
            return false;
        }
    }
    return true;
}
}  // namespace

static ge::graphStatus TilingPrepareForLambApplyOptimizerAssign(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<LambApplyOptimizerAssignCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LambApplyOptimizerAssignTiling::GetShapeAttrsInfo()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    static const char* kInputNames[] = {"grad",   "inputv", "inputm", "input3", "mul0_x",        "mul1_x",
                                        "mul2_x", "mul3_x", "add2_y", "steps",  "do_use_weight", "weight_decay_rate"};
    static const char* kOutputNames[] = {"output0", "inputv", "inputm"};
    for (int32_t inputIdx = 1; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = context_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kInputNames[inputIdx]) + " and input0";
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
            std::string paramNames = std::string(kOutputNames[outputIdx]) + " and input0";
            std::string incorrectDtypes = Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), paramNames.c_str(), incorrectDtypes.c_str(),
                                                   "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    // 标量类输入为每元素计算所必需的系数, 空Tensor 视为缺失必选值(畸形输入), 不支持。
    static const int32_t kScalarInputIdx[] = {4, 5, 6, 7, 8, 9, 10, 11};
    for (int32_t scalarIdx : kScalarInputIdx) {
        auto scalarShape = context_->GetInputShape(scalarIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, scalarShape);
        OP_CHECK_IF(
            scalarShape->GetStorageShape().GetShapeSize() == 0,
            OP_LOGE(context_->GetNodeName(), "Scalar input %s does not support empty tensor.", kInputNames[scalarIdx]),
            return ge::GRAPH_FAILED);
    }
    // ---- in-place 形状约束校验(A5/arch35)----
    // inputv、inputm 是 in-place 更新的动量输出(next_v/next_m 原地写回它们的输入 buffer,见 proto 中 "(in-place)")。
    // 内核按 grad/inputv/inputm/input3 广播出的最大网格计算并写回,故 inputv、inputm 的形状必须 == 该广播网格,
    // 否则原地写会越界(设备侧 VEC_ERROR / MTE address out of range)。grad、input3 及标量系数可小、向上广播。
    // 等价充要条件:inputv 与 inputm 同形状,且 grad、input3 均能广播进 inputv。
    auto gradShape = context_->GetInputShape(0);
    auto inputvShape = context_->GetInputShape(1);
    auto inputmShape = context_->GetInputShape(2);
    auto input3Shape = context_->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradShape);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputmShape);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input3Shape);
    const auto& gs = gradShape->GetStorageShape();
    const auto& vs = inputvShape->GetStorageShape();
    const auto& ms = inputmShape->GetStorageShape();
    const auto& ps = input3Shape->GetStorageShape();
    if (!LambSameShape(vs, ms)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "inputv and inputm",
            (Ops::Base::ToString(vs) + " and " + Ops::Base::ToString(ms)).c_str(),
            "inputv and inputm are in-place updated moments and must have the same shape equal to the broadcast "
            "output shape");
        return ge::GRAPH_FAILED;
    }
    if (!LambBroadcastsInto(gs, vs)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "grad", Ops::Base::ToString(gs).c_str(),
            "grad must be broadcastable into the in-place moment shape inputv/inputm");
        return ge::GRAPH_FAILED;
    }
    if (!LambBroadcastsInto(ps, vs)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "input3", Ops::Base::ToString(ps).c_str(),
            "input3 must be broadcastable into the in-place moment shape inputv/inputm");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool LambApplyOptimizerAssignTiling::IsCapable() { return true; }

ge::graphStatus LambApplyOptimizerAssignTiling::DoOpTiling()
{
    // 空 tensor 应对(空进空出): 输出为空(0元素)时设 1 核(空转), 配合全0 tiling 数据(blockFormer=0)使 kernel 空转退出,
    // 直接成功。
    auto emptyTensorOutShape0 = context_->GetOutputShape(0);
    if (emptyTensorOutShape0 != nullptr && emptyTensorOutShape0->GetStorageShape().GetShapeSize() == 0) {
        auto emptyRawTiling = context_->GetRawTilingData();
        if (emptyRawTiling != nullptr && emptyRawTiling->GetData() != nullptr) {
            size_t emptyCap = emptyRawTiling->GetCapacity();
            uint8_t* emptyPtr = reinterpret_cast<uint8_t*>(emptyRawTiling->GetData());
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
        BroadcastBaseTiling<LambApplyOptimizerAssignOp::LambApplyOptimizerAssignCompute<half, float>::OpDag>
            brcBaseTiling(context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (input0DType == ge::DT_FLOAT) {
        BroadcastBaseTiling<LambApplyOptimizerAssignOp::LambApplyOptimizerAssignCompute<float, float>::OpDag>
            brcBaseTiling(context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "grad", Ops::Base::ToString(input0DType).c_str(),
                                  "fp16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LambApplyOptimizerAssignTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t LambApplyOptimizerAssignTiling::GetTilingKey() const { return tilingKey; }

ge::graphStatus LambApplyOptimizerAssignTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus LambApplyOptimizerAssignTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus LambApplyOptimizerAssignTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus TilingForLambApplyOptimizerAssign(gert::TilingContext* context)
{
    OP_LOGD("LambApplyOptimizerAssignTiling", "Enter TilingForLambApplyOptimizerAssign");
    if (context == nullptr) {
        OP_LOGE("LambApplyOptimizerAssignTiling", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = reinterpret_cast<const LambApplyOptimizerAssignCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    OP_LOGD(context, "Enter ascendc LambApplyOptimizerAssignTiling");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(LambApplyOptimizerAssign)
    .Tiling(TilingForLambApplyOptimizerAssign)
    .TilingParse<LambApplyOptimizerAssignCompileInfo>(TilingPrepareForLambApplyOptimizerAssign);

REGISTER_OPS_TILING_TEMPLATE(LambApplyOptimizerAssign, LambApplyOptimizerAssignTiling,
                             LAMB_APPLY_OPTIMIZER_ASSIGN_TILING_PRIORITY);
} // namespace optiling
