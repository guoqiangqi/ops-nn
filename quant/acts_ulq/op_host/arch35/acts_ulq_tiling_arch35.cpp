/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "acts_ulq_tiling_arch35.h"
#include <algorithm>
#include <cstdint>
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

using namespace ge;

namespace acts_ulq {

// clamp_min/clamp_max 仅支持标量: 元素个数必须为 1（GetShapeSize 一行判定；
// 空 clamp (0,) 的 size 0 != 1 在此被拒）
bool CheckClampScalar(const char* nodeName, const gert::Shape& clampShape)
{
    if (clampShape.GetShapeSize() != 1) {
        OP_LOGE(nodeName, "ActsULQ: clamp input must be scalar (numel == 1)");
        return false;
    }
    return true;
}

// 4 输出的元素个数须与 x 相同（逐元素按一维连续布局读写）
bool CheckOutputsEqualX(const char* nodeName, const gert::Shape& xShape, const gert::Shape& outShape)
{
    if (outShape.GetShapeSize() != xShape.GetShapeSize()) {
        OP_LOGE(nodeName, "ActsULQ: output element count must be the same as x");
        return false;
    }
    return true;
}

} // namespace acts_ulq

namespace optiling {

using namespace acts_ulq;

// num_bits 仅支持 8：kernel 的量化步长按 8bit 语义实现
static bool CheckNumBits(int64_t numBits, const char* nodeName)
{
    if (numBits != 8) {
        OP_LOGE(nodeName, "ActsULQ: num_bits only supports 8, but got %ld", numBits);
        return false;
    }
    return true;
}

static void LogTilingData(const char* nodeName, const ActsUlqTilingData* tiling)
{
    OP_LOGI(nodeName,
            "TilingData: dim0=%lld blockFormer=%lld blockNum=%lld ubFormer=%lld "
            "ubLoopOfFormerBlock=%lld ubTailOfFormerBlock=%lld ubLoopOfTailBlock=%lld "
            "ubTailOfTailBlock=%lld fixed_min=%lld num_bits=%lld",
            tiling->dim0, tiling->blockFormer, tiling->blockNum, tiling->ubFormer, tiling->ubLoopOfFormerBlock,
            tiling->ubTailOfFormerBlock, tiling->ubLoopOfTailBlock, tiling->ubTailOfTailBlock, tiling->fixedMin,
            tiling->numBits);
}

ActsUlqTiling::ActsUlqTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

ge::graphStatus ActsUlqTiling::GetShapeInfo()
{
    // ---- 前置收集：computeNodeInfo 判空 + def 钉死 3 输入 + 全部输入/输出 shape 指针判空（带索引日志）----
    auto* computeNodeInfo = ctx_->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, computeNodeInfo);
    const size_t inputsNum = computeNodeInfo->GetInputsNum();
    const size_t outputsNum = computeNodeInfo->GetOutputsNum();
    // def 钉死 3 输入（x/clamp_min/clamp_max）：数量不足时下方 clamp 索引不可达，先行拒绝
    OP_CHECK_IF(inputsNum < 3UL, OP_LOGE(ctx_->GetNodeName(), "ActsULQ: inputs num %zu less than 3", inputsNum),
                return ge::GRAPH_FAILED);
    std::vector<const gert::StorageShape*> inShapes(inputsNum, nullptr);
    for (size_t i = 0; i < inputsNum; ++i) {
        inShapes[i] = ctx_->GetInputShape(i);
        OP_CHECK_IF(inShapes[i] == nullptr,
                    OP_LOGE(ctx_->GetNodeName(), "ActsULQ: get input shape(index %zu) failed", i),
                    return ge::GRAPH_FAILED);
    }
    std::vector<const gert::StorageShape*> outShapes(outputsNum, nullptr);
    for (size_t i = 0; i < outputsNum; ++i) {
        outShapes[i] = ctx_->GetOutputShape(i);
        OP_CHECK_IF(outShapes[i] == nullptr,
                    OP_LOGE(ctx_->GetNodeName(), "ActsULQ: get output shape(index %zu) failed", i),
                    return ge::GRAPH_FAILED);
    }

    // ---- 步骤1：三输入 dtype 一致性（kernel 按 x 的 dtype 解释 clamp 缓冲数据，不一致即拒；
    // dtype 取编译期 TensorDesc 元数据，GetInputTensor 未声明数据依赖时返回空，不可作为依据）----
    const gert::CompileTimeTensorDesc* inputDesc = ctx_->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* clampMinDesc = ctx_->GetInputDesc(1);
    const gert::CompileTimeTensorDesc* clampMaxDesc = ctx_->GetInputDesc(2);
    OP_CHECK_IF(inputDesc == nullptr || clampMinDesc == nullptr || clampMaxDesc == nullptr,
                OP_LOGE(ctx_->GetNodeName(), "ActsULQ: input desc of x/clamp_min/clamp_max must not be null"),
                return ge::GRAPH_FAILED);
    xDtype_ = inputDesc->GetDataType();
    OP_CHECK_IF(clampMinDesc->GetDataType() != xDtype_ || clampMaxDesc->GetDataType() != xDtype_,
                OP_LOGE(ctx_->GetNodeName(),
                        "ActsULQ: dtype of clamp_min/clamp_max must be the same as x, but got "
                        "x[%d], clamp_min[%d], clamp_max[%d]",
                        static_cast<int32_t>(xDtype_), static_cast<int32_t>(clampMinDesc->GetDataType()),
                        static_cast<int32_t>(clampMaxDesc->GetDataType())),
                return ge::GRAPH_FAILED);

    // ---- 步骤2：输出 dtype 符合要求（canndev acts_ulq.ini/def.cpp 对位真值：y/x_clamped_loss
    // 须等于 x dtype；两 mask 须为 x dtype 或 bool 且相互一致——kernel 模板仅按 x 与
    // clamp_min_mask 的 dtype 实例化，clamp_max_mask 无独立实例化位）----
    const gert::CompileTimeTensorDesc* outDescs[4] = {ctx_->GetOutputDesc(0), ctx_->GetOutputDesc(1),
                                                      ctx_->GetOutputDesc(2), ctx_->GetOutputDesc(3)};
    for (size_t i = 0; i < 4UL; ++i) {
        OP_CHECK_IF(outDescs[i] == nullptr,
                    OP_LOGE(ctx_->GetNodeName(), "ActsULQ: output desc(index %zu) must not be null", i),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(
        outDescs[0]->GetDataType() != xDtype_,
        OP_LOGE(ctx_->GetNodeName(), "ActsULQ: dtype of output y(index 0) must be the same as x, but got y[%d], x[%d]",
                static_cast<int32_t>(outDescs[0]->GetDataType()), static_cast<int32_t>(xDtype_)),
        return ge::GRAPH_FAILED);
    const ge::DataType minMaskDtype = outDescs[1]->GetDataType();
    const ge::DataType maxMaskDtype = outDescs[2]->GetDataType();
    OP_CHECK_IF(
        (minMaskDtype != xDtype_ && minMaskDtype != ge::DT_BOOL) ||
            (maxMaskDtype != xDtype_ && maxMaskDtype != ge::DT_BOOL) || minMaskDtype != maxMaskDtype,
        OP_LOGE(ctx_->GetNodeName(),
                "ActsULQ: dtype of clamp_min_mask(index 1)/clamp_max_mask(index 2) must be the same "
                "as x or bool, and consistent with each other, but got x[%d], clamp_min_mask[%d], "
                "clamp_max_mask[%d]",
                static_cast<int32_t>(xDtype_), static_cast<int32_t>(minMaskDtype), static_cast<int32_t>(maxMaskDtype)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(outDescs[3]->GetDataType() != xDtype_,
                OP_LOGE(ctx_->GetNodeName(),
                        "ActsULQ: dtype of output x_clamped_loss(index 3) must be the same as x, but got "
                        "x_clamped_loss[%d], x[%d]",
                        static_cast<int32_t>(outDescs[3]->GetDataType()), static_cast<int32_t>(xDtype_)),
                return ge::GRAPH_FAILED);

    // ---- 步骤3：clamp 两输入仅支持标量（numel == 1，gert::Shape 框架 size 判定）----
    if (!CheckClampScalar(ctx_->GetNodeName(), inShapes[1]->GetStorageShape()) ||
        !CheckClampScalar(ctx_->GetNodeName(), inShapes[2]->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }

    // ---- 步骤4：四输出元素个数与 x 相同（elewise 逐元素按一维连续布局读写；
    // rank-0 形态 ()/(1,) 的元素个数均为 1，天然互认）----
    for (size_t i = 0; i < outputsNum; ++i) {
        if (!CheckOutputsEqualX(ctx_->GetNodeName(), inShapes[0]->GetStorageShape(), outShapes[i]->GetStorageShape())) {
            return ge::GRAPH_FAILED;
        }
    }

    // ---- 步骤5：x 元素总数为负属非法（GetShapeSize 求积为负：动态 -1/-2 占位维传播或
    // int64 溢出哨兵两种来源统一在负值拒绝；任一维为 0 时框架早退返 0，不经过本判）----
    const int64_t xElems = inShapes[0]->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(xElems < 0,
                OP_LOGE(ctx_->GetNodeName(), "ActsULQ: element count of x must not be negative, but got %ld", xElems),
                return ge::GRAPH_FAILED);

    // ---- 步骤6：元素总数为 0 的空 tensor 提前路由空切分 ----
    if (xElems == 0) {
        is_empty_ = true;
        dim0_ = 0;
        return GRAPH_SUCCESS;
    }

    // ---- 步骤7：正常切分 ----
    dim0_ = xElems;
    return GRAPH_SUCCESS;
}

ge::graphStatus ActsUlqTiling::DoTilingAndSet()
{
    auto* tiling = ctx_->GetTilingData<ActsUlqTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    auto* compileInfo = static_cast<const ActsUlqCompileInfo*>(ctx_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, compileInfo);
    int64_t ubSize = (int64_t)compileInfo->ubSize;

    // V9/V5: 属性读取与 num_bits==8 校验（fixed_min 透传，bool 属性域即 0/1）
    const gert::RuntimeAttrs* attrs = ctx_->GetAttrs();
    if (attrs != nullptr) {
        const bool* fixed_min_ptr = attrs->GetBool(0);
        tiling->fixedMin = (fixed_min_ptr != nullptr) ? static_cast<int64_t>(*fixed_min_ptr) : 0;
        const int64_t* num_bits_ptr = attrs->GetInt(1);
        tiling->numBits = (num_bits_ptr != nullptr) ? *num_bits_ptr : 8;
    } else {
        tiling->fixedMin = 0;
        tiling->numBits = 8;
    }
    if (!CheckNumBits(tiling->numBits, ctx_->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    // 空 tensor 走空切分（全 0 字段 + blockDim 1，kernel 空守卫直接返回；
    // is_empty_ 仅由 GetShapeInfo 步骤6 赋值）
    if (is_empty_) {
        tiling->dim0 = 0;
        tiling->blockFormer = 0;
        tiling->blockNum = 0;
        tiling->ubFormer = 0;
        tiling->ubLoopOfFormerBlock = 0;
        tiling->ubTailOfFormerBlock = 0;
        tiling->ubLoopOfTailBlock = 0;
        tiling->ubTailOfTailBlock = 0;
        ctx_->SetBlockDim(1);
        LogTilingData(ctx_->GetNodeName(), tiling);
        return GRAPH_SUCCESS;
    }

    // ---- elewise 一维切分（每核 blockFormer 基块 512 对齐 + UB 段 ubFormer 256B 对齐）----
    const bool isFp16 = (xDtype_ == ge::DataType::DT_FLOAT16);
    const int64_t minDtypeBits = isFp16 ? 16 : 32;
    const int64_t bytesPerElem = isFp16 ? kBytesPerElemFp16 : kBytesPerElemFp32;
    const int64_t dim0 = dim0_;

    // 1) 多核切分: 每核至少 4KB(bits) 数据
    int64_t coreNum = 1;
    if (dim0 <= (INT64_MAX - (kMinTilingBitsPerCore - 1)) / minDtypeBits) {
        coreNum = Ops::Base::CeilDiv(dim0 * minDtypeBits, kMinTilingBitsPerCore);
    } else {
        coreNum = INT64_MAX; // 饱和，随后钳到可用核数（dim0*bits 溢出域必然超核数）
    }
    coreNum = std::min(std::max(coreNum, (int64_t)1), std::max((int64_t)compileInfo->coreNum, (int64_t)1));

    // 2) 每核基础元素数，512 对齐
    const int64_t quot = Ops::Base::CeilDiv(dim0, coreNum);
    const int64_t blockFormer = (quot <= INT64_MAX - kElemAlignFactor) ?
                                    Ops::Base::CeilDiv(quot, kElemAlignFactor) * kElemAlignFactor :
                                    INT64_MAX;

    // 3) 虚拟 block 数与尾 block 原始数据量
    const int64_t blockNum = Ops::Base::CeilDiv(dim0, blockFormer);
    const int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;

    // 4) UB 切分: ubFormer 256B 对齐（float 计），尾段 LoadAlign 整 256B 物理读界由对齐保证
    const int64_t maxElemNum = (ubSize - kUbFixedBytes) / bytesPerElem;
    const int64_t alignFactor = kUbAlignBytes / (int64_t)sizeof(float);
    const int64_t ubFormer = (maxElemNum / alignFactor) * alignFactor;
    // 极小 UB（容不下单段 256B 对齐缓冲）无法切分，按平台参数异常拒绝
    OP_CHECK_IF(ubFormer <= 0,
                OP_LOGE(ctx_->GetNodeName(),
                        "ActsULQ: UB size %ld too small for one 256B-aligned "
                        "segment",
                        ubSize),
                return ge::GRAPH_FAILED);

    // 5) 首/尾 block 的 UB 循环四元组（kernel.h 头注释契约: tail==0 时无尾段全满段）
    const int64_t ubLoopOfFormerBlock = Ops::Base::CeilDiv(blockFormer, ubFormer);
    const int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
    const int64_t ubLoopOfTailBlock = Ops::Base::CeilDiv(blockTail, ubFormer);
    const int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    tiling->dim0 = dim0;
    tiling->blockFormer = blockFormer;
    tiling->blockNum = blockNum;
    tiling->ubFormer = ubFormer;
    tiling->ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tiling->ubTailOfFormerBlock = ubTailOfFormerBlock;
    tiling->ubLoopOfTailBlock = ubLoopOfTailBlock;
    tiling->ubTailOfTailBlock = ubTailOfTailBlock;

    ctx_->SetBlockDim(blockNum);
    LogTilingData(ctx_->GetNodeName(), tiling);

    return GRAPH_SUCCESS;
}

ge::graphStatus ActsUlqTiling::RunTiling()
{
    ge::graphStatus ret = GetShapeInfo();
    if (ret != GRAPH_SUCCESS)
        return ret;

    // 单形态: RANK 模板分叉取消，TilingKey 钉 0（无 ASCENDC_TPL 二进制的默认派发键；
    // 不显式设置时框架读取侧为未初始化值）
    ctx_->SetTilingKey(0);
    return DoTilingAndSet();
}

static ge::graphStatus TilingFuncActsUlq(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process");
    ActsUlqTiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != GRAPH_SUCCESS)
        return ret;
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = sysWorkspaceSize;
    return GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForActsUlq(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<ActsUlqCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(compileInfo->coreNum <= 0,
                OP_LOGE(context->GetNodeName(), "ActsULQ: invalid AIV core number %ld", (int64_t)compileInfo->coreNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compileInfo->ubSize == 0, OP_LOGE(context->GetNodeName(), "ActsULQ: invalid UB size 0"),
                return ge::GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ActsULQ).Tiling(TilingFuncActsUlq).TilingParse<ActsUlqCompileInfo>(TilingPrepareForActsUlq);

} // namespace optiling
