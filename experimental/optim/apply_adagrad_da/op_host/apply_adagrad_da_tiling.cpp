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

/*!
 * \file apply_adagrad_da_tiling.cpp
 * \brief ApplyAdagradDA Host Tiling（迭代三锁定：全功能覆盖）
 *
 * 迭代三锁定说明：
 *   - TilingKey：按 dtype 分 3 组（fp32/fp16/bf16），L1Branch/Aligned 通过 TilingData
 *     下发，Kernel 内 if 分发（per-core 仅判一次，开销可忽略）。
 *   - 边界保护：
 *     · totalLength<=0 拦截；
 *     · usedCoreNum=CeilDiv(totalLength, blockLength) 保证尾核不出现 0 元素；
 *     · lastBlockLength/lastTileLength/lastBlockLastTileLength 全兜底（<=0 回落）；
 *     · N<elemPerBlock 时 aligned=0，自动走 DataCopyPad 路径。
 *   - 本文件在迭代三锁定，如需变更请先走设计变更审批流程。
 */

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <set>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/apply_adagrad_da_struct.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

// 输入索引（与 _def.cpp Input 顺序一致）
constexpr size_t INPUT_IDX_VAR  = 0;
constexpr size_t INPUT_IDX_GA   = 1;
constexpr size_t INPUT_IDX_GSA  = 2;
constexpr size_t INPUT_IDX_GRAD = 3;

// Attr 索引
constexpr size_t ATTR_IDX_LR          = 0;
constexpr size_t ATTR_IDX_L1          = 1;
constexpr size_t ATTR_IDX_L2          = 2;
constexpr size_t ATTR_IDX_GLOBAL_STEP = 3;

constexpr uint32_t WS_SYS_SIZE = 0U;

// 估算每元素 UB 占用：迭代一仅 fp32，4 输入 q + 3 输出 q + 4 临时 buf = 11 × sizeof(float)
// 后续支持 cast 分支再扩展。
static int64_t EstimateBytesPerElem(ge::DataType dtype, bool isCastBranch)
{
    int64_t typeSize = 4;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) typeSize = 2;
    if (isCastBranch) {
        // 7 * sizeof(T) + 8 * sizeof(float)
        return 7 * typeSize + 8 * 4;
    }
    return 11 * 4;  // fp32
}

static ge::graphStatus ApplyAdagradDATilingFunc(gert::TilingContext* context)
{
    // 1. 平台
    auto* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "ApplyAdagradDA: coreNum is 0"),
                return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ApplyAdagradDA: ubSize is 0"),
                return ge::GRAPH_FAILED);

    // 2. TilingData
    auto* td = context->GetTilingData<ApplyAdagradDaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(ApplyAdagradDaTilingData), 0,
                         sizeof(ApplyAdagradDaTilingData)) != EOK,
                OP_LOGE(context, "ApplyAdagradDA: memset tiling failed"),
                return ge::GRAPH_FAILED);

    // 3. dtype
    auto varDesc = context->GetInputDesc(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    ge::DataType dtype = varDesc->GetDataType();
    const std::set<ge::DataType> supported = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supported.count(dtype) == 0,
                OP_LOGE(context, "ApplyAdagradDA: unsupported dtype=%d", static_cast<int>(dtype)),
                return ge::GRAPH_FAILED);

    // 迭代二：支持 fp32 / fp16 / bf16，L1==0 / L1>0，对齐 / 非对齐

    // 4. shape
    auto varShape = context->GetInputShape(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    int64_t totalLength = varShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalLength <= 0,
                OP_LOGE(context, "ApplyAdagradDA: totalLength=%ld invalid", (long)totalLength),
                return ge::GRAPH_FAILED);

    // 5. Attr
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float*   lrPtr   = attrs->GetFloat(ATTR_IDX_LR);
    const float*   l1Ptr   = attrs->GetFloat(ATTR_IDX_L1);
    const float*   l2Ptr   = attrs->GetFloat(ATTR_IDX_L2);
    const int64_t* stepPtr = attrs->GetInt(ATTR_IDX_GLOBAL_STEP);
    OP_CHECK_IF(lrPtr == nullptr || l1Ptr == nullptr || l2Ptr == nullptr || stepPtr == nullptr,
                OP_LOGE(context, "ApplyAdagradDA: attr ptr nullptr"),
                return ge::GRAPH_FAILED);

    td->lr          = *lrPtr;
    td->l1          = *l1Ptr;
    td->l2          = *l2Ptr;
    td->globalStepF = static_cast<float>(*stepPtr);
    td->l2t         = (*l2Ptr) * td->globalStepF;
    td->l1t         = (*l1Ptr) * td->globalStepF;

    // 分支标志：L1Branch / Aligned 通过 TilingData 下发（详见 struct.h 注释）
    td->l1Branch = (td->l1 != 0.0f) ? 1 : 0;

    // 6. 多核切分 + UB 分块
    int64_t ubBlockSize  = GetUbBlockSize(context);  // 32B
    int64_t typeSize     = (dtype == ge::DT_FLOAT) ? 4 : 2;
    int64_t elemPerBlock = ubBlockSize / typeSize;

    int64_t blockLength = CeilAlign(CeilDiv(totalLength, coreNum), elemPerBlock);
    int64_t usedCoreNum = CeilDiv(totalLength, blockLength);
    int64_t lastBlockLength = totalLength - blockLength * (usedCoreNum - 1);
    if (lastBlockLength <= 0) lastBlockLength = blockLength;

    bool isCastBranch = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    int64_t bytesPerElem = EstimateBytesPerElem(dtype, isCastBranch);
    int64_t maxTileElems = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, elemPerBlock);
    OP_CHECK_IF(maxTileElems <= 0,
                OP_LOGE(context, "ApplyAdagradDA: maxTileElems=%ld <= 0", (long)maxTileElems),
                return ge::GRAPH_FAILED);

    int64_t tileLength = maxTileElems;
    if (tileLength > blockLength) tileLength = CeilAlign(blockLength, elemPerBlock);
    if (tileLength > maxTileElems) tileLength = maxTileElems;

    int64_t tileNum = CeilDiv(blockLength, tileLength);
    int64_t lastTileLength = blockLength - tileLength * (tileNum - 1);
    if (lastTileLength <= 0) lastTileLength = tileLength;

    int64_t lastBlockTileNum = CeilDiv(lastBlockLength, tileLength);
    int64_t lastBlockLastTileLength = lastBlockLength - tileLength * (lastBlockTileNum - 1);
    if (lastBlockLastTileLength <= 0) lastBlockLastTileLength = tileLength;

    td->totalLength             = totalLength;
    td->blockLength             = blockLength;
    td->lastBlockLength         = lastBlockLength;
    td->tileLength              = tileLength;
    td->tileNum                 = tileNum;
    td->lastTileLength          = lastTileLength;
    td->lastBlockTileNum        = lastBlockTileNum;
    td->lastBlockLastTileLength = lastBlockLastTileLength;
    td->usedCoreNum             = static_cast<int32_t>(usedCoreNum);

    // Aligned 判定：各 tile 长度及尾核尾 tile 均需 32B 对齐
    bool allAligned = (blockLength % elemPerBlock == 0) &&
                      (lastBlockLength % elemPerBlock == 0) &&
                      (tileLength % elemPerBlock == 0) &&
                      (lastTileLength % elemPerBlock == 0) &&
                      (lastBlockLastTileLength % elemPerBlock == 0);
    td->aligned = allAligned ? 1 : 0;

    // 7. workspace
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WS_SYS_SIZE;

    // 8. SetBlockDim
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 9. SetTilingKey 按 dtype 分发（迭代一只有 fp32 一组）
    uint32_t dTypeVar = static_cast<uint32_t>(dtype);
    ASCENDC_TPL_SEL_PARAM(context, dTypeVar);

    OP_LOGI(context,
        "ApplyAdagradDA Tiling iter2: dtype=%d total=%ld block=%ld lastBlock=%ld "
        "tile=%ld tileNum=%ld lastTile=%ld lastBlockTileNum=%ld lastBlockLastTile=%ld "
        "cores=%ld l1Branch=%d aligned=%d lr=%f l1=%f l2=%f step=%f l2t=%f l1t=%f",
        (int)dtype, (long)totalLength, (long)blockLength, (long)lastBlockLength,
        (long)tileLength, (long)tileNum, (long)lastTileLength,
        (long)lastBlockTileNum, (long)lastBlockLastTileLength,
        (long)usedCoreNum, td->l1Branch, td->aligned, td->lr, td->l1, td->l2,
        td->globalStepF, td->l2t, td->l1t);
    fprintf(stderr,
        "[ApplyAdagradDA Tiling iter2] dtype=%d total=%ld block=%ld lastBlock=%ld "
        "tile=%ld tileNum=%ld lastTile=%ld lastBlockTileNum=%ld lastBlockLastTile=%ld "
        "cores=%ld l1Branch=%d aligned=%d lr=%g l1=%g l2=%g step=%g l2t=%g l1t=%g\n",
        (int)dtype, (long)totalLength, (long)blockLength, (long)lastBlockLength,
        (long)tileLength, (long)tileNum, (long)lastTileLength,
        (long)lastBlockTileNum, (long)lastBlockLastTileLength,
        (long)usedCoreNum, td->l1Branch, td->aligned, td->lr, td->l1, td->l2,
        td->globalStepF, td->l2t, td->l1t);
    fflush(stderr);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAdagradDA([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ApplyAdagradDACompileInfo {};

IMPL_OP_OPTILING(ApplyAdagradDA)
    .Tiling(ApplyAdagradDATilingFunc)
    .TilingParse<ApplyAdagradDACompileInfo>(TilingParseForApplyAdagradDA);

}  // namespace optiling
