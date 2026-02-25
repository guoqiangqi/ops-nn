/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file index_fill_tiling_simt.cpp
 * \brief
 */

#include "common/runtime2_util.h"
#include "util/platform_util.h"
#include "util/math_util.h"
#include "op_util.h"
#include "log/log.h"
#include "tiling_base/tiling_templates_registry.h"
#include "index_fill_tiling_simt.h"

namespace optiling
{
bool IndexFillSimtTiling::IsCapable()
{
    return true;
}

void IndexFillSimtTiling::DoUBTiling()
{
    int64_t simd_used_core_num = coreNum_;
    int64_t numel_per_core = Ops::Base::CeilDiv(inputData.numel, simd_used_core_num); // 平均每个核要处理的元素数
    int64_t numel_for_tail_core = 0;
    int64_t block_size = 0;
    int64_t tail_block_size = 0;
    // 如果所有核均分后，每个核要搬运的数据小于阈值BLOCK_SPLIT_THREHOLD个元素, 则以阈值大小为准，重新计算需要多少核来搬运.
    if (numel_per_core < BLOCK_SPLIT_THREHOLD) {
        numel_per_core = BLOCK_SPLIT_THREHOLD;
        block_size = numel_per_core;

        int64_t totalSliceNum = Ops::Base::CeilDiv(inputData.numel, block_size);
        simd_used_core_num = totalSliceNum;
        numel_for_tail_core = inputData.numel - numel_per_core * (simd_used_core_num - 1);
        tail_block_size = numel_for_tail_core;

        inputData.front_core_num = 0;
        inputData.block_size = block_size;
        inputData.tail_block_size = tail_block_size;
        inputData.loops_per_front_core = 1;
        inputData.loops_per_tail_core = 1;

    } else {
        // 判断numel_per_core是否超过ub大小，进行ub切分
        int64_t oneBlockNum = Ops::Base::GetUbBlockSize(context_) / inputData.dtypeSize;
        // maxUbAvailable表示ub最大能承载的元素数
        int64_t maxUbAvailable = Ops::Base::FloorAlign(static_cast<int64_t>((ubSize_ - UB_RESVERVED_SIZE) / inputData.dtypeSize), oneBlockNum);
        int64_t ubFactor = numel_per_core;
        while (ubFactor > maxUbAvailable) {
            // 如果一个批次搬运的数据量numel_per_core大于ub最大可承载元素数，则需要进一步进行ub切分
            int64_t halfFactor = 2;
            int64_t halfUbFactor = Ops::Base::CeilAlign(Ops::Base::CeilDiv(ubFactor, halfFactor), oneBlockNum);
            if (halfUbFactor <= BLOCK_SPLIT_THREHOLD) {
                break;
            }
            ubFactor = halfUbFactor;
        }

        block_size = ubFactor;
        // 根据每个块的大小block_size， 算出可以切分出totalSliceNum个块
        int64_t totalSliceNum = Ops::Base::CeilDiv(inputData.numel, block_size);
        tail_block_size = inputData.numel - (totalSliceNum - 1) * block_size;

        // 对切分的块，分核
        int64_t front_core_num = totalSliceNum % simd_used_core_num;
        int64_t loops_per_front_core = Ops::Base::CeilDiv(totalSliceNum, simd_used_core_num);
        int64_t loops_per_tail_core = totalSliceNum /simd_used_core_num;
        numel_per_core = loops_per_front_core * block_size;
        numel_for_tail_core = (loops_per_tail_core - 1) * block_size + tail_block_size;

        inputData.front_core_num = front_core_num;
        inputData.block_size = block_size;
        inputData.tail_block_size = tail_block_size;
        inputData.loops_per_front_core = loops_per_front_core;
        inputData.loops_per_tail_core = loops_per_tail_core;
    }

    // 使用的核数以simt为准还是以simd为准.
    usedCoreNum_ = simd_used_core_num;
}

ge::graphStatus IndexFillSimtTiling::DoOpTiling()
{
    DoUBTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFillSimtTiling::GetWorkspaceSize()
{
    uint32_t sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;

    // 涉及到核间同步，需要设置该模式.
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexFillSimtTiling::GetTilingKey() const
{
    uint64_t totalDataSize = inputData->numel;
    if (totalDataSize > INT32_MAX) {
        return INDEX_FILL_SIMT_INT64_TILING_KEY;
    }
    return INDEX_FILL_SIMT_INT32_TILING_KEY;
}

void IndexFillSimtTiling::SetTilingData()
{
    IndexFillNS::IndexFillSimtTilingData* tilingData = context_->GetTilingData<IndexFillNS::IndexFillSimtTilingData>();
    tilingData->p = static_cast<int64_t>(inputData.P);
    tilingData->n = static_cast<int64_t>(inputData.N);
    tilingData->q = static_cast<int64_t>(inputData.Q);
    tilingData->indices_num = static_cast<int64_t>(inputData.indicesNum);
    tilingData->core_num = static_cast<int64_t>(coreNum_);
    tilingData->used_core_num = static_cast<int64_t>(usedCoreNum_);
    tilingData->front_core_num = inputData.front_core_num;
    tilingData->block_size = inputData.block_size;
    tilingData->tail_block_size = inputData.tail_block_size;
    tilingData->loops_per_front_core = inputData.loops_per_front_core;
    tilingData->loops_per_tail_core = inputData.loops_per_tail_core;
    tilingData->tilingKey = GetTilingKey();
}

void IndexFillSimtTiling::DumpTilingInfo()
{
    IndexFillNS::IndexFillSimtTilingData* tilingData = context_->GetTilingData<IndexFillNS::IndexFillSimtTilingData>();
    OP_LOGI(context_->GetNodeName(), "IndexFill tilingInfo is: %s", tilingData->ToString().c_str());
}

REGISTER_OPS_TILING_TEMPLATE(IndexFill, IndexFillSimtTiling, 2);
}  // namespace optiling
