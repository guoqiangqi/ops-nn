/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file inplace_index_add_simt_tiling.cpp
 * \brief
 */

#include "inc/platform.h"
#include "runtime2_util.h"
#include "op_tiling_util.h"
#include "util/math_util.h"
#include "op_util.h"
#include "op_log.h"
#include "tiling/tiling_templates_registry.h"
#include "index_fill_tiling_common.h"

namespace optiling {
constexpr uint64_t BUFFER_NUM = 2;

bool IndexFillSimdTiling::IsCapable()
{
    return true;
}

void IndexFillSimdTiling::CalcUsedCoreNum()
{
    ubSize_ -= SIMD_RESERVED_SIZE;
    uint64_t ubBlock = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context_));
    usedCoreNum_ = std::min(coreNum_, static_cast<uint64_t>(inputData.P * inputData.Q));


}

ge::graphStatus IndexFillSimdTiling::DoOpTiling()
{
    CalcUsedCoreNum();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFillSimdTiling::GetWorkspaceSize()
{
    uint32_t sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = (inputData.N * sizeof(int8_t)) +
                          sysWorkspace; // workspace上申请额外申请一片内存，用于存放索引位图;每个核对应一份位图.

    // 涉及到核间同步，需要设置该模式.
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexFillSimdTiling::GetTilingKey() const
{
    return INDEX_FILL_SIMT_TILING_KEY;
}

void IndexFillSimdTiling::SetTilingData()
{
    IndexFill::IndexFillSimtTilingData* tilingData = context_->GetTilingData<IndexFill::IndexFillSimtTilingData>();
    tilingData->p = static_cast<int64_t>(inputData.P);
    tilingData->n = static_cast<int64_t>(inputData.N);
    tilingData->q = static_cast<int64_t>(inputData.Q);
    tilingData->indicesNum = static_cast<int64_t>(inputData.indicesNum);
    tilingData->coreNum = static_cast<int64_t>(coreNum_);
    tilingData->usedCoreNum = static_cast<int64_t>(usedCoreNum_);
    tilingData->tilingKey = GetTilingKey();
}

void IndexFillSimdTiling::DumpTilingInfo()
{
    IndexFill::IndexFillSimtTilingData* tilingData = context_->GetTilingData<IndexFill::IndexFillSimtTilingData>();
    std::ostringstream info;
    info << "tilingKey: " << tilingData->tilingKey;
    info << ", p: " << tilingData->p;
    info << ", n: " << tilingData->n;
    info << ", q: " << tilingData->q;
    info << ", indicesNum: " << tilingData->indicesNum;
    info << ", coreNum: " << tilingData->coreNum;
    info << ", usedCoreNum: " << tilingData->usedCoreNum;
    OP_LOGI(context_->GetNodeName(), "IndexFill tilingInfo is: %s", info.str().c_str());
}

REGISTER_OPS_TILING_TEMPLATE(IndexFill, IndexFillSimdTiling, 2);
} // namespace optiling
