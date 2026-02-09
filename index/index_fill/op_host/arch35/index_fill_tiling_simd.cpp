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
constexpr int64_t DCACHE_SIZE_SIMT = 32 * 1024;
constexpr int64_t SPLITQ_SIZE = 2048;
constexpr int64_t MAX_MASK_SIZE = 2048;

bool IndexFillSimdTiling::IsCapable()
{
    return true;
}

void IndexFillSimdTiling::CalcUsedCoreNum()
{
    perCorePreBlockNum_ = inputData.P * inputData.N / coreNum_;
    tailBlockNum_ = inputData.P * inputData.N - perCorePreBlockNum_ * coreNum_;
    usedCoreNum_ = tailBlockNum_;
    if (perCorePreBlockNum_ > 0) {
        usedCoreNum_ = coreNum_;
    }
    usedCoreNumQ_ = 1;
    // q较大时需要切分q，计算切分q所需要的分核数，且一定是p*n较小的场景
    while (usedCoreNum_ * usedCoreNumQ_ < coreNum_ / 2 &&
           Ops::Base::CeilAlign(inputData.Q, usedCoreNumQ_) * inputData.dtypeSize >= SPLITQ_SIZE) {
        splitQ_ = true;
        usedCoreNumQ_ += 1;
    }
    blockFactorQ_ = Ops::Base::CeilAlign(inputData.Q, usedCoreNumQ_);
    usedCoreNumQ_ = Ops::Base::CeilAlign(inputData.Q, blockFactorQ_);
    usedCoreNum_ = usedCoreNum_ * usedCoreNumQ_;
}

void IndexFillSimdTiling::CalcUBBlock()
{
    ubSize_ = ubSize_ - SIMD_RESERVED_SIZE - DCACHE_SIZE_SIMT;
    uint64_t ubBlock = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context_));
    uint64_t ubBlockQ = ubBlock / inputData.dtypeSize;
    uint64_t qAlign = Ops::Base::CeilAlign(inputData.Q, ubBlockQ);
    uint64_t maskAlign = Ops::Base::CeilAlign(inputData.N, ubBlock / ge::GetSizeByDataType(ge::DT_INT8));
    if (qAlign * 3 + maskAlign <= ubSize_) { // 一次全搬入，不需要切分
        maskUbBuffer_ = maskAlign;
        qUbfactor = qAlign;
    } else {
        maskUbBuffer_ = min(MAX_MASK_SIZE, maskAlign);
        qUbFactor_ = Ops::Base::FloorAlign((ubSize_ - maskUbBuffer_) / 3, ubBlockQ);
        if (qUbFactor_ * 2 > qAlign) {
            qUbFactor_ = Ops::Base::CeilAlign(Ops::Base::CeilAlign(qAlign, 2), ubBlockQ);
        }
    }
    qTileNum_ = Ops::Base::CeilDiv(qAlign, qUbFactor_);
    qUbFactor_ = Ops::Base::CeilDiv(qAlign, qTileNum_);
    qUbTail_ = qAlign - qTileNum_ * qUbFactor_;
}

ge::graphStatus IndexFillSimdTiling::DoOpTiling()
{
    CalcUsedCoreNum();
    CalcUBBlock();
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
    tilingData->splitQ = static_cast<bool>(splitQ_);
    tilingData->usedCoreNum = static_cast<int64_t>(usedCoreNum);
    tilingData->perCorePreBlockNum = static_cast<int64_t>(perCorePreBlockNum_);
    tilingData->tailBlockNum = static_cast<int64_t>(tailBlockNum_);
    tilingData->usedCoreNumQ = static_cast<int64_t>(usedCoreNumQ_);
    tilingData->maskUbBuffer = static_cast<int64_t>(maskUbBuffer_);
    tilingData->qTileNum = static_cast<int64_t>(qTileNum_);
    tilingData->qUbFactor = static_cast<int64_t>(qUbFactor_);
    tilingData->qUbTail = static_cast<int64_t>(qUbTail_);
}

void IndexFillSimdTiling::DumpTilingInfo()
{
    IndexFill::IndexFillSimtTilingData* tilingData = context_->GetTilingData<IndexFill::IndexFillSimtTilingData>();
    std::ostringstream info;
    info << ", p: " << tilingData->p;
    info << ", n: " << tilingData->n;
    info << ", q: " << tilingData->q;
    info << ", splitQ: " << tilingData->splitQ;
    info << ", usedCoreNum: " << tilingData->usedCoreNum;
    info << ", perCorePreBlockNum: " << tilingData->perCorePreBlockNum;
    info << ", tailBlockNum: " << tilingData->tailBlockNum;
    info << ", usedCoreNumQ: " << tilingData->usedCoreNumQ;
    info << ", maskUbBuffer: " << tilingData->maskUbBuffer;
    info << ", qTileNum: " << tilingData->qTileNum;
    info << ", qUbFactor: " << tilingData->qUbFactor;
    info << ", qUbTail: " << tilingData->qUbTail;
    OP_LOGI(context_->GetNodeName(), "IndexFill tilingInfo is: %s", info.str().c_str());
}

REGISTER_OPS_TILING_TEMPLATE(IndexFill, IndexFillSimdTiling, 2);
} // namespace optiling
