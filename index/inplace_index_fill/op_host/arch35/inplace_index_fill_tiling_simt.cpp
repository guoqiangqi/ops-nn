/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_tiling_simt.cpp
 * \brief
 */

#include "inplace_index_fill_tiling_simt.h"
#include "log/log.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {
bool InplaceIndexFillTilingSimt::IsCapable()
{
    return true;
}

void InplaceIndexFillTilingSimt::BlockTiling(
    uint64_t dataSize, uint64_t numCores, uint64_t& threadNum, uint64_t& perBlockData, uint64_t& usedCoreNum,
    uint64_t& tailBlockData)
{
    perBlockData = (dataSize + numCores - 1) / numCores;
    perBlockData = ((perBlockData + threadNum - 1) / threadNum) * threadNum;
    usedCoreNum_ = (dataSize + perBlockData - 1) / perBlockData;
    tailBlockData = dataSize - (usedCoreNum - 1) * perBlockData;
}

ge::graphStatus InplaceIndexFillTilingSimt::DoOpTiling()
{
    coreNum_ = coreNum;
    uint64_t dataSize = inputData.totalDataSize;
    uint64_t threadNum = MAX_THREAD_NUM;
    uint64_t perBlockData = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t tailBlockData = 0;

    // x空tensor处理
    if (inputData.xDataSize == 0) {
        SetTilingData(threadNum, perBlockData, usedCoreNum_, tailBlockData);
        tilingData_->totalDataSize = inputData.xDataSize;
        return ge::GRAPH_SUCCESS;
    }

    BlockTiling(dataSize, coreNum_, threadNum, perBlockData, usedCoreNum_, tailBlockData);

    while (tilingData_->usedCoreNum <= coreNum_ / 2 && threadNum > MIN_THREAD_NUM) {
        threadNum /= 2;
        tilingData_->threadNum = threadNum;

        // 打印查看线程获取情况，后续删掉
        std::ostringstream info;
        info << "threadNum: " << threadNum << std::endl;
        info << "tilingData_->threadNum: " << tilingData_->threadNum << std::endl;
        OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());

        BlockTiling(dataSize, coreNum_, threadNum, perBlockData, usedCoreNum_, tailBlockData);
    }

    SetTilingData(threadNum, perBlockData, usedCoreNum_, tailBlockData);

    return ge::GRAPH_SUCCESS;
}

uint64_t InplaceIndexFillTilingSimt::GetTilingKey() const
{
    uint64_t totalDataSize = tilingData_->totalDataSize;
    if (totalDataSize > INT32_MAX) {
        return TILING_KEY_SIMT_INT64;
    }
    return TILING_KEY_SIMT_INT32;
}

void InplaceIndexFillTilingSimt::SetTilingData(
    uint64_t threadNum, uint64_t perBlockData, uint64_t usedCoreNum_, uint64_t tailBlockData)
{
    tilingData_->tilingKeySimt = GetTilingKey();
    tilingData_->p = inputData.P;
    tilingData_->n = inputData.N;
    tilingData_->q = inputData.Q;
    tilingData_->indicesNum = inputData.indicesNum;
    tilingData_->totalDataSize = inputData.totalDataSize;
    tilingData_->usedCoreNum = usedCoreNum_;
    usedCoreNum = tilingData_->usedCoreNum;
    tilingData_->perBlockData = perBlockData;
    tilingData_->tailBlockData = tailBlockData;
    tilingData_->threadNum = threadNum;
}

void InplaceIndexFillTilingSimt::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKeySimt: " << tilingData_->tilingKeySimt << std::endl;
    info << "p: " << tilingData_->p << std::endl;
    info << "n: " << tilingData_->n << std::endl;
    info << "q: " << tilingData_->q << std::endl;
    info << "indicesNum: " << tilingData_->indicesNum << std::endl;
    info << "totalDataSize: " << tilingData_->totalDataSize << std::endl;
    info << "usedCoreNum: " << tilingData_->usedCoreNum << std::endl;
    info << "perBlockData: " << tilingData_->perBlockData << std::endl;
    info << "tailBlockData: " << tilingData_->tailBlockData << std::endl;
    info << "threadNum: " << tilingData_->threadNum << std::endl;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_OPS_TILING_TEMPLATE(InplaceIndexFill, InplaceIndexFillTilingSimt, 10);
} // namespace optiling