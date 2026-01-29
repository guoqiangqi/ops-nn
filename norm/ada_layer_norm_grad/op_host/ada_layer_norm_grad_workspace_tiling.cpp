/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/* !
 * \file ada_layer_norm_grad_workspace_tiling.cc
 * \brief
 */

#include "ada_layer_norm_grad_tiling.h"

namespace optiling {
static const int64_t LNG_TMP_BUFFER_SIZE_0 = 64;
static const int64_t LNG_B32_DTYPE_SIZE = 4;
static const int64_t LNG_B16_ALIGN_FACTOR = 16;
static const int64_t LNG_B32_ALIGN_FACTOR = 8;
static const int64_t LNG_MAX_BUFFER_NUM = 6;
static const int64_t LNG_CONSTANT_THREE = 3;
static const size_t LNG_WORKSPACE_RESERVED = 16 * 1024 * 1024;
static const int64_t LNG_MAX_COL = 12176;

static inline int64_t CeilDiv(int64_t value, int64_t factor) // 除法向上取整
{
    return factor == 0 ? value : (value + factor - 1) / factor;
}

bool AdaLayerNormGradWorkspaceTiling::IsCapable() // 是否基于寄存器，即是否支持tiling？
{
    if (commonParams.isRegBase) {
        return false;
    }
    return true;
}

uint64_t AdaLayerNormGradWorkspaceTiling::GetTilingKey() const // 计算tilingKEY值，用于tiling策略的选择
{
    uint64_t templateKey = static_cast<uint64_t>(LNGTemplateKey::WORKSPACE);
    return templateKey * LNG_TEMPLATE_KEY_WEIGHT + commonParams.isDeterministicKey * LNG_DETERMINISTIC_KEY_WEIGHT +
           static_cast<uint64_t>(commonParams.dtypeKey);
}

ge::graphStatus AdaLayerNormGradWorkspaceTiling::PostTiling()
{
    context_->SetBlockDim(commonParams.coreNum); // 设置blockdim为核数
    td_.SaveToBuffer(
        context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity()); // 数据置于缓冲区
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());                              // 设置数据大小

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaLayerNormGradWorkspaceTiling::DoOpTiling() // 执行tiling
{
    int64_t colAlignV = CeilDiv(static_cast<int64_t>(commonParams.colSize), LNG_B16_ALIGN_FACTOR) *
                        LNG_B16_ALIGN_FACTOR; // 列方向对齐16,V向量列对齐？M矩阵对齐列？
    int64_t colAlignM = 0;
    if (commonParams.dyDtype == ge::DataType::DT_FLOAT) {
        colAlignM = colAlignV;
    } else {
        colAlignM = CeilDiv(static_cast<int64_t>(commonParams.colSize), LNG_B16_ALIGN_FACTOR) * LNG_B16_ALIGN_FACTOR;
    }

    td_.set_row(commonParams.rowSize); // 设置数据基本参数
    td_.set_col(commonParams.colSize);
    td_.set_colAlignV(colAlignV);
    td_.set_colAlignM(colAlignM);
    // calculate block tiling, row split block
    // tiling策略，block层采用行切分，UB层采用列切分
    int64_t blockFormer = CeilDiv(
        static_cast<int64_t>(commonParams.rowSize),
        static_cast<int64_t>(commonParams.coreNum));                                     // block前驱块要处理的行数
    int64_t blockNum = CeilDiv(static_cast<int64_t>(commonParams.rowSize), blockFormer); // 参与计算的block数量
    int64_t blockTail = commonParams.rowSize - (blockNum - 1) * blockFormer;             // 尾部block需处理的行数
    td_.set_blockFormer(blockFormer);
    td_.set_blockNum(blockNum);
    td_.set_blockTail(blockTail);
    // calculate ub tiling, row split block
    // 由于UB采用列对齐，所以UB的最后一次循环的列数不用特殊处理
    int64_t maxBufferSize = (commonParams.ubSizePlatForm - LNG_TMP_BUFFER_SIZE_0 * LNG_CONSTANT_THREE) /
                            LNG_MAX_BUFFER_NUM / LNG_B32_DTYPE_SIZE / LNG_B16_ALIGN_FACTOR *
                            LNG_B16_ALIGN_FACTOR;                                   // 计算最大缓冲区大小
    int64_t ubFormer = std::min(maxBufferSize, colAlignV);                          // 前驱UB块需处理列数
    int64_t ubLoop = CeilDiv(static_cast<int64_t>(commonParams.colSize), ubFormer); // 前驱UB块循环次数
    int64_t ubTail = commonParams.colSize - (ubLoop - 1) * ubFormer;                // 尾部UB块所需处理列数
    td_.set_ubFormer(ubFormer);
    td_.set_ubLoop(ubLoop);
    td_.set_ubTail(ubTail);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaLayerNormGradWorkspaceTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    // workspace size is coreNum * colAlignV * 4 * 2
    workspaces[0] = td_.get_blockNum() * td_.get_colAlignV() * LNG_B32_DTYPE_SIZE * 4 + LNG_WORKSPACE_RESERVED;

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("AdaLayerNormGrad", AdaLayerNormGradWorkspaceTiling, 4000); //
} // namespace optiling