/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file ada_layer_norm_grad_common_tiling.cc
 * \brief
 */

#include "ada_layer_norm_grad_tiling.h"

namespace optiling {
static const int64_t COMMON_LNG_BLOCK_BYTES = 32;
static const int64_t COMMON_LNG_B32_DTYPE_SIZE = 4;
static const int64_t COMMON_LNG_B16_ALIGN_FACTOR = 16;
static const int64_t COMMON_LNG_B32_ALIGN_FACTOR = 8;
static const int64_t COMMON_LNG_WHOLE_BUFFER_NUM = 4;
static const int64_t COMMON_LNG_NLAST_R_BUFFER_NUM = 4;
static const int64_t COMMON_LNG_LAST_R_BUFFER_NUM = 2;
static const int64_t COMMON_LNG_BRCB_ALIGN_FACTOR = 8;
static const int64_t COMMON_LNG_SCALE_BUFFER_NUM = 3;
static const int64_t COMMON_LNG_WORKSPACE_NUM = 2;
static const size_t COMMON_LNG_WORKSPACE_RESERVED = 16 * 1024 * 1024;
static const int64_t COMMON_LNG_MAX_COL = 768;

static inline int64_t CommonCeilDiv(int64_t value, int64_t factor)
{
    return factor == 0 ? value : (value + factor - 1) / factor;
}

//检查硬件是否支持当前tiling策略,判断是否走相应模板
bool AdaLayerNormGradCommonTiling::IsCapable()
{
    if (commonParams.isRegBase) {
        return false;
    }
    if (commonParams.colSize > COMMON_LNG_MAX_COL) {//检查列数是否超过最大limit
        OP_LOGI(
            context_,
            "AdaLayerNormGradCommonTiling: col value(=%ld) is not support now, "
            "please check.",
            commonParams.colSize);
        return false;
    }
    return true;
}

uint64_t AdaLayerNormGradCommonTiling::GetTilingKey() const//生成tiling_Key，用于识别对应的tiling策略
{
    uint64_t templateKey = static_cast<uint64_t>(LNGTemplateKey::COMMON);
    return templateKey * LNG_TEMPLATE_KEY_WEIGHT + commonParams.isDeterministicKey * LNG_DETERMINISTIC_KEY_WEIGHT +
           static_cast<uint64_t>(commonParams.dtypeKey);
}

ge::graphStatus AdaLayerNormGradCommonTiling::DoOpTiling()
{   
    batch_ = static_cast<int64_t>(commonParams.batchSize);
    seq_ = static_cast<int64_t>(commonParams.seqSize);
    row_ = static_cast<int64_t>(commonParams.rowSize);
    col_ = static_cast<int64_t>(commonParams.colSize);
    colAlignV_ = CommonCeilDiv(col_, COMMON_LNG_B32_ALIGN_FACTOR) * COMMON_LNG_B32_ALIGN_FACTOR;
    if (commonParams.dyDtype == ge::DataType::DT_FLOAT) {//float类型使用相同对齐（V：向量操作,M：矩阵操作）
        colAlignM_ = colAlignV_;
    } else {
        colAlignM_ = CommonCeilDiv(col_, COMMON_LNG_B16_ALIGN_FACTOR) * COMMON_LNG_B16_ALIGN_FACTOR;//float16使用16对齐
    }

    td_.set_batch(batch_);
    td_.set_seq(seq_);
    td_.set_row(row_);
    td_.set_col(col_);
    td_.set_colAlignV(colAlignV_);
    td_.set_colAlignM(colAlignM_);
    // calculate block tiling, row split block
    int64_t blockFormer = CommonCeilDiv(batch_, static_cast<int64_t>(commonParams.coreNum));//每个核心的处理batch数
    int64_t blockNum = CommonCeilDiv(batch_, blockFormer);//规避batch数<核数情况
    int64_t blockTail = batch_ - (blockNum - 1) * blockFormer;//处理尾块边界
    td_.set_blockFormer(blockFormer * seq_);//每个核心处理的行数
    td_.set_blockNum(blockNum);
    td_.set_blockTail(blockTail * seq_);
    td_.set_nlastRBufferBytes(colAlignM_ * COMMON_LNG_B32_DTYPE_SIZE);//分配列空间，存储尺寸为（1，colAlignM（float））
    
    int64_t blockFormerScaleBufferBytes_ =  blockFormer * colAlignM_ * COMMON_LNG_B32_DTYPE_SIZE;
    int64_t blockTailScaleBufferBytes_ =  blockTail * colAlignM_ * COMMON_LNG_B32_DTYPE_SIZE;
    td_.set_blockFormerScaleBufferBytes(blockFormerScaleBufferBytes_);
    td_.set_blockFormerScaleBufferElemNums(blockFormer * colAlignM_);//FormerBlock涉及batch总数
    td_.set_blockTailScaleBufferBytes(blockTailScaleBufferBytes_);
    td_.set_blockTailScaleBufferElemNums(blockTail * colAlignM_);

    // calculate ub tiling, row split ub
    int64_t ubFormer = CalculateUbFormer();//计算UB块大小（一次能处理的最大行数）
    OP_CHECK_IF(//验证UB分块有效性
        (ubFormer <= 0),
        OP_LOGE(
            context_,
            "TilingForAdaLayerNormGrad: ub former(=%ld) is not greater than 0 "
            "in common tiling, please check",
            ubFormer),
        return ge::GRAPH_FAILED);
    int64_t ubLoopOfFormerBlock = Ops::Base::CeilDiv(blockFormer * seq_, ubFormer);//除尾块block的UBFormer循环次数
    int64_t ubLoopOfTailBlock = Ops::Base::CeilDiv(blockTail * seq_, ubFormer);//尾块的UBFormer循环次数
    td_.set_ubFormer(ubFormer);
    td_.set_ubLoopOfFormerBlock(ubLoopOfFormerBlock);
    td_.set_ubLoopOfTailBlock(ubLoopOfTailBlock);
    td_.set_ubTailOfFormerBlock(blockFormer * seq_ - (ubLoopOfFormerBlock - 1) * ubFormer);//前驱块UB最后一次循环处理的行数
    td_.set_ubTailOfTailBlock(blockTail * seq_ - (ubLoopOfTailBlock - 1) * ubFormer);//尾块最后一次循环处理的行数
    td_.set_wholeBufferElemNums(colAlignM_ * ubFormer);//缓冲区元素数量

    

    return ge::GRAPH_SUCCESS;
}

int64_t AdaLayerNormGradCommonTiling::CalculateUbFormer()
{
    int64_t maxUBSize = commonParams.ubSizePlatForm - td_.get_nlastRBufferBytes() * COMMON_LNG_NLAST_R_BUFFER_NUM  - td_.get_blockFormerScaleBufferBytes() * COMMON_LNG_SCALE_BUFFER_NUM - 1024;//除缓冲区外的内存
    int64_t coff = colAlignM_ * COMMON_LNG_B32_DTYPE_SIZE * COMMON_LNG_WHOLE_BUFFER_NUM +
                   COMMON_LNG_B32_DTYPE_SIZE * COMMON_LNG_LAST_R_BUFFER_NUM + COMMON_LNG_BLOCK_BYTES;//每增加一行需要的UB字节数
    int64_t curUbFormer = maxUBSize / coff;//可能的最大处理行数
    for (; curUbFormer >= 0; curUbFormer--) {//迭代搜优
        int64_t wholeBufferBytes = curUbFormer * colAlignM_ * COMMON_LNG_B32_DTYPE_SIZE;//UB处理一轮输入所需空间大小（字节数）
        int64_t lastRBufferBytes =
            CommonCeilDiv(curUbFormer * COMMON_LNG_B32_DTYPE_SIZE, COMMON_LNG_BLOCK_BYTES) * COMMON_LNG_BLOCK_BYTES;//lastRBuffer大小，中间结果存储
        int64_t lastBrcbBufferBytes = CommonCeilDiv(curUbFormer, COMMON_LNG_BRCB_ALIGN_FACTOR) *
                                      COMMON_LNG_BRCB_ALIGN_FACTOR * COMMON_LNG_BLOCK_BYTES;//BRCB大小
        int64_t curUBSize = wholeBufferBytes * COMMON_LNG_WHOLE_BUFFER_NUM + lastRBufferBytes * COMMON_LNG_LAST_R_BUFFER_NUM + lastBrcbBufferBytes;//总UB使用量
        if (curUBSize <= maxUBSize && lastBrcbBufferBytes <= wholeBufferBytes) {
            td_.set_wholeBufferBytes(wholeBufferBytes);//输入所需空间
            td_.set_lastRBufferBytes(lastRBufferBytes);//分配行空间，存储（mean、rstd等）行共用参数
            td_.set_lastBrcbBufferBytes(lastBrcbBufferBytes);//分配行广播空间，存储一次列方向全部运算所需广播空间：一次列方向完整运算所需元素空间大小（up(curubformer/8) * 8，8）
            break;
        }
    }

    return curUbFormer;
}

ge::graphStatus AdaLayerNormGradCommonTiling::PostTiling()//执行配置并保存tiling
{
    context_->SetBlockDim(commonParams.coreNum);
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());//设置数据大小
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaLayerNormGradCommonTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    // workspace size is coreNum * colAlignV * 4 * 2
    workspaces[0] = td_.get_blockNum() * colAlignV_ * COMMON_LNG_B32_DTYPE_SIZE * COMMON_LNG_WORKSPACE_NUM +
                    COMMON_LNG_WORKSPACE_RESERVED;

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("AdaLayerNormGrad", AdaLayerNormGradCommonTiling, 3000);//注册tiling模板，将类与算子名称关联，映射到3000
} // namespace optiling