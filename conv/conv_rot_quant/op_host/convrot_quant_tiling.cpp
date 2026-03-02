/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file convrot_quant_tiling.cpp
 * \brief ConvRotQuant算子Tiling计算实现
 */

#include "convrot_quant_tiling.h"

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"


namespace optiling {

/*=====================================================================
 * 解析输入和属性信息
 *=====================================================================*/

/**
 * \brief 解析输入和属性信息
 */
ge::graphStatus ConvRotQuantTiling::ParseInputAndAttr()
{
    // 获取平台编译信息
    auto compileInfoPtr = context_->GetCompileInfo<ConvRotQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfoPtr);

    aicCoreNum_ = static_cast<uint32_t>(compileInfoPtr->aicNum);
    aivCoreNum_ = static_cast<uint32_t>(compileInfoPtr->aivNum);
    ubSize_ = compileInfoPtr->ubSize;

    OP_CHECK_IF(
        (aicCoreNum_ <= 0 || aivCoreNum_ <= 0 || ubSize_ <= 0),
        OP_LOGE(context_->GetNodeName(), "GetCompileInfo Failed, aicNum:%u, aivNum:%u, ubSize:%lu.",
            aicCoreNum_, aivCoreNum_, ubSize_),
        return ge::GRAPH_FAILED);

    // 获取输入形状信息
    const gert::StorageShape* xShape = context_->GetInputShape(0);
    const gert::StorageShape* rotShape = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context_, rotShape);

    mM_ = xShape->GetStorageShape().GetDim(0);
    kK_ = xShape->GetStorageShape().GetDim(1);
    nN_ = rotShape->GetStorageShape().GetDim(1);

    // 获取输出数据类型
    auto yDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    yDtype_ = yDesc->GetDataType();

    // 检查输入数据类型必须是BF16
    auto xDesc = context_->GetInputDesc(0);
    if (xDesc->GetDataType() != ge::DataType::DT_BF16) {
        OP_LOGE(context_->GetNodeName(), "x dtype only support bf16.");
        return ge::GRAPH_FAILED;
    }

    // 检查输出数据类型必须是INT4或INT8
    if (yDtype_ != ge::DataType::DT_INT8 && yDtype_ != ge::DataType::DT_INT4) {
        OP_LOGE(context_->GetNodeName(), "y dtype only support int8 or int4!");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

/*=====================================================================
 * 填充Tiling数据
 *=====================================================================*/

/**
 * \brief 填充Tiling数据
 */
void ConvRotQuantTiling::FillTilingData()
{
    // 计算分块参数
    ubFactorDimx_ = 64;  // 默认X维度分块因子
    ubFactorDimy_ = 256; // 默认Y维度分块因子

    // 填充核心计算参数
    tilingData_.set_mM(mM_);
    tilingData_.set_kK(kK_);
    tilingData_.set_nN(nN_);

    // 填充Vector计算参数
    tilingData_.set_ubFactorDimx(ubFactorDimx_);
    tilingData_.set_ubFactorDimy(ubFactorDimy_);

    // 设置输出类型
    int8_t dstType = (yDtype_ == ge::DataType::DT_INT4) ? 1 : 0;
    tilingData_.set_dstType(dstType);
}

/*=====================================================================
 * 打印Tiling数据
 *=====================================================================*/

/**
 * \brief 打印Tiling数据
 */
void ConvRotQuantTiling::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "=== ConvRotQuant Tiling Data ===");
    OP_LOGD(context_->GetNodeName(), "mM:              [%ld]", tilingData_.get_mM());
    OP_LOGD(context_->GetNodeName(), "kK:              [%ld]", tilingData_.get_kK());
    OP_LOGD(context_->GetNodeName(), "nN:              [%ld]", tilingData_.get_nN());
    OP_LOGD(context_->GetNodeName(), "ubFactorDimx:    [%ld]", tilingData_.get_ubFactorDimx());
    OP_LOGD(context_->GetNodeName(), "ubFactorDimy:    [%ld]", tilingData_.get_ubFactorDimy());
    OP_LOGD(context_->GetNodeName(), "dstType:         [%d]", tilingData_.get_dstType());
    OP_LOGD(context_->GetNodeName(), "=== End Tiling Data ===");
}

/*=====================================================================
 * 获取TilingKey
 *=====================================================================*/

/**
 * \brief 获取TilingKey
 */
uint64_t ConvRotQuantTiling::GetTilingKey() const
{
    // 使用固定的tiling key
    return 0;
}

/*=====================================================================
 * DoOpTiling实现
 *=====================================================================*/

/**
 * \brief DoOpTiling实现
 */
ge::graphStatus ConvRotQuantTiling::DoOpTiling()
{
    // 解析输入和属性信息
    if (ParseInputAndAttr() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 设置tiling key
    tilingKey_ = GetTilingKey();
    context_->SetTilingKey(tilingKey_);

    // 填充基础tiling数据
    FillTilingData();

    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

/*=====================================================================
 * PostTiling实现
 *=====================================================================*/

/**
 * \brief PostTiling实现
 */
ge::graphStatus ConvRotQuantTiling::PostTiling()
{
    // 检查tiling数据大小是否对齐
    OP_CHECK_IF(
        tilingData_.GetDataSize() % sizeof(uint64_t) != 0,
        OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] is not aligned to 8",
                tilingData_.GetDataSize()),
        return ge::GRAPH_FAILED);

    // 保存tiling数据到buffer
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                              context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    // 设置block维度
    uint32_t totalBlocks = aicCoreNum_ + aivCoreNum_;
    context_->SetBlockDim(totalBlocks);
    context_->SetScheduleMode(1);

    // 设置workspace大小
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr,
        OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "workspaces is null"),
        return ge::GRAPH_FAILED);
    workspaces[0] = SYS_WORKSPACE_SIZE;

    return ge::GRAPH_SUCCESS;
}

/*=====================================================================
 * Tiling函数入口
 *=====================================================================*/

/**
 * \brief ConvRotQuant算子的Tiling函数入口
 *
 * \param context Tiling上下文
 * \return GRAPH_SUCCESS - Tiling成功
 *         GRAPH_FAILED - Tiling失败
 */
static ge::graphStatus TilingFuncConvRotQuant(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr,
        OPS_REPORT_CUBE_INNER_ERR("[ConvRotQuantTilingFunc]", "context is null"),
        return ge::GRAPH_FAILED);

    // 实例化Tiling类并调用DoTiling
    ConvRotQuantTiling tiling(context);
    return tiling.DoTiling();
}

/**
 * \brief ConvRotQuant算子的TilingPrepare函数
 *
 * \param context TilingParse上下文
 * \return GRAPH_SUCCESS - 准备成功
 *         GRAPH_FAILED - 准备失败
 */
static ge::graphStatus TilingPrepareConvRotQuant(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr,
        OPS_REPORT_CUBE_INNER_ERR("[TilingPrepareConvRotQuant]", "context is null"),
        return ge::GRAPH_FAILED);

    // 获取平台信息
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr,
        OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "platformInfoPtr is null"),
        return ge::GRAPH_FAILED);

    // 获取编译信息指针
    auto compileInfoPtr = context->GetCompiledInfo<ConvRotQuantCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr,
        OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "compileInfoPtr is null"),
        return ge::GRAPH_FAILED);

    // 创建AscendC平台对象
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    // 获取核心数量
    compileInfoPtr->aicNum = 24;
    compileInfoPtr->aivNum = 48;

    // 获取各级存储大小
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);

    OP_LOGI(context->GetNodeName(),
            "ConvRotQuant TilingPrepare: aicNum=%lu, aivNum=%lu, ubSize=%lu",
            compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize);

    return ge::GRAPH_SUCCESS;
}

// 注册ConvRotQuant算子的Tiling和TilingPrepare函数
IMPL_OP_OPTILING(ConvRotQuant)
    .Tiling(TilingFuncConvRotQuant)
    .TilingParse<ConvRotQuantCompileInfo>(TilingPrepareConvRotQuant);

} // namespace optiling