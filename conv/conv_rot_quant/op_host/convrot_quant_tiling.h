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
 * \file convrot_quant_tiling.h
 * \brief ConvRotQuant算子Tiling数据结构定义
 */

#ifndef __OP_HOST_CONVROT_QUANT_TILING_H__
#define __OP_HOST_CONVROT_QUANT_TILING_H__

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

/*=====================================================================
 * 编译时信息结构体定义
 *=====================================================================*/

/**
 * \brief ConvRotQuant算子的编译时信息
 *
 * 该结构在算子编译阶段填充，包含硬件平台参数。
 */
struct ConvRotQuantCompileInfo {
    // 核心数量信息
    uint64_t aicNum{0UL};    // AIC（AI Core）核数，用于矩阵乘法等cube指令
    uint64_t aivNum{0UL};    // AIV（AI Vector）核数，用于vector指令计算

    // 存储资源信息
    uint64_t ubSize{0UL};    // UB（Unified Buffer）大小，核心内的通用缓冲区
    uint64_t l1Size{0UL};    // L1缓存大小
    uint64_t l2Size{0UL};    // L2缓存大小

    // Cube单元存储信息
    uint64_t l0CSize{0UL};   // L0_C存储大小（C矩阵的cube寄存器）
    uint64_t l0ASize{0UL};   // L0_A存储大小（A矩阵的cube寄存器）
    uint64_t l0BSize{0UL};   // L0_B存储大小（B矩阵的cube寄存器）
};

/*=====================================================================
 * Tiling数据结构定义
 *=====================================================================*/

/**
 * \brief ConvRotQuant算子的Tiling数据结构
 */
BEGIN_TILING_DATA_DEF(ConvRotQuantTilingData)
  // 核心计算参数
  TILING_DATA_FIELD_DEF(int64_t, mM);                  // M维度大小
  TILING_DATA_FIELD_DEF(int64_t, kK);                  // K维度大小
  TILING_DATA_FIELD_DEF(int64_t, nN);                  // N维度大小

  // Vector计算参数
  TILING_DATA_FIELD_DEF(int64_t, ubFactorDimx);        // UB中X维度的分块因子
  TILING_DATA_FIELD_DEF(int64_t, ubFactorDimy);        // UB中Y维度的分块因子
  TILING_DATA_FIELD_DEF(int8_t, dstType);              // 输出数据类型（0=INT8, 1=INT4）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ConvRotQuant, ConvRotQuantTilingData);

/*=====================================================================
 * Tiling基类定义
 *=====================================================================*/

/**
 * \brief ConvRotQuant算子的Tiling基类
 */
using Ops::NN::Optiling::TilingBaseClass;

class ConvRotQuantTiling : public TilingBaseClass {
public:
    explicit ConvRotQuantTiling(gert::TilingContext* context) : TilingBaseClass(context) {}

    ~ConvRotQuantTiling() override = default;

protected:
    /**
     * \brief 获取平台信息
     * \return GRAPH_SUCCESS
     */
    ge::graphStatus GetPlatformInfo() override {
        return ge::GRAPH_SUCCESS;
    }

    /**
     * \brief 获取形状和属性信息
     * \return GRAPH_SUCCESS
     */
    ge::graphStatus GetShapeAttrsInfo() override {
        return ge::GRAPH_SUCCESS;
    }

    /**
     * \brief 判断是否支持当前配置
     * \return true - 支持
     */
    bool IsCapable() override {
        return true;
    }

    /**
     * \brief 计算数据切分TilingData（入口函数）
     *
     * \return GRAPH_SUCCESS - 计算成功
     *         GRAPH_FAILED - 计算失败
     */
    ge::graphStatus DoOpTiling() override;

    /**
     * \brief 执行LibApi Tiling
     * \return GRAPH_SUCCESS
     */
    ge::graphStatus DoLibApiTiling() override {
        return ge::GRAPH_SUCCESS;
    }

    /**
     * \brief 获取TilingKey
     *
     * \return tiling key值
     */
    uint64_t GetTilingKey() const override;

    /**
     * \brief 计算Workspace大小
     *
     * \return GRAPH_SUCCESS
     */
    ge::graphStatus GetWorkspaceSize() override {
        return ge::GRAPH_SUCCESS;
    }

    /**
     * \brief 保存Tiling数据到context
     *
     * \return GRAPH_SUCCESS - 保存成功
     *         GRAPH_FAILED - 保存失败
     */
    ge::graphStatus PostTiling() override;

    /**
     * \brief 解析输入和属性信息
     *
     * \return GRAPH_SUCCESS - 解析成功
     *         GRAPH_FAILED - 解析失败
     */
    ge::graphStatus ParseInputAndAttr();

    /**
     * \brief 填充Tiling数据
     */
    void FillTilingData();

    /**
     * \brief 打印Tiling数据
     */
    void PrintTilingData();

private:
    // Tiling数据结构
    ConvRotQuantTilingData tilingData_;

    // 平台信息
    uint32_t aicCoreNum_;    // AIC核数
    uint32_t aivCoreNum_;    // AIV核数
    uint64_t ubSize_;        // UB大小

    // 计算参数
    int64_t mM_;             // M维度
    int64_t kK_;             // K维度
    int64_t nN_;             // N维度
    int32_t yDtype_;        // 输出数据类型

    // 分块参数
    int64_t ubFactorDimx_;   // UB中X维度的分块因子
    int64_t ubFactorDimy_;   // UB中Y维度的分块因子

    // 常量定义
    static constexpr uint32_t SYS_WORKSPACE_SIZE = 16777216; // 16MB系统workspace
};

} // namespace optiling

#endif // __OP_HOST_CONVROT_QUANT_TILING_H__