/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_tiling_arch35.h
 * \brief RmsNormDynamicMxQuant tiling data structure for arch35
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_TILING_ARCH35_H
#define RMS_NORM_DYNAMIC_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include <set>
#include <sstream>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

using Ops::NN::Optiling::TilingBaseClass;
using Ops::NN::Optiling::TilingRegistry;

enum class RoundModeList
{
    MODE_ROUND = 0,
    MODE_FLOOR = 1,
    MODE_CEIL = 2,
    MODE_TRUNC = 3,
    MODE_RINT = 4,
    MODE_HYBRID = 5,
    MODE_UNDEFINED = -1,
};

// ============== Constants ==============
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t DIM1_BLOCK_COUNT = 8;
constexpr int64_t TWO = 2;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t RESERVED_UB_SIZE = 2048;
constexpr int64_t FULL_LOAD_THRESHOLD = 4096;
constexpr size_t MAX_DIM_NUM = 7;
constexpr int64_t N_ALIGN32 = 32;
constexpr int64_t N_ALIGN64 = 64;
constexpr int64_t N_ALIGN128 = 128;
constexpr int64_t BLOCK_PER_GROUP = 2;
constexpr int64_t WORKSPACE_ALIGN_SIZE = 512;
constexpr int64_t BYTES_OF_INPUT_TYPE = 2;
constexpr int64_t MAX_BYTES_OF_OUTPUT_TYPE = 1;
constexpr int64_t UINT16_BYTES_SIZE = 2;
constexpr int64_t UINT8_BYTES_SIZE = 1;

// ============== Attr Default Values ==============
constexpr float EPSILON_DEFAULT = 1e-6f;
constexpr int64_t QUANT_ALG_DEFAULT = 0;
constexpr int64_t ROUND_MODE_DEFAULT = static_cast<int64_t>(RoundModeList::MODE_RINT);
constexpr int64_t DST_TYPE_DEFAULT = 40; // DT_FLOAT4_E2M1

// ============== Priority ==============
constexpr int32_t TEMPLATE_FULL_LOAD_GENERAL_PRIORITY = 100;
constexpr int32_t TEMPLATE_SPLIT_AXIS_GENERAL_PRIORITY = 200;
constexpr int32_t TEMPLATE_FULL_LOAD_OPTIMIZE_PRIORITY = 50;
constexpr int32_t TEMPLATE_SPLIT_AXIS_OPTIMIZE_PRIORITY = 60;

// ============== TilingKey ==============
constexpr int64_t TILINGKEY_FULL_LOAD_GENERAL = 1000;
constexpr int64_t TILINGKEY_SPLIT_AXIS_GENERAL = 2000;
constexpr int64_t TILINGKEY_FULL_LOAD_OPTIMIZE = 10000;
constexpr int64_t TILINGKEY_SPLIT_AXIS_OPTIMIZE = 20000;

// ============== Dtype Support ==============
const std::set<ge::DataType> X_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> GAMMA_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP4_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP8_SET = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> MXSCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
const std::set<ge::DataType> RSTD_SUPPORT_DTYPE_SET = {ge::DT_FLOAT};

// ============== TilingData Definitions ==============

BEGIN_TILING_DATA_DEF(RmsNormDynamicMxQuantFullLoadGeneralTilingData)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, mTailCores);
TILING_DATA_FIELD_DEF(int64_t, numM);
TILING_DATA_FIELD_DEF(int64_t, numN);
TILING_DATA_FIELD_DEF(int64_t, mPerCore);
TILING_DATA_FIELD_DEF(int64_t, mUbFactor);
TILING_DATA_FIELD_DEF(int64_t, mxBlockSize);          // 进行微缩的数据块大小
TILING_DATA_FIELD_DEF(int64_t, numNMxBlockAligned);
TILING_DATA_FIELD_DEF(int64_t, numNMxBlockNum);  
TILING_DATA_FIELD_DEF(int64_t, numNMxBlockNumAlignedTwo); 
TILING_DATA_FIELD_DEF(int64_t, numNMxBlockNumSplitNum); 
TILING_DATA_FIELD_DEF(int64_t, hasPad);
TILING_DATA_FIELD_DEF(int64_t, needPadScale);
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);           // scale计算方法
TILING_DATA_FIELD_DEF(int64_t, hasInputBeta);
TILING_DATA_FIELD_DEF(int64_t, hasOutputRstd);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);

// TILING_DATA_FIELD_DEF(int64_t, dstType);
// TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
// TILING_DATA_FIELD_DEF(int64_t, roundMode);
// TILING_DATA_FIELD_DEF(int64_t, hasInputBeta);
// TILING_DATA_FIELD_DEF(int64_t, hasOutputRstd);
// TILING_DATA_FIELD_DEF(int64_t, isPad);
// TILING_DATA_FIELD_DEF(int64_t, tilingKey);
// TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);

// TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
// TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);        // 实际使用的核数
// TILING_DATA_FIELD_DEF(int64_t, blockFactor);        // 单核循环次数
// TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);    // 尾核循环次数
// TILING_DATA_FIELD_DEF(int64_t, ubDim);              // 合轴后，ubfactor所切的轴
// TILING_DATA_FIELD_DEF(int64_t, uo);                 // 切分轴上的循环次数
// TILING_DATA_FIELD_DEF(int64_t, ubFactor);           // 单次循环要处理的数据大小
// TILING_DATA_FIELD_DEF(int64_t, tailUbFactor);       // 尾循环要处理的数据大小
// TILING_DATA_FIELD_DEF(int64_t, roundMode);          // 数据类型转换的模式
// TILING_DATA_FIELD_DEF(int64_t, dstType);            // 输出y的数据类型
// TILING_DATA_FIELD_DEF(int64_t, mxBlockSize);          // 进行微缩的数据块大小
// // TILING_DATA_FIELD_DEF(int64_t, scaleAlg);           // scale计算方法
// TILING_DATA_FIELD_DEF(int64_t, blockSizeNumInAxis); // 在axis轴上有多少个blocksize
// TILING_DATA_FIELD_DEF(int64_t, tailBlockSize);      // 指定轴要进行微缩的最后一个数据块大小
// TILING_DATA_FIELD_DEF(int64_t, isPad);              // axis指定的轴是否需要补到blocksize的整数倍
// TILING_DATA_FIELD_DEF(int64_t, isTailAxis);         // 是否为尾轴场景
// TILING_DATA_FIELD_DEF(int64_t, preAxisSize);        // 合轴后axis前面轴的大小
// TILING_DATA_FIELD_DEF(int64_t, postAxisSize);       // 合轴后axis后面轴的大小
// TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);        // scale数据大小
// TILING_DATA_FIELD_DEF(int64_t, tilingKey);
// TILING_DATA_FIELD_DEF(int64_t, ubFactorDim0TailAxis);                  // 尾轴方向计算时dim0方向UB处理的行数
// TILING_DATA_FIELD_DEF(int64_t, ubFactorDim1TailAxis);                  // 尾轴方向计算时dim1方向UB处理的block数
// TILING_DATA_FIELD_DEF(int64_t, blockFactorDim0TailAxis);               // 尾轴方向计算时dim0方向正常核处理的循环次数
// TILING_DATA_FIELD_DEF(int64_t, blockFactorDim1TailAxis);               // 尾轴方向计算时dim1方向正常核处理的循环次数
// TILING_DATA_FIELD_DEF(int64_t, tailBlockFactorDim0TailAxis);           // 尾轴方向计算时dim0方向尾核处理的循环次数
// TILING_DATA_FIELD_DEF(int64_t, tailBlockCountDim1TailAxis);            // 尾轴方向计算时dim1方向尾循环处理的block数
// TILING_DATA_FIELD_DEF(int64_t, tailCoreStartIdxDim0TailAxis);          // dim0方向尾尾核开始索引
// TILING_DATA_FIELD_DEF(int64_t, cutNumberForDim1TailAxis);              // 尾轴方向计算时1轴切分的次数
// TILING_DATA_FIELD_DEF(int64_t, inputShapeDim1TailAxis);                // 尾轴大小
// TILING_DATA_FIELD_DEF(int64_t, tailUbFactorDim0TailAxis);              // 尾轴行方向尾核最后一个循环处理的行数
// TILING_DATA_FIELD_DEF(int64_t, isSplitDim1TailAxis);                   // 尾轴行方向是否切分1轴
// TILING_DATA_FIELD_DEF(int64_t, tailBlockFactorDim1ForSplitDim1);       // 尾轴方向切分1轴后尾核dim1方向循环次数
// TILING_DATA_FIELD_DEF(int64_t, tailLoopBlockTailCoreDim1ForSplitDim1); // 尾轴方向切分1轴后尾核dim1方向尾循环block数
// TILING_DATA_FIELD_DEF(int64_t, dim1EachCoreForSplitDim1);              // 尾轴方向切分1轴后正常核处理的BLOCK数
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(RmsNormDynamicMxQuantSplitAxisGeneralTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, numM);
TILING_DATA_FIELD_DEF(int64_t, numN);
TILING_DATA_FIELD_DEF(int64_t, numBlocks);
TILING_DATA_FIELD_DEF(int64_t, mPerCore);
TILING_DATA_FIELD_DEF(int64_t, mLastCore);
TILING_DATA_FIELD_DEF(int64_t, ubFactor);
TILING_DATA_FIELD_DEF(int64_t, ubLoop);
TILING_DATA_FIELD_DEF(int64_t, ubFactorTail);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(int64_t, dstType);
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
TILING_DATA_FIELD_DEF(int64_t, roundMode);
TILING_DATA_FIELD_DEF(int64_t, isOutputRstd);
TILING_DATA_FIELD_DEF(int64_t, isPad);
TILING_DATA_FIELD_DEF(int64_t, tilingKey);
TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(RmsNormDynamicMxQuantFullLoadOptimizeTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, numM);
TILING_DATA_FIELD_DEF(int64_t, numN);
TILING_DATA_FIELD_DEF(int64_t, mPerCore);
TILING_DATA_FIELD_DEF(int64_t, mLastCore);
TILING_DATA_FIELD_DEF(int64_t, mAlignSize);
TILING_DATA_FIELD_DEF(int64_t, nAlignSize);
TILING_DATA_FIELD_DEF(int64_t, mAlignBlockSize);
TILING_DATA_FIELD_DEF(int64_t, nAlignBlockSize);
TILING_DATA_FIELD_DEF(int64_t, mAlignGroupSize);
TILING_DATA_FIELD_DEF(int64_t, quantAxisIsOdd);
TILING_DATA_FIELD_DEF(int64_t, totalGroupNum);
TILING_DATA_FIELD_DEF(int64_t, groupPerCore);
TILING_DATA_FIELD_DEF(int64_t, groupPerTail);
TILING_DATA_FIELD_DEF(int64_t, groupPerUb);
TILING_DATA_FIELD_DEF(int64_t, totalBlockNum);
TILING_DATA_FIELD_DEF(int64_t, blockNumPerTask);
TILING_DATA_FIELD_DEF(int64_t, totalTaskNum);
TILING_DATA_FIELD_DEF(int64_t, rowPerHeadCore);
TILING_DATA_FIELD_DEF(int64_t, rowPerTailCore);
TILING_DATA_FIELD_DEF(int64_t, needPadPostAxis);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(int64_t, dstType);
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
TILING_DATA_FIELD_DEF(int64_t, roundMode);
TILING_DATA_FIELD_DEF(int64_t, isOutputRstd);
TILING_DATA_FIELD_DEF(int64_t, isPad);
TILING_DATA_FIELD_DEF(int64_t, tilingKey);
TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);
TILING_DATA_FIELD_DEF(int64_t, tailBlockSize);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(RmsNormDynamicMxQuantSplitAxisOptimizeTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, numM);
TILING_DATA_FIELD_DEF(int64_t, numN);
TILING_DATA_FIELD_DEF(int64_t, numBlocks);
TILING_DATA_FIELD_DEF(int64_t, mPerCore);
TILING_DATA_FIELD_DEF(int64_t, mLastCore);
TILING_DATA_FIELD_DEF(int64_t, ubFactor);
TILING_DATA_FIELD_DEF(int64_t, ubLoop);
TILING_DATA_FIELD_DEF(int64_t, ubFactorTail);
TILING_DATA_FIELD_DEF(int64_t, mAlignSize);
TILING_DATA_FIELD_DEF(int64_t, nAlignSize);
TILING_DATA_FIELD_DEF(int64_t, mAlignBlockSize);
TILING_DATA_FIELD_DEF(int64_t, nAlignBlockSize);
TILING_DATA_FIELD_DEF(int64_t, mAlignGroupSize);
TILING_DATA_FIELD_DEF(int64_t, quantAxisIsOdd);
TILING_DATA_FIELD_DEF(int64_t, totalGroupNum);
TILING_DATA_FIELD_DEF(int64_t, groupPerCore);
TILING_DATA_FIELD_DEF(int64_t, groupPerTail);
TILING_DATA_FIELD_DEF(int64_t, groupPerUb);
TILING_DATA_FIELD_DEF(int64_t, totalBlockNum);
TILING_DATA_FIELD_DEF(int64_t, blockNumPerTask);
TILING_DATA_FIELD_DEF(int64_t, totalTaskNum);
TILING_DATA_FIELD_DEF(int64_t, rowPerHeadCore);
TILING_DATA_FIELD_DEF(int64_t, rowPerTailCore);
TILING_DATA_FIELD_DEF(int64_t, needPadPostAxis);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(int64_t, dstType);
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
TILING_DATA_FIELD_DEF(int64_t, roundMode);
TILING_DATA_FIELD_DEF(int64_t, isOutputRstd);
TILING_DATA_FIELD_DEF(int64_t, isPad);
TILING_DATA_FIELD_DEF(int64_t, tilingKey);
TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);
TILING_DATA_FIELD_DEF(int64_t, tailBlockSize);
END_TILING_DATA_DEF;

// ============== Register TilingData ==============
// REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant, RmsNormDynamicMxQuantFullLoadGeneralTilingData);
REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant_1000, RmsNormDynamicMxQuantFullLoadGeneralTilingData);
REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant_2000, RmsNormDynamicMxQuantSplitAxisGeneralTilingData);
REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant_10000, RmsNormDynamicMxQuantFullLoadOptimizeTilingData);
REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant, RmsNormDynamicMxQuantSplitAxisOptimizeTilingData);
// REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant_20000, RmsNormDynamicMxQuantSplitAxisOptimizeTilingData);

// ============== CompileInfo ==============
struct RmsNormDynamicMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

// ============== Helper Functions ==============
template <typename T>
static inline uint64_t GetRemainder(uint64_t num, T div)
{
    return div == 0 ? div : num % div;
}

template <typename T>
std::string Shape2String(const T& shape)
{
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

// ============== Base Class ==============
class RmsNormDynamicMxQuantTilingBase : virtual public TilingBaseClass {
public:
    explicit RmsNormDynamicMxQuantTilingBase(gert::TilingContext* context) : TilingBaseClass(context)
    {}
    ~RmsNormDynamicMxQuantTilingBase() override = default;

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }

protected:
    bool IsCapable() override
    {
        return false;
    }
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }
    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t GetTilingKey() const override
    {
        return 0;
    }
    ge::graphStatus GetWorkspaceSize() override
    {
        return ge::GRAPH_SUCCESS;
    }
    ge::graphStatus PostTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckDtype();
    ge::graphStatus GetAttr();
    ge::graphStatus CheckShape();
    RoundModeList GetRoundMode(const std::string& roundMode);
    bool IsOptimizeCondition();

    int64_t totalCoreNum_{0};
    int64_t usedCoreNum_{0};
    int64_t ubSize_{0};
    uint32_t workspaceSize_{0};

    int64_t numM_{0};
    int64_t numN_{0};
    int64_t scaleSize_{0};
    float epsilon_{EPSILON_DEFAULT};
    float avgFactor_{0};
    int64_t dstType_{DST_TYPE_DEFAULT};
    int64_t scaleAlg_{QUANT_ALG_DEFAULT};
    int64_t roundMode_{ROUND_MODE_DEFAULT};
    int64_t hasOutputRstd_{0};
    int64_t hasInputBeta_{0};

    ge::DataType xDtype_{ge::DT_UNDEFINED};
    ge::DataType yDtype_{ge::DT_UNDEFINED};
};

// ============== FullLoad General Template ==============
class RmsNormDynamicMxQuantFullLoadGeneralTiling : virtual public RmsNormDynamicMxQuantTilingBase {
public:
    explicit RmsNormDynamicMxQuantFullLoadGeneralTiling(gert::TilingContext* context)
        : TilingBaseClass(context), RmsNormDynamicMxQuantTilingBase(context)
    {}
    ~RmsNormDynamicMxQuantFullLoadGeneralTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        RmsNormDynamicMxQuantTilingBase::Reset(context);
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    RmsNormDynamicMxQuantFullLoadGeneralTilingData tilingData_;
    // int64_t usedCoreNum_{0};
    // int64_t mPerCore_{0};
    // int64_t mLastCore_{0};
    // int64_t isPad_{0};
    // int64_t mxScaleSize_{0};
};

// ============== FullLoad Optimize Template ==============
class RmsNormDynamicMxQuantFullLoadOptimizeTiling : virtual public RmsNormDynamicMxQuantTilingBase {
public:
    explicit RmsNormDynamicMxQuantFullLoadOptimizeTiling(gert::TilingContext* context)
        : TilingBaseClass(context), RmsNormDynamicMxQuantTilingBase(context)
    {}
    ~RmsNormDynamicMxQuantFullLoadOptimizeTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        RmsNormDynamicMxQuantTilingBase::Reset(context);
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus CalShapeAlign(int64_t& nAlignNum);

private:
    RmsNormDynamicMxQuantFullLoadOptimizeTilingData tilingData_;
    int64_t usedCoreNum_{0};
    int64_t mPerCore_{0};
    int64_t mLastCore_{0};
    int64_t tailBlockSize_{0};
    int64_t isPad_{0};
    int64_t mxScaleSize_{0};
    int64_t mAlignSize_{1};
    int64_t nAlignSize_{1};
    int64_t mAlignBlockSize_{1};
    int64_t nAlignBlockSize_{1};
    int64_t mAlignGroupSize_{1};
    int64_t quantAxisIsOdd_{0};
    int64_t totalGroupNum_{0};
    int64_t groupPerCore_{0};
    int64_t groupPerTail_{0};
    int64_t groupPerUb_{0};
    int64_t totalBlockNum_{0};
    int64_t blockNumPerTask_{0};
    int64_t totalTaskNum_{0};
    int64_t rowPerHeadCore_{0};
    int64_t rowPerTailCore_{0};
    bool needPadPostAxis_{false};
};

// ============== SplitAxis General Template ==============
class RmsNormDynamicMxQuantSplitAxisGeneralTiling : virtual public RmsNormDynamicMxQuantTilingBase {
public:
    explicit RmsNormDynamicMxQuantSplitAxisGeneralTiling(gert::TilingContext* context)
        : TilingBaseClass(context), RmsNormDynamicMxQuantTilingBase(context)
    {}
    ~RmsNormDynamicMxQuantSplitAxisGeneralTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        RmsNormDynamicMxQuantTilingBase::Reset(context);
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    RmsNormDynamicMxQuantSplitAxisGeneralTilingData tilingData_;
    int64_t usedCoreNum_{0};
    int64_t numBlocks_{0};
    int64_t mPerCore_{0};
    int64_t mLastCore_{0};
    int64_t ubFactor_{0};
    int64_t ubLoop_{1};
    int64_t ubFactorTail_{0};
    int64_t isPad_{0};
    int64_t mxScaleSize_{0};
};

// ============== SplitAxis Optimize Template ==============
class RmsNormDynamicMxQuantSplitAxisOptimizeTiling : virtual public RmsNormDynamicMxQuantTilingBase {
public:
    explicit RmsNormDynamicMxQuantSplitAxisOptimizeTiling(gert::TilingContext* context)
        : TilingBaseClass(context), RmsNormDynamicMxQuantTilingBase(context)
    {}
    ~RmsNormDynamicMxQuantSplitAxisOptimizeTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        RmsNormDynamicMxQuantTilingBase::Reset(context);
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus CalShapeAlign(int64_t& nAlignNum);

private:
    RmsNormDynamicMxQuantSplitAxisOptimizeTilingData tilingData_;
    int64_t usedCoreNum_{0};
    int64_t numBlocks_{0};
    int64_t mPerCore_{0};
    int64_t mLastCore_{0};
    int64_t ubFactor_{0};
    int64_t ubLoop_{1};
    int64_t ubFactorTail_{0};
    int64_t tailBlockSize_{0};
    int64_t isPad_{0};
    int64_t mxScaleSize_{0};
    int64_t mAlignSize_{1};
    int64_t nAlignSize_{1};
    int64_t mAlignBlockSize_{1};
    int64_t nAlignBlockSize_{1};
    int64_t mAlignGroupSize_{1};
    int64_t quantAxisIsOdd_{0};
    int64_t totalGroupNum_{0};
    int64_t groupPerCore_{0};
    int64_t groupPerTail_{0};
    int64_t groupPerUb_{0};
    int64_t totalBlockNum_{0};
    int64_t blockNumPerTask_{0};
    int64_t totalTaskNum_{0};
    int64_t rowPerHeadCore_{0};
    int64_t rowPerTailCore_{0};
    bool needPadPostAxis_{false};
};

// ============== Entry Functions ==============
extern ge::graphStatus TilingForRmsNormDynamicMxQuant(gert::TilingContext* context);
extern ge::graphStatus TilingPrepareForRmsNormDynamicMxQuant(gert::TilingParseContext* context);

} // namespace optiling

#endif // RMS_NORM_DYNAMIC_MX_QUANT_TILING_ARCH35_H
