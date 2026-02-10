/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_v2_tiling.h
 * \brief InstanceNorm V2 tiling data structures and base classes
 */

#ifndef INSTANCE_NORM_V2_TILING_BASE_H_
#define INSTANCE_NORM_V2_TILING_BASE_H_

#include <cmath>
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "register/op_impl_registry.h"
#include "op_util.h"
#include <vector>
#include <exe_graph/runtime/tiling_context.h>

using namespace Ops::NN::Optiling;
using namespace std;

namespace optiling
{
// AR全载 (NCHW format)
BEGIN_TILING_DATA_DEF(InstanceNormV2ARTilingData)
TILING_DATA_FIELD_DEF(int64_t, a);             // a轴大小 (N*C)
TILING_DATA_FIELD_DEF(int64_t, r);             // r轴大小 (H*W for reduce)
TILING_DATA_FIELD_DEF(int64_t, rAligned);      // r轴对齐后大小
TILING_DATA_FIELD_DEF(int64_t, ubFactor);      // UB内一次循环处理的a_in
TILING_DATA_FIELD_DEF(int64_t, aBlockFactor);  // 单核处理的行数a_in
TILING_DATA_FIELD_DEF(int64_t, rLoopCount);    // r / VL_Len
TILING_DATA_FIELD_DEF(int64_t, blockNum);      // block数量
TILING_DATA_FIELD_DEF(float, epsilon);         // epsilon参数
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR); // 2的幂次方用于rstd计算
END_TILING_DATA_DEF;

// AR非全载
BEGIN_TILING_DATA_DEF(InstanceNormV2ARSmallRTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);     // A轴大小
TILING_DATA_FIELD_DEF(int64_t, totalRLen);      // R轴大小
TILING_DATA_FIELD_DEF(int64_t, totalTiles);     // tiling块数量
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);   // 单核处理的tiling块数
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);      // tiling块在A方向的长度
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);     // tiling块在A方向的尾块长度
TILING_DATA_FIELD_DEF(int64_t, tileRLen);       // tiling块在R方向长度
TILING_DATA_FIELD_DEF(int64_t, tileRTail);      // tiling块在R方向尾块长度
TILING_DATA_FIELD_DEF(float, epsilon);          // epsilon参数
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR); // 2的幂次方用于rstd计算
END_TILING_DATA_DEF;

// AR重计算
BEGIN_TILING_DATA_DEF(InstanceNormV2ARRecomputeTilingData)
TILING_DATA_FIELD_DEF(int64_t, a);               // a轴大小
TILING_DATA_FIELD_DEF(int64_t, r);               // r轴大小
TILING_DATA_FIELD_DEF(int64_t, ubFactor);        // UB处理的r_in
TILING_DATA_FIELD_DEF(int64_t, ubFactorTail);    // UB处理的r_in的尾块
TILING_DATA_FIELD_DEF(int64_t, aBlockFactor);    // 每个AIV处理的行数a_in
TILING_DATA_FIELD_DEF(int64_t, aLoopCountCeil);  // CeilDiv(r, r_in)
TILING_DATA_FIELD_DEF(int64_t, basicBlockLoop);  // 二分累加循环次数
TILING_DATA_FIELD_DEF(int64_t, mainFoldCount);   // 折叠的块数
TILING_DATA_FIELD_DEF(float, epsilon);           // epsilon参数
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR);  // 2的幂次方用于rstd计算
END_TILING_DATA_DEF;

// ARA全载 (NHWC format)
BEGIN_TILING_DATA_DEF(InstanceNormV2ARATilingData)
TILING_DATA_FIELD_DEF(int64_t, totalA1Len);
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);     // tiling块数量
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);   // 单核处理的tiling块数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, a1Outer);
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);
TILING_DATA_FIELD_DEF(int64_t, a0Outer);
TILING_DATA_FIELD_DEF(int64_t, a1Outer);
// 二分累加
TILING_DATA_FIELD_DEF(uint16_t, binaryAddK);
TILING_DATA_FIELD_DEF(uint16_t, binaryAddLast);
TILING_DATA_FIELD_DEF(uint16_t, binaryAddInnerLoop);
TILING_DATA_FIELD_DEF(uint16_t, remainderLoopCount);
TILING_DATA_FIELD_DEF(uint16_t, quotientLoopCount);
TILING_DATA_FIELD_DEF(uint16_t, remainderTailCount);
TILING_DATA_FIELD_DEF(uint32_t, remainderOffset);
TILING_DATA_FIELD_DEF(uint32_t, baseLineOffset);
TILING_DATA_FIELD_DEF(uint32_t, validNumInXUb);
TILING_DATA_FIELD_DEF(uint32_t, quotientTailOffset);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset0);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset1);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset2);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset3);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset4);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset5);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset6);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset7);
TILING_DATA_FIELD_DEF(float, epsilon);          // epsilon参数
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR); // 2的幂次方用于rstd计算
END_TILING_DATA_DEF;

// ARA非全载
BEGIN_TILING_DATA_DEF(InstanceNormV2ARASmallRTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);     // tiling块数量
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);   // 单核处理的tiling块数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, tileA0Outer);
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);
TILING_DATA_FIELD_DEF(int64_t, a0Outer);
// 二分累加
TILING_DATA_FIELD_DEF(int64_t, smallRFactor);
TILING_DATA_FIELD_DEF(int64_t, smallRLoop);
TILING_DATA_FIELD_DEF(int64_t, smallRTotalLoop);
TILING_DATA_FIELD_DEF(int64_t, smallRTail);
TILING_DATA_FIELD_DEF(float, epsilon);          // epsilon参数
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR); // 2的幂次方用于rstd计算
END_TILING_DATA_DEF;

// ARA重计算
BEGIN_TILING_DATA_DEF(InstanceNormV2ARARecomputeTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);     // tiling块数量
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);   // 单核处理的tiling块数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, tileA0Outer);
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);
// 二分累加
TILING_DATA_FIELD_DEF(int64_t, binAddRFactor);
TILING_DATA_FIELD_DEF(int64_t, binAddRLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddRTotalLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddRTail);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCount);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheID);
TILING_DATA_FIELD_DEF(float, epsilon);          // epsilon参数
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR); // 2的幂次方用于rstd计算
END_TILING_DATA_DEF;

constexpr int32_t TEMPLATE_AR_SMALL_R_PRIORITY = 50;
constexpr int32_t TEMPLATE_AR_FULL_LOAD_PRIORITY = 100;
constexpr int32_t TEMPLATE_AR_RECOMPUTE_PRIORITY = 200;
constexpr int32_t TEMPLATE_ARA_FULL_LOAD_PRIORITY = 300;
constexpr int32_t TEMPLATE_ARA_SMALL_R_PRIORITY = 350;
constexpr int32_t TEMPLATE_ARA_RECOMPUTE_PRIORITY = 400;

constexpr int64_t TILINGKEY_AR_SMALL_R = 500;
constexpr int64_t TILINGKEY_AR = 1000;
constexpr int64_t TILINGKEY_AR_RECOMPUTE = 2000;
constexpr int64_t TILINGKEY_ARA = 10000;
constexpr int64_t TILINGKEY_ARA_SMALL_R = 15000;
constexpr int64_t TILINGKEY_ARA_RECOMPUTE = 20000;

REGISTER_TILING_DATA_CLASS(InstanceNormV2_500, InstanceNormV2ARSmallRTilingData);
REGISTER_TILING_DATA_CLASS(InstanceNormV2_1000, InstanceNormV2ARTilingData);
REGISTER_TILING_DATA_CLASS(InstanceNormV2_2000, InstanceNormV2ARRecomputeTilingData);
REGISTER_TILING_DATA_CLASS(InstanceNormV2_10000, InstanceNormV2ARATilingData);
REGISTER_TILING_DATA_CLASS(InstanceNormV2_15000, InstanceNormV2ARASmallRTilingData);
REGISTER_TILING_DATA_CLASS(InstanceNormV2, InstanceNormV2ARARecomputeTilingData);

struct InstanceNormV2CompileInfo {
    int32_t coreNum;
    int64_t ubSize;
    int64_t blockSize;
    int64_t vlFp32;
    int64_t vlFp16;
};

constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t FLOAT32_BYTES = 4;
constexpr int64_t FLOAT16_BYTES = 2;
constexpr int64_t DIM_NUM_ONE = 1;
constexpr int64_t MAX_DIMS = 8;

// binary add constants
constexpr int64_t CONST_ZERO = 0;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_EIGHT = 8;
constexpr int64_t CONST_THREE = 3;
constexpr uint64_t ULONG_BIT_LEN = 64;
constexpr int64_t SCALE_COEF_FOUR = 4;

constexpr uint16_t ROW_ZERO = 0;
constexpr uint16_t ROW_ONE = 1;
constexpr uint16_t ROW_TWO = 2;
constexpr uint16_t ROW_THREE = 3;
constexpr uint16_t ROW_FOUR = 4;
constexpr uint16_t ROW_FIVE = 5;
constexpr uint16_t ROW_SIX = 6;
constexpr uint16_t ROW_SEVEN = 7;
constexpr uint32_t ROW_TWO_OFFSET = 2;
constexpr uint32_t ROW_THREE_OFFSET = 3;
constexpr uint32_t ROW_FOUR_OFFSET = 4;
constexpr uint32_t ROW_FIVE_OFFSET = 5;
constexpr uint32_t ROW_SIX_OFFSET = 6;
constexpr uint32_t ROW_SEVEN_OFFSET = 7;

constexpr uint32_t MINIMAL_WORKSPACE = 16 * 1024 * 1024;

class InstanceNormV2TilingBase : virtual public TilingBaseClass
{
public:
    explicit InstanceNormV2TilingBase(gert::TilingContext* context) : TilingBaseClass(context) {}
    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }
    ~InstanceNormV2TilingBase() override = default;

protected:
    bool IsCapable() override { return false; }

    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    uint64_t GetTilingKey() const override { return 0; }
    ge::graphStatus GetWorkspaceSize() override
    {
        workspaceSize_ = MINIMAL_WORKSPACE;
        return ge::GRAPH_SUCCESS;
    }
    ge::graphStatus PostTiling() override { return ge::GRAPH_SUCCESS; }

    ge::graphStatus GetAndCheckDtypes();
    ge::graphStatus GetDimsAndCheckShapeValid();

    int64_t usedCoreNums_;
    int64_t blockSize_;
    int64_t vlFp32_;
    int64_t vlFp16_;

    ge::DataType xDtype_{ge::DataType::DT_FLOAT};
    ge::DataType yDtype_{ge::DataType::DT_FLOAT};
    ge::DataType gammaDtype_{ge::DataType::DT_FLOAT};
    ge::DataType betaDtype_{ge::DataType::DT_FLOAT};
    int64_t xDtypeSize_{0};
    int64_t yDtypeSize_{0};
    int64_t gammaDtypeSize_{0};
    int64_t betaDtypeSize_{0};

    int64_t xShapeSize_;
    vector<int64_t> xShape_;

    int64_t a1_{DIM_NUM_ONE};
    int64_t r_{DIM_NUM_ONE};
    int64_t a0_{DIM_NUM_ONE};

    ge::Format dataFormat_{ge::Format::FORMAT_NCHW};
    float epsilon_{1e-6};
};

// AR全载
class InstanceNormV2TilingAR : virtual public InstanceNormV2TilingBase
{
public:
    explicit InstanceNormV2TilingAR(gert::TilingContext* context)
        : TilingBaseClass(context), InstanceNormV2TilingBase(context) {}
    ~InstanceNormV2TilingAR() override = default;

    void Reset(gert::TilingContext* context) override
    {
        InstanceNormV2TilingBase::Reset(context);
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

protected:
    InstanceNormV2ARTilingData tilingData_;
};

// AR非全载
class InstanceNormV2TilingARSmallR : virtual public InstanceNormV2TilingBase
{
public:
    explicit InstanceNormV2TilingARSmallR(gert::TilingContext* context)
        : TilingBaseClass(context), InstanceNormV2TilingBase(context) {}
    ~InstanceNormV2TilingARSmallR() override = default;

    void Reset(gert::TilingContext* context) override
    {
        InstanceNormV2TilingBase::Reset(context);
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

protected:
    InstanceNormV2ARSmallRTilingData tilingData_;
};

// ARA全载
class InstanceNormV2ARATiling : virtual public InstanceNormV2TilingBase
{
public:
    explicit InstanceNormV2ARATiling(gert::TilingContext* context)
        : TilingBaseClass(context), InstanceNormV2TilingBase(context) {}
    ~InstanceNormV2ARATiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus BinaryAddTiling();

private:
    InstanceNormV2ARATilingData tilingData_;

    int64_t a0TileBase_;
    int64_t tileA0Len_;
    int64_t totalTiles_;
    int64_t tilesPerCore_;
    int64_t binaryAddQuotient_{0};
};

// ARA非全载
class InstanceNormV2ARASmallRTiling : virtual public InstanceNormV2TilingBase
{
public:
    explicit InstanceNormV2ARASmallRTiling(gert::TilingContext* context)
        : TilingBaseClass(context), InstanceNormV2TilingBase(context) {}
    ~InstanceNormV2ARASmallRTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    InstanceNormV2ARASmallRTilingData tilingData_;

    int64_t totalTiles_;
    int64_t tilesPerCore_;
    int64_t a0TileBase_;
    int64_t a0Outer_;
    int64_t tileA0Len_;
    int64_t tileA0Tail_;
};

// ARA重计算
class InstanceNormV2ARARecomputeTiling : virtual public InstanceNormV2TilingBase
{
public:
    explicit InstanceNormV2ARARecomputeTiling(gert::TilingContext* context)
        : TilingBaseClass(context), InstanceNormV2TilingBase(context) {}
    ~InstanceNormV2ARARecomputeTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus ComputeBinaryAddParams();
    int64_t GetCacheID(const int64_t idx);

private:
    InstanceNormV2ARARecomputeTilingData tilingData_;

    int64_t totalTiles_;
    int64_t tilesPerCore_;
    int64_t a0TileBase_;
    int64_t a0Outer_;
    int64_t tileA0Len_;
    int64_t tileA0Tail_;

    int64_t binAddRFactor_;
    int64_t binAddRLoop_;
    int64_t binAddRTotalLoop_;
    int64_t binAddRTail_;
    int64_t binAddBasicBlockLoop_;
    int64_t mainFoldCount_;
    int64_t binAddCacheBufferCount_ = 1;
    int64_t binAddResultCacheID_ = 0;
};

extern ge::graphStatus TilingForInstanceNormV2(gert::TilingContext* context);
extern ge::graphStatus TilingPrepareForInstanceNormV2(gert::TilingParseContext* context);

}  // namespace optiling

#endif  // INSTANCE_NORM_V2_TILING_BASE_H_