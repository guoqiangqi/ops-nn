/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file instance_norm_tiling.h
 * \brief
 */

#ifndef INSTANCE_NORM_TILING_H
#define INSTANCE_NORM_TILING_H

#include <cmath>
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling_base/tiling_templates_registry.h"

using namespace Ops::NN::Optiling;

namespace optiling {
static constexpr uint64_t IN_AR_FULL_REDUCE_PRIORITY = 9000;
static constexpr uint64_t IN_AR_WRLFORD_PRIORITY = 9100;
static constexpr uint64_t IN_ARA_FULL_REDUCE_PRIORITY = 10000;
static constexpr uint64_t IN_ARA_WRLFORD_PRIORITY = 15000;


BEGIN_TILING_DATA_DEF(InstanceNormARFullReduceTilingData)
TILING_DATA_FIELD_DEF(uint64_t, a1);            // 在AR Pattern下输入tensor的行
TILING_DATA_FIELD_DEF(uint64_t, r);             // 输入tensor的列，即reduce的轴

TILING_DATA_FIELD_DEF(uint64_t, blockNum);      // 实际使用的core数量
TILING_DATA_FIELD_DEF(uint64_t, aBlockFactor);  // 整核处理的row大小
TILING_DATA_FIELD_DEF(uint64_t, aFactor);       // 每个UB内处理的A的行数（对齐值）
TILING_DATA_FIELD_DEF(uint64_t, rAlign);        // r的维度与UB（32B）和元素类型长度的对齐值

TILING_DATA_FIELD_DEF(uint64_t, binaryAddQuotient);
TILING_DATA_FIELD_DEF(uint64_t, binaryAddK);
TILING_DATA_FIELD_DEF(uint64_t, binaryAddLast);
TILING_DATA_FIELD_DEF(uint64_t, powerOfTwoForR); // 小于r的最大的2的幂次

TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(InstanceNorm, InstanceNormARFullReduceTilingData)
REGISTER_TILING_DATA_CLASS(InstanceNorm_20000, InstanceNormARFullReduceTilingData)



BEGIN_TILING_DATA_DEF(InstanceNormARWelfordTilingData)
TILING_DATA_FIELD_DEF(uint64_t, a1);            // 在AR Pattern下输入tensor的行
TILING_DATA_FIELD_DEF(uint64_t, r);             // 输入tensor的列，即reduce的轴

TILING_DATA_FIELD_DEF(uint64_t, blockNum);      // 实际使用的core数量
TILING_DATA_FIELD_DEF(uint64_t, aBlockFactor);  // 整核处理的row大小
TILING_DATA_FIELD_DEF(uint64_t, tileLength);         // tile块的元素个数

TILING_DATA_FIELD_DEF(uint64_t, welfordTempSize);    // welford临时buffer的大小
TILING_DATA_FIELD_DEF(uint64_t, welfordUpdateTimes); // welford update的次数
TILING_DATA_FIELD_DEF(uint64_t, welfordUpdateTail);  // welford update的尾数
TILING_DATA_FIELD_DEF(uint64_t, apiTempBufferSize);

TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(InstanceNorm_300000, InstanceNormARWelfordTilingData)



BEGIN_TILING_DATA_DEF(InstanceNormARAFullReduceTilingData)
TILING_DATA_FIELD_DEF(int64_t, a1);
TILING_DATA_FIELD_DEF(int64_t, r);
TILING_DATA_FIELD_DEF(int64_t, a0);

TILING_DATA_FIELD_DEF(int64_t, blockNum);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, totalA1Len);
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, a1Outer);
TILING_DATA_FIELD_DEF(int64_t, a0Outer);
TILING_DATA_FIELD_DEF(uint64_t, tileA1Len);
TILING_DATA_FIELD_DEF(uint64_t, tileA1Tail);
TILING_DATA_FIELD_DEF(uint64_t, tileA0Len);
TILING_DATA_FIELD_DEF(uint64_t, tileA0Tail); 

TILING_DATA_FIELD_DEF(uint64_t, binaryAddQuotient);
TILING_DATA_FIELD_DEF(uint64_t, binaryAddK);
TILING_DATA_FIELD_DEF(uint64_t, binaryAddLast);
TILING_DATA_FIELD_DEF(uint64_t, powerOfTwoForR); // 小于r的最大的2的幂次
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(InstanceNorm_400000, InstanceNormARAFullReduceTilingData);


<<<<<<< Updated upstream
=======

>>>>>>> Stashed changes
BEGIN_TILING_DATA_DEF(InstanceNormARAWelfordTilingData)
TILING_DATA_FIELD_DEF(int64_t, a1);
TILING_DATA_FIELD_DEF(int64_t, r);
TILING_DATA_FIELD_DEF(int64_t, a0);

TILING_DATA_FIELD_DEF(int64_t, blockNum);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, totalA1Len);
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, a1Outer);
TILING_DATA_FIELD_DEF(int64_t, a0Outer);
TILING_DATA_FIELD_DEF(uint64_t, tileA1Len);
TILING_DATA_FIELD_DEF(uint64_t, tileA1Tail);
TILING_DATA_FIELD_DEF(uint64_t, tileA0Len);
TILING_DATA_FIELD_DEF(uint64_t, tileA0Tail); 

<<<<<<< Updated upstream
TILING_DATA_FIELD_DEF(uint64_t, welfordrFactor);         // welford的迭代段的长度

TILING_DATA_FIELD_DEF(int64_t, binaryAddQuotient);
TILING_DATA_FIELD_DEF(int64_t, binaryAddK);
TILING_DATA_FIELD_DEF(int64_t, binaryAddLast);
TILING_DATA_FIELD_DEF(int64_t, powerOfTwoForR);

=======
TILING_DATA_FIELD_DEF(uint64_t, welfordTileLength);         // welford tile块的元素个数
TILING_DATA_FIELD_DEF(uint64_t, welfordTempSize);    // welford临时buffer的大小
TILING_DATA_FIELD_DEF(uint64_t, welfordUpdateTimes); // welford update的次数
TILING_DATA_FIELD_DEF(uint64_t, welfordUpdateTail);  // welford update的尾数
TILING_DATA_FIELD_DEF(uint64_t, apiTempBufferSize);
>>>>>>> Stashed changes
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(InstanceNorm_500000, InstanceNormARAWelfordTilingData);



struct InstanceNormCompileInfo{
    uint64_t coreNum;       // 系统核数
    uint64_t ubSize;        // UB空间
    uint32_t vectorLength;  // 256
    uint64_t blockSize;     // 32B，UB的字节对齐单位
};

class InstanceNormRegbaseTilingBase : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit InstanceNormRegbaseTilingBase(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context)
    {}

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
        a1 = 0;
        a0 = 0;
        r = 0;
        vl = 0;
        blockSize = 0;
        epsilon = 0;
    }
protected:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus CheckInputValid();
    ge::graphStatus CheckOneInputShape(int64_t idx);
    ge::graphStatus CheckShapeAllPositive(gert::Shape& shape);
protected:
    int64_t a1;
    int64_t a0;
    int64_t r;
    int64_t vl;
    int64_t vectorLength;
    int64_t blockSize;  // 用于在UB上进行32B的字节对齐
    float epsilon;
    ge::DataType dataType;
    ge::DataType gammaDataType;
    ge::Format format;
};


class InstanceNormARFullReduceTiling : public InstanceNormRegbaseTilingBase {
public:
    explicit InstanceNormARFullReduceTiling(gert::TilingContext* context) : InstanceNormRegbaseTilingBase(context)
    {}
    ~InstanceNormARFullReduceTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        InstanceNormRegbaseTilingBase::Reset(context);
        blockNum_ = 0;
        binaryAddQuotient = 0;
    }

protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus BinaryAddTiling();
private:
    int64_t blockNum_;
    int64_t binaryAddQuotient;
    InstanceNormARFullReduceTilingData td_;
};


class InstanceNormARWelfordTiling : public InstanceNormRegbaseTilingBase {
public:
    explicit InstanceNormARWelfordTiling(gert::TilingContext* context) : InstanceNormRegbaseTilingBase(context)
    {}
    ~InstanceNormARWelfordTiling() override = default;
    void Reset(gert::TilingContext* context) override;
protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling();
    ge::graphStatus PostTiling() override;
    bool IsValidTileLength(int64_t tileLength);
private:
    int64_t blockNum_;
    InstanceNormARWelfordTilingData td_;
};

class InstanceNormARAFullReduceTiling : public InstanceNormRegbaseTilingBase {
public:
    explicit InstanceNormARAFullReduceTiling(gert::TilingContext* context) : InstanceNormRegbaseTilingBase(context)
    {}
    ~InstanceNormARAFullReduceTiling() override = default;
    void Reset(gert::TilingContext* context) override {};
protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus BinaryAddTiling();
private:
    int64_t blockNum;
    int64_t binaryAddQuotient;
    InstanceNormARAFullReduceTilingData td_;
};

class InstanceNormARAWelfordTiling : public InstanceNormRegbaseTilingBase {
public:
    explicit InstanceNormARAWelfordTiling(gert::TilingContext* context) : InstanceNormRegbaseTilingBase(context)
    {}
    ~InstanceNormARAWelfordTiling() override = default;
protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    void SetInputInfo();
    ge::graphStatus BinaryAddTiling(int64_t elemSize, int64_t weightElemSize, int64_t theLeastAPerCore);
private:
    int64_t blockNum;
<<<<<<< Updated upstream
    InstanceNormARAWelfordTilingData td_;
=======
    InstanceNormARAWelfordTilingData instanceNormTilingData;
>>>>>>> Stashed changes
};

} // namespace optiling
#endif // INSTANCE_NORM_TILING_H
