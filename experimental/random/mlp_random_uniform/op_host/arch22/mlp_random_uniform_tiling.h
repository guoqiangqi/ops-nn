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
 * \file mlp_random_uniform_tiling.h
 * \brief MlpRandomUniform tiling 数据结构与 Tiling 类定义
 */

#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_MLP_RANDOM_UNIFORM_H_
#define OPS_BUILD_IN_OP_TILING_RUNTIME_MLP_RANDOM_UNIFORM_H_

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MlpRandomUniformTilingData)
TILING_DATA_FIELD_DEF(uint32_t, key0);
TILING_DATA_FIELD_DEF(uint32_t, key1);
TILING_DATA_FIELD_DEF(uint32_t, useCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, batchNumPerCore);
TILING_DATA_FIELD_DEF(uint32_t, batchNumTailCore);
TILING_DATA_FIELD_DEF(uint32_t, batchNumTotal);
TILING_DATA_FIELD_DEF(int64_t, numel);
TILING_DATA_FIELD_DEF(uint32_t, stepBlock);
TILING_DATA_FIELD_DEF(uint32_t, roundedSizeBlock);
TILING_DATA_FIELD_DEF(float, range);
TILING_DATA_FIELD_DEF(uint32_t, handleNumLoop);
TILING_DATA_FIELD_DEF(uint32_t, handleNumTail);
TILING_DATA_FIELD_DEF(float, from_val);
TILING_DATA_FIELD_DEF(float, to_val);
TILING_DATA_FIELD_DEF(uint64_t, global_offset);
TILING_DATA_FIELD_DEF(uint32_t, tensorDims);
TILING_DATA_FIELD_DEF(uint64_t, single_thread_n);
TILING_DATA_FIELD_DEF(uint64_t, offset_gen);
TILING_DATA_FIELD_DEF_ARR(uint64_t, 64, global_shape);
TILING_DATA_FIELD_DEF_ARR(uint64_t, 64, local_shape);
TILING_DATA_FIELD_DEF_ARR(uint64_t, 64, local_offset);
TILING_DATA_FIELD_DEF_ARR(uint64_t, 64, global_strides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpRandomUniform, MlpRandomUniformTilingData)

struct MlpTiling4RandomUniformCompileInfo {};

class MlpRandomUniformTiling {
public:
    explicit MlpRandomUniformTiling(gert::TilingContext* context_) : context(context_) {};
    virtual ~MlpRandomUniformTiling() = default;
    ge::graphStatus DoTiling();
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetInputTensorInfo();
    ge::graphStatus SetAttrParams();
    ge::graphStatus Tiling4Block();
    uint64_t GetTilingKey();
    bool GetDataTypeKey(ge::DataType dataType);

    void PrintInfo();
    void SetTilingKey();
    void SetTilingData();

private:
    MlpRandomUniformTilingData tiling;
    gert::TilingContext* context = nullptr;

    template <typename T>
    inline auto Min(T x, T y) const -> T
    {
        return x <= y ? x : y;
    }

    int64_t usrWorkspaceSize = 1;
    int64_t dataTypeTilingKey = 0;
    uint64_t tilingKey_{0};

    uint32_t key0 = 5;
    uint32_t key1 = 0;
    uint32_t useCoreNum = 48;
    uint32_t batchNumPerCore = 18;
    uint32_t batchNumTailCore = 18;
    uint64_t batchNumTotal = 864;
    int64_t numel = 250000;
    uint64_t global_offset;

    uint64_t stepNum;
    uint64_t stepBlock;
    uint64_t roundedSizeNum;
    uint64_t roundedSizeBlock;
    float range;
    uint32_t handleNumLoop;
    uint32_t handleNumTail;
    uint32_t totalCoreNum;
    uint32_t ubSize;

    float from_val = 0;
    float to_val = 1;

    uint32_t dataSizeType = 3;
    int64_t count;
    uint64_t seed;
    uint64_t offset;
    int threadPerProcessor;
    int streamProcessorCount;
    uint64_t global_shape[64] = {2, 3, 4, 5};
    uint64_t global_strides[64] = {60, 20, 5, 1};
    uint64_t local_shape[64] = {1, 2, 2, 3};
    uint64_t local_offset[64] = {0, 1, 2, 1};
    uint32_t tensorDims = 1;
    uint64_t global_idx = 0;
    uint64_t single_thread_n = 0;
    uint64_t offset_gen = 0;

    ge::DataType selfDType;
};
} // namespace optiling

#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_RANDOM_UNIFORM_H_
