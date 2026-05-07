/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_H

#include "register/tilingdata_base.h"
#include "log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling
{
constexpr uint64_t TEMPLATE_KEY_WEIGHT = 100;
constexpr uint64_t BLOCK_SIZE = 32;
constexpr uint64_t VREG_SIZE = 256;
constexpr uint64_t VL_FP32 = VREG_SIZE / sizeof(float);
constexpr uint64_t FLOAT_SIZE = 4;
constexpr uint64_t HALF_SIZE = 2;

enum class DtypeKey : int {
    FLOAT32 = 1,
    FLOAT16 = 2,
    BFLOAT16 = 3
};

enum class TemplateKey : int {
    COMMON = 1,
    WORKSPACE = 2
};

struct ParamsSyncBatchNormGatherStatsFused {
    uint32_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    int64_t nLength = 1;
    int64_t cLength = 1;
    ge::DataType dtype;
    DtypeKey dtypeKey;
    float momentum = 0.1f;
    float eps = 1e-5f;
};

struct SyncBatchNormGatherStatsFusedCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    bool isRegBase;
};

// COMMON策略：Block切分C，UB切分C，N完整ReduceSum
BEGIN_TILING_DATA_DEF(SyncBatchNormGatherStatsFusedTilingDataCommon)
TILING_DATA_FIELD_DEF(int64_t, nLength);
TILING_DATA_FIELD_DEF(int64_t, cLength);
TILING_DATA_FIELD_DEF(int64_t, cAlign);
TILING_DATA_FIELD_DEF(int64_t, nAlign);
TILING_DATA_FIELD_DEF(int64_t, blockFormer);          // 每个核处理的C通道数
TILING_DATA_FIELD_DEF(int64_t, blockNum);             // 使用的核数
TILING_DATA_FIELD_DEF(int64_t, blockTail);            // 尾核的C通道数
TILING_DATA_FIELD_DEF(int64_t, ubFormer);             // UB批次：每批次的C通道数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock);  // 整核的UB循环次数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock);    // 尾核的UB循环次数
TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock);  // 整核UB尾批次C通道数
TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock);    // 尾核UB尾批次C通道数
TILING_DATA_FIELD_DEF(float, momentum);
TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_101, SyncBatchNormGatherStatsFusedTilingDataCommon)
REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_102, SyncBatchNormGatherStatsFusedTilingDataCommon)
REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_103, SyncBatchNormGatherStatsFusedTilingDataCommon)

// WORKSPACE策略：Block切分C，UB切分C，N完整ReduceSum（大C场景）
BEGIN_TILING_DATA_DEF(SyncBatchNormGatherStatsFusedTilingDataWorkspace)
TILING_DATA_FIELD_DEF(int64_t, nLength);
TILING_DATA_FIELD_DEF(int64_t, cLength);
TILING_DATA_FIELD_DEF(int64_t, cAlign);
TILING_DATA_FIELD_DEF(int64_t, nAlign);
TILING_DATA_FIELD_DEF(int64_t, blockFormer);          // 每个核处理的C通道数
TILING_DATA_FIELD_DEF(int64_t, blockNum);             // 使用的核数
TILING_DATA_FIELD_DEF(int64_t, blockTail);            // 尾核的C通道数
TILING_DATA_FIELD_DEF(int64_t, ubFormer);             // UB批次：每批次的C通道数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock);  // 整核的UB循环次数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock);    // 尾核的UB循环次数
TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock);  // 整核UB尾批次C通道数
TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock);    // 尾核UB尾批次C通道数
TILING_DATA_FIELD_DEF(float, momentum);
TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_201, SyncBatchNormGatherStatsFusedTilingDataWorkspace)
REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_202, SyncBatchNormGatherStatsFusedTilingDataWorkspace)
REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_203, SyncBatchNormGatherStatsFusedTilingDataWorkspace)

class SyncBatchNormGatherStatsFusedTilingBase : public Ops::NN::Optiling::TilingBaseClass
{
public:
    explicit SyncBatchNormGatherStatsFusedTilingBase(gert::TilingContext* context)
        : Ops::NN::Optiling::TilingBaseClass(context) {}
    ~SyncBatchNormGatherStatsFusedTilingBase() override = default;

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

public:
    ParamsSyncBatchNormGatherStatsFused commonParams;
};

class SyncBatchNormGatherStatsFusedCommonTiling : public SyncBatchNormGatherStatsFusedTilingBase
{
public:
    explicit SyncBatchNormGatherStatsFusedCommonTiling(gert::TilingContext* context)
        : SyncBatchNormGatherStatsFusedTilingBase(context) {}
    ~SyncBatchNormGatherStatsFusedCommonTiling() override = default;

protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    int64_t cAlign_ = 0;
    int64_t nAlign_ = 0;
    
    SyncBatchNormGatherStatsFusedTilingDataCommon td_;
};

class SyncBatchNormGatherStatsFusedWorkspaceTiling : public SyncBatchNormGatherStatsFusedTilingBase
{
public:
    explicit SyncBatchNormGatherStatsFusedWorkspaceTiling(gert::TilingContext* context)
        : SyncBatchNormGatherStatsFusedTilingBase(context) {}
    ~SyncBatchNormGatherStatsFusedWorkspaceTiling() override = default;

protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    SyncBatchNormGatherStatsFusedTilingDataWorkspace td_;
};

} // namespace optiling

#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_H