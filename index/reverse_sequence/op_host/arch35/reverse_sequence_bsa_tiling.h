/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file avg_pool_common_nhwc_small_kernel_tiling.h
 * \brief
 */

#ifndef REVERSE_SEQUENCE_BSA_TILING_H_
#define REVERSE_SEQUENCE_BSA_TILING_H_

#pragma once
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "reverse_sequence_tiling_common.h"

namespace optiling
{

using Ops::NN::Optiling::TilingBaseClass;

class ReverseSequenceBSATiling : public TilingBaseClass
{
public:
    explicit ReverseSequenceBSATiling(gert::TilingContext* context) : TilingBaseClass(context)
    {
    }

    ~ReverseSequenceBSATiling() override
    {
    }

protected:
    void DoUBTiling();
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    void DumpTilingInfo() override;
    void SetTilingData();

public:
    ge::DataType dtype = ge::DataType::DT_FLOAT;
    uint64_t coreNum_ = 1;
    uint64_t ubSize_ = 0;

private:
    
    void InitializationVars();
    void DoUBTilingSingle();
    void DoBlockTiling();
    int64_t CalcBufferSize(int64_t inDimB, int64_t inDimS, int64_t inDimA, bool isMultiB = false);
    void CalcSplitDimA();
    void CalcSplitDimS();
    void CalcSplitDimB();
    void CalcGatherMode();
    std::string TilingDataToString();

    int64_t blockFactor_{0};
    int64_t blockTail_{0};
    int64_t ubFactorB_{0};
    int64_t ubFactorS_{0};
    int64_t ubFactorA_{0};
    int64_t bLoop_{0};
    int64_t sLoop_{0};
    int64_t aLoop_{0};
    int64_t oneBlockNum_{32};
    int64_t paraNum_{64};
    int64_t availableUb_{0};
    int64_t inUbSize_{0};
    int64_t usedCoreNum_{0};
    int64_t gatherMode_{0};
    int64_t splitMode_{0};
    int64_t dtypeSize_{0};
    int64_t gatherUbSize_{0};
    ReverseInputInfo inputData_;
    bool isZero_ = false;
};

} // namespace optiling
#endif // REVERSE_SEQUENCE_BSA_TILING_H_
