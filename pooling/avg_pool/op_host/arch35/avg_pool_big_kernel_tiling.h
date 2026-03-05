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
 * \file avg_pool_big_kernel_tiling.h
 * \brief big kernel tiling for avg_pool
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_AVG_POOL_BIG_KERNEL_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_AVG_POOL_BIG_KERNEL_TILING_H_

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_base.h"
#include "op_tiling_util.h"
#include "runtime/runtime2_util.h"
#include "auto_tiling_rt2.h"
#include "register/op_compile_info_base.h"
#include "pooling/avg_pool/op_host/avg_pool_tiling_common.h"
#include "pooling/avg_pool_v2/op_host/avg_pool_v2_tiling_common.h"
#include "pooling/avg_pool/op_kernel/arch35/avg_pool_struct.h"

namespace optiling {
class AvgPoolCommonBigKernelTiling : public TilingBaseClass
{
public:
    explicit AvgPoolCommonBigKernelTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {
    }
    ~AvgPoolCommonBigKernelTiling() override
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
    void DumpTilingInfo() override;
    void SetTilingData();
public:
    AvgPoolInputInfo inputData_;
    uint64_t coreNum_ = 1;
    uint64_t ubSize_ = 0;
    int64_t totalIdx_{0};
    int64_t blockFactor_{0};
    int64_t blockTail_{0};
    int64_t maxCount_{0};
    int64_t isSigOut_{0};
};

class AvgPoolBigKernelTiling : public AvgPoolCommonBigKernelTiling
{
public:
    explicit AvgPoolBigKernelTiling(gert::TilingContext* context) : AvgPoolCommonBigKernelTiling(context)
    {
    }
    ~AvgPoolBigKernelTiling() override
    {
    }

private:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
};

class AvgPoolV2BigKernelTiling : public AvgPoolCommonBigKernelTiling
{
public:
    explicit AvgPoolV2BigKernelTiling(gert::TilingContext* context) : AvgPoolCommonBigKernelTiling(context)
    {
    }
    ~AvgPoolV2BigKernelTiling() override
    {
    }

private:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
};

}  // namespace optiling
#endif  // AVG_POOL_BIG_KERNEL_TILING_H