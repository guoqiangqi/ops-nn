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
 * \file avg_pool_simt_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_POOL_SIMT_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_POOL_SIMT_TILING_H_

#include <array>

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_base.h"
#include "op_tiling_util.h"
#include "runtime/runtime2_util.h"
#include "auto_tiling_rt2.h"
#include "register/op_compile_info_base.h"
#include "pooling/avg_pool/op_host/avg_pool_tiling_common.h"
#include "pooling/avg_pool/op_kernel/arch35/avg_pool_struct.h"

namespace optiling
{
class PoolSimtTiling : public TilingBaseClass
{
public:
    explicit PoolSimtTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {
    }

    ~PoolSimtTiling() override
    {
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;
    void SetTilingData();

public:
    AvgPoolInputInfo inputData;
    ge::DataType dtype = ge::DataType::DT_FLOAT;
    uint64_t coreNum = 1;
    uint64_t ubSize = 0;
};


// class MaxPoolSimtTiling : public PoolSimtTiling
// {
// public:
//     explicit MaxPoolSimtTiling(gert::TilingContext* context) : PoolSimtTiling(context)
//     {
//     }
//     ~MaxPoolSimtTiling() override
//     {
//     }

// private:
//     ge::graphStatus GetPlatformInfo() override;
//     ge::graphStatus GetShapeAttrsInfo() override;
// };

class AvgPoolSimtTiling : public PoolSimtTiling
{
public:
    explicit AvgPoolSimtTiling(gert::TilingContext* context) : PoolSimtTiling(context)
    {
    }
    ~AvgPoolSimtTiling() override
    {
    }

private:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
};

class AvgPoolV2SimtTiling : public PoolSimtTiling
{
public:
    explicit AvgPoolV2SimtTiling(gert::TilingContext* context) : PoolSimtTiling(context)
    {
    }
    ~AvgPoolV2SimtTiling() override
    {
    }

private:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
};
}
#endif