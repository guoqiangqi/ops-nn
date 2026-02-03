/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2025. All rights reserved.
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

/* !
 * \file index_fill_simt_tiling.h
 * \brief
 */

#ifndef INDEX_FILL_TILING_COMMON_H_
#define INDEX_FILL_TILING_COMMON_H_

#include "tiling_base/tiling_base.h"
#include "index/index_fill/op_kernel/arch35/index_fill_struct.h"

namespace optiling
{
constexpr int64_t INDEX_INPUT_X = 0;
constexpr int64_t INDEX_INPUT_INDICES = 1;
constexpr int64_t INDEX_OUTPUT_Y = 0;
constexpr int64_t ROW_ELE_NUM_THRESHOLD = 128;
constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
constexpr uint64_t MAX_THREAD_NUM = 2048;
static constexpr uint64_t INDEX_FILL_SIMT_TILING_KEY         = 10011;
static constexpr uint64_t INDEX_FILL_SIMD_BIG_Q_TILING_KEY   = 10000;
static constexpr uint64_t INDEX_FILL_SIMD_SMALL_Q_TILING_KEY = 10001;

struct IndexFillInputInfo {
    int64_t xDims;
    int64_t axis;
    uint64_t P = 0;
    uint64_t N = 0;
    uint64_t Q = 0;
    uint64_t totalProcessElementSize = 0;
    uint64_t indicesNum = 0; // 索引tensor长度
    uint32_t tilingKey = 0;
};

class IndexFillCommonTiling : public Ops::NN::Optiling::TilingBaseClass
{
public:
    explicit IndexFillCommonTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {
    }
    ~IndexFillCommonTiling() override
    {
    }

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void SetTilingData();
    void CalcUsedCoreNum();

public:
    ge::DataType dtype_;
    uint64_t dtypeSize_ = 0;
    uint64_t coreNum_ = 1;
    uint64_t ubSize_ = 0;

private:
    IndexFillInputInfo inputData;
    uint64_t usedCoreNum_ = 0;
};

class IndexFillSimtTiling : public IndexFillCommonTiling
{
public:
    explicit IndexFillSimtTiling(gert::TilingContext* context) : IndexFillCommonTiling(context)
    {
    }
    ~IndexFillSimtTiling() override
    {
    }
};

ge::graphStatus Tiling4IndexFillArch35(gert::TilingContext* context);
}  // namespace optiling
#endif  // INDEX_FILL_TILING_COMMON_H_