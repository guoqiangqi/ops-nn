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
 * \file index_fill_tiling_simd.h
 * \brief
 */

#ifndef INDEX_FILL_TILING_SIMD_H_
#define INDEX_FILL_TILING_SIMD_H_

#include "index_fill_tiling_common.h"

namespace optiling
{
class IndexFillSimdTiling : public IndexFillCommonTiling
{
public:
    explicit IndexFillSimdTiling(gert::TilingContext* context) : IndexFillCommonTiling(context)
    {
    }
    ~IndexFillSimdTiling() override
    {
    }
private:
    bool splitQ_ = false;
    uint64_t perCorePreBlockNum_;
    uint64_t tailBlockNum_;
    uint64_t usedCoreNumQ_;
    uint64_t blockFactorQ_;
    uint64_t blockTailQ_;
    uint64_t blockFactorUbBufferMask_;
    uint64_t blockFactorTileNumQ_;
    uint64_t blockFactorUbFactorQ_;
    uint64_t blockFactorUbTailQ_;
    uint64_t blockTailUbBufferMask_;
    uint64_t blockTailTileNumQ_;
    uint64_t blockTailUbFactorQ_;
    uint64_t blockTailUbTailQ_;


    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    void SetTilingData() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;

private:
    void CalcUsedCoreNum();
    void CalcUBBlock();
};

}  // namespace optiling
#endif  // INDEX_FILL_TILING_COMMON_H_