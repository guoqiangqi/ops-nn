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
 * \file index_fill_tiling_simt.h
 * \brief
 */

#ifndef INDEX_FILL_TILING_SIMT_H_
#define INDEX_FILL_TILING_SIMT_H_

#include "index_fill_tiling_common.h"

namespace optiling
{
class IndexFillSimtTiling : public IndexFillCommonTiling
{
public:
    explicit IndexFillSimtTiling(gert::TilingContext* context) : IndexFillCommonTiling(context)
    {
    }
    ~IndexFillSimtTiling() override
    {
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    void SetTilingData() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;

private:
    void CalcUsedCoreNum();
};

ge::graphStatus Tiling4IndexFillSupportSimt(gert::TilingContext* context);

}  // namespace optiling
#endif  // INDEX_FILL_TILING_SIMT_H_
