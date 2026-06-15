	/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
 * \file my_operator_tiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_MY_OPERATOR_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_MY_OPERATOR_TILING_H

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"


namespace optiling {
BEGIN_TILING_DATA_DEF(MyOperatorWHBTilingData)
    TILING_DATA_FIELD_DEF(int64_t, blockNum);
    TILING_DATA_FIELD_DEF(int64_t, elementNum);
    // 数据按照line的大小分核
    TILING_DATA_FIELD_DEF(int64_t, cacheLineNum);
    TILING_DATA_FIELD_DEF(bool, isAdd);
    TILING_DATA_FIELD_DEF(uint64_t, ubSize)
END_TILING_DATA_DEF;

struct MyOperatorWHBCompileInfo {
    uint64_t ubSize;
    int32_t coreNum;
};
REGISTER_TILING_DATA_CLASS(MyOperatorWHB, MyOperatorWHBTilingData)
}
#endif