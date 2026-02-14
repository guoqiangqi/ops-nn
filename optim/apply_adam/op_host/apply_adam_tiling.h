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
 * \file apply_adam_tiling.h
 * \brief apply_adam_tiling head file
 */
#ifndef RUNTIME_V2_OP_IMPL_APPLY_ADAM_TILING_H_
#define RUNTIME_V2_OP_IMPL_APPLY_ADAM_TILING_H_

#include "register/tilingdata_base.h"
#include "elewise_tiling.h"

namespace optiling {
    BEGIN_TILING_DATA_DEF(ApplyAdamTilingData)
    TILING_DATA_FIELD_DEF_STRUCT(EleBaseTilingData, baseTiling);
    TILING_DATA_FIELD_DEF(int64_t, useLocking);
    TILING_DATA_FIELD_DEF(int64_t, useNesterov);
    END_TILING_DATA_DEF;

    REGISTER_TILING_DATA_CLASS(ApplyAdam, ApplyAdamTilingData)
}

#endif // RUNTIME_V2_OP_IMPL_APPLY_ADAM_TILING_H_