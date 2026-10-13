/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_tiling.h
 * \brief GroupedMatmulSituQuant compile info (tiling entry functions live in the .cpp only).
 */
#ifndef GROUPED_MATMUL_SITU_QUANT_TILING_H
#define GROUPED_MATMUL_SITU_QUANT_TILING_H

#include "graph/ge_error_codes.h"
#include "platform/platform_infos_def.h"
#include "platform/soc_spec.h"

namespace optiling {
namespace GMSQ_HOST {
// Compile-time platform info filled by TilingPrepareForGroupedMatmulSituQuant.
struct GmsqCompileInfo {
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;
    uint64_t ubSize = 0;
    uint64_t l0cSize = 0;
    NpuArch npuArch = NpuArch::DAV_RESV;
    char socVersion[64] = {0};
};
} // namespace GMSQ_HOST
} // namespace optiling

#endif
