/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_compile_info.h
 * \brief
 */
#ifndef __OP_HOST_QUANT_BATCH_MATMUL_V3_COMPILE_INFO_H__
#define __OP_HOST_QUANT_BATCH_MATMUL_V3_COMPILE_INFO_H__
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

namespace optiling {

struct QuantBatchMatmulV3CompileInfo {
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l2Size = 0;
    uint64_t l0cSize = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint32_t workspaceNum = 0;
    uint32_t aivNum = 0;
    uint32_t aicNum = 0;
    bool supportL0c2Out = false;
    bool supportL12BtBf16 = false;
    bool supportMmadS8S4 = false;
    platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    NpuArch npuArch = NpuArch::DAV_2201;
    std::string socVersionStr = "";
};

}
#endif // __OP_HOST_QUANT_BATCH_MATMUL_V3_COMPILE_INFO_H__
