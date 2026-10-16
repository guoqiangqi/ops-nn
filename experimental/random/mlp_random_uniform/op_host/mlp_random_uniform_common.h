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
 * \file mlp_random_uniform_common.h
 * \brief MlpRandomUniform 公共头：引入 ops-nn 日志/校验宏（OP_LOGE/OP_LOGD/OP_CHECK_IF/OP_CHECK_NULL_WITH_CONTEXT）
 */

#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_MLP_RANDOM_UNIFORM_COMMON_H_
#define OPS_BUILD_IN_OP_TILING_RUNTIME_MLP_RANDOM_UNIFORM_COMMON_H_

#include "log/log.h"

// required by tiling_base
#include <sstream>
#include <exe_graph/runtime/tiling_context.h>
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"

#ifdef ASCENDC_OP_TEST
#define ASCENDC_EXTERN_C extern "C"
#else
#define ASCENDC_EXTERN_C
#endif

#endif
