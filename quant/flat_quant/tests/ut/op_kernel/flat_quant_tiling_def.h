/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flat_quant_tiling_def.h
 * \brief UT tiling data shim — delegates to production header
 */

#ifndef FLAT_QUANT_TILING_DEFH
#define FLAT_QUANT_TILING_DEFH

#define __CCE_UT_TEST__

#include "../../op_kernel/flat_quant_tiling_data.h"

#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(tilingStruct)
#endif

#endif
