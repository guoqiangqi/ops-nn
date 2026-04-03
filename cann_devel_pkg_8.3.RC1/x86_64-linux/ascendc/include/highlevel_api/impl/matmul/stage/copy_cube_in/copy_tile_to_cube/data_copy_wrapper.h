/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
* \file data_copy_wrapper.h
* \brief
*/
#ifndef IMPL_MATMUL_STAGE_COPY_CUBE_IN_COPY_TILE_TO_CUBE_DATA_COPY_WRAPPER_H
#define IMPL_MATMUL_STAGE_COPY_CUBE_IN_COPY_TILE_TO_CUBE_DATA_COPY_WRAPPER_H

#include "data_copy_wrapper_nd.h"
#include "data_copy_wrapper_nz.h"
#include "data_copy_wrapper_vec.h"
#include "data_copy_wrapper_using_ub_nd.h"
#if defined(__DAV_C310__) || defined(__DAV_310R6__)
#include "data_copy_wrapper_mx.h"
#include "data_copy_wrapper_dn.h"
#endif
#if  __NPU_ARCH__ == 5102
#include "data_copy_wrapper_dn.h"
#endif

#endif // IMPL_MATMUL_STAGE_COPY_CUBE_IN_COPY_TILE_TO_CUBE_DATA_COPY_WRAPPER_H
