/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file kernel_micro_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_KERNEL_MICRO_INTF_IMPL_H
#define ASCENDC_KERNEL_MICRO_INTF_IMPL_H

#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 2103) || \
    (__NPU_ARCH__ == 3003) || ((__NPU_ARCH__ == 3103) && !defined(__DAV_L310_EFF__)) || \
    ((__NPU_ARCH__ == 3113) && !defined(__DAV_L311_EFF__)) || (__NPU_ARCH__ == 5101)
#include "kernel_micro_maskreg_intf_impl.h"
#include "kernel_micro_addrreg_intf_impl.h"
#include "kernel_micro_common_intf_impl.h"
#include "kernel_micro_copy_intf_impl.h"
#include "kernel_micro_vec_duplicate_intf_impl.h"
#include "kernel_micro_datacopy_intf_impl.h"
#include "kernel_micro_gather_mask_intf_impl.h"
#include "kernel_micro_pack_intf_impl.h"
#include "kernel_micro_vec_binary_scalar_intf_impl.h"
#include "kernel_micro_vec_binary_intf_impl.h"
#include "kernel_micro_vec_cmpsel_intf_impl.h"
#include "kernel_micro_vec_createvecindex_intf_impl.h"
#include "kernel_micro_vec_reduce_intf_impl.h"
#include "kernel_micro_vec_ternary_scalar_intf_impl.h"
#include "kernel_micro_vec_unary_intf_impl.h"
#include "kernel_micro_vec_vconv_intf_impl.h"
#include "kernel_micro_vec_fused_intf_impl.h"
#include "kernel_micro_histograms_intf_impl.h"
#endif

#endif  // ASCENDC_KERNEL_MICRO_INTF_IMPL_H