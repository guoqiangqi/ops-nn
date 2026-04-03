/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_INTERFACE_IMPL_H
#define ASCENDC_MODULE_OPERATOR_INTERFACE_IMPL_H

#include "kernel_operator_data_copy_intf_impl.h"
#include "kernel_operator_dump_tensor_intf_impl.h"
#include "kernel_operator_mm_intf_impl.h"
#include "kernel_operator_gemm_intf_impl.h"
#include "kernel_operator_fixpipe_intf_impl.h"
#include "kernel_operator_conv2d_intf_impl.h"
#include "kernel_operator_common_intf_impl.h"
#include "kernel_operator_proposal_intf_impl.h"
#include "kernel_operator_vec_bilinearinterpolation_intf_impl.h"
#include "kernel_operator_vec_createvecindex_intf_impl.h"
#include "kernel_operator_vec_mulcast_intf_impl.h"
#include "kernel_operator_determine_compute_sync_intf_impl.h"
#include "kernel_operator_vec_transpose_intf_impl.h"
#include "kernel_operator_vec_gather_intf_impl.h"
#include "kernel_operator_vec_scatter_intf_impl.h"
#include "kernel_operator_vec_brcb_intf_impl.h"
#include "kernel_operator_vec_binary_intf_impl.h"
#include "kernel_operator_vec_binary_scalar_intf_impl.h"
#include "kernel_operator_vec_cmpsel_intf_impl.h"
#include "kernel_operator_vec_duplicate_intf_impl.h"
#include "kernel_operator_vec_reduce_intf_impl.h"
#include "kernel_operator_vec_gather_mask_intf_impl.h"
#include "kernel_operator_vec_ternary_scalar_intf_impl.h"
#include "kernel_operator_vec_unary_intf_impl.h"
#include "kernel_operator_vec_vconv_intf_impl.h"
#include "kernel_operator_vec_vpadding_intf_impl.h"
#include "kernel_operator_scalar_intf_impl.h"
#include "kernel_operator_sys_var_intf_impl.h"
#include "kernel_operator_set_atomic_intf_impl.h"
#include "kernel_prof_trace_intf_impl.h"
#include "kernel_operator_atomic_intf_impl.h"

#endif // ASCENDC_MODULE_OPERATOR_INTERFACE_IMPL_H
