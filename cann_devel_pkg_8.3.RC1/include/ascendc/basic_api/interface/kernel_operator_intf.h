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
 * \file kernel_operator_intf.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_INTERFACE_H
#define ASCENDC_MODULE_OPERATOR_INTERFACE_H
#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 2103) || \
    (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 5101)))
// MICRO API
#include "micro_api/kernel_micro_intf.h"
#endif
#include "kernel_prof_trace_intf.h"
#include "kernel_operator_data_copy_intf.h"
#include "kernel_operator_fixpipe_intf.h"
#include "kernel_operator_dump_tensor_intf.h"
#include "kernel_operator_mm_intf.h"
#include "kernel_operator_gemm_intf.h"
#include "kernel_operator_conv2d_intf.h"
#include "kernel_operator_common_intf.h"
#include "kernel_operator_vec_binary_intf.h"
#include "kernel_operator_vec_binary_scalar_intf.h"
#include "kernel_operator_vec_duplicate_intf.h"
#include "kernel_operator_vec_gather_mask_intf.h"
#include "kernel_operator_vec_vconv_intf.h"
#include "kernel_operator_scalar_intf.h"
#include "kernel_operator_vec_reduce_intf.h"
#include "kernel_operator_proposal_intf.h"
#include "kernel_operator_determine_compute_sync_intf.h"
#include "kernel_operator_vec_transpose_intf.h"
#include "kernel_operator_vec_gather_intf.h"
#include "kernel_operator_vec_scatter_intf.h"
#include "kernel_operator_vec_brcb_intf.h"
#include "kernel_operator_vec_cmpsel_intf.h"
#include "kernel_operator_vec_mulcast_intf.h"
#include "kernel_operator_vec_bilinearinterpolation_intf.h"
#include "kernel_operator_vec_createvecindex_intf.h"
#include "kernel_operator_vec_ternary_scalar_intf.h"
#include "kernel_operator_vec_unary_intf.h"
#include "kernel_operator_vec_vpadding_intf.h"
#include "kernel_operator_limits_intf.h"
#include "kernel_operator_sys_var_intf.h"
#include "kernel_operator_atomic_intf.h"
#include "kernel_operator_set_atomic_intf.h"

#include "lib/kernel_api.h"

#if __NPU_ARCH__ == 2201
#include "core_mng/roc/kernel_operator_cube_group_intf.h"
#include "core_mng/roc/kernel_operator_group_barrier_intf.h"
#endif

#if ((__NPU_ARCH__ != 3102) && !defined(__DAV_C310__) &&                       \
     !defined(__DAV_310R6__)) &&                                               \
    (__NPU_ARCH__ != 5102)
#include "lib/filter/dropout.h"
#include "lib/activation/sigmoid.h"
#include "lib/activation/softmax.h"
#include "lib/activation/simplesoftmax.h"
#include "lib/activation/softmaxflashv2.h"
#include "lib/activation/softmaxgrad.h"
#endif
#if (__NPU_ARCH__ <= 1001) || (__NPU_ARCH__ == 2002) || (__NPU_ARCH__ == 2201)
#include "lib/index/arithprogression.h"
#include "lib/normalization/layernormgrad.h"
#include "lib/normalization/layernormgradbeta.h"
#include "lib/pad/pad.h"
#include "lib/math/frac.h"
#include "lib/math/power.h"
#include "lib/math/log.h"
#include "lib/math/sin.h"
#include "lib/math/cos.h"
#include "lib/math/asin.h"
#include "lib/math/acos.h"
#include "lib/math/asinh.h"
#include "lib/math/acosh.h"
#include "lib/math/atan.h"
#include "lib/math/cosh.h"
#include "lib/math/erf.h"
#include "lib/math/erfc.h"
#include "lib/math/clamp.h"
#include "lib/normalization/rmsnorm.h"
#include "lib/normalization/batchnorm.h"
#include "lib/math/tanh.h"
#include "lib/math/atanh.h"
#include "lib/normalization/deepnorm.h"
#include "lib/math/exp.h"
#include "lib/normalization/layernorm.h"
#include "lib/reduce/sum.h"
#include "lib/activation/silu.h"
#include "lib/activation/gelu.h"
#include "lib/quantization/ascend_quant.h"
#include "lib/quantization/ascend_dequant.h"
#include "lib/quantization/ascend_antiquant.h"
#include "lib/activation/logsoftmax.h"
#include "lib/activation/softmaxflash.h"
#include "lib/transpose/confusion_transpose.h"
#include "lib/select/selectwithbytesmask.h"
#include "lib/math/sinh.h"
#include "lib/activation/swiglu.h"
#include "lib/activation/reglu.h"
#include "lib/math/tan.h"
#include "lib/math/round.h"
#include "lib/math/trunc.h"
#include "lib/activation/swish.h"
#include "lib/sort/topk.h"
#include "lib/activation/geglu.h"
#include "lib/math/lgamma.h"
#include "lib/math/digamma.h"
#include "lib/math/xor.h"
#include "lib/math/sign.h"
#include "lib/reduce/mean.h"
#include "lib/math/axpy.h"
#include "lib/math/ceil.h"
#include "lib/math/floor.h"
#include "lib/pad/broadcast.h"
#include "lib/reduce/reduce_xor_sum.h"
#include "lib/math/cumsum.h"
#endif
#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
// SIMT API
#include "simt_api/kernel_simt_intf.h"
#endif
#endif // ASCENDC_MODULE_OPERATOR_INTERFACE_H
