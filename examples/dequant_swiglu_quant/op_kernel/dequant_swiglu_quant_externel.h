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
 * \file dequant_swiglu_quant_external.h
 * \brief
 */


#ifndef DEQUANT_SWIGLU_QUANT_EXTERNEL_H
#define DEQUANT_SWIGLU_QUANT_EXTERNEL_H

#include "dequant_swiglu_quant_tilingdata.h"

extern "C" void DsqKernel_STATIC_FLOAT16_X(uint64_t blockDim, void *stream, uint8_t *x_ptr, uint8_t *weight_scale_ptr, uint8_t *activation_scale_ptr,
    uint8_t *bias_ptr, uint8_t *quant_scale_ptr, uint8_t *quant_offset_ptr, uint8_t *y_out_ptr, uint8_t *scale_out_ptr, SwiGluTilingData* tilingData);

extern "C" void DsqKernel_STATIC_FLOAT16_XD(uint64_t blockDim, void *stream, uint8_t *x_ptr, uint8_t *weight_scale_ptr, uint8_t *activation_scale_ptr,
    uint8_t *bias_ptr, uint8_t *quant_scale_ptr, uint8_t *quant_offset_ptr, uint8_t *y_out_ptr, uint8_t *scale_out_ptr, SwiGluTilingData* tilingData);

#endif
