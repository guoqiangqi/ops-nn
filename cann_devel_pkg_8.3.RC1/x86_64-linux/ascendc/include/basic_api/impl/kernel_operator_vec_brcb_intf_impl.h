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
 * \file kernel_operator_vec_brcb_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_VEC_BRCB_INTERFACE_IMPL_H
#define ASCENDC_MODULE_OPERATOR_VEC_BRCB_INTERFACE_IMPL_H
#include "kernel_tensor.h"
#include "kernel_check.h"
#include "kernel_struct_brcb.h"

#if __NPU_ARCH__ == 1001
#include "dav_c100/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 2002
#include "dav_m200/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 2201
#include "dav_c220/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 3002
#include "dav_m300/kernel_operator_vec_brcb_impl.h"
#elif defined(__DAV_C310__) || defined(__DAV_310R6__)
#include "dav_c310/kernel_operator_vec_brcb_impl.h"
#elif (__NPU_ARCH__ == 5102)
#include "dav_m510/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 2103
#include "dav_l210/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 3003
#include "dav_l300/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 3103 && defined(__DAV_L310_EFF__)
#include "dav_l310_eff/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 3103
#include "dav_l310/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 3113 && defined(__DAV_L311_EFF__)
#include "dav_l311_eff/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 3113
#include "dav_l311/kernel_operator_vec_brcb_impl.h"
#elif __NPU_ARCH__ == 5101
#include "dav_l510/kernel_operator_vec_brcb_impl.h"
#endif
#pragma begin_pipe(V)
namespace AscendC {
/*
 * @ingroup brcb Level 0
 * @brief this function fetches 8 b16/b32 data from src0, broadcast each data into one 32B block,
 * @brief then finally writes these 8 blocks into dst continously.
 * @brief gather element in the uint of block
 * @param [out] dst output LocalTensor
 * @param [in] src0 input LocalTensor
 * @param [in] repeatTime repeat times
 * @param [in] repeatParams.dstBlkStride dst block stride
 * @param [in] repeatParams.dstRepStride dst repeat stride
 */
template <typename T>
__aicore__ inline void Brcb(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const uint8_t repeatTime,
    const BrcbRepeatParams& repeatParams)
{
    using PrimType = PrimT<T>;
#if ASCENDC_CPU_DEBUG
    if (!CheckFunBcB(dst, src0, repeatTime, repeatParams, "Brcb")) {
        ASCENDC_REPORT_CHECK_ERROR("Brcb", KernelFuncType::NONE_MODE);
    }
#endif
    BrcbImpl((__ubuf__ PrimType*)dst.GetPhyAddr(), (__ubuf__ PrimType*)src0.GetPhyAddr(), repeatTime, repeatParams);
}
} // namespace AscendC
#pragma end_pipe
#endif // ASCENDC_MODULE_OPERATOR_VEC_BRCB_INTERFACE_IMPL_H
