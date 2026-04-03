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
 * \file kernel_operator_list_tensor_intf_impl.h
 * \brief
 */

#ifndef ASCENDC_MODULE_OPERATOR_LIST_TENSOR_INTERFACE_IMPL_H
#define ASCENDC_MODULE_OPERATOR_LIST_TENSOR_INTERFACE_IMPL_H

#if __NPU_ARCH__ == 2201
#include "dav_c220/kernel_operator_list_tensor_impl.h"
#elif __NPU_ARCH__ == 2002
#include "dav_m200/kernel_operator_list_tensor_impl.h"
#elif __NPU_ARCH__ == 1001
#include "dav_c100/kernel_operator_list_tensor_impl.h"
#elif defined(__DAV_C310__) || defined(__DAV_310R6__)
#include "dav_c310/kernel_operator_list_tensor_impl.h"
#elif __NPU_ARCH__ == 3003
#include "dav_l300/kernel_operator_list_tensor_impl.h"
#elif __NPU_ARCH__ == 3103
#include "dav_l310/kernel_operator_list_tensor_impl.h"
#include "dav_l310_eff/kernel_operator_list_tensor_impl.h"
#elif __NPU_ARCH__ == 3113
#include "dav_l311/kernel_operator_list_tensor_impl.h"
#include "dav_l311_eff/kernel_operator_list_tensor_impl.h"
#elif __NPU_ARCH__ == 5101
#include "dav_l510/kernel_operator_list_tensor_impl.h"
#endif

#endif // ASCENDC_MODULE_OPERATOR_LIST_TENSOR_INTERFACE_IMPL_H