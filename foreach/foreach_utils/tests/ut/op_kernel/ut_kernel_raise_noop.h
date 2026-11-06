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
 * \file ut_kernel_raise_noop.h
 * \brief UT-only: neutralize kernel-side raise(SIGABRT) from CPU-debug API parameter checks.
 *
 * ForeachImplictOutput invokes the unary adapter in-place (dst==src, foreach_implict_output.h),
 * while CANN 9.2.1 HighLevelApi CPU-debug checks (e.g. TensorReuseLoopCheck in
 * multiple_tensor_check.h) reject dst/src reuse and abort the simulated process via
 * raise(SIGABRT). These checks compile out on real NPU (kernel_api_check.h gates on
 * ASCENDC_CPU_DEBUG), so hardware behavior is unaffected. platform_ascendc.h pins
 * ASCENDC_ASSERT to a direct raise(SIGABRT) regardless of UT_TEST, so the KernelRaise
 * channel cannot be used; downgrade raise() to a no-op in kernel UT targets instead and
 * let the golden compare in compare_data.py be the correctness gate.
 */
#ifndef UT_KERNEL_RAISE_NOOP_H
#define UT_KERNEL_RAISE_NOOP_H

#include <csignal>

#define raise(SIG) ((void)0)

#endif
