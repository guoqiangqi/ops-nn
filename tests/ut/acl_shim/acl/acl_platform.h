/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file acl_platform.h
 * \brief Minimal fallback of acl_platform.h for host UT when the installed CANN
 *        package predates this header. Only the subset required by
 *        tests/ut/acl_platform_stub.cpp is declared; the real header in the
 *        CANN installation always takes precedence when present.
 */
#ifndef ACL_PLATFORM_H
#define ACL_PLATFORM_H

#include "acl/acl_base.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum aclplatformDevInfo { ACL_PLATFORM_NPU_ARCH = 0 } aclplatformDevInfo;

#ifdef __cplusplus
}
#endif

#endif /* ACL_PLATFORM_H */
