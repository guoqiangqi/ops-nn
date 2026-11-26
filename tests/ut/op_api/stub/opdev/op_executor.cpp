/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aicore_launcher_stub.h"
#include "opdev/aicpu/aicpu_task.h"

namespace {
thread_local op_api_ut::AiCoreLauncherHook g_launcherHook = nullptr;
} // namespace

namespace op_api_ut {
void SetAiCoreLauncherHook(AiCoreLauncherHook hook) { g_launcherHook = hook; }
} // namespace op_api_ut

aclnnStatus CreatAiCoreKernelLauncher(const char* l0Name, uint32_t opType, aclOpExecutor* executor,
                                      op::OpArgContext* args)
{
    return g_launcherHook == nullptr ? ACLNN_SUCCESS : g_launcherHook(l0Name);
}

namespace op::internal {
aclnnStatus CreatAicpuKernelLauncher(uint32_t opType, op::internal::AicpuTaskSpace& space, aclOpExecutor* executor,
                                     const op::FVector<std::string>& attrNames, op::OpArgContext* args)
{
    return ACLNN_SUCCESS;
}
} // namespace op::internal
