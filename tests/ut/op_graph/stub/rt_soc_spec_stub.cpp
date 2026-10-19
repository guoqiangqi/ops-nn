/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * rtGetSocSpec 确定性桩（强符号定义，随 nn_op_graph_ut 可执行文件参与链接，优先于运行时库解析）：
 * - 默认查询失败，保持被测代码"查询失败即返回 false"的原语义，对未使用本桩的用例零影响；
 * - ut::SetUtNpuArch 按用例控制 ("version", "NpuArch") 的返回值（如 "3510"），
 *   驱动融合规则 IsDav3510Arch() 平台门禁的正/反向场景；
 * - 未登记的 label/key 一律按查询失败处理。
 * 先例参考：matmul/batch_mat_mul_v3/tests/ut/op_host/test_aclnn_batch_matmul.cpp 的桩注释
 * （weak 声明在门禁机会解析到真实 libruntime 导致回归，故本桩为普通强定义，可执行文件内定义优先）。
 */

#include <cstring>
#include "../../common/rt_soc_spec_stub.h"
#include "runtime/runtime/base.h"

namespace {
constexpr uint32_t kUtSocSpecMaxLen = 32;
char gUtNpuArch[kUtSocSpecMaxLen] = ""; // 空串表示查询失败
} // namespace

namespace ut {
void SetUtNpuArch(const char *arch)
{
    if (arch == nullptr || arch[0] == '\0') {
        gUtNpuArch[0] = '\0';
        return;
    }
    strncpy(gUtNpuArch, arch, kUtSocSpecMaxLen - 1);
    gUtNpuArch[kUtSocSpecMaxLen - 1] = '\0';
}
} // namespace ut

rtError_t rtGetSocSpec(const char *label, const char *key, char *val, const uint32_t maxLen)
{
    if (label == nullptr || key == nullptr || val == nullptr || maxLen == 0 || gUtNpuArch[0] == '\0') {
        return static_cast<rtError_t>(1);
    }
    if (strcmp(label, "version") != 0 || strcmp(key, "NpuArch") != 0) {
        return static_cast<rtError_t>(1);
    }
    strncpy(val, gUtNpuArch, maxLen - 1);
    val[maxLen - 1] = '\0';
    return static_cast<rtError_t>(0);
}
