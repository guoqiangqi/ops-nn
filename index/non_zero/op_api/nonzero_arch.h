/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nonzero_arch.h
 * \brief NonZero 算子内部的芯片架构判定。
 */
#ifndef OP_API_INC_LEVEL0_OP_NONZERO_ARCH_H_
#define OP_API_INC_LEVEL0_OP_NONZERO_ARCH_H_

#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

// Ascend5162A（dav-516r2）：部分 toolkit 的 NpuArch 枚举尚未收编 DAV_5162，
// 以数值常量比对，枚举收编后数值一致（DAV_5162 = 5162），前后兼容
static constexpr NpuArch NPU_ARCH_DAV_5162 = static_cast<NpuArch>(5162);

namespace NonZeroArch {
// Ascend960 对应 NpuArch DAV_9201(960DT)/DAV_9202(960PR)。
// SocVersion 枚举中 960 排在末尾，无法用 SocVersion 区间覆盖，只能按 NpuArch 显式判定。
inline bool IsArch92(NpuArch npuArch) { return npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202; }

// Ascend5162A 对应 NpuArch DAV_5162，公共 IsRegbase 集合未覆盖，需按 NpuArch 显式判定。
inline bool IsArch51(NpuArch npuArch) { return npuArch == NPU_ARCH_DAV_5162; }

// Ascend960/Ascend5162A 与 RegBase 芯片(Ascend950/Ascend350)共用同一套 NonZero 实现。
inline bool IsRegbaseOrArch92(NpuArch npuArch)
{
    return Ops::NN::AclnnUtil::IsRegbase(npuArch) || IsArch92(npuArch) || IsArch51(npuArch);
}
} // namespace NonZeroArch

#endif // OP_API_INC_LEVEL0_OP_NONZERO_ARCH_H_
