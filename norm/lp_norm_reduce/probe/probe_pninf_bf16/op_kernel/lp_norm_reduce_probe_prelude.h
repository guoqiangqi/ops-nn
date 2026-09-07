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
 * \file lp_norm_reduce_probe_prelude.h
 * \brief bisheng ASC（__vector__ 直调模式）cce 环境补齐 prelude
 *
 * ⚠️ 必须是本 TU 的第一个 include（先于 tiling/dag/atvoss 的一切头）——
 *    atvoss 的 reduce_util.h / reduce_tiling_data.h 含 #ifdef __CCE_AICORE__ 保护的
 *    类型定义（Shape/SliceView/ReduceSchLoopInfo），include guard 一旦在宏未定义时
 *    被消耗，后续定义宏也无法再展开这些类型。
 *
 * bisheng ASC(__vector__) 直调模式编译要点（本机 cann-9.2.0 实测，迭代一穿刺定案）：
 *   1. __vector__ 生成 .AIV_Kernel_Type_<fn> 标记（链接器推导 kernel 类型必需）；
 *   2. __vector__ 模式不定义 __CCE_AICORE__——手动定义为版本号宏
 *      （>=210 才展开 PIPE_FIX/ROUND 完整分支；注册式 ccec 环境同语义）；
 *   3. __NPU_ARCH__ 不能手动定义（会破坏 kernel_event.h 的分支选择），其缺失导致
 *      kernel_macros.h 的 MicroAPI alias 不生成——在 kernel_operator.h 之后手动补齐。
 *
 * 复用自 probe_p2_fp32_fullaxis（迭代一验证通过的方案，本穿刺原样沿用）。
 */

#ifndef LP_NORM_REDUCE_PROBE_PRELUDE_H
#define LP_NORM_REDUCE_PROBE_PRELUDE_H

#ifndef __CCE_AICORE__
#define __CCE_AICORE__ 3510 // 版本号宏（>=210 展开 PIPE_FIX/ROUND；atvoss 头仅 #ifdef 消费）
#endif
#include "kernel_operator.h"
// __vector__ 模式下 kernel_macros.h 因 __NPU_ARCH__ 未注入而不生成 MicroAPI alias，
// 照 kernel_macros.h L129 同款手动补齐（MicroAPI = Reg）
namespace AscendC {
namespace MicroAPI = Reg;
}

#endif // LP_NORM_REDUCE_PROBE_PRELUDE_H
