/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
inline void SetFusedMatMulCommonConfig(OpDef& op)
{
    op.Attr("transpose_x1").AttrType(OPTIONAL).Bool(false);
    op.Attr("transpose_x2").AttrType(OPTIONAL).Bool(false);
    op.Attr("enable_hf32").AttrType(OPTIONAL).Bool(false);
    op.Attr("fused_op_type").AttrType(OPTIONAL).String("");
    op.Attr("inner_precise").AttrType(OPTIONAL).Int(1);
    op.Attr("alpha").AttrType(OPTIONAL).Float(1.0f);
    op.Attr("beta").AttrType(OPTIONAL).Float(1.0f);

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(true);
    opbase::ArchConfigHelper::AddConfigByArch(op.AICore(), Ops::Base::DAV_3510, aicConfig);
    opbase::ArchConfigHelper::AddConfigByArch(op.AICore(), Ops::Base::DAV_9201, aicConfig);
    opbase::ArchConfigHelper::AddConfigByArch(op.AICore(), Ops::Base::DAV_9202, aicConfig);
}
} // namespace ops
