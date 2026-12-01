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
 * \file fused_batch_mat_mul_def.cpp
 * \brief
 */
#include "../../fused_mat_mul/op_host/fused_mat_mul_def.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
class FusedBatchMatMul : public OpDef {
public:
    explicit FusedBatchMatMul(const char* name) : OpDef(name)
    {
        SetFusedMatMulNdParams(*this);
        OpAICoreConfig aicConfig;
        SetFusedMatMulCommonConfig(*this, aicConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicConfig);

        // A2/A3: ND MatMul/BatchMatMul + FixPipe ReLU. x3 stays in the signature and is unused for relu.
        OpAICoreConfig a2A3Config(aicConfig);
        a2A3Config.ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910b", a2A3Config);
        this->AICore().AddConfig("ascend910_93", a2A3Config);
    }
};

OP_ADD(FusedBatchMatMul);

} // namespace ops
