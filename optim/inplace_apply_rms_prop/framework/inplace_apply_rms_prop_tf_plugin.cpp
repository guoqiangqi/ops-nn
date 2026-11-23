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
 * \file inplace_apply_rms_prop_tf_plugin.cpp
 * \brief TF ApplyRMSProp / ResourceApplyRMSProp -> InplaceApplyRMSProp plugin mapping.
 *
 * TensorFlow hands the RMSProp state update over as one of two operator variants:
 *   - ApplyRMSProp         : V1 operator, ref inputs, one data output (updated var)
 *   - ResourceApplyRMSProp : resource variables, no data output
 * Both names are claimed here. The parser is the framework AutoMappingByOpFn, so
 * every same-named input/attribute is forwarded as-is and the V1 data output is
 * mapped to output 0 of the destination operator.
 *
 * The destination operator is selected once, when this plugin library is loaded:
 *   - Ascend950 series             -> InplaceApplyRMSProp
 *   - other SoCs / SoC query fail  -> built-in ApplyRMSProp (historical mapping)
 *
 * The custom OPP plugin is loaded before the built-in TensorFlow plugins, so the
 * Ascend950 decision is deterministic. ShouldUseInplaceOpMapping() calls
 * aclrtGetSocName() directly and does not require GEInitialize(); a failed query is
 * treated as "not Ascend950" and keeps the historical mapping. Falling back is
 * logged so a misplaced package (wrong vendor path) is visible in the ATC/npu_device
 * log instead of silently running the wrong operator.
 */
#include <vector>

#include "framework/plugin_util.h" /* ShouldUseInplaceOpMapping */
#include "log/log.h"
#include "register/register.h"

// Contract forwarded unchanged to the destination operator:
//   inputs : var, ms, mom, lr, rho, momentum, epsilon, grad
//            (FLOAT / FLOAT16 / BFLOAT16, all identical; scalars are 0-D or {1})
//   attrs  : use_locking
//   outputs: var (V1 ref output) plus the destination state outputs ms/mom
// InplaceApplyRMSProp keeps var/ms/mom as explicit outputs instead of writing the
// state back through the input addresses, so the mapping relies on the framework
// ref-port alias between the TF ref variables and the destination outputs.

namespace domi {
namespace {

constexpr char kLogTag[] = "InplaceApplyRMSProp";
constexpr char kInplaceOpType[] = "InplaceApplyRMSProp";
constexpr char kBuiltinOpType[] = "ApplyRMSProp";

bool SelectInplaceMapping()
{
    if (ShouldUseInplaceOpMapping()) {
        return true;
    }
    OP_LOGW(kLogTag, "SoC is not Ascend950 or the SoC query failed; TF ApplyRMSProp/ResourceApplyRMSProp falls back to "
                     "the built-in ApplyRMSProp operator.");
    return false;
}

const bool gUseInplaceMapping = SelectInplaceMapping();

} // namespace

static OpReceiver registerInplaceApplyRmsProp = OpRegistrationData(gUseInplaceMapping ? kInplaceOpType : kBuiltinOpType)
                                                    .FrameworkType(TENSORFLOW)
                                                    .OriginOpType(std::vector<ge::AscendString>{"ApplyRMSProp",
                                                                                                "ResourceApplyRMSProp"})
                                                    .ParseParamsByOperatorFn(AutoMappingByOpFn)
                                                    .ImplyType(ImplyType::TVM);
} // namespace domi
