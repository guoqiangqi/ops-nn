/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// inplace_apply_adam_with_amsgrad_package/op_graph/inplace_apply_adam_with_amsgrad_proto.cc
// =============================================================================
//
// ROLE: Compilation unit for the InplaceApplyAdamWithAmsgrad graph IR operator proto.
//   This file exists because the REG_OP macro in inplace_apply_adam_with_amsgrad_proto.h
//   generates declarations that need to be compiled in exactly one
//   translation unit. The header is included here to satisfy the
//   "one definition" requirement.
//
//   The ge namespace block is required by the CANN GE framework for
//   symbol visibility.
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — (defined in the .h this includes)
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — (defined in the .h)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   inplace_apply_adam_with_amsgrad_proto → foo_bar_proto  (filename and #include)
//   The ge namespace stays the same (standard CANN convention).
//
// =============================================================================

// Include the header that contains the REG_OP block — this provides the
// actual definition for the operator prototype symbols.
#include "inplace_apply_adam_with_amsgrad_proto.h"

// The ge namespace must be opened here so that the REG_OP symbols from
// the header are defined within the correct namespace scope.
namespace ge {}
