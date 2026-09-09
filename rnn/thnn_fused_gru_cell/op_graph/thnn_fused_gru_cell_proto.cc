/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_graph/thnn_fused_gru_cell_proto.cc
 * =============================================================================
 * Role: Operator prototype (proto) implementation file for ThnnFusedGruCell.
 *        Provides the translation unit that instantiates the REG_OP(ThnnFusedGruCell)
 *        registration from thnn_fused_gru_cell_proto.h.  Without this .cc file, the
 *        REG_OP macro would be expanded in the header but never actually
 *        compiled into an object file.
 *
 * Contents:
 *   - #include "thnn_fused_gru_cell_proto.h": pulls in the REG_OP declaration.
 *   - namespace ge {}: the REG_OP expansion happens inside the ge namespace,
 *     so we need the namespace braces here even if empty (the include provides
 *     the actual code).
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 *
 * To create a new operator (e.g. FooBar), replace:
 *   thnn_fused_gru_cell_proto.h → foo_bar_proto.h
 *   ThnnFusedGruCell → FooBar
 * =============================================================================
 */

// Includes the REG_OP(ThnnFusedGruCell) declaration.  The REG_OP macro expansion at
// namespace scope registers the operator type with the GE operator factory.
#include "thnn_fused_gru_cell_proto.h"

// The namespace must wrap the include because REG_OP is inside `namespace ge`.
// The actual registration code emitted by the macro lives in thnn_fused_gru_cell_proto.h.
namespace ge {}
