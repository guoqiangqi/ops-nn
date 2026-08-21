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
namespace ge {
}
