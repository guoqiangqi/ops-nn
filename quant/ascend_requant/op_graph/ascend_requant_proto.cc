// =============================================================================
// ascend_requant_package/op_graph/ascend_requant_proto.cc
// =============================================================================
//
// ROLE: Compilation unit for the AscendRequant graph IR operator proto.
//   This file exists because the REG_OP macro in ascend_requant_proto.h
//   generates declarations that need to be compiled in exactly one
//   translation unit. The header is included here to satisfy the
//   "one definition" requirement.
//
//   The ge namespace block is required by the CANN GE framework for
//   symbol visibility.
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : AscendRequant   — (defined in the .h this includes)
//   snake_case   : ascend_requant  — filename
//   UPPER_SNAKE  : ASCEND_REQUANT  — (defined in the .h)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   ascend_requant_proto → foo_bar_proto  (filename and #include)
//   The ge namespace stays the same (standard CANN convention).
//
// =============================================================================

// Include the header that contains the REG_OP block — this provides the
// actual definition for the operator prototype symbols.
#include "ascend_requant_proto.h"

// The ge namespace must be opened here so that the REG_OP symbols from
// the header are defined within the correct namespace scope.
namespace ge {
}
