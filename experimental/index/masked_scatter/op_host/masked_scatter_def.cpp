/**
 * MaskedScatter operator definition and registration
 * Follows ops-nn framework naming: <optype>_def.cpp
 */
#include "register/op_def_registry.h"

namespace ops {

class MaskedScatter : public ge::OpDef {
public:
    explicit MaskedScatter(const char* name) : ge::OpDef(name) {
        this->Input("x");
        this->Input("mask");
        this->Input("updates");
        this->Output("y");
    }
};

}  // namespace ops

static ops::MaskedScatter g_masked_scatter("MaskedScatter");

OP_ADD(MaskedScatter);
