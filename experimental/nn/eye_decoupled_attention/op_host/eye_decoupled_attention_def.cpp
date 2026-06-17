#include "register/op_def_registry.h"
namespace ops {
class EyeDecoupledAttention : public OpDef {
public:
    explicit EyeDecoupledAttention(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("pos").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("C").Int(); this->Attr("hb").Int(); this->Attr("wb").Int();
        this->Attr("bn_h").Int(); this->Attr("bn_w").Int();
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(EyeDecoupledAttention);
} // namespace ops
