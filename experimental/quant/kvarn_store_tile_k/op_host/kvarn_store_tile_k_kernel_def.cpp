#include "register/op_def_registry.h"

namespace ops {

class KvarnStoreTileKKernel : public OpDef {
public:
    explicit KvarnStoreTileKKernel(const char* name) : OpDef(name)
    {
        this->Input("k_tile_rotated")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("q_packed")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("s_col_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("zp_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("s_row_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("bits").AttrType(REQUIRED).Int(0);
        this->Attr("sinkhorn_iters").AttrType(REQUIRED).Int(0);

        // This source contains A5/C310 vector instructions. Keep the
        // registration restricted to the target that has been generated and
        // tested; add other SOCs only after separate validation.
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(KvarnStoreTileKKernel);

}  // namespace ops
