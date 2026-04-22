#include "register/op_def_registry.h"

namespace ops {
class BnTrainingReduce : public OpDef {
public:
	explicit BnTrainingReduce(const char* name) : OpDef(name)
	{
		this->Input("x")
			.ParamType(REQUIRED)
			.DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
						  ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
						  ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
						  ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
						  ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
			.Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
					 ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC,
					 ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
					 ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0,
					 ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0})
			.UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
							 ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC,
							 ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
							 ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0,
							 ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0});

		this->Output("sum")
			.ParamType(REQUIRED)
			.DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
			.Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
			.UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
		this->Output("squareSum")
			.ParamType(REQUIRED)
			.DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
					   ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
			.Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
				 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
			.UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
						 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

		this->SetInferShape([](gert::InferShapeContext* context) -> ge::graphStatus {
			(void)context;
			return ge::GRAPH_SUCCESS;
		});
		this->SetInferDataType([](gert::InferDataTypeContext *context) -> ge::graphStatus {
			context->SetOutputDataType(0, ge::DT_FLOAT);
			context->SetOutputDataType(1, ge::DT_FLOAT);
			return ge::GRAPH_SUCCESS;
		});

		this->AICore().AddConfig("ascend910b");
	}
};

OP_ADD(BnTrainingReduce);
}
