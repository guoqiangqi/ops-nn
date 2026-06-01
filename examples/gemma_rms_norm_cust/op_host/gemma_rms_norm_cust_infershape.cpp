/*
 * gemma_rms_norm_cust_infershape.cpp
 *
 * Phase 6 — InferShape + InferDataType 注册
 *
 * y.shape = x.shape; y.dtype = x.dtype
 * rstd.shape = x.shape[:n] where n = x.rank - gamma.rank; rstd.dtype = FP32
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t IDX_X     = 0;
static constexpr size_t IDX_GAMMA = 1;
static constexpr size_t IDX_Y     = 0;
static constexpr size_t IDX_RSTD  = 1;

static ge::graphStatus InferShapeGemmaRmsNormCust(gert::InferShapeContext* context) {
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeGemmaRmsNormCust");

    const gert::Shape* xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* gammaShape = context->GetInputShape(IDX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* rstdShape = context->GetOutputShape(IDX_RSTD);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdShape);

    const size_t xRank     = xShape->GetDimNum();
    const size_t gammaRank = gammaShape->GetDimNum();

    // y.shape = x.shape
    yShape->SetDimNum(xRank);
    for (size_t i = 0; i < xRank; ++i) {
        yShape->SetDim(i, xShape->GetDim(i));
    }

    // rstd.shape = x.shape[:n], n = xRank - gammaRank
    if (gammaRank > xRank) {
        OP_LOGE(context, "InferShape: gamma.rank(%zu) > x.rank(%zu)", gammaRank, xRank);
        return GRAPH_FAILED;
    }
    const size_t n = xRank - gammaRank;
    rstdShape->SetDimNum(n);
    for (size_t i = 0; i < n; ++i) {
        rstdShape->SetDim(i, xShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeGemmaRmsNormCust");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeGemmaRmsNormCust(gert::InferDataTypeContext* context) {
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeGemmaRmsNormCust");

    ge::DataType xDtype = context->GetInputDataType(IDX_X);
    // y.dtype = x.dtype
    context->SetOutputDataType(IDX_Y, xDtype);
    // rstd.dtype = FP32 (硬约束)
    context->SetOutputDataType(IDX_RSTD, ge::DT_FLOAT);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeGemmaRmsNormCust");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GemmaRmsNormCust)
    .InferShape(InferShapeGemmaRmsNormCust)
    .InferDataType(InferDataTypeGemmaRmsNormCust);

}  // namespace ops
