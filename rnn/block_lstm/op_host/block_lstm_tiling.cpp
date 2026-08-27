/*!
 * \file block_lstm_tiling.cpp
 * \brief Unified BlockLSTM (V1+V2) forward -- TilingFunc. fp32, Ascend 950PR.
 */
#include <cstdio>
#include <cstring>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/arch35/block_lstm_tiling.h"
#include "proj_budget.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(BlockLstmTilingDataRaw)
    TILING_DATA_FIELD_DEF_ARR(uint8_t, sizeof(BlockLstmTilingData), raw);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BlockLstm, BlockLstmTilingDataRaw)

#define BLSTM_REFUSE(why)                                                                          \
    do {                                                                                           \
        fprintf(stderr, "[BlockLstm tiling] refused: %s (%s:%d)\n", (why), __FILE__, __LINE__);    \
        return ge::GRAPH_FAILED;                                                                   \
    } while (0)

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto* td = context->GetTilingData<BlockLstmTilingData>();
    const gert::StorageShape* xs = context->GetInputShape(1);
    const gert::StorageShape* cs = context->GetInputShape(2);
    const gert::StorageShape* ws = context->GetInputShape(4);
    if (td == nullptr) {
        BLSTM_REFUSE("tiling data buffer is null or smaller than BlockLstmTilingData");
    }
    if (xs == nullptr || cs == nullptr || ws == nullptr) {
        BLSTM_REFUSE("x / cs_prev / w shape missing from the tiling context");
    }
    if (xs->GetStorageShape().GetDimNum() != 3 || cs->GetStorageShape().GetDimNum() != 2) {
        BLSTM_REFUSE("expected x rank 3 and cs_prev rank 2");
    }
    const uint32_t T = (uint32_t)xs->GetStorageShape().GetDim(0);
    const uint32_t B = (uint32_t)xs->GetStorageShape().GetDim(1);
    const uint32_t I = (uint32_t)xs->GetStorageShape().GetDim(2);
    const uint32_t H = (uint32_t)cs->GetStorageShape().GetDim(1);
    if (T == 0 || B == 0 || I == 0 || H == 0) {
        BLSTM_REFUSE("a zero extent in T / B / I / H");
    }
    if (ws->GetStorageShape().GetDim(0) != (int64_t)(I + H) ||
        ws->GetStorageShape().GetDim(1) != (int64_t)(fwd::GATES * H)) {
        BLSTM_REFUSE("w is not [I+H, 4H]");
    }

    auto* attrs = context->GetAttrs();
    float forgetBias = 0.0f;
    float cellClip = 0.0f;
    bool usePeephole = false;
    uint32_t gateOrder = 0;  // 0=IFCO (V2), 1=ICFO (V1)
    if (attrs != nullptr) {
        const float* fb = attrs->GetAttrPointer<float>(0);
        if (fb != nullptr) { forgetBias = *fb; }
        const float* cc = attrs->GetAttrPointer<float>(1);
        if (cc != nullptr) { cellClip = *cc; }
        const bool* up = attrs->GetAttrPointer<bool>(2);
        if (up != nullptr) { usePeephole = *up; }
        const char* go = attrs->GetAttrPointer<char>(3);
        if (go != nullptr) {
            if (strcmp(go, "icfo") == 0 || strcmp(go, "ICFO") == 0) {
                gateOrder = 1;
            } else if (strcmp(go, "ifco") == 0 || strcmp(go, "IFCO") == 0) {
                gateOrder = 0;
            } else {
                BLSTM_REFUSE("gate_order must be 'icfo' or 'ifco'");
            }
        }
    }

    uint32_t seqLenMax = T;
    const gert::Tensor* slm = context->GetInputTensor(0);
    if (slm != nullptr && slm->GetShapeSize() >= 1) {
        const int64_t* p = slm->GetData<int64_t>();
        if (p != nullptr && *p >= 0 && *p <= (int64_t)T) {
            seqLenMax = (uint32_t)*p;
        }
    }

    // Detect input dtype for correct buffer sizing
    uint32_t dtypeSize = 4;  // default float32
    auto* inputDesc1 = context->GetInputDesc(1);
    if (inputDesc1 != nullptr) {
        auto dt = inputDesc1->GetDataType();
        if (dt == ge::DT_FLOAT16) {
            dtypeSize = 2;
        }
    }

    const uint32_t mBlk = fwd::PickRowsPerBlock(B, blv2::MAX_CLUSTERS);
    if (mBlk == 0 || B % mBlk != 0) {
        BLSTM_REFUSE("no rows-per-cluster that divides B exactly");
    }
    if (!blv2::RecurrenceFits(B, H, T, mBlk, dtypeSize)) {
        BLSTM_REFUSE("the persistent recurrence does not fit on chip at this H");
    }
    uint32_t tChunk = 0, kChunk = 0;
    if (!blv2::PickProjTiling(mBlk, I, H, T, &tChunk, &kChunk, dtypeSize)) {
        BLSTM_REFUSE("the input projection does not fit on chip");
    }

    td->batch = B;
    td->inputSize = I;
    td->hiddenSize = H;
    td->timeStep = T;
    td->seqLenMax = seqLenMax;
    td->rowsPerBlock = mBlk;
    td->blockDim = B / mBlk;
    td->tChunk = tChunk;
    td->kChunk = kChunk;
    td->forgetBias = forgetBias;
    td->cellClip = cellClip;
    td->usePeephole = usePeephole ? 1 : 0;
    td->gateOrder = gateOrder;

    uint32_t off = 0;
    td->offIgates = off; off += T * B * fwd::GATES * H;
    td->offHAll   = off; off += (T + 1) * B * H;
    td->offCAll   = off; off += (T + 1) * B * H;
    td->offStore  = off; off += T * B * fwd::GATES * H;

    context->SetBlockDim(td->blockDim);
    (void)context->SetScheduleMode(1U);
    size_t sysWs = 16UL * 1024 * 1024;
    if (context->GetPlatformInfo() != nullptr) {
        auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        sysWs = (size_t)plat.GetLibApiWorkSpaceSize();
    }
    size_t* wsSizes = context->GetWorkspaceSizes(1);
    if (wsSizes == nullptr) {
        BLSTM_REFUSE("the tiling context returned no workspace slot");
    }
    wsSizes[0] = sysWs + (size_t)off * dtypeSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParse([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

}   // namespace optiling

struct BlockLstmCompileInfo {};

static ge::graphStatus GenSimplifiedKey([[maybe_unused]] gert::TilingContext* context, ge::char_t* key)
{
    if (key != nullptr) {
        key[0] = '\0';
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BlockLstm)
    .Tiling(optiling::TilingFunc)
    .GenSimplifiedKey(GenSimplifiedKey)
    .TilingParse<BlockLstmCompileInfo>(optiling::TilingParse);
