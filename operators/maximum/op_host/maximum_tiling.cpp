/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_impl_registry.h"
#include "maximum_tiling_data.h"
#include "kernel_tiling/kernel_tiling.h"
#include <set>
#include <algorithm>

using namespace Ops::Base;

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_RESERVE = 16 * 1024;

struct MaximumCompileInfo {
    int32_t coreNum;
    int64_t ubSize;
};

static int32_t GetDtypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT: return 4;
        case ge::DT_FLOAT16: return 2;
        case ge::DT_BF16: return 2;
        case ge::DT_INT8: return 1;
        case ge::DT_INT32: return 4;
        case ge::DT_INT64: return 8;
        default: return 4;
    }
}

static int64_t BrcCeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
static int64_t BrcAlignDown(int64_t a, int64_t al) { return (a / al) * al; }

static void ComputeTiling(MaximumTilingData& td, int dtSize, int64_t coreNum,
                          int64_t ubSize, int64_t aliveBuf)
{
    int rank = td.shapeLen;
    int64_t alignEle = BLOCK_LENGTH / dtSize;
    if (alignEle < 1) alignEle = 1;
    int64_t usableUb = ubSize - UB_RESERVE;
    td.elemNum = BrcAlignDown(usableUb / (aliveBuf * dtSize * 2), alignEle);
    if (td.elemNum < alignEle) td.elemNum = alignEle;

    int splitAxis = 0;
    int64_t innerBelow = 1;
    for (int ax = rank - 1; ax >= 0; ax--) {
        if (innerBelow * td.outputDims[ax] > td.elemNum) { splitAxis = ax; break; }
        innerBelow *= td.outputDims[ax];
        splitAxis = ax;
    }

    int64_t ubFormer;
    if (innerBelow > td.elemNum) {
        td.ubSplitAxis = rank - 1;
        innerBelow = 1;
        ubFormer = td.elemNum;
    } else {
        td.ubSplitAxis = splitAxis;
        ubFormer = td.elemNum / innerBelow;
    }
    int64_t splitDim = td.outputDims[td.ubSplitAxis];
    if (ubFormer > splitDim) ubFormer = splitDim;
    if (ubFormer < 1) ubFormer = 1;
    td.ubFormer = static_cast<int32_t>(ubFormer);
    td.ubOuter = BrcCeilDiv(splitDim, ubFormer);
    td.ubTail = static_cast<int32_t>(splitDim - (td.ubOuter - 1) * ubFormer);

    int64_t outerProd = 1;
    for (int j = 0; j < td.ubSplitAxis; j++) outerProd *= td.outputDims[j];
    td.dimProductBeforeUbInner = outerProd * td.ubOuter;

    int64_t totalTiles = td.dimProductBeforeUbInner;
    td.blockNum = (coreNum < totalTiles) ? coreNum : totalTiles;
    if (td.blockNum < 1) td.blockNum = 1;
    td.blockFormer = BrcCeilDiv(totalTiles, td.blockNum);
    td.blockTail = totalTiles - (td.blockNum - 1) * td.blockFormer;
}

static int PickBrcMode(const MaximumTilingData& td, int i, int dtSize, ge::DataType dtype)
{
    bool anyBrc = false, brcInTile = false, nonLastBrc = false, lastAxisBrc = false;
    for (int j = 0; j < td.shapeLen; j++) {
        if (td.inputStrides[i][j] == 0 && td.outputStrides[j] != 0) {
            anyBrc = true;
            if (j >= td.ubSplitAxis) brcInTile = true;
            if (j < td.shapeLen - 1) nonLastBrc = true;
            else lastAxisBrc = true;
        }
    }
    if (!anyBrc) return BRC_NONE;
    if (!brcInTile) return BRC_DATACOPYPAD;

    bool inTileExpandable = false;
    for (int j = td.ubSplitAxis + 1; j < td.shapeLen; j++)
        if (td.inputStrides[i][j] == 0 && td.outputDims[j] > 1) inTileExpandable = true;
    if (td.inputStrides[i][td.ubSplitAxis] == 0 && td.outputDims[td.ubSplitAxis] > 1 && td.ubFormer > 1)
        inTileExpandable = true;

    int64_t lastDim = td.outputDims[td.shapeLen - 1];
    int64_t alignEle = BLOCK_LENGTH / dtSize;
    static const std::set<ge::DataType> kUb = {
        ge::DT_INT8, ge::DT_UINT8, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT16, ge::DT_UINT16};

    if (inTileExpandable) {
        if (lastDim % alignEle == 0 && kUb.count(dtype)) return BRC_UB;
        if (nonLastBrc && !lastAxisBrc && lastDim * dtSize >= 4096) return BRC_UB;
    }
    if (inTileExpandable && td.shapeLen - td.ubSplitAxis > NDDMA_DIM) return BRC_UB;
    return BRC_NDDMA;
}

static ge::graphStatus MaximumTilingFunc(gert::TilingContext* context)
{
    auto ci = static_cast<const MaximumCompileInfo*>(context->GetCompileInfo());
    if (ci == nullptr) { OP_LOGE(context, "compileInfo null"); return ge::GRAPH_FAILED; }
    int64_t coreNum = ci->coreNum;
    int64_t ubSize = ci->ubSize;

    auto x1Shape = context->GetInputShape(0);
    auto x2Shape = context->GetInputShape(1);
    auto yShape = context->GetOutputShape(0);
    if (x1Shape == nullptr || x2Shape == nullptr || yShape == nullptr) {
        OP_LOGE(context, "null shape");
        return ge::GRAPH_FAILED;
    }

    auto desc1 = context->GetInputDesc(0);
    auto desc2 = context->GetInputDesc(1);
    if (desc1 == nullptr || desc2 == nullptr) {
        OP_LOGE(context, "null desc");
        return ge::GRAPH_FAILED;
    }
    ge::DataType dtype = desc1->GetDataType();
    int32_t dtSize = GetDtypeSize(dtype);

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) { OP_LOGE(context, "null ws"); return ge::GRAPH_FAILED; }
    ws[0] = WS_SYS_SIZE;

    MaximumTilingData* td = context->GetTilingData<MaximumTilingData>();
    if (td == nullptr) { OP_LOGE(context, "null tiling"); return ge::GRAPH_FAILED; }
    if (memset_s(td, sizeof(MaximumTilingData), 0, sizeof(MaximumTilingData)) != EOK) {
        OP_LOGE(context, "memset failed");
        return ge::GRAPH_FAILED;
    }

    auto& x1S = x1Shape->GetStorageShape();
    auto& x2S = x2Shape->GetStorageShape();
    auto& yS = yShape->GetStorageShape();
    int32_t r1 = x1S.GetDimNum(), r2 = x2S.GetDimNum(), ry = yS.GetDimNum();
    if (ry == 0) ry = 1;
    int32_t rank = ry;
    td->shapeLen = rank;

    int64_t x1Dims[MAX_DIM] = {1,1,1,1,1,1,1,1};
    int64_t x2Dims[MAX_DIM] = {1,1,1,1,1,1,1,1};
    int64_t yDims[MAX_DIM] = {1,1,1,1,1,1,1,1};
    for (int i = 0; i < r1; i++) x1Dims[rank - r1 + i] = x1S.GetDim(i);
    for (int i = 0; i < r2; i++) x2Dims[rank - r2 + i] = x2S.GetDim(i);
    for (int i = 0; i < ry; i++) yDims[i] = yS.GetDim(i);

    int64_t yStrides[MAX_DIM] = {0};
    int64_t x1Strides[MAX_DIM] = {0}, x2Strides[MAX_DIM] = {0};
    int64_t yCur = 1, x1Cur = 1, x2Cur = 1;
    for (int i = rank - 1; i >= 0; i--) {
        yStrides[i] = yCur; yCur *= yDims[i];
        x1Strides[i] = (x1Dims[i] == 1) ? 0 : x1Cur; x1Cur *= x1Dims[i];
        x2Strides[i] = (x2Dims[i] == 1) ? 0 : x2Cur; x2Cur *= x2Dims[i];
    }

    for (int i = 0; i < MAX_DIM; i++) {
        td->outputDims[i] = yDims[i];
        td->outputStrides[i] = yStrides[i];
        td->inputDims[0][i] = x1Dims[i];
        td->inputStrides[0][i] = x1Strides[i];
        td->inputDims[1][i] = x2Dims[i];
        td->inputStrides[1][i] = x2Strides[i];
    }

    td->dtype = static_cast<int32_t>(dtype);
    td->dtypeSize = dtSize;

    ComputeTiling(*td, dtSize, coreNum, ubSize, 6);

    td->brcMode[0] = PickBrcMode(*td, 0, dtSize, dtype);
    td->brcMode[1] = PickBrcMode(*td, 1, dtSize, dtype);

    context->SetTilingKey(0);
    context->SetBlockDim(static_cast<int32_t>(td->blockNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForMaximum(gert::TilingParseContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    auto ci = context->GetCompiledInfo<MaximumCompileInfo>();
    if (ci == nullptr) return ge::GRAPH_FAILED;
    fe::PlatFormInfos* pi = context->GetPlatformInfo();
    if (pi == nullptr) return ge::GRAPH_FAILED;
    auto plat = platform_ascendc::PlatformAscendC(pi);
    ci->coreNum = plat.GetCoreNumAiv();
    if (ci->coreNum <= 0) return ge::GRAPH_FAILED;
    uint64_t ub = 0;
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    ci->ubSize = static_cast<int64_t>(ub);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Maximum).Tiling(MaximumTilingFunc).TilingParse<MaximumCompileInfo>(TilingPrepareForMaximum);

} // namespace optiling
