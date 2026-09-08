/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file dynamic_augru_grad_tiling_arch35.cpp
 * \brief DynamicAUGRUGrad tiling实现（ascend950/arch35）
 *
 * 单kernel完成AUGRU反向BPTT：按T倒序逐时间步执行"向量阶段（门梯度+融合掩码）->
 * cube matmul（dh回传）->向量累加"，循环结束后做权重梯度/dx/bias归约的matmul与reduce。
 * tiling内容：4个matmul的TCubeTiling、向量分块（bTile/hTile/ubLength）、
 * bias归约切分与workspace大小。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "rnn/dynamic_augru_grad/op_kernel/arch35/dynamic_augru_grad_tiling_data.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;

namespace {
constexpr int64_t GATE_NUM = 3;
constexpr int64_t FP32_BYTES = 4;
constexpr int64_t FP32_ALIGN = 8; // fp32向量32B块对齐元素数
/* 向量阶段fp32 UB缓冲个数（VF操作数9：dy/dhp/update/uAtt/att/reset/new/hn/hPrev
 * + VF结果6：fromH/dnt/dGhN/dr/dz/wa），合计15 */
constexpr int64_t NUM_VEC_BUFFERS = 15;
constexpr int64_t UB_RESERVE_BYTES = 16384;  // TPipe元数据与matmul预留UB
/* 辅助缓冲字节：rowAcc(512*4)+rowSum(512*4)+rowAccHalf(512*2)+reduceTmp(64*64*4) */
constexpr int64_t AUX_BUF_BYTES = 21504;
constexpr int64_t MAX_UB_LENGTH = 2048;      // 单缓冲元素上限（真机UB占用需留冗余）
constexpr int64_t DEFAULT_BUFFER_SPACE = -1; // matmul L1/L0缓冲由lib自动分配
constexpr int64_t REDUCE_N_LIMIT = 128;      // bias归约单核列数上限（启发式）

/* 输入索引（与canndev一致：x/wi/wh/att/y/init_h/h/dy/dh/update/update_att/reset/new/hidden_new/seq_length/mask） */
constexpr int64_t IDX_X = 0;
constexpr int64_t IDX_WI = 1;
constexpr int64_t IDX_WH = 2;
constexpr int64_t IDX_ATT = 3;
constexpr int64_t IDX_Y = 4;
constexpr int64_t IDX_INIT_H = 5;
constexpr int64_t IDX_H = 6;
constexpr int64_t IDX_DY = 7;
constexpr int64_t IDX_DH = 8;
constexpr int64_t IDX_UPDATE = 9;
constexpr int64_t IDX_UATT = 10;
constexpr int64_t IDX_RESET = 11;
constexpr int64_t IDX_NEW = 12;
constexpr int64_t IDX_HN = 13;
constexpr int64_t IDX_SEQ_LEN = 14;
constexpr int64_t IDX_MASK = 15;
} // namespace

struct DynamicAUGRUGradCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& aicCoreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    aicCoreNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicCoreNum == 0, OP_LOGE(context, "aic core num is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetMatmulTilings(gert::TilingContext* context, DynamicAUGRUGradTilingData* tiling,
                                        int64_t tSize, int64_t bSize, int64_t hSize, int64_t iSize,
                                        int64_t aicCoreNum)
{
    // cube路径统一fp32（fp16在kernel边界做Cast），matmul tiling恒按DT_FLOAT
    // matmul使用padded维：K=3*HPad、dw_hidden的A列距=HPad、C行距=3*HPad
    auto mmDataType = matmul_tiling::DataType::DT_FLOAT;
    int64_t tb = tSize * bSize;
    int64_t hPad = CeilDiv(hSize, static_cast<int64_t>(16)) * 16;
    int64_t threeH = GATE_NUM * hPad;
    int64_t tbPad = CeilDiv(tb, static_cast<int64_t>(16)) * 16;
    // L1统一限制128KB：auto（-1）时mmlib静态构建产物在M/N/K大维组合下会选出
    // scK达3072、shareL1=344064量级的分块参数组合，静态微码消费该类组合片上地址
    // 越界（EZ9999 aicore 263，多AIC核同pc崩溃；同形状动态编译正常，缺陷单已提交
    // mmlib）。实测触发不限于单一matmul：dxMM在tb>=1024、I>=512、3H>=3072类触发，
    // dwInputMM/dwHiddenMM在K=tb>=8192且M、N均大时同样触发，故4个MM统一限制。
    // 限L1后库选出的分块组合真机验证安全（缺陷形状类用例与边界探针全PASS），
    // mmlib修复后可恢复auto
    constexpr int32_t MM_L1_SIZE = 128 * 1024;

    auto setCommon = [&](matmul_tiling::MultiCoreMatmulTiling& mm, int64_t m, int64_t n, int64_t k) {
        OP_CHECK_IF(mm.SetDim(aicCoreNum) == -1, OP_LOGE(context, "matmul SetDim fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetOrgShape(m, n, k) == -1, OP_LOGE(context, "matmul SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetShape(m, n, k) == -1, OP_LOGE(context, "matmul SetShape fail."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBufferSpace(MM_L1_SIZE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE) == -1,
                    OP_LOGE(context, "matmul SetBufferSpace fail."), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    };

    // MM1: dh = dgate_h[t] @ w_hidden^T, M=B, N=H, K=3H（B转置）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dgateMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dgateMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dgateMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, bSize, hPad, threeH) != ge::GRAPH_SUCCESS, OP_LOGE(context, "dgateMM common tiling fail."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dgateMMParam) == -1, OP_LOGE(context, "dgateMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    // MM2: dw_input = x^T @ dgate_x, M=I, N=3HPad, K=tbPad（A转置；K按16对齐
    // 规避mmlib在K非16倍时选baseK>K引发的装载异常，pad行恒0无贡献）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dwInputMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwInputMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwInputMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, iSize, threeH, tb) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "dwInputMM common tiling fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dwInputMMParam) == -1, OP_LOGE(context, "dwInputMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    // MM3: dw_hidden = h_prev^T @ dgate_h, M=H, N=3H, K=TB（A转置）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dwHiddenMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwHiddenMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwHiddenMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, hPad, threeH, tb) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "dwHiddenMM common tiling fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dwHiddenMMParam) == -1, OP_LOGE(context, "dwHiddenMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    // MM4: dx = dgate_x @ w_input^T, M=TB, N=I, K=3H（B转置）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dxMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dxMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dxMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, tb, iSize, threeH) != ge::GRAPH_SUCCESS, OP_LOGE(context, "dxMM common tiling fail."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dxMMParam) == -1, OP_LOGE(context, "dxMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DynamicAUGRUGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t aicCoreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, aicCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    auto xShapePtr = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto yShapePtr = context->GetInputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);
    auto hShapePtr = context->GetInputShape(IDX_H);
    OP_CHECK_NULL_WITH_CONTEXT(context, hShapePtr);
    auto wHiddenShapePtr = context->GetInputShape(IDX_WH);
    OP_CHECK_NULL_WITH_CONTEXT(context, wHiddenShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const gert::Shape& hShape = hShapePtr->GetStorageShape();
    const gert::Shape& wHiddenShape = wHiddenShapePtr->GetStorageShape();

    OP_CHECK_IF(xShape.GetDimNum() != 3, OP_LOGE(context, "The dim num of x should be 3, but %zu was obtained.",
                                                 xShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(hShape.GetDimNum() != 3, OP_LOGE(context, "The dim num of h should be 3, but %zu was obtained.",
                                                 hShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    int64_t tSize = xShape.GetDim(0);
    int64_t bSize = xShape.GetDim(1);
    int64_t iSize = xShape.GetDim(2);
    int64_t hSize = hShape.GetDim(2);
    OP_CHECK_IF(tSize <= 0 || bSize <= 0 || iSize <= 0 || hSize <= 0,
                OP_LOGE(context, "T/B/I/H should be positive, but T=%lld, B=%lld, I=%lld, H=%lld were obtained.",
                        tSize, bSize, iSize, hSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(wHiddenShape.GetDimNum() != 2 || wHiddenShape.GetDim(0) != hSize ||
                    wHiddenShape.GetDim(1) != GATE_NUM * hSize,
                OP_LOGE(context, "The shape of weight_hidden should be [%lld, %lld].", hSize, GATE_NUM * hSize),
                return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    // H任意（canndev对齐pass等价能力）：workspace按HPad=Ceil(H,16)*16 padded布局，
    // dGi/dGh行距3*HPad、hPrev行距HPad，槽位偏移与matmul K行距均16对齐，pad列恒0
    int64_t hPad = CeilDiv(hSize, static_cast<int64_t>(16)) * 16;
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "invalid dtype of x"), return ge::GRAPH_FAILED);
    // 其余浮点输入需与x的dtype一致
    for (int64_t idx : {IDX_WI, IDX_WH, IDX_ATT, IDX_Y, IDX_INIT_H, IDX_H, IDX_DY, IDX_DH, IDX_UPDATE, IDX_UATT,
                        IDX_RESET, IDX_NEW, IDX_HN}) {
        auto desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dataType,
                    OP_LOGE(context, "The dtype of input(%lld) should be the same as x.", idx), return ge::GRAPH_FAILED);
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    // 属性顺序与canndev一致：direction(0) cell_depth(1) keep_prob(2) cell_clip(3) num_proj(4)
    //                       time_major(5) gate_order(6) reset_after(7)
    const char* directionStr = attrs->GetStr(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, directionStr);
    OP_CHECK_IF(strcmp(directionStr, "UNIDIRECTIONAL") != 0,
                OP_LOGE(context, "direction should be UNIDIRECTIONAL, but %s was obtained.", directionStr),
                return ge::GRAPH_FAILED);
    const char* gateOrderStr = attrs->GetStr(6);
    OP_CHECK_NULL_WITH_CONTEXT(context, gateOrderStr);
    int64_t gateOrder = DYNAMIC_AUGRU_GRAD_GATE_ZRH;
    if (strcmp(gateOrderStr, "rzh") == 0) {
        gateOrder = DYNAMIC_AUGRU_GRAD_GATE_RZH;
    } else {
        OP_CHECK_IF(strcmp(gateOrderStr, "zrh") != 0,
                    OP_LOGE(context, "gate_order should be zrh or rzh, but %s was obtained.", gateOrderStr),
                    return ge::GRAPH_FAILED);
    }
    // 当前实现语义：单层（cell_depth=1）无投影（num_proj=0）time_major恒真
    const int64_t* cellDepthPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, cellDepthPtr);
    OP_CHECK_IF(*cellDepthPtr != 1, OP_LOGE(context, "cell_depth should be 1, but %lld was obtained.", *cellDepthPtr),
                return ge::GRAPH_FAILED);
    const int64_t* numProjPtr = attrs->GetAttrPointer<int64_t>(4);
    OP_CHECK_NULL_WITH_CONTEXT(context, numProjPtr);
    OP_CHECK_IF(*numProjPtr != 0, OP_LOGE(context, "num_proj should be 0, but %lld was obtained.", *numProjPtr),
                return ge::GRAPH_FAILED);
    const bool* timeMajorPtr = attrs->GetAttrPointer<bool>(5);
    OP_CHECK_NULL_WITH_CONTEXT(context, timeMajorPtr);
    OP_CHECK_IF(*timeMajorPtr != true, OP_LOGE(context, "time_major should be true."), return ge::GRAPH_FAILED);
    // 数学硬编码reset_after语义（dr公式按reset后门梯度推导），False走reset_before
    // 公式应得不同结果——静默接受会产生错误数值，与time_major同为显式拒绝项
    const bool* resetAfterPtr = attrs->GetAttrPointer<bool>(7);
    OP_CHECK_NULL_WITH_CONTEXT(context, resetAfterPtr);
    OP_CHECK_IF(*resetAfterPtr != true, OP_LOGE(context, "reset_after should be true."), return ge::GRAPH_FAILED);

    // seq_length可选输入：非空（dimNum>0）时使能融合掩码生成
    int64_t isSeqLength = 0;
    auto seqLenShapePtr = context->GetOptionalInputShape(IDX_SEQ_LEN);
    auto seqLenDescPtr = context->GetOptionalInputDesc(IDX_SEQ_LEN);
    if (seqLenShapePtr != nullptr && seqLenDescPtr != nullptr && seqLenShapePtr->GetStorageShape().GetDimNum() != 0) {
        OP_CHECK_IF(seqLenShapePtr->GetStorageShape().GetDimNum() != 1 ||
                        seqLenShapePtr->GetStorageShape().GetDim(0) != bSize,
                    OP_LOGE(context, "The shape of seq_length should be [%lld].", bSize), return ge::GRAPH_FAILED);
        OP_CHECK_IF(seqLenDescPtr->GetDataType() != ge::DT_INT32,
                    OP_LOGE(context, "The dtype of seq_length should be int32."), return ge::GRAPH_FAILED);
        isSeqLength = 1;
    }

    DynamicAUGRUGradTilingData* tiling = context->GetTilingData<DynamicAUGRUGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(DynamicAUGRUGradTilingData), 0, sizeof(DynamicAUGRUGradTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling->timeStep = tSize;
    tiling->batchSize = bSize;
    tiling->hiddenSize = hSize;
    tiling->inputSize = iSize;
    tiling->hPad = hPad;
    tiling->isSeqLength = isSeqLength;
    tiling->gateOrder = gateOrder;

    OP_CHECK_IF(GetMatmulTilings(context, tiling, tSize, bSize, hSize, iSize, aicCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetMatmulTilings failed."), return ge::GRAPH_FAILED);

    // 向量分块：13个fp32缓冲 + dw_att行累加小缓冲（bTile*(4+2)字节）
    int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    OP_CHECK_IF(ubBudget <= static_cast<int64_t>(FP32_ALIGN * NUM_VEC_BUFFERS * FP32_BYTES),
                OP_LOGE(context, "ub size is too small."), return ge::GRAPH_FAILED);
    int64_t ubLength = std::min(MAX_UB_LENGTH, ubBudget / (NUM_VEC_BUFFERS * FP32_BYTES));
    // fp16暂存区起始地址按32B对齐（fp16偏移ubLength个元素=2*ubLength字节），向下对齐到16；
    // 同时向下对齐到64元素（VF全宽装载按256B寄存器宽读，缓冲需覆盖块上取整）
    ubLength = FloorDiv(ubLength, static_cast<int64_t>(64)) * 64;
    OP_CHECK_IF(ubLength < 16, OP_LOGE(context, "ub size is too small."), return ge::GRAPH_FAILED);
    int64_t hAligned = CeilDiv(hSize, FP32_ALIGN) * FP32_ALIGN;
    int64_t bTile = 1;
    int64_t hTile = 0;
    if (hAligned <= ubLength) {
        hTile = hAligned;
        // dw_att行累加缓冲占用bTile*(4+2)字节，从UB余量中扣除
        int64_t remainBytes = ubBudget - NUM_VEC_BUFFERS * ubLength * FP32_BYTES;
        int64_t maxRows = std::min(ubLength / hAligned, remainBytes / (FP32_BYTES + 2));
        bTile = std::min(maxRows, bSize);
        OP_CHECK_IF(bTile < 1, OP_LOGE(context, "ub size is too small for bTile."), return ge::GRAPH_FAILED);
    } else {
        hTile = FloorDiv(ubLength, FP32_ALIGN) * FP32_ALIGN;
        OP_CHECK_IF(hTile < FP32_ALIGN, OP_LOGE(context, "hidden_size(%lld) is too large for UB.", hSize),
                    return ge::GRAPH_FAILED);
        bTile = 1;
    }
    tiling->bTile = bTile;
    tiling->hTile = hTile;
    tiling->ubLength = ubLength;
    // 单tile流水：fp32（预取走fp32裸搬运路径）且每核batch行数装满单bTile、
    // H装满单hTile时启用；否则保持同步路径（多tile循环与预取缓冲生命周期冲突）
    tiling->enablePipeline = (dataType == ge::DT_FLOAT) && (bTile >= CeilDiv(bSize, aicCoreNum)) &&
                             (hTile >= hSize);
    // db归约内联：UB余量（扣15个向量缓冲与dw_att行累加）装得下两个[3HPad]fp32
    // 累加器时启用；大H放不下则kernel退回收尾全量重读路径
    // db内联累加器UB占用须显式扣除全部辅助缓冲（AUX_BUF_BYTES=rowAcc/rowSum/
    // rowAccHalf/reduceTmp共21504B）+fp16 staging双队列(2*ubLength*2B)。原条件
    // 只扣15个向量缓冲，在UB=256KB档H∈(4160,5104)区间会高估可用余量~24KB导致
    // InitBuffer越界（现有点位恰在区间外，属未触发的鲁棒性缺陷）。收紧后ON/OFF
    // 边界从hPad≈5112前移到≈4260（fp16≈3920），现有302例无一翻转（hPad点位
    // 4096之后直接是6144，均为OFF侧不变）
    int64_t dbInlineBytes = 2 * GATE_NUM * hPad * FP32_BYTES;
    int64_t dbRemainBytes = ubBudget - NUM_VEC_BUFFERS * ubLength * FP32_BYTES - bTile * (FP32_BYTES + 2) -
                            AUX_BUF_BYTES;
    if (dataType == ge::DT_FLOAT16) {
        dbRemainBytes -= 2 * ubLength * static_cast<int64_t>(sizeof(uint16_t));
    }
    tiling->enableDbInline = (dbRemainBytes >= dbInlineBytes) ? 1 : 0;

    // bias归约切分：对[TS, 3H]沿TS求和得[3H]，按列切核
    int64_t threeH = GATE_NUM * hSize;
    int64_t baseReduceN = CeilDiv(CeilDiv(threeH, aicCoreNum), FP32_ALIGN) * FP32_ALIGN;
    baseReduceN = std::min(baseReduceN, REDUCE_N_LIMIT);
    int64_t blockNum = CeilDiv(threeH, baseReduceN);
    int64_t nReduceCnt = std::min(aicCoreNum, blockNum);
    int64_t perCore = CeilDiv(blockNum, nReduceCnt);
    nReduceCnt = CeilDiv(blockNum, perCore);
    tiling->nReduceCnt = nReduceCnt;
    tiling->singleCoreReduceN = perCore * baseReduceN;
    tiling->singleCoreReduceNTail = threeH - (nReduceCnt - 1) * tiling->singleCoreReduceN;

    // workspace(fp32, padded布局，与kernel侧Init的分区严格一致)：dGh[tbPad,3HPad]
    // +dGi[tbPad,3HPad]+hPrev[tbPad,HPad]+dhPrev[B,HPad]+dhFromH[B,H]
    // +wHiddenFp32[HPad,3HPad]+wInputFp32[I,3HPad]+xFp32[TS,I]
    // +dwInputFp32[I,3HPad]+dwHiddenFp32[HPad,3HPad]+dxFp32[TS,I]
    // （fp32对齐模式wInput/x/dwInput/dx直接别名原始张量不占workspace，仅fp16与非对齐需副本；
    //   注意padded分区行距/行数必须按HPad计，按紧凑3H/H计会导致workspace不足，
    //   kernel写出越界破坏相邻GM内存——真机表现为db/dx等输出被随机改写）
    int64_t tb = tSize * bSize;
    bool needPad = (hPad != hSize);
    bool needCast = (dataType == ge::DT_FLOAT16);
    // dGh/dGi/hPrev按tbPad=Ceil(tb,16)行分配（K维防越界pad行清零）
    // dhPrevWs[B,HPad]（dgateMM的C按N=HPad写）+ dhFromH[B,H]
    int64_t tbPad = CeilDiv(tb, static_cast<int64_t>(16)) * 16;
    int64_t threeHPad = GATE_NUM * hPad;
    int64_t userWsFloats = 2 * tbPad * threeHPad + tbPad * hPad + bSize * hPad + bSize * hSize;
    // 权重副本[wHidden: HPad行,3HPad]/[wInput: I行,3HPad]：fp16（cast）或
    // H非对齐（K行距3H!=3HPad）时需要；wHidden含尾行[H,HPad)整行零
    if (needCast || needPad) {
        userWsFloats += hPad * threeHPad + iSize * threeHPad;
    }
    if (needCast) {
        // fp16：x/dw_input/dw_hidden/dx的fp32中转（dw_hidden的C按M=HPad行、
        // dw_input/dw_hidden的C行距均为3HPad）
        userWsFloats += tb * iSize + iSize * threeHPad + hPad * threeHPad + tb * iSize;
    } else if (needPad) {
        // fp32+H非对齐：dw_hidden/dw_input的C行距3HPad>3H，需中转（dx行距=I可直写）
        userWsFloats += hPad * threeHPad + iSize * threeHPad;
    }
    if (tiling->enableDbInline == 1) {
        // db内联partial表：dbPartialGi/blockDim,3H] + dbPartialGh/blockDim,3H]
        userWsFloats += 2 * aicCoreNum * threeH;
    }
    int64_t userWsBytes = userWsFloats * FP32_BYTES;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(userWsBytes + static_cast<int64_t>(sysWorkspaceSize));

    context->SetBlockDim(aicCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDynamicAUGRUGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DynamicAUGRUGrad)
    .Tiling(DynamicAUGRUGradTilingFunc)
    .TilingParse<DynamicAUGRUGradCompileInfo>(TilingParseForDynamicAUGRUGrad);

} // namespace optiling
