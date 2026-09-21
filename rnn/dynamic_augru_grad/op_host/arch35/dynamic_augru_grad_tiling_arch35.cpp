/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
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
// 向量阶段fp32 UB缓冲个数（VF操作数9 + VF结果6），合计15
constexpr int64_t NUM_VEC_BUFFERS = 15;
constexpr int64_t UB_RESERVE_BYTES = 16384; // TPipe元数据与matmul预留UB
constexpr int64_t B32_REPEAT_ELEMS = 64;    // 一个向量repeat的fp32元素数(256B)，与kernel侧一致
constexpr int64_t MAX_ROW_ACC = 512;        // kernel侧vbRowAcc_/vbRowSum_元素数（bTile上限）
constexpr int64_t REDUCE_TMP_ROWS = 64;     // kernel侧vbReduceTmp_行数（行x64列）
constexpr int64_t MAX_UB_SEQ_BYTES = 65536; // seq_length本核分片UB上限，与kernel侧一致
// 辅助缓冲字节（与kernel侧InitBuffer逐项对账）：rowAcc(512*4)+rowSum(512*4)+reduceTmp(64*64*4)
constexpr int64_t AUX_BUF_BYTES = (2 * MAX_ROW_ACC + REDUCE_TMP_ROWS * B32_REPEAT_ELEMS) * FP32_BYTES;
constexpr int64_t MAX_UB_LENGTH = 2048;      // 单缓冲元素上限
constexpr int64_t MIN_UB_LENGTH = 16;        // 单缓冲最小元素数（过小无法承载最小tile）
constexpr int64_t DEFAULT_BUFFER_SPACE = -1; // matmul L1/L0缓冲由lib自动分配
constexpr int64_t REDUCE_N_LIMIT = 128;      // bias归约单核列数上限（启发式）
constexpr int64_t GRAD_SIDE_NUM = 2;         // 门梯度两侧：dGi(输入侧)/dGh(隐状态侧)
constexpr int64_t STAGING_QUEUE_NUM = 2;     // fp16 staging in/out两条暂存队列

// 属性索引（与proto/def定义序一致）
constexpr int64_t ATTR_DIRECTION = 0;
constexpr int64_t ATTR_CELL_DEPTH = 1;
constexpr int64_t ATTR_KEEP_PROB = 2;
constexpr int64_t ATTR_CELL_CLIP = 3;
constexpr int64_t ATTR_NUM_PROJ = 4;
constexpr int64_t ATTR_TIME_MAJOR = 5;
constexpr int64_t ATTR_GATE_ORDER = 6;
constexpr int64_t ATTR_RESET_AFTER = 7;

// 输入索引：x/wi/wh/att/y/init_h/h/dy/dh/update/update_att/reset/new/hidden_new/seq_length/mask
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

static ge::graphStatus GetMatmulTilings(gert::TilingContext* context, DynamicAUGRUGradTilingData* tiling, int64_t tSize,
                                        int64_t bSize, int64_t hSize, int64_t iSize, int64_t aicCoreNum)
{
    // cube路径统一fp32（fp16在kernel边界做Cast），matmul tiling恒按DT_FLOAT，
    // 使用padded维：K=3*HPad、dw_hidden的A列距=HPad、C行距=3*HPad
    auto mmDataType = matmul_tiling::DataType::DT_FLOAT;
    int64_t tb = tSize * bSize;
    int64_t hPad = CeilDiv(hSize, MM_DIM_ALIGN) * MM_DIM_ALIGN;
    int64_t threeHPad = GATE_NUM * hPad;
    // L1统一限制128KB：auto（-1）时mmlib静态构建产物在大M/N/K组合下会选出
    // 片上地址越界的分块参数（EZ9999 aicore 263，缺陷单已提交mmlib），限L1后
    // 真机验证安全，mmlib修复后可恢复auto
    constexpr int32_t MM_L1_SIZE = 128 * 1024;
    auto setCommon = [&](matmul_tiling::MultiCoreMatmulTiling& mm, int64_t m, int64_t n, int64_t k) {
        OP_CHECK_IF(mm.SetDim(aicCoreNum) == -1, OP_LOGE(context, "matmul SetDim fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetOrgShape(m, n, k) == -1, OP_LOGE(context, "matmul SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetShape(m, n, k) == -1, OP_LOGE(context, "matmul SetShape fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBufferSpace(MM_L1_SIZE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE) == -1,
                    OP_LOGE(context, "matmul SetBufferSpace fail."), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    };

    // Weight gradients reduce short, aligned K blocks and merge them with Kahan
    // summation. Zero-padded rows make every block full length; SetTail handles
    // only M/N. MM2 also needs an x copy when padding FP32 inputs.
    // Retain the existing traffic guard for large output matrices. Partial, sum
    // and correction are read and sum/correction written: 20 bytes per element.
    // Recurrent projections use a separate fixed block and explicit SetOrgShape
    // to preserve the full physical stride of both ND operands.
    constexpr int64_t MM_K_CHUNK = 48;
    constexpr int64_t MM_K_CHUNK_THRESHOLD = MM_K_CHUNK;
    constexpr int64_t MM_CHUNK_TRAFFIC_LIMIT = 32LL * 1024 * 1024 * 1024; // 32GB
    tiling->mmChunkK = 0;
    tiling->mmChunkMask = 0;
    int64_t dwInputK = tb;
    int64_t dwHiddenK = tb;
    if (tb > MM_K_CHUNK_THRESHOLD) {
        int64_t chunkP = CeilDiv(tb, MM_K_CHUNK);
        int64_t chunkLen = CeilDiv(CeilDiv(tb, chunkP), MM_DIM_ALIGN) * MM_DIM_ALIGN;
        int64_t chunks = CeilDiv(tb, chunkLen);
        if (chunks * iSize * threeHPad * 20 <= MM_CHUNK_TRAFFIC_LIMIT) {
            tiling->mmChunkMask |= MM_CHUNK_DW_INPUT;
            dwInputK = chunkLen;
        }
        if (chunks * hPad * threeHPad * 20 <= MM_CHUNK_TRAFFIC_LIMIT) {
            tiling->mmChunkMask |= MM_CHUNK_DW_HIDDEN;
            dwHiddenK = chunkLen;
        }
        if (tiling->mmChunkMask != 0) {
            tiling->mmChunkK = chunkLen;
        }
    }

    // MM1: dh = dgate_h[t] @ w_hidden^T, M=B, N=HPad, K=3*HPad（B转置，N维尾列为pad列恒0）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dgateMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dgateMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dgateMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, bSize, hPad, threeHPad) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "dgateMM common tiling fail."), return ge::GRAPH_FAILED);
        // Preserve the physical K stride while reducing one short K block per call.
        OP_CHECK_IF(mm.SetShape(bSize, hPad, MM_RECURRENT_CHUNK) == -1, OP_LOGE(context, "dgateMM chunk shape fail."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dgateMMParam) == -1, OP_LOGE(context, "dgateMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    // MM2: dw_input = x^T @ dgate_x, M=I, N=3*HPad, K=tb（A转置。mmlib可能选
    // baseK>K越界读A/B两侧，B=dGi按tbPad=Ceil(tb,16)行分配且pad行清零，垃圾×0=0无污染）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dwInputMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwInputMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwInputMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, iSize, threeHPad, dwInputK) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "dwInputMM common tiling fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dwInputMMParam) == -1, OP_LOGE(context, "dwInputMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    // MM3: dw_hidden = h_prev^T @ dgate_h, M=HPad, N=3*HPad, K=tb（A转置，M维尾行为pad行恒0）
    // 分块使能时tiling按K=块长生成，kernel按块循环并累加部分和
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dwHiddenMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwHiddenMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dwHiddenMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, hPad, threeHPad, dwHiddenK) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "dwHiddenMM common tiling fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.GetTiling(tiling->dwHiddenMMParam) == -1, OP_LOGE(context, "dwHiddenMM GetTiling fail."),
                    return ge::GRAPH_FAILED);
    }
    // MM4: dx = dgate_x @ w_input^T, M=tb, N=I, K=3*HPad（B转置，K维尾列为pad列恒0）
    {
        matmul_tiling::MultiCoreMatmulTiling mm;
        OP_CHECK_IF(mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dxMM SetAType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true) == -1,
                    OP_LOGE(context, "dxMM SetBType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType) == -1,
                    OP_LOGE(context, "dxMM SetCType fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(setCommon(mm, tb, iSize, threeHPad) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "dxMM common tiling fail."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(mm.SetShape(tb, iSize, std::min(hPad, MM_RECURRENT_CHUNK)) == -1,
                    OP_LOGE(context, "dxMM chunk shape fail."), return ge::GRAPH_FAILED);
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
    auto hShapePtr = context->GetInputShape(IDX_H);
    OP_CHECK_NULL_WITH_CONTEXT(context, hShapePtr);
    auto wHiddenShapePtr = context->GetInputShape(IDX_WH);
    OP_CHECK_NULL_WITH_CONTEXT(context, wHiddenShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const gert::Shape& hShape = hShapePtr->GetStorageShape();
    const gert::Shape& wHiddenShape = wHiddenShapePtr->GetStorageShape();

    OP_CHECK_IF(xShape.GetDimNum() != 3,
                OP_LOGE(context, "The dim num of x should be 3, but %zu was obtained.", xShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(hShape.GetDimNum() != 3,
                OP_LOGE(context, "The dim num of h should be 3, but %zu was obtained.", hShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    int64_t tSize = xShape.GetDim(0);
    int64_t bSize = xShape.GetDim(1);
    int64_t iSize = xShape.GetDim(2);
    int64_t hSize = hShape.GetDim(2);
    OP_CHECK_IF(tSize <= 0 || bSize <= 0 || iSize <= 0 || hSize <= 0,
                OP_LOGE(context, "T/B/I/H should be positive, but T=%lld, B=%lld, I=%lld, H=%lld were obtained.", tSize,
                        bSize, iSize, hSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        wHiddenShape.GetDimNum() != 2 || wHiddenShape.GetDim(0) != hSize || wHiddenShape.GetDim(1) != GATE_NUM * hSize,
        OP_LOGE(context, "The shape of weight_hidden should be [%lld, %lld].", hSize, GATE_NUM * hSize),
        return ge::GRAPH_FAILED);
    // 与InferShape一致的全量输入shape校验：binary复用模式（GE按显式输出desc跳过
    // InferShape）与动态Shape图（-1声明推导）下，tiling是算子侧最后一道防线
    OP_CHECK_IF(hShape.GetDim(0) != tSize || hShape.GetDim(1) != bSize,
                OP_LOGE(context, "The shape of h should be [%lld, %lld, %lld].", tSize, bSize, hSize),
                return ge::GRAPH_FAILED);
    auto wInputShapePtr = context->GetInputShape(IDX_WI);
    OP_CHECK_NULL_WITH_CONTEXT(context, wInputShapePtr);
    const gert::Shape& wInputShape = wInputShapePtr->GetStorageShape();
    OP_CHECK_IF(
        wInputShape.GetDimNum() != 2 || wInputShape.GetDim(0) != iSize || wInputShape.GetDim(1) != GATE_NUM * hSize,
        OP_LOGE(context, "The shape of weight_input should be [%lld, %lld].", iSize, GATE_NUM * hSize),
        return ge::GRAPH_FAILED);
    auto checkBhShape = [&](int64_t idx, const char* name) -> ge::graphStatus {
        auto shapePtr = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
        const gert::Shape& s = shapePtr->GetStorageShape();
        OP_CHECK_IF(s.GetDimNum() != 2 || s.GetDim(0) != bSize || s.GetDim(1) != hSize,
                    OP_LOGE(context, "The shape of %s should be [%lld, %lld].", name, bSize, hSize),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    };
    auto checkTbhShape = [&](int64_t idx, const char* name) -> ge::graphStatus {
        auto shapePtr = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
        const gert::Shape& s = shapePtr->GetStorageShape();
        OP_CHECK_IF(s.GetDimNum() != 3,
                    OP_LOGE(context, "The dim num of %s should be 3, but %zu was obtained.", name, s.GetDimNum()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(s.GetDim(0) != tSize || s.GetDim(1) != bSize || s.GetDim(2) != hSize,
                    OP_LOGE(context, "The shape of %s should be [%lld, %lld, %lld].", name, tSize, bSize, hSize),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    };
    static const int64_t bhInputs[] = {IDX_INIT_H, IDX_DH};
    static const char* bhNames[] = {"init_h", "dh"};
    for (size_t k = 0; k < sizeof(bhInputs) / sizeof(bhInputs[0]); k++) {
        OP_CHECK_IF(checkBhShape(bhInputs[k], bhNames[k]) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "The shape of %s is invalid.", bhNames[k]), return ge::GRAPH_FAILED);
    }
    static const int64_t tbhInputs[] = {IDX_ATT, IDX_Y, IDX_DY, IDX_UPDATE, IDX_UATT, IDX_RESET, IDX_NEW, IDX_HN};
    static const char* tbhNames[] = {"weight_att", "y", "dy", "update", "update_att", "reset", "new", "hidden_new"};
    for (size_t k = 0; k < sizeof(tbhInputs) / sizeof(tbhInputs[0]); k++) {
        OP_CHECK_IF(checkTbhShape(tbhInputs[k], tbhNames[k]) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "The shape of %s is invalid.", tbhNames[k]), return ge::GRAPH_FAILED);
    }

    auto inputDesc = context->GetInputDesc(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    // H任意：workspace按HPad=Ceil(H,MM_DIM_ALIGN)*MM_DIM_ALIGN padded布局，pad区恒0
    int64_t hPad = CeilDiv(hSize, MM_DIM_ALIGN) * MM_DIM_ALIGN;
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "invalid dtype of x"), return ge::GRAPH_FAILED);
    // 其余浮点输入需与x的dtype一致
    for (int64_t idx : {IDX_WI, IDX_WH, IDX_ATT, IDX_Y, IDX_INIT_H, IDX_H, IDX_DY, IDX_DH, IDX_UPDATE, IDX_UATT,
                        IDX_RESET, IDX_NEW, IDX_HN}) {
        auto desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dataType,
                    OP_LOGE(context, "The dtype of input(%lld) should be the same as x.", idx),
                    return ge::GRAPH_FAILED);
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* directionStr = attrs->GetStr(ATTR_DIRECTION);
    OP_CHECK_NULL_WITH_CONTEXT(context, directionStr);
    OP_CHECK_IF(strcmp(directionStr, "UNIDIRECTIONAL") != 0,
                OP_LOGE(context, "direction should be UNIDIRECTIONAL, but %s was obtained.", directionStr),
                return ge::GRAPH_FAILED);
    const char* gateOrderStr = attrs->GetStr(ATTR_GATE_ORDER);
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
    const int64_t* cellDepthPtr = attrs->GetAttrPointer<int64_t>(ATTR_CELL_DEPTH);
    OP_CHECK_NULL_WITH_CONTEXT(context, cellDepthPtr);
    OP_CHECK_IF(*cellDepthPtr != 1, OP_LOGE(context, "cell_depth should be 1, but %lld was obtained.", *cellDepthPtr),
                return ge::GRAPH_FAILED);
    const int64_t* numProjPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_PROJ);
    OP_CHECK_NULL_WITH_CONTEXT(context, numProjPtr);
    OP_CHECK_IF(*numProjPtr != 0, OP_LOGE(context, "num_proj should be 0, but %lld was obtained.", *numProjPtr),
                return ge::GRAPH_FAILED);
    const bool* timeMajorPtr = attrs->GetAttrPointer<bool>(ATTR_TIME_MAJOR);
    OP_CHECK_NULL_WITH_CONTEXT(context, timeMajorPtr);
    OP_CHECK_IF(*timeMajorPtr != true, OP_LOGE(context, "time_major should be true."), return ge::GRAPH_FAILED);
    // keep_prob/cell_clip承载dropout/clip语义但当前实现不生效（与遗留实现
    // dynamic_augru.py一致仅接受"关闭"取值），静默接受会产生错误数值，显式拒绝；
    // keep_prob=1.0为TF侧缺省，-1.0为proto缺省，均表示无dropout
    const float* keepProbPtr = attrs->GetAttrPointer<float>(ATTR_KEEP_PROB);
    OP_CHECK_NULL_WITH_CONTEXT(context, keepProbPtr);
    OP_CHECK_IF(*keepProbPtr != 1.0f && *keepProbPtr != -1.0f,
                OP_LOGE(context, "keep_prob should be 1.0 or -1.0 (dropout is not supported), but %f was obtained.",
                        *keepProbPtr),
                return ge::GRAPH_FAILED);
    const float* cellClipPtr = attrs->GetAttrPointer<float>(ATTR_CELL_CLIP);
    OP_CHECK_NULL_WITH_CONTEXT(context, cellClipPtr);
    OP_CHECK_IF(
        *cellClipPtr != -1.0f,
        OP_LOGE(context, "cell_clip should be -1.0 (clip is not supported), but %f was obtained.", *cellClipPtr),
        return ge::GRAPH_FAILED);
    // reset_after数学上硬编码为reset后语义（False走reset_before公式应得不同结果，
    // 静默接受会产生错误数值），显式拒绝
    const bool* resetAfterPtr = attrs->GetAttrPointer<bool>(ATTR_RESET_AFTER);
    OP_CHECK_NULL_WITH_CONTEXT(context, resetAfterPtr);
    OP_CHECK_IF(*resetAfterPtr != true, OP_LOGE(context, "reset_after should be true."), return ge::GRAPH_FAILED);

    // seq_length可选输入：非空（dimNum>0）时使能在线掩码生成
    int64_t isSeqLength = 0;
    auto seqLenShapePtr = context->GetOptionalInputShape(IDX_SEQ_LEN);
    auto seqLenDescPtr = context->GetOptionalInputDesc(IDX_SEQ_LEN);
    if (seqLenShapePtr != nullptr && seqLenDescPtr != nullptr && seqLenShapePtr->GetStorageShape().GetDimNum() != 0) {
        OP_CHECK_IF(
            seqLenShapePtr->GetStorageShape().GetDimNum() != 1 || seqLenShapePtr->GetStorageShape().GetDim(0) != bSize,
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

    // 向量分块：15个fp32向量缓冲（VF操作数9+结果6）
    int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    OP_CHECK_IF(ubBudget <= static_cast<int64_t>(FP32_ALIGN * NUM_VEC_BUFFERS * FP32_BYTES),
                OP_LOGE(context, "ub size is too small."), return ge::GRAPH_FAILED);
    int64_t ubLength = std::min(MAX_UB_LENGTH, ubBudget / (NUM_VEC_BUFFERS * FP32_BYTES));
    // 向下对齐到一个向量repeat宽度（B32_REPEAT_ELEMS个fp32元素）：fp16暂存区起始
    // 地址32B对齐 + VF全宽装载块上取整
    ubLength = FloorDiv(ubLength, B32_REPEAT_ELEMS) * B32_REPEAT_ELEMS;
    OP_CHECK_IF(ubLength < MIN_UB_LENGTH, OP_LOGE(context, "ub size is too small."), return ge::GRAPH_FAILED);
    int64_t hAligned = CeilDiv(hSize, FP32_ALIGN) * FP32_ALIGN;
    int64_t bTile = 1;
    int64_t hTile = 0;
    if (hAligned <= ubLength) {
        hTile = hAligned;
        // bTile上限受kernel侧rowAcc/rowSum（固定MAX_ROW_ACC元素）与单缓冲容量
        // （每操作数缓冲装[bTile, hAligned]）双重约束
        int64_t maxRows = std::min(ubLength / hAligned, MAX_ROW_ACC);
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
    // 单tile流水：fp32且每核batch行数装满单bTile、H装满单hTile时启用
    // （fp16的staging预取真机数据错乱暂不使能；多tile循环与预取缓冲生命周期冲突）
    tiling->enablePipeline = (dataType == ge::DT_FLOAT) && (bTile >= CeilDiv(bSize, aicCoreNum)) && (hTile >= hSize) &&
                             (GATE_NUM * hPad == MM_RECURRENT_CHUNK);
    // db归约内联：UB余量装得下两个[3HPad]fp32累加器时启用；大H放不下则退回收尾
    // 全量重读路径。预算与kernel侧InitBuffer逐项对账：15个向量缓冲 + rowAcc/
    // rowSum/reduceTmp辅助缓冲（AUX_BUF_BYTES） + fp16暂存队列 + seq_length UB分片
    // （曾试ubLength收缩换累加器容量：向量tile翻倍的损失实测大于bias重读节省，弃用）
    int64_t dbInlineBytes = GRAD_SIDE_NUM * GATE_NUM * hPad * FP32_BYTES;
    int64_t dbRemainBytes = ubBudget - NUM_VEC_BUFFERS * ubLength * FP32_BYTES - AUX_BUF_BYTES;
    if (dataType == ge::DT_FLOAT16) {
        dbRemainBytes -= STAGING_QUEUE_NUM * ubLength * static_cast<int64_t>(sizeof(uint16_t));
    }
    if (isSeqLength == 1) {
        // kernel侧LoadSeqToUb的seq_length分片：Ceil(bPerCore,8)*8个int32；
        // 分片超限（>MAX_UB_SEQ_BYTES）时kernel回退GM直读，不占UB
        int64_t bPerCore = CeilDiv(bSize, aicCoreNum);
        int64_t seqUbBytes = CeilDiv(bPerCore, FP32_ALIGN) * FP32_ALIGN * static_cast<int64_t>(sizeof(int32_t));
        if (seqUbBytes <= MAX_UB_SEQ_BYTES) {
            dbRemainBytes -= seqUbBytes;
        }
    }
    tiling->enableDbInline = (dbRemainBytes >= dbInlineBytes) ? 1 : 0;

    // bias归约切分：对[TS, 3H]沿TS求和得[3H]，按列切核（列块由kernel按
    // blockIdx跨核循环覆盖全部列，无需单独记录核数）。列块宽度不叠加perCore：
    // 收尾归约内部按ubLength二次切列，块宽过大时maxRows=ubLength/块宽退化
    // 为逐行搬+加（大H实测慢数倍）
    int64_t threeH = GATE_NUM * hSize;
    int64_t baseReduceN = CeilDiv(CeilDiv(threeH, aicCoreNum), FP32_ALIGN) * FP32_ALIGN;
    baseReduceN = std::min(baseReduceN, REDUCE_N_LIMIT);
    tiling->singleCoreReduceN = baseReduceN;

    // workspace(fp32, padded布局，与kernel侧Init的分区严格一致)：dGh/dGi[tbPad,3HPad]
    // hPrev[tbPad,HPad] dhPrevWs[B,HPad] dhFromH[B,H]
    // + (fp16/padH)权重padded副本 + (fp16)xFp32 + 输出padded中转区
    // （fp32对齐模式wInput/x/dwInput/dx直接别名原始张量不占workspace；
    //   padded分区行距/行数必须按HPad计，按紧凑3H/H计会导致workspace不足）
    // K分块时tbPad按块长整除对齐（无K尾块，余量行为清零0贡献），x需padded副本
    int64_t tb = tSize * bSize;
    bool needPad = (hPad != hSize);
    bool needCast = (dataType == ge::DT_FLOAT16);
    bool mmChunkOn = (tiling->mmChunkMask & (MM_CHUNK_DW_INPUT | MM_CHUNK_DW_HIDDEN)) != 0;
    int64_t tbPad = CeilDiv(tb, MM_DIM_ALIGN) * MM_DIM_ALIGN;
    if (mmChunkOn) {
        tbPad = CeilDiv(tb, tiling->mmChunkK) * tiling->mmChunkK;
    }
    int64_t threeHPad = GATE_NUM * hPad;
    int64_t userWsFloats = GRAD_SIDE_NUM * tbPad * threeHPad + tbPad * hPad + bSize * hPad + bSize * hSize;
    // 权重副本[wHidden: HPad行,3HPad]/[wInput: I行,3HPad]：fp16（cast）或
    // H非对齐（行距3H!=3HPad）时需要
    if (needCast || needPad) {
        userWsFloats += hPad * threeHPad + iSize * threeHPad;
    }
    if (needCast) {
        // fp16：x/dw_input/dw_hidden/dx的fp32中转（x按tbPad行分配含清零pad行）
        userWsFloats += tbPad * iSize + iSize * threeHPad + hPad * threeHPad + tb * iSize;
    } else {
        if (needPad) {
            // fp32+H非对齐：dw_hidden/dw_input的C行距3HPad>3H需中转（dx行距=I可直写）
            userWsFloats += hPad * threeHPad + iSize * threeHPad;
        }
        if (tiling->mmChunkMask & MM_CHUNK_DW_INPUT) {
            // fp32+MM2分块：x的padded副本（不再别名输入，尾块K读到清零pad行）
            userWsFloats += tbPad * iSize;
        }
    }
    if (tiling->enableDbInline == 1) {
        // db内联partial表：dbPartialGi/Gh[blockDim,3H]
        userWsFloats += GRAD_SIDE_NUM * aicCoreNum * threeH;
    }
    // K分块部分和缓冲（与kernel侧Init分配严格同序）：dwInput[I,3HPad]/dwHidden[HPad,3HPad]
    if (tiling->mmChunkMask & MM_CHUNK_DW_INPUT) {
        userWsFloats += iSize * threeHPad;
    }
    if (tiling->mmChunkMask & MM_CHUNK_DW_HIDDEN) {
        userWsFloats += hPad * threeHPad;
    }
    int64_t correctionRows = 0;
    if (tiling->mmChunkMask & MM_CHUNK_DW_INPUT) {
        correctionRows = iSize;
    }
    if (tiling->mmChunkMask & MM_CHUNK_DW_HIDDEN) {
        correctionRows = std::max(correctionRows, hPad);
    }
    userWsFloats += correctionRows * threeHPad;
    // Recurrent and dx projections execute sequentially and share their scratch.
    userWsFloats += 2 * std::max(bSize * hPad, tb * iSize);
    int64_t userWsBytes = userWsFloats * FP32_BYTES;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(userWsBytes + static_cast<int64_t>(sysWorkspaceSize));

    OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Failed to set ScheduleMode!"),
                return ge::GRAPH_FAILED);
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
