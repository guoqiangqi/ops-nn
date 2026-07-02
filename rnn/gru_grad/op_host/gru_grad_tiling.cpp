/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gru_grad_tiling.h"
#include <iostream>
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"
#include "util/math_util.h"
#include "tiling/tiling_api.h"
#include "error_util.h"
#include "platform/platform_infos_def.h"

namespace optiling {

const int64_t GATES_NUM = 3;
const int64_t AIV_DOUBLE = 2;
const int64_t FP32_BYTES = 4;
const int64_t GM2L1_CHECK = 65535;
const int64_t INPUT_NUM = 12;
const int64_t OUTPUT_NUM = 6;
const int64_t OPT_INPUT_BATCH_SIZES = 11;
const int64_t INPUT_DIM_NUM = 3;
const int64_t DEFAULT_UB_RESERVE_SIZE = 1024;
const int64_t BLOCK_BYTES = 32;
const int64_t DEFAULT_ALIGNED_FP16 = 16;
const int64_t DEFAULT_ALIGNED_FP32 = 8;
const int64_t DEFAULT_BUFFER_SPACE = -1;
const int64_t DEFAULT_SPLIT_FACTOR = 4;
const int64_t DEFAULT_REDUCE_N_LIMIT = 128;
const int64_t DEFAULT_COPY_FACTOR_FP32 = 4;
const int64_t DEFAULT_COPY_FACTOR_FP16 = 6;
const int64_t MM_GATE_KEY_FACTOR = 1000;
const int64_t MM_WEIGHT_KEY_FACTOR = 10;
const int64_t SMALL_FLAG_MULTIPLIER = 1000;
const int64_t SMALL_FLAG_MULTIPLIER_CONCAT = 100;

const int64_t INPUT_X = 0, INPUT_WI = 1, INPUT_WH = 2, INPUT_H0 = 3;
const int64_t INPUT_H = 4, INPUT_R = 5, INPUT_Z = 6, INPUT_N = 7, INPUT_HN = 8, INPUT_DY = 9, INPUT_DH = 10, INPUT_BS = 11;
const int64_t OUT_DX = 0, OUT_DHP = 1, OUT_DWI = 2, OUT_DWH = 3, OUT_DBI = 4, OUT_DBH = 5;
const int64_t T_IDX = 0, B_IDX = 1, S_IDX = 2;

const std::vector<std::string> SUPPORT_DIRECTION = {"UNIDIRECTIONAL"};


// tiling log uses std::cout / std::endl

// ==================== 虚函数 ====================

bool GruGradTiling::IsCapable() { return true; }

ge::graphStatus GruGradTiling::GetPlatformInfo()
{
    OP_LOGD(nodeName_, "GruGradTiling GetPlatformInfo.");
    compileInfo_ = static_cast<const GruGradCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo_);

    params_.sysAicCoreNum = static_cast<int64_t>(compileInfo_->aicCoreNum);
    params_.sysAivCoreNum = static_cast<int64_t>(compileInfo_->aivCoreNum);
    params_.ubSize = compileInfo_->ubSizePlatForm;

    auto dataType = context_->GetInputDesc(INPUT_X)->GetDataType();
    inputDSize_ = dataType == ge::DT_FLOAT ? FP32_BYTES : FP32_BYTES / AIV_DOUBLE;
    alignedPara_ = dataType == ge::DT_FLOAT ? DEFAULT_ALIGNED_FP32 : DEFAULT_ALIGNED_FP16;

    std::cout << "[GruGradTiling] ===== CompileInfo =====" << std::endl;
    std::cout << "[GruGradTiling] aicCoreNum=" << compileInfo_->aicCoreNum
         << ", aivCoreNum=" << compileInfo_->aivCoreNum
         << ", ubSize=" << compileInfo_->ubSizePlatForm
         << ", sysWs=" << compileInfo_->sysWorkspaceSize << std::endl;
    std::cout << "[GruGradTiling] inputDSize=" << inputDSize_ << ", alignedPara=" << alignedPara_ << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruGradTiling::GetShapeAttrsInfo()
{
    nodeName_ = context_->GetNodeName();
    auto xIn = context_->GetInputShape(INPUT_X);
    OP_CHECK_IF(xIn == nullptr, OP_LOGE(nodeName_, "x nullptr"), return ge::GRAPH_FAILED);
    auto xS = xIn->GetStorageShape();
    OP_CHECK_IF(xS.GetDimNum() != INPUT_DIM_NUM, OP_LOGE(nodeName_, "x must 3D"), return ge::GRAPH_FAILED);

    auto h0In = context_->GetInputShape(INPUT_H0);
    OP_CHECK_IF(h0In == nullptr, OP_LOGE(nodeName_, "h0 nullptr"), return ge::GRAPH_FAILED);
    auto h0S = h0In->GetStorageShape();

    auto wiIn = context_->GetInputShape(INPUT_WI);
    OP_CHECK_IF(wiIn == nullptr, OP_LOGE(nodeName_, "wi nullptr"), return ge::GRAPH_FAILED);
    auto wiS = wiIn->GetStorageShape();

    auto whIn = context_->GetInputShape(INPUT_WH);
    OP_CHECK_IF(whIn == nullptr, OP_LOGE(nodeName_, "wh nullptr"), return ge::GRAPH_FAILED);
    auto whS = whIn->GetStorageShape();

    params_.timeStep = xS.GetDim(T_IDX);
    params_.batch = xS.GetDim(B_IDX);
    params_.inputSize = xS.GetDim(S_IDX);
    params_.hiddenSize = h0S.GetDim(S_IDX);

    std::cout << "[GruGradTiling] ===== Input Shape =====" << std::endl;
    std::cout << "[GruGradTiling] x: [" << params_.timeStep << "," << params_.batch << "," << params_.inputSize << "]"
         << " wi: [" << wiS.GetDim(0) << "," << wiS.GetDim(1) << "]"
         << " wh: [" << whS.GetDim(0) << "," << whS.GetDim(1) << "]" << std::endl;
    std::cout << "[GruGradTiling] T=" << params_.timeStep << " B=" << params_.batch
         << " I=" << params_.inputSize << " H=" << params_.hiddenSize << std::endl;

    auto psh = [&](int i, const char* n, bool isOut) {
        auto s = isOut ? context_->GetOutputShape(i) : context_->GetInputShape(i);
        if (s) {
            auto sh = s->GetStorageShape();
            std::cout << "[GruGradTiling] " << (isOut ? "out" : "in ") << " " << n << ": [";
            for (size_t d = 0; d < sh.GetDimNum(); d++) { if (d) std::cout << ","; std::cout << sh.GetDim(d); }
            std::cout << "]" << std::endl;
        }
    };
    psh(INPUT_H, "h", false); psh(INPUT_R, "r", false); psh(INPUT_Z, "z", false);
    psh(INPUT_N, "n", false); psh(INPUT_HN, "hn", false); psh(INPUT_DY, "dy", false);
    psh(INPUT_DH, "dh", false);
    psh(OUT_DX, "dx", true); psh(OUT_DHP, "dhp", true);
    psh(OUT_DWI, "dwi", true); psh(OUT_DWH, "dwh", true);
    psh(OUT_DBI, "dbi", true); psh(OUT_DBH, "dbh", true);

    OP_TILING_CHECK(params_.inputSize<=0||params_.hiddenSize<=0||params_.timeStep<=0||params_.batch<=0,
        VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "shape<=0"), return ge::GRAPH_FAILED);

    auto bsS = context_->GetOptionalInputShape(INPUT_BS);
    auto bsD = context_->GetOptionalInputDesc(INPUT_BS);
    params_.isSeqLength = (bsD && bsS && bsS->GetStorageShape().GetDimNum() != 0) ? 1 : 0;
    std::cout << "[GruGradTiling] isSeqLength=" << params_.isSeqLength << std::endl;

    OP_TILING_CHECK(!CheckParamsShape(), VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "shape fail"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckParamsDtype(), VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dtype fail"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckAttr(), VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "attr fail"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruGradTiling::DoOpTiling()
{
    context_->SetScheduleMode(1);  // batch mode: 所有核同时启动

    // ===================== Vector Phase Tiling =====================
    // UB 分 12 份(峰值), 临时暂存 2KB, FP16 输入转 FP32 计算
    // 每份可容纳 elements_per_part 个 FP32 元素
    const int64_t UB_PARTS = 12;
    const int64_t UB_TEMP = 2048;  // 2KB 临时暂存

    // 1) 每份 UB 大小 (FP32 元素数)
    int64_t ubAvailable = params_.ubSize - UB_TEMP - DEFAULT_UB_RESERVE_SIZE;
    int64_t partBytes = ubAvailable / UB_PARTS;
    int64_t elementsPerPart = partBytes / FP32_BYTES;
    // 32B 对齐: FP32 每 8 个元素 = 32B
    elementsPerPart = (elementsPerPart / DEFAULT_ALIGNED_FP32) * DEFAULT_ALIGNED_FP32;

    // 2) D 对齐: hiddenSize 向上对齐到 8 (32B / 4B = 8 FP32 elements)
    int64_t D_aligned = (params_.hiddenSize + DEFAULT_ALIGNED_FP32 - 1) / DEFAULT_ALIGNED_FP32 * DEFAULT_ALIGNED_FP32;

    // 3) B 轴按核切分: 每核负责 B_per_core 行
    int64_t B_per_core = (params_.batch + params_.sysAivCoreNum - 1) / params_.sysAivCoreNum;

    // 4) 判断 D 是否需要切分, 计算 B_tile
    int64_t B_tile_max = elementsPerPart / D_aligned;
    int64_t B_tile = 0;
    int64_t B_tile_tail = 0;
    int64_t B_tile_cnt = 0;
    int64_t D_tile = 0;
    int64_t D_tile_tail = 0;
    int64_t D_tile_cnt = 0;
    int64_t needDSplit = 0;

    if (B_tile_max >= 1) {
        // D 不需要切分
        B_tile = B_tile_max < B_per_core ? B_tile_max : B_per_core;
        B_tile_cnt = (B_per_core + B_tile - 1) / B_tile;
        B_tile_tail = B_per_core - (B_tile_cnt - 1) * B_tile;
        D_tile = D_aligned;
        D_tile_cnt = 1;
        D_tile_tail = D_aligned;
        needDSplit = 0;
    } else {
        // D 需要切分: B_tile=1, D_tile 尽量大
        B_tile = 1;
        B_tile_cnt = B_per_core;  // 每核循环 B_per_core 次, 每次 1 行
        B_tile_tail = 1;
        D_tile = (elementsPerPart / DEFAULT_ALIGNED_FP32) * DEFAULT_ALIGNED_FP32;
        D_tile_cnt = (D_aligned + D_tile - 1) / D_tile;
        D_tile_tail = D_aligned - (D_tile_cnt - 1) * D_tile;
        needDSplit = 1;
    }

    std::cout << "[GruGradTiling] ===== Vector Tiling =====" << std::endl;
    std::cout << "[GruGradTiling] ubAvailable=" << ubAvailable
         << ", partBytes=" << partBytes
         << ", elementsPerPart=" << elementsPerPart << std::endl;
    std::cout << "[GruGradTiling] D_aligned=" << D_aligned
         << ", B_per_core=" << B_per_core
         << ", B_tile_max=" << B_tile_max
         << ", needDSplit=" << needDSplit << std::endl;
    std::cout << "[GruGradTiling] B_tile=" << B_tile
         << ", B_tile_cnt=" << B_tile_cnt
         << ", B_tile_tail=" << B_tile_tail << std::endl;
    std::cout << "[GruGradTiling] D_tile=" << D_tile
         << ", D_tile_cnt=" << D_tile_cnt
         << ", D_tile_tail=" << D_tile_tail << std::endl;

    // 写入 params (复用现有字段: singleCoreM=B_tile, singleCoreMTail=B_tile_tail,
    //              singleCoreN=D_tile, singleCoreNTail=D_tile_tail,
    //              baseN=elementsPerPart, mCnt=B_tile_cnt, nCnt=D_tile_cnt)
    params_.singleCoreM = B_tile;
    params_.singleCoreMTail = B_tile_tail;
    params_.singleCoreN = D_tile;
    params_.singleCoreNTail = D_tile_tail;
    params_.baseN = elementsPerPart;
    params_.baseM = 0;
    params_.mCnt = B_tile_cnt;
    params_.nCnt = D_tile_cnt;

    // ===================== 后续 matmul / reduce / split =====================
    GetMatmulTiling();
    ReduceBlockCalculate();
    SplitDxhBlockCalculate();
    ConcatXhBlockCalculate();

    // ===================== 对齐参数 =====================
    params_.inputSizeAligned = (params_.inputSize + alignedPara_ - 1) / alignedPara_ * alignedPara_;
    params_.hiddenSizeAligned = D_aligned;
    params_.oneLineAligned = params_.inputSizeAligned + params_.hiddenSizeAligned;

    // ===================== 设置 blockDim / tilingKey =====================
    SetTilingData();
    context_->SetBlockDim(params_.sysAicCoreNum);
    int64_t gF = params_.hiddenSize * GATES_NUM > GM2L1_CHECK ? MM_GATE_KEY_FACTOR : 0;
    int64_t wF = params_.timeStep * params_.batch > GM2L1_CHECK ? MM_WEIGHT_KEY_FACTOR : 0;
    tilingKey_ += gF + wF;
    context_->SetTilingKey(tilingKey_);
    std::cout << "[GruGradTiling] tilingKey=" << tilingKey_ << ", blockDim=" << params_.sysAicCoreNum << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruGradTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }
uint64_t GruGradTiling::GetTilingKey() const { return static_cast<uint64_t>(tilingKey_); }
ge::graphStatus GruGradTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus GruGradTiling::GetWorkspaceSize()
{
    // workspace 布局(FP32, 与 kernel InitGlobalBuffers 一一对应):
<<<<<<< HEAD
    //   R1 dGiAll [T*B, 3H]    : dwIhMM B + dxMM A
    //   R2 dghAll [TB, 3H]      : dgateMM A + dwHhMM B + db_hh src
    //   R3 dhp    [B, H]        : dgateMM C
=======
    //   R1 dGiAll [T*B, 3H]  : dwIhMM 的 B + dxMM 的 A
    //   R2 dgh    [B, 3H]     : dgateMM 的 A + dwHhMM 的 B
    //   R3 dhp    [B, H]      : dgateMM 的 C
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    int64_t TB = params_.timeStep * params_.batch;
    int64_t H = params_.hiddenSize;
    int64_t I = params_.inputSize;
    int64_t r1 = TB * GATES_NUM * H;               // dGiAll
<<<<<<< HEAD
    int64_t r2 = TB * GATES_NUM * H;                // dghAll (all time steps)
    int64_t r3 = TB * H;                            // hPrevAll (all time steps)
    int64_t r4 = TB * params_.inputSize;            // xRevAll (all time steps)
    int64_t r5 = params_.batch * H;                 // dhpStep
    int64_t ws1 = (r1 + r2 + r3 + r4 + r5) * FP32_BYTES;

    size_t *ws = context_->GetWorkspaceSizes(1);
    ws[0] = ws1 + compileInfo_->sysWorkspaceSize;
    std::cout << "[GruGradTiling] >>> NEW_SO_V2: r1=" << r1 << " r2=" << r2 << " r3=" << r3 << " r4=" << r4 << std::endl;
    std::cout << "[GruGradTiling] workspace=" << ws[0]
              << " (user=" << ws1 << ", sys=" << compileInfo_->sysWorkspaceSize << ")" << std::endl;
    std::cout << "[GruGradTiling]   dGiAll=" << r1
              << " dghAll=" << r2 << " hPrevAll=" << r3
              << " dhpStep=" << r4 << " (floats)" << std::endl;
=======
    int64_t r2 = params_.batch * GATES_NUM * H;     // dghStep
    int64_t r3 = params_.batch * H;                 // dhpStep
    int64_t ws1 = (r1 + r2 + r3) * FP32_BYTES;

    size_t *ws = context_->GetWorkspaceSizes(1);
    ws[0] = ws1 + compileInfo_->sysWorkspaceSize;
    std::cout << "[GruGradTiling] workspace=" << ws[0]
              << " (user=" << ws1 << ", sys=" << compileInfo_->sysWorkspaceSize << ")" << std::endl;
    std::cout << "[GruGradTiling]   dGiAll=" << r1
              << " dghStep=" << r2 << " dhpStep=" << r3 << " (floats)" << std::endl;
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    return ge::GRAPH_SUCCESS;
}

// ==================== 校验 ====================

bool GruGradTiling::CheckParamsDtype()
{
    std::vector<ge::DataType> sup = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto base = context_->GetInputDesc(INPUT_X)->GetDataType();
    for (int64_t i = 0; i < INPUT_NUM; i++) {
        if (i == OPT_INPUT_BATCH_SIZES && !params_.isSeqLength) continue;
        auto dt = context_->GetInputDesc(i)->GetDataType();
        if (std::find(sup.begin(), sup.end(), dt) == sup.end() || dt != base) return false;
    }
    for (int64_t i = 0; i < OUTPUT_NUM; i++) {
        auto dt = context_->GetOutputDesc(i)->GetDataType();
        if (std::find(sup.begin(), sup.end(), dt) == sup.end() || dt != base) return false;
    }
    return true;
}

bool GruGradTiling::ValidateInputShape(int idx, const std::vector<int64_t>& e)
{
    auto in = context_->GetInputShape(idx);
    if (!in) return false;
    auto s = in->GetStorageShape();
    if (s.GetDimNum() != (int64_t)e.size()) return false;
    for (size_t i = 0; i < e.size(); i++) if (e[i] != s.GetDim(i)) return false;
    return true;
}

bool GruGradTiling::ValidateOutputShape(int idx, const std::vector<int64_t>& e)
{
    auto out = context_->GetOutputShape(idx);
    if (!out) return false;
    auto s = out->GetStorageShape();
    if (s.GetDimNum() != (int64_t)e.size()) return false;
    for (size_t i = 0; i < e.size(); i++) if (e[i] != s.GetDim(i)) return false;
    return true;
}

bool GruGradTiling::CheckParamsShape()
{
    std::vector<int64_t> inD = {params_.timeStep, params_.batch, params_.inputSize};
    std::vector<int64_t> ihD = {1, params_.batch, params_.hiddenSize};
    std::vector<int64_t> hidD = {params_.timeStep, params_.batch, params_.hiddenSize};
    std::vector<int64_t> wiD = {params_.inputSize, GATES_NUM * params_.hiddenSize};
    std::vector<int64_t> whD = {params_.hiddenSize, GATES_NUM * params_.hiddenSize};

    std::cout << "[GruGradTiling] ===== CheckParamsShape =====" << std::endl;
    bool ret = true;
    auto ci = [&](int i, auto& e, const char* n) {
        bool ok = ValidateInputShape(i, e);
        std::cout << "[GruGradTiling]  in" << i << " " << n << " " << (ok ? "PASS" : "FAIL") << std::endl;
        return ok;
    };
    auto co = [&](int i, auto& e, const char* n) {
        bool ok = ValidateOutputShape(i, e);
        std::cout << "[GruGradTiling] out" << i << " " << n << " " << (ok ? "PASS" : "FAIL") << std::endl;
        return ok;
    };
    ret = ci(INPUT_WI, wiD, "w_input") && ret;
    ret = ci(INPUT_WH, whD, "w_hidden") && ret;
    ret = ci(INPUT_H0, ihD, "init_h") && ret;
    ret = ci(INPUT_H, hidD, "h") && ret;
    ret = ci(INPUT_R, hidD, "r") && ret;
    ret = ci(INPUT_Z, hidD, "z") && ret;
    ret = ci(INPUT_N, hidD, "n") && ret;
    ret = ci(INPUT_HN, hidD, "hn") && ret;
    ret = ci(INPUT_DY, hidD, "dy") && ret;
    ret = ci(INPUT_DH, ihD, "dh") && ret;
    ret = co(OUT_DX, inD, "dx") && ret;
    ret = co(OUT_DHP, ihD, "dh_prev") && ret;
    ret = co(OUT_DWI, wiD, "dw_input") && ret;
    ret = co(OUT_DWH, whD, "dw_hidden") && ret;
    ret = co(OUT_DBI, wiD, "db_input") && ret;
    ret = co(OUT_DBH, whD, "db_hidden") && ret;
    if (params_.isSeqLength) {
        std::vector<int64_t> bsD = {params_.timeStep};
        ret = ci(INPUT_BS, bsD, "batch_sz") && ret;
    }
    std::cout << "[GruGradTiling] CheckParamsShape " << (ret ? "ALL PASSED" : "FAILED") << std::endl;
    return ret;
}

bool GruGradTiling::CheckAttr()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* dir = attrs->GetAttrPointer<char>(0);
    OP_CHECK_IF(std::find(SUPPORT_DIRECTION.begin(), SUPPORT_DIRECTION.end(), dir) == SUPPORT_DIRECTION.end(),
        OP_LOGE(nodeName_, "direction not supported"), return false);
    params_.direction = 0;
    return true;
}

// ==================== 计算 ====================

void GruGradTiling::GetMatmulTiling()
{
    params_.usedCoreNum = context_->GetPlatformInfo()->GetCoreNum() * AIV_DOUBLE;

    // 从输入推导 matmul 数据类型，与 gru 前向一致
    auto geDataType = context_->GetInputDesc(INPUT_X)->GetDataType();
    auto mmDataType = static_cast<matmul_tiling::DataType>(geDataType);

    // ========== MM1: dgateMM — 计算 grad_h_prev = d_gh × w_hh ==========
    // 对应 gru.py:41  torch.matmul(d_gh, w_hh)
    // A: d_gh      [B, 3H]
    // B: w_hh      [3H, H]
    // C: grad_h_prev [B, H]
    {
        matmul_tiling::MultiCoreMatmulTiling dgateMM;
        auto ret = dgateMM.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetAType fail."), return);
<<<<<<< HEAD
        ret = dgateMM.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true);
=======
        // B = w_hh_T [3H,H] pre-transposed in workspace, no transpose needed
        ret = dgateMM.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetBType fail."), return);
        ret = dgateMM.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetCType fail."), return);

        // bias 梯度通过 reduce 计算，matmul 不带 bias

        ret = dgateMM.SetDim(params_.sysAivCoreNum);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetDim fail."), return);
        // M=B, N=H, K=3H
        ret = dgateMM.SetOrgShape(params_.batch,
                                  params_.hiddenSize, params_.hiddenSize * GATES_NUM);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetOrgShape fail."), return);
        ret = dgateMM.SetShape(params_.batch,
                               params_.hiddenSize, params_.hiddenSize * GATES_NUM);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetShape fail."), return);
        ret = dgateMM.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM SetBufferSpace fail."), return);

        ret = dgateMM.GetTiling(tilingData_.dgateMMParam);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dgateMM GetTiling fail."), return);
    }

    // ========== MM2a: dwIhMM — dw_ih = x^T × d_gi  [I,T*B]×[T*B,3H]=[I,3H] ==========
    {
        matmul_tiling::MultiCoreMatmulTiling dwIhMM;
        auto ret = dwIhMM.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetAType fail."), return);
        ret = dwIhMM.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetBType fail."), return);
        ret = dwIhMM.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmul_tiling::DataType::DT_FLOAT);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetCType fail."), return);
        ret = dwIhMM.SetDim(params_.sysAivCoreNum);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetDim fail."), return);
        ret = dwIhMM.SetOrgShape(params_.inputSize, params_.hiddenSize * GATES_NUM,
<<<<<<< HEAD
                               params_.batch * params_.timeStep);  // M=I, N=3H, K=T*B
=======
                               params_.batch * params_.timeStep);
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetOrgShape fail."), return);
        ret = dwIhMM.SetShape(params_.inputSize, params_.hiddenSize * GATES_NUM,
                            params_.batch * params_.timeStep);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetShape fail."), return);
        ret = dwIhMM.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM SetBufferSpace fail."), return);
        ret = dwIhMM.GetTiling(tilingData_.dwIhMMParam);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwIhMM GetTiling fail."), return);
<<<<<<< HEAD
        std::cout << "[GruGradTiling] dwIhMM from GetTiling: M=" << tilingData_.dwIhMMParam.get_M()
                  << " N=" << tilingData_.dwIhMMParam.get_N()
                  << " Ka=" << tilingData_.dwIhMMParam.get_Ka()
                  << " Kb=" << tilingData_.dwIhMMParam.get_Kb()
                  << " sM=" << tilingData_.dwIhMMParam.get_singleCoreM()
                  << " sN=" << tilingData_.dwIhMMParam.get_singleCoreN() << std::endl;
=======
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    }

    // ========== MM2b: dwHhMM — dw_hh = h^T × d_gh  [H,T*B]×[T*B,3H]=[H,3H] ==========
    {
        matmul_tiling::MultiCoreMatmulTiling dwHhMM;
<<<<<<< HEAD
        auto ret = dwHhMM.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true);
=======
        auto ret = dwHhMM.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);  // h pre-transposed
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetAType fail."), return);
        ret = dwHhMM.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetBType fail."), return);
        ret = dwHhMM.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmul_tiling::DataType::DT_FLOAT);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetCType fail."), return);
        ret = dwHhMM.SetDim(params_.sysAivCoreNum);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetDim fail."), return);
<<<<<<< HEAD
        ret = dwHhMM.SetOrgShape(params_.hiddenSize * GATES_NUM, params_.hiddenSize,
                               params_.batch * params_.timeStep);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetOrgShape fail."), return);
        ret = dwHhMM.SetShape(params_.hiddenSize * GATES_NUM, params_.hiddenSize,
=======
        ret = dwHhMM.SetOrgShape(params_.hiddenSize, params_.hiddenSize * GATES_NUM,
                               params_.batch * params_.timeStep);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetOrgShape fail."), return);
        ret = dwHhMM.SetShape(params_.hiddenSize, params_.hiddenSize * GATES_NUM,
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
                            params_.batch * params_.timeStep);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetShape fail."), return);
        ret = dwHhMM.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM SetBufferSpace fail."), return);
        ret = dwHhMM.GetTiling(tilingData_.dwHhMMParam);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dwHhMM GetTiling fail."), return);
    }

    // ========== MM3: dxMM — dx = d_gi × w_input^T (gru.py:89) ==========
    // A: d_gi_all [T*B, 3H]   不转置
    // B: w_input  [I, 3H]     转置 -> [3H, I]
    // C: dx       [T*B, I]    直接写回 dx 输出
    {
        matmul_tiling::MultiCoreMatmulTiling dxMM;
        auto ret = dxMM.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetAType fail."), return);
<<<<<<< HEAD
        ret = dxMM.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true);
=======
        ret = dxMM.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);  // w_ih pre-transposed
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetBType fail."), return);
        ret = dxMM.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmul_tiling::DataType::DT_FLOAT);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetCType fail."), return);

        ret = dxMM.SetDim(params_.sysAivCoreNum);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetDim fail."), return);
        // M=T*B, N=I, K=3H
        ret = dxMM.SetOrgShape(params_.batch * params_.timeStep,
                               params_.inputSize, params_.hiddenSize * GATES_NUM);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetOrgShape fail."), return);
        ret = dxMM.SetShape(params_.batch * params_.timeStep,
                            params_.inputSize, params_.hiddenSize * GATES_NUM);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetShape fail."), return);
        ret = dxMM.SetBufferSpace(DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE, DEFAULT_BUFFER_SPACE);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM SetBufferSpace fail."), return);

        ret = dxMM.GetTiling(tilingData_.dxMMParam);
        OP_TILING_CHECK(ret == -1,
            VECTOR_INNER_ERR_REPORT_TILIING(nodeName_, "dxMM GetTiling fail."), return);
<<<<<<< HEAD
        std::cout << "[GruGradTiling] dxMM from GetTiling: M=" << tilingData_.dxMMParam.get_M()
                  << " N=" << tilingData_.dxMMParam.get_N()
                  << " Ka=" << tilingData_.dxMMParam.get_Ka()
                  << " Kb=" << tilingData_.dxMMParam.get_Kb()
                  << " sM=" << tilingData_.dxMMParam.get_singleCoreM()
                  << " sN=" << tilingData_.dxMMParam.get_singleCoreN() << std::endl;
=======
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    }

    std::cout << "[GruGradTiling] ===== Matmul Tiling =====" << std::endl;
    std::cout << "[GruGradTiling] usedCoreNum=" << params_.usedCoreNum
              << ", mmDataType=" << (inputDSize_ == FP32_BYTES ? "FP32" : "FP16") << std::endl;
    std::cout << "[GruGradTiling] dgateMM: M=" << params_.batch
              << " N=" << params_.hiddenSize
              << " K=" << (params_.hiddenSize * GATES_NUM) << std::endl;
    std::cout << "[GruGradTiling] dwMM(A^T): M=" << (params_.hiddenSize * GATES_NUM)
              << " N=" << (params_.hiddenSize + params_.inputSize)
              << " K=" << (params_.batch * params_.timeStep) << std::endl;
    std::cout << "[GruGradTiling] dxMM(B^T): M=" << (params_.batch * params_.timeStep)
              << " N=" << params_.inputSize
              << " K=" << (params_.hiddenSize * GATES_NUM) << std::endl;
}

void GruGradTiling::VectorBlockCalculate()
{
    // 已在 DoOpTiling 中完成 vector tiling 计算, 此处为空
}

void GruGradTiling::ReduceBlockCalculate()
{
    params_.baseReduceN = Ops::Base::CeilDiv(
        Ops::Base::CeilDiv(params_.hiddenSize * GATES_NUM, params_.sysAivCoreNum), alignedPara_) * alignedPara_;
    params_.baseReduceN = params_.baseReduceN > DEFAULT_REDUCE_N_LIMIT ? DEFAULT_REDUCE_N_LIMIT : params_.baseReduceN;
    params_.maxReduceNumOnce = (params_.ubSize - DEFAULT_UB_RESERVE_SIZE) / FP32_BYTES / params_.baseReduceN;
    params_.reduceBlockSize = params_.timeStep * params_.batch;
    int64_t bn = Ops::Base::CeilDiv(params_.hiddenSize * GATES_NUM, params_.baseReduceN);
    params_.nReduceCnt = params_.sysAivCoreNum < bn ? params_.sysAivCoreNum : bn;
    int64_t pc = Ops::Base::CeilDiv(bn, params_.nReduceCnt);
    params_.nReduceCnt = Ops::Base::CeilDiv(bn, pc);
    params_.singleCoreReduceN = pc * params_.baseReduceN;
    params_.singleCoreReduceNTail = params_.hiddenSize * GATES_NUM - (params_.nReduceCnt - 1) * params_.singleCoreReduceN;
    std::cout << "[GruGradTiling] Red: baseN=" << params_.baseReduceN << " nCnt=" << params_.nReduceCnt
         << " maxOnce=" << params_.maxReduceNumOnce << " blkSize=" << params_.reduceBlockSize << std::endl;
}

CutBatchTilingParam GruGradTiling::CalculateCutBatchTilingParam(int64_t ub, int64_t al, int64_t act, int64_t ml, int64_t b)
{
    CutBatchTilingParam r;
    r.copyMLines = ub > al ? ub / al : 1;
    r.copyMLines = r.copyMLines < ml ? r.copyMLines : ml;
    r.taskNum = Ops::Base::CeilDiv(b, r.copyMLines);
    r.copyMLinesTail = b - (r.taskNum - 1) * r.copyMLines;
    r.copyNLength = Ops::Base::CeilAlign(Ops::Base::CeilDiv(ub, r.copyMLines), al);
    r.nLoop = Ops::Base::CeilDiv(act, r.copyNLength);
    r.copyNLengthTail = act - (r.nLoop - 1) * r.copyNLength;
    r.splitTaskPerCore = r.taskNum / params_.sysAivCoreNum;
    r.splitPreCore = r.taskNum % params_.sysAivCoreNum;
    return r;
}

void GruGradTiling::SplitDxhBlockCalculate()
{
    int64_t f = DEFAULT_SPLIT_FACTOR;
    int64_t ub = Ops::Base::CeilAlign((params_.ubSize - DEFAULT_UB_RESERVE_SIZE) / f, alignedPara_);
    params_.inputSizeAligned = Ops::Base::CeilAlign(params_.inputSize, alignedPara_);
    params_.hiddenSizeAligned = Ops::Base::CeilAlign(params_.hiddenSize, alignedPara_);
    params_.oneLineAligned = params_.inputSizeAligned + params_.hiddenSizeAligned;
    int64_t sf = ub <= params_.oneLineAligned ? 1 : 0;
    tilingKey_ += sf * SMALL_FLAG_MULTIPLIER;
    int64_t ml = Ops::Base::CeilDiv(params_.batch, params_.sysAivCoreNum);
    std::cout << "[GruGradTiling] SplitDxh: ub=" << ub << " oneLine=" << params_.oneLineAligned << " small=" << sf << std::endl;
    if (ub > params_.oneLineAligned && params_.isSeqLength == 0) {
        dxhInputParam_ = dxhHiddenParam_ = CalculateCutBatchTilingParam(ub, params_.oneLineAligned,
            params_.inputSize + params_.hiddenSize, ml, params_.batch);
    } else if (params_.isSeqLength == 0) {
        f = inputDSize_ == FP32_BYTES ? DEFAULT_COPY_FACTOR_FP32 : DEFAULT_COPY_FACTOR_FP16;
        ub = Ops::Base::CeilAlign((params_.ubSize - DEFAULT_UB_RESERVE_SIZE) / f, alignedPara_);
        dxhInputParam_ = CalculateCutBatchTilingParam(ub, params_.inputSizeAligned, params_.inputSize, ml, params_.batch);
        dxhHiddenParam_ = CalculateCutBatchTilingParam(ub, params_.hiddenSizeAligned, params_.hiddenSize, ml, params_.batch);
    }
}

void GruGradTiling::ConcatXhBlockCalculate()
{
    int64_t f = inputDSize_ == FP32_BYTES ? DEFAULT_COPY_FACTOR_FP32 : DEFAULT_COPY_FACTOR_FP16;
    int64_t ub = Ops::Base::CeilDiv((params_.ubSize - DEFAULT_UB_RESERVE_SIZE) / f, alignedPara_) * alignedPara_;
    int64_t sf = ub <= params_.oneLineAligned ? 1 : 0;
    tilingKey_ += sf * SMALL_FLAG_MULTIPLIER_CONCAT;
    int64_t ml = Ops::Base::CeilDiv(params_.batch, params_.sysAivCoreNum);
    std::cout << "[GruGradTiling] ConcatXh: ub=" << ub << " small=" << sf << std::endl;
    if (ub > params_.oneLineAligned) {
        xhInputParam_ = xhHiddenParam_ = CalculateCutBatchTilingParam(ub, params_.oneLineAligned,
            params_.inputSize + params_.hiddenSize, ml, params_.batch);
    } else {
        xhHiddenParam_ = CalculateCutBatchTilingParam(ub, params_.hiddenSizeAligned, params_.hiddenSize, ml, params_.batch);
        int64_t mli = Ops::Base::CeilDiv(params_.batch * params_.timeStep, params_.sysAivCoreNum);
        xhInputParam_ = CalculateCutBatchTilingParam(ub, params_.inputSizeAligned, params_.inputSize, mli, params_.batch * params_.timeStep);
    }
}

void GruGradTiling::SetTilingData()
{
    tilingData_.set_ubSize(params_.ubSize);
    tilingData_.set_timeStep(params_.timeStep);
    tilingData_.set_batch(params_.batch);
    tilingData_.set_inputSize(params_.inputSize);
    tilingData_.set_hiddenSize(params_.hiddenSize);
    tilingData_.set_isBias(params_.isBias);
    tilingData_.set_isSeqLength(params_.isSeqLength);
    tilingData_.set_singleCoreM(params_.singleCoreM);
    tilingData_.set_singleCoreMTail(params_.singleCoreMTail);
    tilingData_.set_singleCoreN(params_.singleCoreN);
    tilingData_.set_singleCoreNTail(params_.singleCoreNTail);
    tilingData_.set_mCnt(params_.mCnt);
    tilingData_.set_nCnt(params_.nCnt);
    tilingData_.set_baseM(params_.baseM);
    tilingData_.set_baseN(params_.baseN);
    tilingData_.set_singleCoreReduceN(params_.singleCoreReduceN);
    tilingData_.set_singleCoreReduceNTail(params_.singleCoreReduceNTail);
    tilingData_.set_baseReduceN(params_.baseReduceN);
    tilingData_.set_nReduceCnt(params_.nReduceCnt);
    tilingData_.set_maxReduceNumOnce(params_.maxReduceNumOnce);
    tilingData_.set_reduceBlockSize(params_.reduceBlockSize);
    tilingData_.set_direction(params_.direction);
    tilingData_.set_inputSizeAligned(params_.inputSizeAligned);
    tilingData_.set_hiddenSizeAligned(params_.hiddenSizeAligned);
    tilingData_.set_oneLineAligned(params_.oneLineAligned);

    auto setCB = [&](CutBatchTiling& t, CutBatchTilingParam& p) {
        t.set_taskNum(p.taskNum); t.set_copyMLines(p.copyMLines); t.set_copyMLinesTail(p.copyMLinesTail);
        t.set_nLoop(p.nLoop); t.set_copyNLength(p.copyNLength); t.set_copyNLengthTail(p.copyNLengthTail);
        t.set_splitTaskPerCore(p.splitTaskPerCore); t.set_splitPreCore(p.splitPreCore);
    };
    setCB(tilingData_.dxhInputTiling, dxhInputParam_);
    setCB(tilingData_.dxhHiddenTiling, dxhHiddenParam_);
    setCB(tilingData_.xhInputTiling, xhInputParam_);
    setCB(tilingData_.xhHiddenTiling, xhHiddenParam_);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    std::cout << "[GruGradTiling] ===== Tiling Summary =====" << std::endl;
    std::cout << "[GruGradTiling] T=" << params_.timeStep << " B=" << params_.batch
         << " I=" << params_.inputSize << " H=" << params_.hiddenSize << " ub=" << params_.ubSize << std::endl;
    std::cout << "[GruGradTiling] vec: M=" << params_.singleCoreM << " N=" << params_.singleCoreN
         << " baseM=" << params_.baseM << " baseN=" << params_.baseN
         << " mCnt=" << params_.mCnt << " nCnt=" << params_.nCnt << std::endl;
    std::cout << "[GruGradTiling] red: baseN=" << params_.baseReduceN << " nCnt=" << params_.nReduceCnt
         << " maxOnce=" << params_.maxReduceNumOnce << " blkSize=" << params_.reduceBlockSize << std::endl;
    std::cout << "[GruGradTiling] align: I=" << params_.inputSizeAligned
         << " H=" << params_.hiddenSizeAligned << " oneLine=" << params_.oneLineAligned << std::endl;
    std::cout << "[GruGradTiling] ================================" << std::endl;
}

// ==================== 注册 ====================

static ge::graphStatus TilingFunc4GruGrad(gert::TilingContext* ctx)
{
    GruGradTiling obj(ctx);
    auto ret = obj.DoTiling();
    if (ret != ge::GRAPH_SUCCESS) { OP_LOGE(ctx->GetNodeName(), "GruGradTiling failed!"); return ge::GRAPH_FAILED; }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForGruGrad(gert::TilingParseContext *context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepareForGruGrad start.");
    auto ci = context->GetCompiledInfo<GruGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, ci);
    fe::PlatFormInfos *pi = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, pi);
    auto plat = platform_ascendc::PlatformAscendC(pi);
    ci->aicCoreNum = plat.GetCoreNumAic();
    OP_CHECK_IF(ci->aicCoreNum <= 0, OP_LOGE(context->GetNodeName(), "aicCore<=0"), return ge::GRAPH_FAILED);
    ci->aivCoreNum = ci->aicCoreNum * AIV_DOUBLE;
    OP_CHECK_IF(ci->aivCoreNum <= 0, OP_LOGE(context->GetNodeName(), "aivCore<=0"), return ge::GRAPH_FAILED);
    uint64_t ub = 0;
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    ci->ubSizePlatForm = static_cast<int64_t>(ub);
    ci->sysWorkspaceSize = static_cast<int64_t>(plat.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GruGrad)
    .Tiling(TilingFunc4GruGrad)
    .TilingParse<GruGradCompileInfo>(TilingPrepareForGruGrad);

}  // namespace optiling
