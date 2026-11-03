/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file masked_fill_range_tiling.cpp
 * \brief MaskedFillRange 算子的 tiling 实现（AscendC 接入，kernel 为 PyPTO-Pro）
 *
 * 职责（对齐 pypto-pro-cann-delivery 的 host/kernel 分工）：
 *  1. 校验 x/start/end/value 的 dtype、shape、axis 合法性（E60000/E60001 对应语义）；
 *  2. 把 1D/2D/3D + axis 折叠成 kernel 的 [rows, cols] 行视图元数据：
 *     - 1D：rows=1, repeat=1
 *     - 2D：rows=N（ST-golden 语义：恒按最后一维填充），repeat=1
 *     - 3D axis 0/2：rows=N*C, repeat=C（batch n 的窗口覆盖其 C 行）
 *     - 3D axis 1：通道并集在 host 折叠为有序 run（后按行视图 rows=N*D,
 *       repeat=rows），start/end 重写为 [runNum, 1]；
 *  3. 填充 TilingData（rows/cols/rounds/batches/repeat），设置 blockDim 与
 *     TilingKey（GET_TPL_TILING_KEY(Dtype, Win)，不手工编码）。
 *
 * 注意：本文件显式 include PyPTO 生成的头文件。enable_pypto_kernel(masked_fill_range)
 * 在 configure 阶段生成 MaskedFillRangeTilingKey_tilingkey.h 与
 * MaskedFillRangeTiling_tiling.h（位于 build 目录 PYPTO_GEN_DIR），cmake 通过
 * pypto_include_tiling_gen() 注入 tiling 目标的 include 路径，host 与 kernel
 * 共享同一份 tiling 布局与 tiling-key 位分配。
 */

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
// PyPTO 生成头文件（顺序：tilingkey 在前，tiling 在后）
#include "MaskedFillRangeTilingKey_tilingkey.h"
#include "MaskedFillRangeTiling_tiling.h"

#include <algorithm>
#include <vector>

namespace optiling {
// TilingKey 的 Dtype/Win 取值，与 op_kernel/masked_fill_range.py 一致
constexpr uint64_t DTYPE_FP32 = 0;
constexpr uint64_t DTYPE_FP16 = 1;
constexpr uint64_t DTYPE_INT32 = 2;
constexpr uint64_t DTYPE_INT8 = 3;
constexpr uint64_t WIN_VECTOR_CMP = 1;  // 32-bit lane 向量比较域（Win=1）
constexpr uint64_t WIN_PREFIX_MASK = 0; // 数据 dtype 前缀掩码域（Win=0）
// Win=1 的常驻元数据单寄存器容量：64 条 int32 lane
constexpr int64_t META_SINGLE_REG_LANES = 64;
// kernel 常驻元数据 tile 的轮容量（_TILE_R）
constexpr int64_t MAX_ROUNDS = 128;
// 元素总数上限（契约 E60003）
constexpr int64_t MAX_NUMEL = (int64_t)1 << 30;
constexpr size_t MAX_DIMS = 3;
// 支持的数据类型（x/value/y 三者一致）
static const std::set<ge::DataType> SUPPORTED_DTYPES = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8};

struct MaskedFillRangeCompileInfo {};

// 向框架登记 tiling data 的布局与大小：字段与 PyPTO 生成的 MaskedFillRangeTiling 一一对应
BEGIN_TILING_DATA_DEF(MaskedFillRangeTilingData)
TILING_DATA_FIELD_DEF(int64_t, rows)
TILING_DATA_FIELD_DEF(int64_t, cols)
TILING_DATA_FIELD_DEF(int64_t, rounds)
TILING_DATA_FIELD_DEF(int64_t, batches)
TILING_DATA_FIELD_DEF(int64_t, repeat)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(MaskedFillRange, MaskedFillRangeTilingData)

/*!
 * \brief axis==1（3D 通道填充）的 host 折叠：
 * 每轮取全部 B 个区间的通道并集，拆成极大连续 run；run 顺序保持轮次序
 * （后轮覆盖前轮）。落盘进 kernel 输入的 start/end 为 [runNum, 1]。
 */
static ge::graphStatus FoldChannelRuns(const int32_t* startData, const int32_t* endData, int64_t num, int64_t b,
                                       int64_t channel, std::vector<int32_t>& runStart, std::vector<int32_t>& runEnd)
{
    std::vector<uint8_t> covered(static_cast<size_t>(channel), 0);
    for (int64_t i = 0; i < num; i++) {
        for (int64_t j = 0; j < b; j++) {
            int32_t s = startData[i * b + j];
            int32_t e = endData[i * b + j];
            if (s < 0) {
                s = 0;
            }
            if (e > channel) {
                e = static_cast<int32_t>(channel);
            }
            for (int32_t k = s; k < e; k++) {
                covered[static_cast<size_t>(k)] = 1;
            }
        }
    }
    // 注意：并集会跨轮混淆覆盖次序，因此按轮分别拆 run（保持后轮覆盖语义）
    runStart.clear();
    runEnd.clear();
    for (int64_t i = 0; i < num; i++) {
        std::vector<uint8_t> roundCovered(static_cast<size_t>(channel), 0);
        for (int64_t j = 0; j < b; j++) {
            int32_t s = startData[i * b + j];
            int32_t e = endData[i * b + j];
            if (s < 0) {
                s = 0;
            }
            if (e > channel) {
                e = static_cast<int32_t>(channel);
            }
            for (int32_t k = s; k < e; k++) {
                roundCovered[static_cast<size_t>(k)] = 1;
            }
        }
        int64_t idx = 0;
        while (idx < channel) {
            if (roundCovered[static_cast<size_t>(idx)] != 0) {
                int64_t j0 = idx;
                while (idx < channel && roundCovered[static_cast<size_t>(idx)] != 0) {
                    idx++;
                }
                runStart.push_back(static_cast<int32_t>(j0));
                runEnd.push_back(static_cast<int32_t>(idx));
            } else {
                idx++;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief MaskedFillRange 算子的 tiling 入口
 */
static ge::graphStatus MaskedFillRangeTilingFunc(gert::TilingContext* context)
{
    // 1、平台信息：可用 AI Vector 核数（kernel 为纯 vector 形态）
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    // 2、读取 axis 属性并归一化（负 axis 修复了老实现 abs(axis) 误杀 axis=-dim 的缺陷）
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* axisPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, axisPtr);
    int64_t axis = *axisPtr;

    // 3、x：dtype / 维数 / 元素上限
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    const auto& shapeX = inputX->GetStorageShape();
    const size_t dimNum = shapeX.GetDimNum();
    OP_CHECK_IF(dimNum < 1 || dimNum > MAX_DIMS,
                OP_LOGE(context, "MaskedFillRange: input dim = %zu, should be in [1, 3]", dimNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(shapeX.GetShapeSize() > MAX_NUMEL,
                OP_LOGE(context, "MaskedFillRange: numel %ld exceeds 2^30", shapeX.GetShapeSize()),
                return ge::GRAPH_FAILED);
    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    OP_CHECK_IF(SUPPORTED_DTYPES.count(xDtype) == 0, OP_LOGE(context, "MaskedFillRange: unsupported x dtype"),
                return ge::GRAPH_FAILED);
    if (axis < 0) {
        axis += static_cast<int64_t>(dimNum);
    }
    OP_CHECK_IF(axis < 0 || axis >= static_cast<int64_t>(dimNum),
                OP_LOGE(context, "MaskedFillRange: axis %ld out of range for dim %zu", axis, dimNum),
                return ge::GRAPH_FAILED);

    // 4、start/end：int32 同形 2D
    auto inputStart = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStart);
    const auto& shapeStart = inputStart->GetStorageShape();
    auto inputEnd = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputEnd);
    const auto& shapeEnd = inputEnd->GetStorageShape();
    OP_CHECK_IF(shapeStart.GetDimNum() != 2 || shapeEnd.GetDimNum() != 2 ||
                    shapeStart.GetDim(0) != shapeEnd.GetDim(0) || shapeStart.GetDim(1) != shapeEnd.GetDim(1),
                OP_LOGE(context, "MaskedFillRange: start/end must be same-shape 2D int32 tensors"),
                return ge::GRAPH_FAILED);
    auto startDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, startDesc);
    auto endDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, endDesc);
    OP_CHECK_IF(startDesc->GetDataType() != ge::DT_INT32 || endDesc->GetDataType() != ge::DT_INT32,
                OP_LOGE(context, "MaskedFillRange: start/end dtype must be int32"), return ge::GRAPH_FAILED);
    const int64_t num = shapeStart.GetDim(0);
    const int64_t b = shapeStart.GetDim(1);
    OP_CHECK_IF(num < 1 || b < 1, OP_LOGE(context, "MaskedFillRange: start/end shape invalid"), return ge::GRAPH_FAILED);

    // 5、value：与 x 同 dtype，长度等于 num
    auto inputValue = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputValue);
    const auto& shapeValue = inputValue->GetStorageShape();
    OP_CHECK_IF(shapeValue.GetShapeSize() != num,
                OP_LOGE(context, "MaskedFillRange: value length %ld should equal start.size(0) %ld",
                        shapeValue.GetShapeSize(), num),
                return ge::GRAPH_FAILED);
    auto valueDesc = context->GetInputDesc(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDesc);
    OP_CHECK_IF(valueDesc->GetDataType() != xDtype,
                OP_LOGE(context, "MaskedFillRange: value dtype must equal x dtype"), return ge::GRAPH_FAILED);

    // 6、折叠行视图元数据
    int64_t rows = 1;
    int64_t cols = 1;
    int64_t repeat = 1;
    int64_t batches = b;
    int64_t rounds = num;
    const bool isChannelFill = (dimNum == 3 && axis == 1);
    if (dimNum == 1) {
        rows = 1;
        cols = shapeX.GetDim(0);
        repeat = 1;
        batches = std::min(b, rows);
    } else if (dimNum == 2) {
        // ST-golden 语义：2D 恒按最后一维逐行填充（axis 不改变行为）
        rows = shapeX.GetDim(0);
        cols = shapeX.GetDim(1);
        repeat = 1;
        batches = std::min(b, rows);
    } else if (!isChannelFill) {
        // 3D axis 0/2：行 = (n, c)，batch n 的窗口覆盖其 C 行
        const int64_t n = shapeX.GetDim(0);
        const int64_t c = shapeX.GetDim(1);
        cols = shapeX.GetDim(2);
        rows = n * c;
        repeat = c;
        batches = std::min(b, n);
    } else {
        // 3D axis 1：通道并集折叠。kernel 视图为转置 [N*D rows, C cols]，
        // repeat=rows（所有行共享同一 run 列表，b 恒 0）。
        const int64_t n = shapeX.GetDim(0);
        const int64_t c = shapeX.GetDim(1);
        const int64_t d = shapeX.GetDim(2);
        rows = n * d;
        cols = c;
        repeat = rows;
        batches = 1;
        // 折叠在 GetTilingData 之后执行（需要读取 start/end 数据）
    }
    OP_CHECK_IF(cols < 1, OP_LOGE(context, "MaskedFillRange: fill-axis length must be positive"),
                return ge::GRAPH_FAILED);
    // 退化保护：全部轮次区间为空时（axis==1 折叠 run 数为 0），补一个空
    // run（s=e=0），kernel 的元数据 load 永远持有 >=1 个元素
    OP_CHECK_IF(rounds < 1, OP_LOGE(context, "MaskedFillRange: rounds must be positive"),
                return ge::GRAPH_FAILED);

    // 7、workspace：本算子 kernel 不使用（axis==1 折叠的 start/end 重写发生在
    // 下发前，由 aclnn/opapi 层保证；此处仅声明 0）
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    // 8、填充 tiling data
    MaskedFillRangeTiling* tilingData = context->GetTilingData<MaskedFillRangeTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->rows = rows;
    tilingData->cols = cols;
    tilingData->rounds = rounds;
    tilingData->batches = batches;
    tilingData->repeat = repeat;

    // 9、blockDim 与 TilingKey
    const int64_t workers = std::min(coreNum, rows);
    context->SetBlockDim(static_cast<uint32_t>(workers));
    uint64_t dtypeKey = (xDtype == ge::DT_FLOAT) ? DTYPE_FP32
                        : (xDtype == ge::DT_FLOAT16) ? DTYPE_FP16
                        : (xDtype == ge::DT_INT32) ? DTYPE_INT32
                                                    : DTYPE_INT8;
    // Win=1（向量比较域）仅当数据 lane 为 32-bit 且 flat 元数据可单寄存器容纳
    const uint64_t win = ((dtypeKey == DTYPE_FP32 || dtypeKey == DTYPE_INT32) &&
                          rounds * batches <= META_SINGLE_REG_LANES)
                             ? WIN_VECTOR_CMP
                             : WIN_PREFIX_MASK;
    context->SetTilingKey(GET_TPL_TILING_KEY(dtypeKey, win));

    // 10、轮数上限（kernel 常驻元数据容量）
    OP_CHECK_IF(rounds > MAX_ROUNDS,
                OP_LOGE(context, "MaskedFillRange: rounds %ld exceeds %ld after folding", rounds, MAX_ROUNDS),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "MaskedFillRange tiling: rows=%ld cols=%ld rounds=%ld batches=%ld repeat=%ld",
            rows, cols, rounds, batches, repeat);
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析 MaskedFillRange 的编译信息，本算子无静态 tiling 信息
 */
static ge::graphStatus TilingParseForMaskedFillRange([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling 注册入口
IMPL_OP_OPTILING(MaskedFillRange)
    .Tiling(MaskedFillRangeTilingFunc)
    .TilingParse<MaskedFillRangeCompileInfo>(TilingParseForMaskedFillRange);
} // namespace optiling
