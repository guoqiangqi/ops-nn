/*
 * Copyright (c) 2026 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "matmul_add_tiling.h"
#include "opdev/op_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/matrix/matmul_tiling.h"

namespace optiling {

constexpr uint64_t TILING_KEY_FP16 = 10;
constexpr uint64_t TILING_KEY_BF16 = 30;
constexpr uint32_t REQUIRED_DIM_NUM = 2;
constexpr uint32_t MIN_ATTR_NUM = 2;
constexpr uint32_t INPUT_A_IDX = 0;
constexpr uint32_t INPUT_B_IDX = 1;
constexpr uint32_t INPUT_BIAS_IDX = 2;

struct DtypeInfo {
    uint32_t dtype_size;
    uint64_t tiling_key;
    matmul_tiling::DataType mm_dtype;
};

static bool GetDtypeInfo(ge::DataType dtype, DtypeInfo& info)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
            info = {sizeof(uint16_t), TILING_KEY_FP16, matmul_tiling::DataType::DT_FLOAT16};
            return true;
        case ge::DT_BF16:
            info = {sizeof(uint16_t), TILING_KEY_BF16, matmul_tiling::DataType::DT_BFLOAT16};
            return true;
        default:
            return false;
    }
}

ge::graphStatus MatmulAddTiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aiv_core_num = platform.GetCoreNumAiv();
    uint32_t block_num = aiv_core_num == 0 ? 1 : static_cast<uint32_t>(aiv_core_num);

    auto a_shape = context->GetInputShape(INPUT_A_IDX);
    auto b_shape = context->GetInputShape(INPUT_B_IDX);
    if (a_shape == nullptr || b_shape == nullptr) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s input shape is null.", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    auto a_dims = a_shape->GetOriginShape().GetDimNum();
    auto b_dims = b_shape->GetOriginShape().GetDimNum();

    if (a_dims != REQUIRED_DIM_NUM) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s input a must be 2-D, got %zu dims.",
            context->GetNodeName(), a_dims);
        return ge::GRAPH_FAILED;
    }
    if (b_dims != REQUIRED_DIM_NUM) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s input b must be 2-D, got %zu dims.",
            context->GetNodeName(), b_dims);
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    bool trans_a = false;
    bool trans_b = false;
    if (attrs != nullptr && attrs->GetAttrNum() >= MIN_ATTR_NUM) {
        auto ta = attrs->GetBool(0);
        auto tb = attrs->GetBool(1);
        if (ta != nullptr) {
            trans_a = *ta;
        }
        if (tb != nullptr) {
            trans_b = *tb;
        }
    }

    uint32_t a_row = static_cast<uint32_t>(a_shape->GetOriginShape().GetDim(0));
    uint32_t a_col = static_cast<uint32_t>(a_shape->GetOriginShape().GetDim(1));
    uint32_t b_row = static_cast<uint32_t>(b_shape->GetOriginShape().GetDim(0));
    uint32_t b_col = static_cast<uint32_t>(b_shape->GetOriginShape().GetDim(1));

    uint32_t M = trans_a ? a_col : a_row;
    uint32_t K_a = trans_a ? a_row : a_col;
    uint32_t K_b = trans_b ? b_col : b_row;
    uint32_t N = trans_b ? b_row : b_col;

    if (K_a != K_b) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s inner dimension mismatch: K_a=%u K_b=%u.",
            context->GetNodeName(), K_a, K_b);
        return ge::GRAPH_FAILED;
    }
    uint32_t K = K_a;

    auto input_desc = context->GetInputDesc(INPUT_A_IDX);
    if (input_desc == nullptr) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s input desc is null.", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    auto dtype = input_desc->GetDataType();
    DtypeInfo dtype_info{};
    if (!GetDtypeInfo(dtype, dtype_info)) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s does not support dtype %d.",
            context->GetNodeName(), static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }

    bool has_bias = (context->GetInputShape(INPUT_BIAS_IDX) != nullptr);

    matmul_tiling::MatmulApiTiling mmTiling(platform);
    mmTiling.SetAType(matmul_tiling::TPosition::GM,
                      matmul_tiling::CubeFormat::ND,
                      dtype_info.mm_dtype, trans_a);
    mmTiling.SetBType(matmul_tiling::TPosition::GM,
                      matmul_tiling::CubeFormat::ND,
                      dtype_info.mm_dtype, trans_b);
    mmTiling.SetCType(matmul_tiling::TPosition::GM,
                      matmul_tiling::CubeFormat::ND,
                      dtype_info.mm_dtype);
    mmTiling.SetBiasType(matmul_tiling::TPosition::GM,
                         matmul_tiling::CubeFormat::ND,
                         dtype_info.mm_dtype);
    mmTiling.SetShape(M, N, K);
    mmTiling.SetOrgShape(M, N, K);
    mmTiling.SetBias(has_bias);

    MatmulAddTilingData tiling;
    tiling.set_M(M);
    tiling.set_N(N);
    tiling.set_K(K);
    tiling.set_has_bias(has_bias);
    if (mmTiling.GetTiling(tiling.cubeTiling) != 0) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s MatmulApiTiling::GetTiling failed.",
            context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    auto raw_tiling_data = context->GetRawTilingData();
    if (raw_tiling_data == nullptr) {
        OP_LOGE(static_cast<int32_t>(ge::GRAPH_FAILED),
            "MatmulAdd node %s GetRawTilingData returned null.",
            context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(raw_tiling_data->GetData(), raw_tiling_data->GetCapacity());
    raw_tiling_data->SetDataSize(tiling.GetDataSize());

    context->SetTilingKey(dtype_info.tiling_key);
    context->SetBlockDim(tiling.cubeTiling.get_usedCoreNum());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MatmulAdd).Tiling(MatmulAddTiling);

} // namespace optiling
