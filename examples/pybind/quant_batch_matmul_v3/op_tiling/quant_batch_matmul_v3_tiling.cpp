/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_tiling.cc
 * \brief
 */

#include "quant_batch_matmul_v3_tiling.h"
#include "op_cache_tiling.h"
#include <map>
#include <numeric>

// #include "op_host/tiling_templates_registry.h"
#include "matmul/common/op_host/op_tiling/tiling_type.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "platform/platform_infos_def.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_tiling_key.h"
#include "platform_util.h"


using AscendC::BLOCK_CUBE;    // uint32_t 16
// using AscendC::ONE_BLK_SIZE;  // uint32_t 32
const uint32_t ONE_BLK_SIZE = 32;
// using Ops::NN::GenTiling;
using Ops::NN::TilingPrepareForOpCache;
using ge::float32_t;

namespace {
constexpr uint64_t INT_REDUCE_FACTOR = 32;
constexpr size_t LAST_FIRST_DIM_INDEX = 1;
constexpr size_t LAST_SECOND_DIM_INDEX = 2;
constexpr size_t BIAS_THREE_DIM = 3;
constexpr uint32_t WORKSPACE_LIMIT = 50U * 1024U * 1024U; // workspaca limit 50M
constexpr int32_t BANK_LEN = 512;
constexpr int64_t LAST_AXIS_LIMIT = 65535;

// QuantBatchMatmulV3 input index, mc2 is not same
constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X2_INDEX = 1;
constexpr uint32_t SCALE_INDEX = 2;
constexpr uint32_t OFFSET_INDEX = 3;
constexpr uint32_t BIAS_INDEX = 4;
constexpr uint32_t PERTOKEN_SCALE_INDEX = 5;

constexpr uint64_t BIAS_TABLE_NUM = 256;
constexpr uint64_t DATA_SIZE_FP32 = 4;
constexpr uint64_t UB_EXTRE_BYTE = 8;

const std::map<ge::DataType, matmul_tiling::DataType> DTYPE_MAP =
{
    {ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
    {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT},
    {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
    {ge::DT_INT8, matmul_tiling::DataType::DT_INT8},
    {ge::DT_INT4, matmul_tiling::DataType::DT_INT4},
    {ge::DT_INT32, matmul_tiling::DataType::DT_INT32},
};

matmul_tiling::DataType GetMatmulTilingDtype(ge::DataType dtype)
{
std::cout << "Function: " << __func__ << std::endl;
    auto it = DTYPE_MAP.find(dtype);
    return it != DTYPE_MAP.end() ? it->second : matmul_tiling::DataType::DT_UNDEFINED;
}

template <typename T>
static T CalcTailSize(T num1, T num2)
{
std::cout << "Function: " << __func__ << std::endl;
    OP_TILING_CHECK(num2 == 0, CUBE_INNER_ERR_REPORT("Nil", "cannot divide by zero"), return 0);

    T mod = num1 % num2;
    if (mod != 0) {
        return mod;
    } else {
        return num2;
    }
}

std::string DType2Str(const ge::DataType dataType)
{
std::cout << "Function: " << __func__ << std::endl;
    std::string serialString;
    return serialString;
}
}  // namespace

namespace optiling {

QuantBatchMatmulV3Tiling::QuantBatchMatmulV3Tiling()
{
std::cout << "Function: " << __func__ << std::endl;
    InitCompileInfo();
}

bool QuantBatchMatmulV3Tiling::GetPlatformInfo()
{
std::cout << "Function: " << __func__ << std::endl;
    return true;
}

bool QuantBatchMatmulV3Tiling::BiasShapeCheck(const std::vector<int64_t> &biasShape) const
{
std::cout << "Function: " << __func__ << std::endl;
    auto biasDimNum = biasShape.size();
    if (biasDimNum == 1) {
        OP_TILING_CHECK(static_cast<uint64_t>(biasShape[0]) != inputParams_.nSize,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The bias dimension should equal n, but it is %ld while n is %lu.",
                                              biasShape[0], inputParams_.nSize),
                                              return false);
    }
    // 3 dim bias case
    if (biasDimNum == BIAS_THREE_DIM) {
        auto biasFirstDim = static_cast<uint64_t>(biasShape[0]); // using index 0 to get bias first dim value
        auto biasSecondDim = static_cast<uint64_t>(biasShape[1]); // using index 1 to get bias second dim value
        auto biasThirdDim = static_cast<uint64_t>(biasShape[2]); // using index 2 to get bias third dim value
        OP_TILING_CHECK(biasFirstDim != inputParams_.batchC,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The bias's 1st dimension size should equal to batchC, but it is %zu.",
                                              biasFirstDim), return false);
        OP_TILING_CHECK(biasSecondDim != 1,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The bias's 2nd dimension size should equal to 1, but it is %zu.",
                                              biasSecondDim), return false);
        OP_TILING_CHECK(biasThirdDim != inputParams_.nSize,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The bias's 3rd dimension size should equal to inputParams_.nSize, \
but it is %zu while n is %lu.",
                                              biasThirdDim, inputParams_.nSize), return false);
    }
    return true;
}

void QuantBatchMatmulV3Tiling::SetQuantBatchMatmulRunParas(QuantBatchMatmulRunParas& runParams, const optiling::QuantBatchMatmulInfo& inputParams) {
    runParams.mSize = inputParams.mSize;
    runParams.kSize = inputParams.kSize;
    runParams.nSize = inputParams.nSize;
    runParams.transA = inputParams.transA;
    runParams.transB = inputParams.transB;
    runParams.hasBias = inputParams.hasBias;
    runParams.isPertoken = inputParams.isPertoken;
    runParams.aFormat = inputParams.aFormat;
    runParams.bFormat = inputParams.bFormat;
    runParams.aDtype = inputParams.aDtype;
    runParams.bDtype = inputParams.bDtype;
    runParams.cDtype = inputParams.cDtype;
    runParams.batchC = inputParams.batchC;
}

// 适用整网decode m方向被切分但每核仍计算一个baseM的场景
bool QuantBatchMatmulV3Tiling::IsKCNetDecode() const
{
std::cout << "Function: " << __func__ << std::endl;
    // 1. only support int8 pertoken-perchannel
    if (inputParams_.aDtype != ge::DT_INT8 || !inputParams_.isPertoken || inputParams_.isPerTensor) {
        return false;
    }
    // 2. only support no batch or batch = 1
    if (inputParams_.batchC != 1UL) {
        return false;
    }
    // 3. only support m <= 256
    if (inputParams_.mSize > 256UL) {
        return false;
    }
    // 4. only support no bias
    if (inputParams_.hasBias) {
        return false;
    }
    // 5. only support transA = false, weightnz-transB = false or weightnd-transB = true
    if (inputParams_.transA || (inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ && inputParams_.transB) ||
        (inputParams_.bFormat == ge::FORMAT_ND && !inputParams_.transB)) {
        return false;
    }
    // 6. only support K/N 64 aligned
    if (inputParams_.kSize % 64UL != 0 || inputParams_.nSize % 64UL != 0) {
        return false;
    }
    // 7. only support singleCoreM <= baseM for one core
    if (ops::CeilDiv(inputParams_.mSize, static_cast<uint64_t>(tbeTiling_.m_dim)) >
        static_cast<uint64_t>(tbeTiling_.m_l0) * BLOCK_CUBE) {
        return false;
    }
    return true;
}

void QuantBatchMatmulV3Tiling::ProcessMSmall()
{
std::cout << "Function: " << __func__ << std::endl;
}

bool QuantBatchMatmulV3Tiling::DoOpTiling()
{
std::cout << "Function: " << __func__ << std::endl;
    return true;
}

bool QuantBatchMatmulV3Tiling::InitTilingData(matmul_tiling::MatmulApiTilingBase &mm, bool fallback)
{
std::cout << "Function: " << __func__ << std::endl;
    auto aFormat = inputParams_.aFormat == ge::FORMAT_ND ? matmul_tiling::CubeFormat::ND : matmul_tiling::CubeFormat::NZ;
    auto bFormat = inputParams_.bFormat == ge::FORMAT_ND ? matmul_tiling::CubeFormat::ND : matmul_tiling::CubeFormat::NZ;
    auto cFormat = inputParams_.cFormat == ge::FORMAT_ND ? matmul_tiling::CubeFormat::ND : matmul_tiling::CubeFormat::NZ;
    auto aDtype = GetMatmulTilingDtype(inputParams_.aDtype);
    auto bDtype = GetMatmulTilingDtype(inputParams_.bDtype);
    auto cDtype = GetMatmulTilingDtype(inputParams_.cDtype);
    OP_LOGE_IF(aDtype == matmul_tiling::DataType::DT_UNDEFINED, false, inputParams_.opName,
               "invalid A dtype %s", DType2Str(inputParams_.aDtype).c_str());
    OP_LOGE_IF(bDtype == matmul_tiling::DataType::DT_UNDEFINED, false, inputParams_.opName,
               "invalid B dtype %s", DType2Str(inputParams_.bDtype).c_str());
    OP_LOGE_IF(cDtype == matmul_tiling::DataType::DT_UNDEFINED, false, inputParams_.opName,
               "invalid C dtype %s", DType2Str(inputParams_.cDtype).c_str());
    mm.SetAType(matmul_tiling::TPosition::GM, aFormat, aDtype, inputParams_.transA);
    mm.SetBType(matmul_tiling::TPosition::GM, bFormat, bDtype, inputParams_.transB);
    mm.SetCType(matmul_tiling::TPosition::GM, cFormat, cDtype);
    mm.SetShape(inputParams_.mSize, inputParams_.nSize, inputParams_.kSize);
    if (fallback) {
        mm.SetShape(ops::CeilDiv<uint64_t>(inputParams_.mSize, tbeTiling_.m_dim),
                    ops::CeilDiv<uint64_t>(inputParams_.nSize, tbeTiling_.n_dim),
                    ops::CeilDiv<uint64_t>(inputParams_.kSize, tbeTiling_.k_dim));
        mm.SetMatmulConfigParams(1, false, matmul_tiling::ScheduleType::INNER_PRODUCT, matmul_tiling::MatrixTraverse::NOSET, true);
    }
    mm.SetOrgShape(inputParams_.mSize, inputParams_.nSize, inputParams_.kSize);
    if (inputParams_.hasBias) {
        mm.SetBias(true);
        auto biasDtype = GetMatmulTilingDtype(inputParams_.biasDtype);
        OP_LOGE_IF(biasDtype == matmul_tiling::DataType::DT_UNDEFINED, false, inputParams_.opName,
                "invalid bias dtype %s", DType2Str(inputParams_.biasDtype).c_str());
        mm.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, biasDtype);
    }
    mm.SetBufferSpace(compileInfo_.l1Size, compileInfo_.l0cSize, compileInfo_.ubSize);
    printf("1 tilingData_ shareL1Size %d\n", tilingData_.matmulTiling.shareL1Size);
    if (mm.GetTiling(tilingData_.matmulTiling) == -1) {
        OP_LOGE(inputParams_.opName, "Quant MatmulV3 Get Tiling Failed!");
        return false;
    }
    printf("2 tilingData_ shareL1Size %d\n", tilingData_.matmulTiling.shareL1Size);
    return true;
}

void QuantBatchMatmulV3Tiling::ConstructCacheParams(BatchmatmulCompileParas &compileParams,
                                                    BatchmatmulRunParas &runParams) const
{
std::cout << "Function: " << __func__ << std::endl;
    compileParams.binary_mode_flag = true;
    compileParams.bias_flag = inputParams_.hasBias && (inputParams_.biasDtype == ge::DT_INT32);
    compileParams.pattern_flag = compileInfo_.supportL0c2Out;
    compileParams.zero_flag = false;
    compileParams.aub_double_num = 1;
    compileParams.bub_double_num = 1;

    runParams.trans_a_flag = inputParams_.transA;
    runParams.trans_b_flag = inputParams_.transB;
    // 知识库的匹配用真实的format a和format b, 后面tiling计算全部使用FORMAT_ND
    runParams.format_a_nd = (inputParams_.aFormat == ge::FORMAT_ND);
    runParams.format_b_nd = (inputParams_.bFormat == ge::FORMAT_ND);
    runParams.format_out_nd = true;
    runParams.format_a = inputParams_.aFormat;
    runParams.format_b = inputParams_.bFormat;
    runParams.format_out = ge::FORMAT_ND;
    runParams.reserved_bool = !inputParams_.isPerTensor;
    runParams.nd_flag = runParams.format_a_nd && runParams.format_b_nd;
    runParams.use_pre_ub = runParams.nd_flag && !compileInfo_.supportL0c2Out;
    runParams.weight_nz_flag = !runParams.format_b_nd;
    runParams.batch_a1 = inputParams_.batchA1;
    runParams.batch_a2 = inputParams_.batchA2;
    runParams.batch_a3 = inputParams_.batchA3;
    runParams.batch_a4 = inputParams_.batchA4;
    runParams.batch_b1 = inputParams_.batchB1;
    runParams.batch_b2 = inputParams_.batchB2;
    runParams.batch_b3 = inputParams_.batchB3;
    runParams.batch_b4 = inputParams_.batchB4;

    runParams.b_have_batch = inputParams_.batchB != 1 && inputParams_.batchC > 1;
    runParams.is_batch_matmul_mode = inputParams_.batchC > 1;
    runParams.is_batch_matmul_op = inputParams_.batchC > 1;
    bool alignedMKN = inputParams_.mSize % BLOCK_CUBE == 0 && inputParams_.kSize % INT_REDUCE_FACTOR == 0 &&
                      inputParams_.nSize % BLOCK_CUBE == 0;
    runParams.used_aligned_pattern = alignedMKN && runParams.nd_flag;
    runParams.bias_flag = inputParams_.hasBias && (inputParams_.biasDtype == ge::DT_INT32);
    runParams.pattern_flag = compileParams.pattern_flag;
    runParams.unaligned_flag = !alignedMKN;
    runParams.zero_flag = compileParams.zero_flag;
    runParams.hf32_flag = 0;
    runParams.dtype_a = static_cast<int32_t>(inputParams_.aDtype);
    runParams.dtype_b = static_cast<int32_t>(inputParams_.bDtype);
    // scale为必选输入，因scale导致mix和纯cube场景的baseN可能不同，需要区分
    // 后面tiling计算全部使用fp16，特别的：int32场景下要用int32匹配知识库，用fp16去计算tiling
    runParams.dtype_out = static_cast<int32_t>(inputParams_.cDtype);
    runParams.dtype_bias = ge::GetSizeByDataType(inputParams_.biasDtype);
    runParams.m = ops::CeilDiv(inputParams_.mSize, static_cast<uint64_t>(BLOCK_CUBE));
    runParams.k = ops::CeilDiv(inputParams_.kSize, INT_REDUCE_FACTOR);
    runParams.n = ops::CeilDiv(inputParams_.nSize, static_cast<uint64_t>(BLOCK_CUBE));
    runParams.batch = static_cast<int64_t>(inputParams_.batchC);
    runParams.ori_shape_m = inputParams_.mSize;
    runParams.ori_shape_k = inputParams_.kSize;
    runParams.ori_shape_n = inputParams_.nSize;
    runParams.m_quant_check = inputParams_.transA;
    runParams.n_quant_check = !inputParams_.transB;
    runParams.bias_dtype = inputParams_.biasDtype;
    runParams.vector_pre_conv_mode = !inputParams_.isPerTensor && !isUbQuant_;
    runParams.is_quant_batch_matmul_v3 = true;
    runParams.is_pertoken = inputParams_.isPertoken;
    ModifyCacheParams(runParams);
}

// 当输入的M轴或N轴dim大小16对齐后超过INT32_MAX
// 需要在传入TBE Tiling前对batch轴解除多核的绑定
// 使得M/N轴上能有更多的核数参与tiling
// 避免singleCoreM/N超过INT32_MAX
void QuantBatchMatmulV3Tiling::ModifyCacheParams(BatchmatmulRunParas &runParams) const
{
std::cout << "Function: " << __func__ << std::endl;
    if (runParams.m * static_cast<int64_t>(BLOCK_CUBE) > static_cast<int64_t>(INT32_MAX) ||
        runParams.n * static_cast<int64_t>(BLOCK_CUBE) > static_cast<int64_t>(INT32_MAX)) {
        runParams.batch = 1;
        runParams.batch_a1 = 1;
        runParams.batch_a2 = 1;
        runParams.batch_a3 = 1;
        runParams.batch_a4 = 1;
        runParams.batch_b1 = 1;
        runParams.batch_b2 = 1;
        runParams.batch_b3 = 1;
        runParams.batch_b4 = 1;
    }
}

template<typename T>
void printStructAsInt32(const T& obj) {
    static_assert(std::is_trivially_copyable_v<T>, "Error: T must be POD/trivially copyable");
    static_assert(sizeof(T) % sizeof(int32_t) == 0, "Error: sizeof(T) must be multiple of 4");
    
    constexpr size_t n = sizeof(T) / sizeof(int32_t);
    int32_t buffer[n];
    
    // 标准兼容：避免 strict aliasing UB
    std::memcpy(buffer, &obj, sizeof(T));
    
    std::cout << "[";
    for (size_t i = 0; i < n; ++i) {
        std::cout << buffer[i];
        if (i + 1 != n) std::cout << ",";
    }
    std::cout << "]\n";
}

bool QuantBatchMatmulV3Tiling::DoLibApiTiling()
{
std::cout << "Function: " << __func__ << std::endl;
    OP_TILING_CHECK(!SetMatmulTilingFromTbeTiling(),
                CUBE_INNER_ERR_REPORT(inputParams_.opName, "Failed to get tbe tiling!"), return false);
    PrintTilingData();
// printf("inputParams_ m %ld\n", inputParams_.mSize);
// printf("inputParams_ n %ld\n", inputParams_.nSize);
    printStructAsInt32(tilingData_);
    return true;
}

/**
 * 1.原则：同一版本修改tilingKey需tiling和kernel匹配
 * 2.mc2涉及tilingkey的文件(目前mc2调用量化MM的tilingKey跟随该设置方法)有：
 *  2.1 matmul_all_reduce_add_rms_norm.cpp
 *  2.2 inplace_matmul_all_reduce_add_rms_norm.cpp
 *  2.3 matmul_all_reduce.cpp
 *  2.4 quant_matmul_all_reduce_tiling.h
 * 3.如何搜索：tiling文件搜索：quant_batch_matmul_v3_tiling.h, matmul_all_reduce_tiling.h
 */
uint64_t QuantBatchMatmulV3Tiling::GetTilingKey(bool isBasicTiling) const
{
std::cout << "Function: " << __func__ << std::endl;
    uint64_t trans =
        (static_cast<uint64_t>(inputParams_.transA) << 1) | static_cast<uint64_t>(inputParams_.transB);
    uint64_t kernelTemplateType = (static_cast<uint64_t>(isBf16Opt_) << 1) | static_cast<uint64_t>(isBasicTiling);
    uint64_t optionAttrs = 0;
    if (inputParams_.cDtype != ge::DT_BF16) {
        optionAttrs = NeedAtomiClean();
    }
    return GET_TPL_TILING_KEY(trans, kernelTemplateType, static_cast<uint64_t>(inputParams_.isPertoken), optionAttrs);
}

uint64_t QuantBatchMatmulV3Tiling::GetTilingKey() const
{
std::cout << "Function: " << __func__ << std::endl;
    return GetTilingKey(false);
}

bool QuantBatchMatmulV3Tiling::GetWorkspaceSize()
{
std::cout << "Function: " << __func__ << std::endl;
    workspaceSize_ = inputParams_.libApiWorkSpaceSize;
    if (isUbQuant_) {
        auto ret = GetUbDequantExtreSpace();
        OP_TILING_CHECK(!ret, CUBE_INNER_ERR_REPORT(inputParams_.opName, "GetUbDequantExtreSpace is failed"),
                        return false);
        workspaceSize_ += inputParams_.bf16ExtreWorkSpaceSize;
    }

    if (NeedAtomiClean() && !compileInfo_.supportL0c2Out) {
        workspaceSize_ += aicoreParams_.aicNum * ONE_BLK_SIZE;
    }
    return true;
}

int32_t QuantBatchMatmulV3Tiling::GetIteratorOrder()
{
std::cout << "Function: " << __func__ << std::endl;
    const int32_t singleCoreM = tilingData_.matmulTiling.singleCoreM;
    const int32_t singleCoreN = tilingData_.matmulTiling.singleCoreN;
    const int32_t singleCoreK = tilingData_.matmulTiling.singleCoreK;
    int32_t reduceSize = GetShapeWithDataType(ONE_BLK_SIZE, inputParams_.aDtype);
    OP_TILING_CHECK(tbeTiling_.kal1_16 * reduceSize == 0 || tbeTiling_.kbl1_16 == 0,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "Tiling kal1(%ld), kbl1(%ld) or reduceSize(%d) is 0.",
                                              tbeTiling_.kal1_16, tbeTiling_.kbl1_16, reduceSize),
                    return -1);
    bool fullkAL1Load = (static_cast<float>(singleCoreK) / (tbeTiling_.kal1_16 * reduceSize)) > 1.0 ? false : true;
    bool fullkBL1Load = (static_cast<float>(singleCoreK) / (tbeTiling_.kbl1_16 * reduceSize)) > 1.0 ? false : true;

    // if KAL1 and KBL1 both can not be full loaded, then select m or n which is no matter
    if (!fullkAL1Load && !fullkBL1Load) {
        return 0;
    } else if (fullkAL1Load && !fullkBL1Load) {  // if KAL1 is full loaded, then select the order N fist
        return 1;
    } else if (!fullkAL1Load && fullkBL1Load) {  // if KBL1 is full loaded, then select the order M fist
        return 0;
    } else {
        // if AL1LoadSize less then BL1LoadSize, then select order N first, vice versa.
        int64_t mLoop =
            ops::CeilDiv(static_cast<int64_t>(singleCoreM), tbeTiling_.m_al1 * tbeTiling_.m_l0 * BLOCK_CUBE);
        int64_t nLoop =
            ops::CeilDiv(static_cast<int64_t>(singleCoreN), tbeTiling_.n_bl1 * tbeTiling_.n_l0 * BLOCK_CUBE);
        int64_t aL1LoadSize = singleCoreM + singleCoreN * mLoop;
        int64_t bL1LoadSize = singleCoreN + singleCoreM * nLoop;
        return aL1LoadSize < bL1LoadSize ? 1 : 0;
    }
}

bool QuantBatchMatmulV3Tiling::SetBlockDimsAndSingleCore(AscendC::tiling::TCubeTiling &mt)
{
std::cout << "Function: " << __func__ << std::endl;
    auto mFactor = (inputParams_.transA && inputParams_.mSize >= static_cast<uint64_t>(mt.baseM)
                        ? static_cast<uint64_t>(mt.baseM)
                        : BLOCK_CUBE);
    auto nFactor = (!inputParams_.transB && inputParams_.nSize >= static_cast<uint64_t>(mt.baseN)
                        ? static_cast<uint64_t>(mt.baseN)
                        : BLOCK_CUBE);
    auto singleCoreM =
        ops::CeilDiv(ops::CeilDiv(inputParams_.mSize, static_cast<uint64_t>(tbeTiling_.m_dim)), mFactor) * mFactor;
    auto singleCoreN =
        ops::CeilDiv(ops::CeilDiv(inputParams_.nSize, static_cast<uint64_t>(tbeTiling_.n_dim)), nFactor) * nFactor;
    auto singleCoreK = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(tbeTiling_.k_dim));
    singleCoreK =
        tbeTiling_.k_dim == 1 ? singleCoreK : ops::CeilAlign(singleCoreK, static_cast<uint64_t>(ONE_BLK_SIZE));
    OP_TILING_CHECK(singleCoreM > static_cast<uint64_t>(std::numeric_limits<int>::max()),
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "Cache tiling inner error: singleCoreM exceeds the expression range of the int."), return false);

    OP_TILING_CHECK(singleCoreN > static_cast<uint64_t>(std::numeric_limits<int>::max()),
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "Cache tiling inner error: singleCoreN exceeds the expression range of the int."), return false);
    mt.singleCoreM = singleCoreM;
    mt.singleCoreN = singleCoreN;
    mt.singleCoreK = singleCoreK;
    if (isBf16Opt_ && inputParams_.isPertoken) {
        mt.singleCoreM = mt.baseM;
        mt.singleCoreN = mt.baseN;
    }
    if (isUbQuant_) {
        tilingData_.params.realSingleCoreM = singleCoreM;
        tilingData_.params.realSingleCoreN = singleCoreN;
    }

    auto mDim = ops::CeilDiv(inputParams_.mSize, static_cast<uint64_t>(singleCoreM));
    auto nDim = ops::CeilDiv(inputParams_.nSize, static_cast<uint64_t>(singleCoreN));
    auto batchDim = ops::CeilDiv(inputParams_.batchC, static_cast<uint64_t>(tilingData_.params.singleCoreBatch));
    auto kDim = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(tilingData_.matmulTiling.singleCoreK));
    auto blockDim = mDim * nDim * batchDim * kDim;
    OP_TILING_CHECK(blockDim > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "Cache tiling inner error: blockDim exceeds the expression range of the int."),
                    return false);
    mt.usedCoreNum = std::min(blockDim, aicoreParams_.aicNum);
    return true;
}

bool QuantBatchMatmulV3Tiling::SetMatmulTilingFromTbeTiling()
{
std::cout << "Function: " << __func__ << std::endl;
    auto &mt = tilingData_.matmulTiling;
    mt.M = inputParams_.mSize;
    mt.N = inputParams_.nSize;
    mt.Ka = inputParams_.kSize;
    mt.Kb = inputParams_.kSize;
    mt.baseM = tbeTiling_.m_l0 * BLOCK_CUBE;
    mt.baseN = tbeTiling_.n_l0 * BLOCK_CUBE;
    OP_TILING_CHECK(!SetBlockDimsAndSingleCore(mt),
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName, "Set usedCoreNum or singleCoreM/N faild when m(%lu) and n(%lu).",
                            inputParams_.mSize, inputParams_.nSize),
                    return false);

    int32_t reduceSize = ONE_BLK_SIZE / ge::GetSizeByDataType(inputParams_.aDtype);
    mt.baseK = tbeTiling_.k_l0 * reduceSize;

    mt.depthA1 = ops::CeilDiv(tbeTiling_.kal1_16, tbeTiling_.k_l0) * tbeTiling_.m_al1 * tbeTiling_.db_al1;
    mt.depthB1 = ops::CeilDiv(tbeTiling_.kbl1_16, tbeTiling_.k_l0) * tbeTiling_.n_bl1 * tbeTiling_.db_bl1;
    mt.stepM = tbeTiling_.m_al1;
    mt.stepN = tbeTiling_.n_bl1;
    mt.stepKa = ops::CeilDiv(tbeTiling_.kal1_16, tbeTiling_.k_l0);
    mt.stepKb = ops::CeilDiv(tbeTiling_.kbl1_16, tbeTiling_.k_l0);

    mt.isBias = inputParams_.hasBias ? 1 : 0;

    int32_t a1Length = mt.baseM * mt.baseK * ge::GetSizeByDataType(inputParams_.aDtype);
    int32_t b1Length = mt.baseN * mt.baseK * ge::GetSizeByDataType(inputParams_.bDtype);
    int32_t c1Length = mt.baseN * mt.baseM * 4;  // L0C
    mt.transLength = std::max(std::max(a1Length, b1Length), c1Length);
    auto iteratorOrder = GetIteratorOrder();
    OP_TILING_CHECK(iteratorOrder < 0,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Get iteratorOrder failed."), return false);
    mt.iterateOrder = iteratorOrder;
    mt.shareMode = 0;
    mt.dbL0A = 2;  // db switch, 1: off, 2: on
    mt.dbL0B = 2;  // db switch, 1: off, 2: on
    mt.dbL0C = tbeTiling_.db_l0c;

    bool fallback = false;
    OP_TILING_CHECK(!CalcUsedL1AndUBSize(a1Length * mt.depthA1, b1Length * mt.depthB1, fallback),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Cache tiling inner error"), return false);
    if (!fallback) {
        OP_LOGD(inputParams_.opName, "SetMatmulTilingFromTbeTiling !fallback");
        mt.shareL0CSize = c1Length;
        mt.batchM = 1;
        mt.batchN = 1;
        mt.singleBatchM = 1;
        mt.singleBatchN = 1;
    }

    tilingData_.tileL2cacheTiling.isBasicTiling = 0U; // kernel分支控制
    return true;
}

uint32_t QuantBatchMatmulV3Tiling::GetABankConflictSize() {
    auto &mt = tilingData_.matmulTiling;
    uint32_t ret = 0;
    if (inputParams_.transA) {
        bool isABankConflict = ops::CeilDiv<uint64_t>(mt.stepM * mt.baseM, ONE_BLK_SIZE) * 32 % 512 == 0;
        ret = isABankConflict ? mt.baseK * ONE_BLK_SIZE * mt.stepKa : 0;
    } else {
        bool isABankConflict = ops::CeilDiv<uint64_t>(mt.stepKa * mt.baseK, ONE_BLK_SIZE) * 32 % 512 == 0;
        ret = isABankConflict ? mt.baseM * ONE_BLK_SIZE * mt.stepM : 0;
    }
    return ret;
}

bool QuantBatchMatmulV3Tiling::CalcUsedL1AndUBSize(int32_t aL1Size, int32_t bL1Size, bool &fallback)
{
std::cout << "Function: " << __func__ << std::endl;
    auto &mt = tilingData_.matmulTiling;
    int32_t biasL1Size = (inputParams_.hasBias && (inputParams_.biasDtype == ge::DT_INT32))
                             ? mt.baseN * ge::GetSizeByDataType(inputParams_.biasDtype) * mt.stepN
                             : 0;
    uint32_t ubSize = 0;
    if (!compileInfo_.supportL0c2Out) {
        biasL1Size = 0;
        ubSize = static_cast<uint32_t>(aicoreParams_.ubSize);
        // ND/NZ trans tensor, bias and scale tensor can reuse UB, and they use tow buffer in UB at the same time
        // so set transLength as half of UB
        mt.transLength = static_cast<int32_t>(ubSize >> 1);

        while (CalcND2NZSpace() > mt.transLength) {
            OP_LOGD(inputParams_.opName, "baseM*baseK*stepKa*stepM > half of UB, decrease stepM");
            mt.stepM = mt.stepM - 1;
            mt.depthA1 = mt.stepKa * mt.stepM * tbeTiling_.db_al1;
            aL1Size = mt.baseM * mt.baseK * ge::GetSizeByDataType(inputParams_.aDtype) * mt.depthA1;
        }

        OP_TILING_CHECK(mt.stepM <= 0,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "get invalid tiling(stepM <= 0)"), return false);
        uint32_t aBankConflictSize = GetABankConflictSize();
        uint32_t rqdL1Size = aL1Size + bL1Size + aBankConflictSize * tbeTiling_.db_al1;
        fallback = rqdL1Size > compileInfo_.l1Size;
        OP_LOGD(inputParams_.opName, "aBankConflictSize: %d", aBankConflictSize);
        OP_LOGD(inputParams_.opName, "rqdL1Size: %d", rqdL1Size);
        auto usedCoreNum = mt.usedCoreNum;
        if (fallback) {
            matmul_tiling::PlatformInfo platformInfo = {platform_ascendc::SocVersion::ASCEND310P,
                static_cast<uint64_t>(compileInfo_.l1Size), static_cast<uint64_t>(compileInfo_.l0cSize),
                static_cast<uint64_t>(compileInfo_.ubSize), static_cast<uint64_t>(compileInfo_.l0aSize),
                static_cast<uint64_t>(compileInfo_.l0bSize)};
            matmul_tiling::MatmulApiTiling mm(platformInfo);
            OP_TILING_CHECK(InitTilingData(mm, fallback) != true,
                            CUBE_INNER_ERR_REPORT(inputParams_.opName, "Init tilingdata (fallback) failed."),
                            return false);
            tilingData_.params.ubSize = ubSize;
            mt.transLength = static_cast<int32_t>(ubSize >> 1);
            mt.usedCoreNum = usedCoreNum;
            return true;
        }
    }

    mt.shareL1Size = aL1Size + bL1Size + biasL1Size;
    printf("aL1Size,  bL1Size,  biasL1Size %d, %d, %d\n", aL1Size, bL1Size, biasL1Size);
    mt.shareUbSize = 0;
    tilingData_.params.ubSize = ubSize;
    return true;
}

int32_t QuantBatchMatmulV3Tiling::CalcND2NZSpace() const {
    auto &mt = tilingData_.matmulTiling;
    auto aDtypeSize = ge::GetSizeByDataType(inputParams_.aDtype);
    int32_t nd2nzSpace = mt.baseM * mt.baseK * mt.stepM * mt.stepKa * aDtypeSize;
    // ub bank confict
    if (ops::CeilAlign(mt.baseK* mt.stepKa, static_cast<int32_t>(ONE_BLK_SIZE)) % BANK_LEN == 0 &&
        ops::CeilDiv(static_cast<uint32_t>(mt.baseK* mt.stepKa), ONE_BLK_SIZE) < ONE_BLK_SIZE) {
        nd2nzSpace += mt.baseM * mt.stepM * aDtypeSize;
    }

    return nd2nzSpace;
}

void QuantBatchMatmulV3Tiling::PrintTilingData()
{
std::cout << "Function: " << __func__ << std::endl;
    if (CheckLogLevel(OP, DLOG_DEBUG) != 1) {
        return;
    }

    // auto &tiling = tilingData_.matmulTiling;
    // std::stringstream ss;
    // ss << " usedCoreNum: " << tiling.usedCoreNum << " M: " << tiling.M << " N: " << tiling.N
    //    << " Ka: " << tiling.Ka << " Kb: " << tiling.Kb << " singleCoreM: " << tiling.singleCoreM
    //    << " singleCoreN: " << tiling.singleCoreN << " singleCoreK: " << tiling.singleCoreK
    //    << " baseM: " << tiling.baseM << " baseN: " << tiling.baseN << " baseK: " << tiling.baseK
    //    << " depthA1: " << tiling.depthA1 << " depthB1: " << tiling.depthB1
    //    << " stepM: " << tiling.stepM << " stepN: " << tiling.stepN << " stepka: " << tiling.stepKa
    //    << " stepkb: " << tiling.stepKb << " isBias: " << tiling.isBias
    //    << " transLength: " << tiling.transLength
    //    << " iterateOrder: " << ((tiling.iterateOrder == 1) ? "orderM" : "orderN")
    //    << " shareMode: " << tiling.shareMode << " dbL0A: " << tiling.dbL0A
    //    << " dbL0B: " << tiling.dbL0B << " dbL0C: " << tiling.dbL0C
    //    << " usedL1Size: " << tiling.shareL1Size << " usedL0CSize: " << tiling.shareL0CSize
    //    << " usedUBSize: " << tiling.shareUbSize << " batchM: " << tiling.batchM
    //    << " batchN: " << tiling.batchN << " singleBatchM: " << tiling.singleBatchM
    //    << " singleBatchN: " << tiling.singleBatchN;
}

void QuantBatchMatmulV3Tiling::PrintTbeTiling()
{
std::cout << "Function: " << __func__ << std::endl;
    if (CheckLogLevel(OP, DLOG_DEBUG) != 1) {
        return;
    }

    optiling::CacheTilingData &tiling = tbeTiling_;
    std::stringstream ss;
    ss << "tiling_id: " << tiling.tiling_id << " n_cub: " << tiling.n_cub << " db_cub: " << tiling.db_cub
       << " m_l0: " << tiling.m_l0 << " k_l0: " << tiling.k_l0 << " n_l0: " << tiling.n_l0
       << " batch_dim: " << tiling.batch_dim << " n_dim: " << tiling.n_dim << " m_dim: " << tiling.m_dim
       << " k_dim: " << tiling.k_dim << " kal1_16: " << tiling.kal1_16 << " kbl1_16: " << tiling.kbl1_16
       << " kal1_factor: " << tiling.kal1_factor << " kbl1_factor: " << tiling.kbl1_factor << " m_al1: " << tiling.m_al1
       << " n_bl1: " << tiling.n_bl1 << " db_al1: " << tiling.db_al1 << " db_bl1: " << tiling.db_bl1
       << " k_aub: " << tiling.k_aub << " m_aub: " << tiling.m_aub << " db_aub: " << tiling.db_aub
       << " k_bub: " << tiling.k_bub << " n_bub: " << tiling.n_bub << " db_bub: " << tiling.db_bub
       << " aub_dim: " << tiling.aub_dim << " bub_dim: " << tiling.bub_dim << " m1_aub: " << tiling.m1_aub
       << " n1_bub: " << tiling.n1_bub << " k1_aub: " << tiling.k1_aub << " k1_bub: " << tiling.k1_bub
       << " m_aub_dim: " << tiling.m_aub_dim << " n_bub_dim: " << tiling.n_bub_dim << " k_aub_dim: " << tiling.k_aub_dim
       << " k_bub_dim: " << tiling.k_bub_dim << " k_org_dim: " << tiling.k_org_dim << " db_l0c: " << tiling.db_l0c
       << " batch_l0: " << tiling.batch_l0 << " batch_aub: " << tiling.batch_aub << " batch_bub: " << tiling.batch_bub
       << " batch_cub: " << tiling.batch_cub << " out_branch_flag: " << tiling.out_branch_flag
       << " bias_flag: " << tiling.bias_flag << " aub_multi_flag: " << tiling.aub_multi_flag
       << " bub_multi_flag: " << tiling.bub_multi_flag << " a_align_value: " << tiling.a_align_value
       << " b_align_value: " << tiling.b_align_value << " aub_align_bound: " << tiling.aub_align_bound
       << " bub_align_bound: " << tiling.bub_align_bound << " min_kl1_cmp_kl0: " << tiling.min_kl1_cmp_kl0
       << " al1_attach_flag: " << tiling.al1_attach_flag << " bl1_attach_flag: " << tiling.bl1_attach_flag
       << " abkl1_attach_flag: " << tiling.abkl1_attach_flag << " l0c_multi_batch: " << tiling.l0c_multi_batch
       << " m_single_core: " << tiling.m_single_core << " n_single_core: " << tiling.n_single_core
       << " flag_cub_solving_bank_conflict: " << tiling.flag_cub_solving_bank_conflict
       << " al1_full_load: " << tiling.al1_full_load << " bl1_full_load: " << tiling.bl1_full_load
       << " hf32_flag: " << tiling.hf32_flag << " zero_flag: " << tiling.zero_flag
       << " datatype_bf16: " << tiling.datatype_bf16 << " deq_scale_var: " << tiling.deq_scale_var;
}

void QuantBatchMatmulV3Tiling::PrintTilingParams() const
{
std::cout << "Function: " << __func__ << std::endl;
    if (CheckLogLevel(OP, DLOG_DEBUG) != 1) {
        return;
    }

    // QuantBatchMatmulV3Params& params = tilingData_.params;
    // std::stringstream ss;
    // ss << " batchA: " << params.batchA << " batchB: " << params.batchB << " batchC: " << params.batchC
    //     << " singleCoreBatch: " << params.singleCoreBatch << " isPerTensor: " << params.isPerTensor
    //     << " isPertoken: " << params.isPertoken << " biasThreeDim: " << params.biasThreeDim
    //     << " ubCalcM: " << params.ubCalcM << " ubCalcN: " << params.ubCalcN
    //     << " needUbBuffer: " << params.needUbBuffer << " realSingleCoreM: " << params.realSingleCoreM
    //     << " realSingleCoreN: " << params.realSingleCoreN << " biasDtype: " << params.biasDtype
    //     << " ubSize: " << params.ubSize;
    // OPS_LOG_D(inputParams_.opName, "QuantBatchMatmulV3Params params: %s", ss.str().c_str());
}

void QuantBatchMatmulV3Tiling::SpiltSingleCore(int32_t &singleCoreM, int32_t &singleCoreN)
{
std::cout << "Function: " << __func__ << std::endl;
    // 任意m,n方向无循环，KFC mm计算分区内不会S型计算，可以确定每次计算的起始点
    if (tilingData_.matmulTiling.baseM >= singleCoreM || tilingData_.matmulTiling.baseN >= singleCoreN) {
        return;
    }
    bool spiltM = ops::CeilDiv(singleCoreM, tilingData_.matmulTiling.baseM) <=
                    ops::CeilDiv(singleCoreN, tilingData_.matmulTiling.baseN);
    //  spilt singleCore down to baseM/N in one direction
    if (spiltM) {
        tilingData_.matmulTiling.singleCoreM = tilingData_.matmulTiling.baseM;
        singleCoreM = tilingData_.matmulTiling.baseM;
        tbeTiling_.m_al1 = 1;
        tilingData_.matmulTiling.depthA1 = ops::CeilDiv(tbeTiling_.kal1_16, tbeTiling_.k_l0) * tbeTiling_.m_al1 *
                                                tbeTiling_.db_al1;
        tilingData_.matmulTiling.stepM = tbeTiling_.m_al1;
    } else {
        tilingData_.matmulTiling.singleCoreN = tilingData_.matmulTiling.baseN;
        singleCoreN = tilingData_.matmulTiling.baseN;
        tbeTiling_.n_bl1 = 1;
        tilingData_.matmulTiling.depthB1 = ops::CeilDiv(tbeTiling_.kbl1_16, tbeTiling_.k_l0) * tbeTiling_.n_bl1 *
                                                tbeTiling_.db_bl1;
        tilingData_.matmulTiling.stepN = tbeTiling_.n_bl1;
    }
}


void QuantBatchMatmulV3Tiling::SpiltForWorkSpaceLimit(int32_t singleCoreM, int32_t singleCoreN, int32_t blockDim)
{
std::cout << "Function: " << __func__ << std::endl;
    int32_t maxSingleCoreM = std::max(singleCoreM, tilingData_.matmulTiling.baseM);
    int32_t maxSingleCoreN = std::max(singleCoreN, tilingData_.matmulTiling.baseN);
    if (isBf16Opt_ && inputParams_.isPertoken) {
        maxSingleCoreN = ops::CeilAlign(singleCoreN, tilingData_.matmulTiling.baseN);
    }
    inputParams_.bf16ExtreWorkSpaceSize = static_cast<uint64_t>(maxSingleCoreM) * static_cast<uint64_t>(maxSingleCoreN) *
                                              sizeof(int32_t) * static_cast<uint64_t>(blockDim);
    if (inputParams_.bf16ExtreWorkSpaceSize <= WORKSPACE_LIMIT) {
        return;
    }
    uint32_t singleCoreLimit = WORKSPACE_LIMIT / blockDim;
    uint64_t singleCoreShapeLimit = static_cast<uint64_t>(singleCoreLimit) / sizeof(int32_t);
    // N after M, minimum is baseM/baseN
    uint64_t spiltFactor = ops::CeilDiv(static_cast<uint64_t>(maxSingleCoreM) * maxSingleCoreN, singleCoreShapeLimit);
    uint64_t newSingleM = (ops::CeilDiv(static_cast<uint64_t>(maxSingleCoreM), static_cast<uint64_t>(BLOCK_CUBE))
                            / spiltFactor) * BLOCK_CUBE;
    newSingleM = std::max(newSingleM, static_cast<uint64_t>(tilingData_.matmulTiling.baseM));
    spiltFactor = ops::CeilDiv(static_cast<uint64_t>(newSingleM) * maxSingleCoreN,  singleCoreShapeLimit);
    uint64_t newSingleN = static_cast<uint64_t>
                            (ops::CeilDiv(ops::CeilDiv(maxSingleCoreN, tilingData_.matmulTiling.baseN),
                            static_cast<int32_t>(spiltFactor))) * tilingData_.matmulTiling.baseN;
    while (newSingleM * newSingleN > singleCoreShapeLimit) {
        newSingleN -= tilingData_.matmulTiling.baseN;
    }
    newSingleN = std::max(newSingleN, static_cast<uint64_t>(tilingData_.matmulTiling.baseN));
    tilingData_.matmulTiling.singleCoreM = newSingleM;
    tilingData_.matmulTiling.singleCoreN = newSingleN;
    if (static_cast<uint32_t>(tilingData_.matmulTiling.baseM * tbeTiling_.m_al1) > newSingleM) {
        tbeTiling_.m_al1 = 1;
        tilingData_.matmulTiling.depthA1 = ops::CeilDiv(tbeTiling_.kal1_16, tbeTiling_.k_l0) * tbeTiling_.m_al1 *
                                                tbeTiling_.db_al1;
        tilingData_.matmulTiling.stepM = tbeTiling_.m_al1;
    }
    if (static_cast<uint32_t>(tilingData_.matmulTiling.baseN * tbeTiling_.n_bl1) > newSingleN) {
        tbeTiling_.n_bl1 = 1;
        tilingData_.matmulTiling.depthB1 = ops::CeilDiv(tbeTiling_.kbl1_16, tbeTiling_.k_l0) * tbeTiling_.n_bl1 *
                                                tbeTiling_.db_bl1;

        tilingData_.matmulTiling.stepN = tbeTiling_.n_bl1;
    }
    inputParams_.bf16ExtreWorkSpaceSize = static_cast<uint64_t>(newSingleM) * static_cast<uint64_t>(newSingleN) * 
                                            sizeof(int32_t) * static_cast<uint64_t>(blockDim);
}

bool QuantBatchMatmulV3Tiling::GetUbDequantExtreSpace()
{
std::cout << "Function: " << __func__ << std::endl;
    int32_t singleCoreM = static_cast<int32_t>(tilingData_.params.realSingleCoreM);
    int32_t singleCoreN = static_cast<int32_t>(tilingData_.params.realSingleCoreN);

    // when M, N both have loops in singlecore/base, fixpipe order would be complex, split singlecore to
    // have only one direction with loop for now
    SpiltSingleCore(singleCoreM, singleCoreN);

    SpiltForWorkSpaceLimit(singleCoreM, singleCoreN, static_cast<int32_t>(tilingData_.matmulTiling.usedCoreNum));
    return true;
}

bool QuantBatchMatmulV3Tiling::CalcPertokenOptUbTiling()
{
std::cout << "Function: " << __func__ << std::endl;
    uint64_t ubSize = aicoreParams_.ubSize;
    uint64_t baseM = tbeTiling_.m_l0 * BLOCK_CUBE;
    uint32_t ubCalcN = static_cast<uint32_t>(tbeTiling_.n_l0) * BLOCK_CUBE;
    // input and ub out: mm out int32, ub out bf16/fp16
    uint64_t ubCalc = NUM_DB * ubCalcN * (sizeof(int32_t) + sizeof(int16_t));
    // BroadCast需要的临时空间，最小为256b，最大为：baseM * 32, baseM不会超过2048，不需要乘法溢出校验
    uint64_t needUbSize = baseM * ONE_BLK_SIZE;
    // veccalc: pertokenScale * scale -> (baseM * baseN) fp32, maxSize: 128KB, in ub each mLoop iteration
    needUbSize += baseM * ubCalcN * sizeof(float32_t);
    // input: pertokenScale, in ub each mLoop's iteration.
    needUbSize += ops::CeilAlign(baseM, 8UL) * sizeof(float32_t); // 8: 32 / sizeof(fp32)
    if (!inputParams_.isPerTensor) {
        // input: scale, fp32: db * sizeof(fp32); bf16：db * sizeof(bf16) + veccalc sizeof(fp32) -> 2 * 4
        needUbSize += NUM_DB * ubCalcN * sizeof(float32_t);
    }
    if (inputParams_.biasDtype != ge::DT_INT32) {
        // input: bias bf16 fp16 fp32
        needUbSize += NUM_DB * ubCalcN * ge::GetSizeByDataType(inputParams_.biasDtype);
        // veccalc: bias fp32
        needUbSize += ubCalcN * sizeof(float32_t);
    }
    OP_TILING_CHECK(needUbSize >= ubSize,
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName, "there is no proper ub tiling when m(%lu) pertoken opt", inputParams_.mSize),
                    return false);

    ubSize -= needUbSize;
    // 已知ubCalcN, 求解还能放得下的ubCalcM
    // veccalc: int32 -> fp32
    ubCalc += ubCalcN * sizeof(float32_t);
    uint32_t ubCalcM = std::min(std::min(ubSize / ubCalc, baseM), inputParams_.mSize);
    OP_TILING_CHECK(ubCalcM == 0,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "failed to calc ubCalcM(0) with ubCalcN(%u)", ubCalcN),
                    return false);
    tilingData_.params.ubCalcM = ubCalcM;
    tilingData_.params.ubCalcN = ubCalcN;
    return true;
}

bool QuantBatchMatmulV3Tiling::CalcUbTiling()
{
std::cout << "Function: " << __func__ << std::endl;
    if (isBf16Opt_ && inputParams_.isPertoken) {
        return CalcPertokenOptUbTiling();
    }
    return CalcUbTiling(static_cast<uint32_t>(tbeTiling_.n_l0) * BLOCK_CUBE,
                        static_cast<uint32_t>(tbeTiling_.m_l0) * BLOCK_CUBE);
}

bool QuantBatchMatmulV3Tiling::CalcUbTiling(uint32_t baseN, uint32_t baseM)
{
std::cout << "Function: " << __func__ << std::endl;
    uint64_t ubSize = aicoreParams_.ubSize;
    uint64_t needUbSize = 0;
    uint32_t ubCalcN = baseN;
    // src(int32) + scale(fp32/bf16) + pertoken(fp32) + out(fp16/bf16) + veccalc, in and out need double buffer
    // int16_t reprersent bf16, input src + output dst + veccalc dequant api
    uint64_t ubCalc = (NUM_DB * (sizeof(int32_t) + sizeof(int16_t)) + UB_EXTRE_BYTE) * ubCalcN;
    // input: scale perchannel
    if (!inputParams_.isPerTensor) {
        ubCalc += NUM_DB * ge::GetSizeByDataType(inputParams_.scaleDtype)* ubCalcN;
    }
    if (inputParams_.isPertoken || (inputParams_.biasDtype != ge::DT_INT32)) {
        // veccalc: dequant api dst fp32
        ubCalc += sizeof(float) * ubCalcN;
    }
    if (inputParams_.isPertoken) {
        // veccalc: BroadCast需要的临时空间，最小为256b，最大为align(ubM, 8) * 32b, 按照baseM先算
        // baseM不会超过2048，不需要乘法溢出校验
        needUbSize += baseM * ONE_BLK_SIZE;
    }
    if (inputParams_.isPertoken) {
        // input: pertokenScale fp32
        ubCalc += NUM_DB * sizeof(float);
        // 7: to comfirm that pertokenScale 32B(8, fp32) aligned, up to 7, eg: 1->8
        needUbSize += NUM_DB * sizeof(float) * 7;
        // veccalc: mul(* pertokenScale) fp32 m * n, res of broadcast
        ubCalc += sizeof(float) * ubCalcN;
    }
    if (inputParams_.biasDtype != ge::DT_INT32) {
        // veccalc: fp32 out muls fp32 bias
        ubCalc += sizeof(float) * ubCalcN;
        // input: bias bf16/fp16/fp32, veccalc: bias fp32
        needUbSize += NUM_DB * ge::GetSizeByDataType(inputParams_.biasDtype) * ubCalcN + sizeof(float) * ubCalcN;
    }
    OP_TILING_CHECK(needUbSize >= ubSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "there is no proper ub tiling when m(%lu) n(%lu) baseM(%u) baseN(%u)",
                                          inputParams_.mSize, inputParams_.nSize, baseM, baseN),
                    return false);
    ubSize -= needUbSize;
    uint32_t ubCalcM = std::min(std::min(ubSize / ubCalc, static_cast<uint64_t>(baseM)), inputParams_.mSize);
    OP_TILING_CHECK(ubCalcM == 0,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "failed to calc ubCalcM(0) with ubCalcN(%u)", ubCalcN),
                    return false);
    tilingData_.params.ubCalcN = ubCalcN;
    tilingData_.params.ubCalcM = ubCalcM;
    tilingData_.params.needUbBuffer = ubCalcN * ubCalcM * UB_EXTRE_BYTE;
    return true;
}

bool QuantBatchMatmulV3Tiling::NeedAtomiClean() const {
    if (!compileInfo_.supportL0c2Out) {
        uint32_t alignSize = ONE_BLK_SIZE / ge::GetSizeByDataType(inputParams_.cDtype);

        uint32_t baseN = static_cast<uint32_t>(tilingData_.matmulTiling.baseN);
        uint32_t singleCoreN = static_cast<uint32_t>(tilingData_.matmulTiling.singleCoreN);
        if (baseN < alignSize || CalcTailSize(singleCoreN, baseN) < alignSize) {
            return true;
        }

        uint32_t nDim = ops::CeilDiv(static_cast<uint32_t>(inputParams_.nSize), singleCoreN);
        uint32_t tailSingleCoreN = inputParams_.nSize - (nDim - 1) * singleCoreN;
        return CalcTailSize(tailSingleCoreN, baseN) < alignSize;
    } else {
        uint32_t singleCoreK = static_cast<uint32_t>(tilingData_.matmulTiling.singleCoreK);
        return singleCoreK < static_cast<uint32_t>(inputParams_.kSize);
    }
}

}  // namespace optiling
