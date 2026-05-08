/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file pp_matmul_w8a8_default.cc
 * \brief
 */
#include "pp_matmul_w8a8_default.h"
#include "pp_matmul_w8a8_common_tiling.h"
#include "pp_matmul_w8a8_tiling.h"

#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"

namespace {
constexpr uint64_t CONST_3 = 3;
constexpr uint64_t CONST_4 = 4;
constexpr uint64_t CONST_16 = 16;
constexpr uint64_t CONST_32 = 32;
constexpr uint64_t CONST_256 = 256;
constexpr uint64_t CONST_512 = 512;
constexpr size_t DIM_0 = 0;
constexpr size_t DIM_1 = 1;
constexpr size_t DIM_2 = 2;
constexpr size_t DIM_3 = 3;
constexpr size_t DIM_4 = 4;
constexpr size_t DIM_5 = 5;
constexpr size_t DIM_6 = 6;
constexpr uint32_t DTYPE_BIT_COUNT = 2;
constexpr uint32_t FORMAT_BIT_COUNT = 1;
constexpr uint32_t INPUT_BIT_COUNT = 2;
constexpr uint32_t QUANT_MODE_BIT_COUNT = 2;
constexpr uint32_t MAX_MOCK_ATTR_NUM = 4;

constexpr uint64_t L1_DESCALE_BUFFER_SIZE_MAX = 6144;
constexpr uint64_t L0AB_PINGPONG_BUFFER_LEN_FP16 = 131072;
constexpr uint64_t L1AB_PINGPONG_BUFFER_LEN_INT8_SPARSE = 160*1024;
constexpr uint32_t TRANS_B_MASK = 0b1000;

const std::map<ge::DataType, uint32_t> G_DTYPE_MAP = {
    {ge::DT_INT8, 0u}, {ge::DT_FLOAT16, 1u}, {ge::DT_BF16, 2u}};
const std::map<ge::Format, uint32_t> G_FORMAT_MAP = {
    {ge::FORMAT_ND, 0u}, {ge::FORMAT_FRACTAL_NZ, 1u}};

/**
 * 获取矩阵A中的m值
 */
uint64_t GetATensorM(gert::Shape inputAStorageShape, bool transA) {
    size_t inputADimNums = inputAStorageShape.GetDimNum();
    if (inputADimNums == DIM_2) {
        return transA ? inputAStorageShape[DIM_1] : inputAStorageShape[DIM_0];
    } else if (inputADimNums == DIM_3) {
        return transA ? inputAStorageShape[DIM_2] : inputAStorageShape[DIM_1];
    }
    return 0;
}

/**
 * 获取矩阵A中的k值
 */
uint64_t GetATensorK(gert::Shape inputAStorageShape, bool transA) {
    size_t inputADimNums = inputAStorageShape.GetDimNum();
    if (inputADimNums == DIM_2) {
        return transA ? inputAStorageShape[DIM_0] : inputAStorageShape[DIM_1];
    } else if (inputADimNums == DIM_3) {
        return transA ? inputAStorageShape[DIM_1] : inputAStorageShape[DIM_2];
    }
    return 0;
}

/**
 * 获取矩阵C中的n值
 */
uint64_t GetCTensorN(gert::Shape outputCStorageShape) {
    size_t outputCDimNums = outputCStorageShape.GetDimNum();
    if (outputCDimNums == DIM_2) {
        return outputCStorageShape[DIM_1];
    } else if (outputCDimNums == DIM_3) {
        return outputCStorageShape[DIM_2];
    }
    return 0;
}
}

namespace optiling {
namespace pp_matmul_w8a8 {

bool isI8Bf16Kernel(const MatMulInfo &mmInfo){
    bool isI8Bf16 = mmInfo.dtypeC == ge::DT_BF16;
    bool isI8Fp16 = mmInfo.dtypeC == ge::DT_FLOAT16 && mmInfo.quantMode == QuantMode::PER_TOKEN_SYMM;
    return isI8Bf16 || isI8Fp16;
}

void PpMatmulW8A8DefaultTilingData::SetBaseShape(uint64_t batchSize, uint64_t m, uint64_t k, uint64_t n) {
    opShape.batchSize = batchSize;
    opShape.m = m;
    opShape.k = k;
    opShape.n = n;
}

void PpMatmulW8A8DefaultTilingData::SetBaseOp910b(uint64_t coreNum, uint64_t l0cSize, uint64_t mBase, uint64_t nBase, const MatMulInfo &mmInfo) {
    if (mLoop == 1uL && mmInfo.transB && static_cast<uint64_t>(coreLoop % coreNum) <
                                static_cast<uint64_t>(coreNum / CONST_4) * CONST_3) {
        mBase = RoundUp(opShape.m, CONST_16);
        opShape.m0 = mBase;
        uint64_t maxN0 = l0cSize / (mBase * sizeof(float));
        maxN0 = maxN0 < CONST_256 ? maxN0 : CONST_256;
        uint64_t x = CeilDiv(opShape.n, coreNum);
        uint64_t y = CeilDiv(x, maxN0);
        nBase = RoundUp(CeilDiv(x, y), CONST_16);
        uint64_t rqdL0CSize = mBase * nBase * sizeof(float);
        if (rqdL0CSize < l0cSize &&
            (mBase + nBase) * CONST_256 * sizeof(uint16_t) < L1AB_PINGPONG_BUFFER_SIZE) {
            opShape.n0 = nBase;
            nLoop = CeilDiv(opShape.n, opShape.n0);
            coreLoop = opShape.batchSize * nLoop;
        }
    }
}

void PpMatmulW8A8DefaultTilingData::SetBaseOp310p(uint64_t coreNum, uint64_t l0cSize, uint64_t mBase, uint64_t nBase, const MatMulInfo &mmInfo) {
    if (mLoop == 1uL && (tilingK == 0u) && mmInfo.transB && static_cast<uint64_t>(coreLoop % coreNum) < static_cast<uint64_t>(coreNum / CONST_4) * CONST_3) {
        uint32_t x = CeilDiv(opShape.n, coreNum);
        uint32_t y = CeilDiv(x, CONST_256);
        nBase = RoundUp(CeilDiv(x, y), CONST_16);
        if (mBase * nBase * sizeof(float) < l0cSize) {
            opShape.n0 = nBase;
            nLoop = CeilDiv(opShape.n, opShape.n0);
            coreLoop = opShape.batchSize * nLoop;
        }
    }
}

void PpMatmulW8A8DefaultTilingData::SetBaseOp(uint64_t coreNum, uint64_t l0cSize, uint64_t mBase, uint64_t nBase, const MatMulInfo &mmInfo) {
    opShape.m0 = mBase;
    opShape.n0 = nBase;
    mLoop = CeilDiv(opShape.m, opShape.m0);
    nLoop = CeilDiv(opShape.n, opShape.n0);
    coreLoop = opShape.batchSize * mLoop * nLoop;
    if (is310pFlag){
        SetBaseOp310p(coreNum, l0cSize, mBase, nBase, mmInfo);
    }else {
        SetBaseOp910b(coreNum, l0cSize, mBase, nBase, mmInfo);
    }
    blockDim = std::min(coreLoop, coreNum);
}

void PpMatmulW8A8DefaultTilingData::SetTilingKey(const MatMulInfo &mmInfo, uint64_t swizzleDirect, uint64_t enSplitK) {
    if (isI8Bf16Kernel(mmInfo)){
        tilingKey = swizzleDirect;
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.transA);
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.transB);
        tilingKey = (tilingKey << 3) + G_DTYPE_MAP.at(mmInfo.dtypeA); // 3bit for dtypeA.
        tilingKey = (tilingKey << 3) + G_DTYPE_MAP.at(mmInfo.dtypeB); // 3bit for dtypeB.
        tilingKey = (tilingKey << 3) + G_DTYPE_MAP.at(mmInfo.dtypeC); // 3bit for dtypeC.
        tilingKey = (tilingKey << 1) + G_FORMAT_MAP.at(mmInfo.formatA);
        tilingKey = (tilingKey << 1) + G_FORMAT_MAP.at(mmInfo.formatB);
        tilingKey = (tilingKey << 1) + G_FORMAT_MAP.at(mmInfo.formatC);
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.biasFlag);
    }else {
        tilingKey = swizzleDirect;
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.transA);
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.transB);
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.isInt8);
        tilingKey = (tilingKey << 1) + static_cast<uint32_t>(mmInfo.biasFlag);
        tilingKey = (tilingKey << 1) + enSplitK;
    }  
}

void PpMatmulW8A8DefaultTilingData::End910b(const MatMulInfo &mmInfo) {
    uint64_t cubeBlockSize = mmInfo.isInt8 ? CUBE_BLOCK_SIZE_INT8 : CUBE_BLOCK_SIZE;
    uint64_t kBlockSize = mmInfo.isInt8 ? BLOCK_SIZE_INT8_K : BLOCK_SIZE;
    uint64_t scaleBlockSize = mmInfo.isInt8 ? L1_DESCALE_BUFFER_SIZE_MAX : 0UL;
    uint64_t shapeSum = opShape.m0 + opShape.n0;
    if (mmInfo.isInt8 && (mmInfo.transA || !mmInfo.transB)) {
        shapeSum = RoundUp(opShape.m0, CONST_32) + RoundUp(opShape.n0, CONST_32);
    }
    uint64_t k0Max = shapeSum == 0UL? L1AB_PINGPONG_BUFFER_SIZE
                    : static_cast<uint64_t>(static_cast<float>(L1AB_PINGPONG_BUFFER_SIZE - scaleBlockSize)
                                            / (shapeSum * mmInfo.inDtype));
    opShape.k0 = k0Max < cubeBlockSize ? RoundDown(k0Max, kBlockSize) : RoundDown(k0Max, cubeBlockSize);
    if (opShape.k0 > CONST_512) {
        opShape.k0 = RoundDown(opShape.k0, CONST_512);
    }
}

void PpMatmulW8A8DefaultTilingData::End310p(const MatMulInfo &mmInfo) {
    uint32_t l1AbPpBuffLen = L0AB_PINGPONG_BUFFER_LEN_FP16; 
    if (mmInfo.isCompress) {
        l1AbPpBuffLen = L1AB_PINGPONG_BUFFER_LEN_INT8_SPARSE;
        uint32_t compressNTile = CeilDiv((opShape.n % opShape.n0), CONST_16) % mmInfo.tilingN;
        compressOverlapN = compressNTile == 0 ? 0 : mmInfo.tilingN - compressNTile;
        tilingK = mmInfo.tilingK;
        tilingN = mmInfo.tilingN;
    }
    uint64_t shapeCount = opShape.m0 + opShape.n0;
    uint32_t k0Max = (shapeCount == 0) ? l1AbPpBuffLen : (l1AbPpBuffLen / shapeCount);
    uint32_t k0Init = mmInfo.isCompress ? mmInfo.tilingK * BLOCK_SIZE_INT8_K : CONST_256;
    opShape.k0 = k0Max < k0Init ? k0Max / CONST_16 * CONST_16   : k0Max / k0Init * k0Init;
}

void PpMatmulW8A8DefaultTilingData::End(const MatMulInfo &mmInfo) {
    if (is310pFlag){
        End310p(mmInfo);
    }else {
        End910b(mmInfo);
    }
    kLoop = CeilDiv(opShape.k, opShape.k0);
}

bool PpMatmulW8A8Default::GetMatMulInfo()
{
    size_t idxA = DIM_0;
    size_t idxB = idxA + static_cast<size_t>(DIM_1);
    size_t idxC = DIM_0;
    size_t idxBias = idxB + static_cast<size_t>(DIM_1);
    size_t idxPertoken = idxBias + static_cast<size_t>(DIM_2);

    OP_TILING_CHECK(context_->GetInputShape(idxA) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Shape of input matmul A should not be nullptr!"), return false);
    auto inputAStorageShape = context_->GetInputShape(idxA)->GetStorageShape();
    OP_TILING_CHECK(context_->GetOutputShape(idxC) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Shape of output matmul C should not be nullptr!"), return false);
    auto outputCStorageShape = context_->GetOutputShape(idxC)->GetStorageShape();
    OP_TILING_CHECK(context_->GetInputDesc(idxA) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Desc of input matmul A should not be nullptr!"), return false);
    matMulInfo_.formatA = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(idxA)->GetStorageFormat()));
    OP_TILING_CHECK(context_->GetInputDesc(idxB) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Desc of input matmul B should not be nullptr!"), return false);
    matMulInfo_.formatB = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(idxB)->GetStorageFormat()));
    OP_TILING_CHECK(context_->GetOutputDesc(idxC) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Desc of output matmul C should not be nullptr!"), return false);
    matMulInfo_.formatC = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetOutputDesc(idxC)->GetStorageFormat()));
    matMulInfo_.dtypeA = context_->GetInputDesc(idxA)->GetDataType();
    matMulInfo_.dtypeB = context_->GetInputDesc(idxB)->GetDataType();
    matMulInfo_.dtypeC = context_->GetOutputDesc(idxC)->GetDataType();
    matMulInfo_.isInt8 = (matMulInfo_.dtypeA == ge::DT_INT8);
    matMulInfo_.biasFlag = context_->GetOptionalInputDesc(idxBias) != nullptr;
    OP_TILING_CHECK(context_->GetAttrs() == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Attrs should not be nullptr!"), return false);
    OP_TILING_CHECK(context_->GetAttrs()->GetAttrPointer<bool>(DIM_0) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Attr transposeA should not be nullptr!"), return false);
    matMulInfo_.transA = *context_->GetAttrs()->GetAttrPointer<bool>(DIM_0);
    OP_TILING_CHECK(context_->GetAttrs()->GetAttrPointer<bool>(DIM_1) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Attr transposeB should not be nullptr!"), return false);
    matMulInfo_.transB = *context_->GetAttrs()->GetAttrPointer<bool>(DIM_1);

    size_t inputADimNums = inputAStorageShape.GetDimNum();
    if (ppmatmulw8a8DefaultTilingData_.is310pFlag) {
        if (inputADimNums == DIM_3) {
            matMulInfo_.batchSize = 1;
        } else if (inputADimNums == DIM_4)
        {
            matMulInfo_.batchSize = static_cast<uint32_t>(inputAStorageShape[0]);
        }
    } else {
        if (inputADimNums == DIM_2) { // 2: [M, K]
            matMulInfo_.batchSize = 1;
        } else if (inputADimNums == DIM_3) { // 3: [B, M, K]
            matMulInfo_.batchSize = static_cast<uint32_t>(inputAStorageShape[0]);
        }
    }

    auto attrs = context_->GetAttrs();
    size_t numAttrs = attrs->GetAttrNum();
    //310p上输入NZ格式需要获取originShape计算，判定参数<=4时从canndev取参，否则从atb取参
    if (!ppmatmulw8a8DefaultTilingData_.is310pFlag) {
        matMulInfo_.m = GetATensorM(inputAStorageShape, matMulInfo_.transA);
        matMulInfo_.k = GetATensorK(inputAStorageShape, matMulInfo_.transA);
        matMulInfo_.n = GetCTensorN(outputCStorageShape);
    }else if(numAttrs <= MAX_MOCK_ATTR_NUM){
        auto inputAOriginShape = context_->GetInputShape(idxA)->GetOriginShape();
        auto outputCOriginShape = context_->GetOutputShape(idxC)->GetOriginShape();
        matMulInfo_.m = GetATensorM(inputAOriginShape, matMulInfo_.transA);
        matMulInfo_.k = GetATensorK(inputAOriginShape, matMulInfo_.transA);
        matMulInfo_.n = GetCTensorN(outputCOriginShape);
        if (numAttrs == MAX_MOCK_ATTR_NUM){
            OP_TILING_CHECK(context_->GetAttrs()->GetAttrPointer<uint32_t>(DIM_2) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                            "Attr tilingK should not be nullptr!"),  return false);
            matMulInfo_.tilingK = *context_->GetAttrs()->GetAttrPointer<uint32_t>(DIM_2);
            OP_TILING_CHECK(context_->GetAttrs()->GetAttrPointer<uint32_t>(DIM_3) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                            "Attr tilingN should not be nullptr!"),  return false);
            matMulInfo_.tilingN = *context_->GetAttrs()->GetAttrPointer<uint32_t>(DIM_3);
        }
    }else{
        OP_TILING_CHECK(attrs->GetAttrPointer<gert::ContinuousVector>(2) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                            "oriShape should not be nullptr!"),  return false);
        auto oriShape = static_cast<const int64_t*>(attrs->GetAttrPointer<gert::ContinuousVector>(2)->GetData());
        matMulInfo_.m = oriShape[0];
        matMulInfo_.k = oriShape[1];
        matMulInfo_.n = oriShape[2];

        OP_TILING_CHECK(attrs->GetAttrPointer<uint32_t>(DIM_5) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                            "Attr tilingK should not be nullptr!"),  return false);
        matMulInfo_.tilingK = *(attrs->GetAttrPointer<uint32_t>(DIM_5));
        OP_TILING_CHECK(attrs->GetAttrPointer<uint32_t>(DIM_6) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                            "Attr tilingN should not be nullptr!"),  return false);
        matMulInfo_.tilingN = *(attrs->GetAttrPointer<uint32_t>(DIM_6));
    }

    OP_TILING_CHECK(matMulInfo_.batchSize == 0 || matMulInfo_.m == 0 || matMulInfo_.k == 0 || matMulInfo_.n == 0, 
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "Shape value(b, m, k, n) of matmul should not be zero!"), 
                    return false);

    ppmatmulw8a8DefaultTilingData_.tilingK = matMulInfo_.tilingK;
    ppmatmulw8a8DefaultTilingData_.tilingN = matMulInfo_.tilingN;
    matMulInfo_.isCompress = (matMulInfo_.tilingK > 0 && matMulInfo_.tilingN > 0);
    if (!matMulInfo_.isCompress && context_->GetOptionalInputDesc(idxPertoken) != nullptr) {
        matMulInfo_.quantMode = QuantMode::PER_TOKEN_SYMM;
    }

    ppmatmulw8a8DefaultTilingData_.needApplyWorkspace = isI8Bf16Kernel(matMulInfo_);
    return true;
}

bool PpMatmulW8A8Default::GetHardwareInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE("[PpMatmulW8A8]", "platformInfo is nullptr");
        return false;
    }
    HardwareInfo hardwareInfo;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    platformInfo->GetPlatformRes("version", "SoC_version", hardwareInfo.socVersionStr);

    hardwareInfo.coreNum = static_cast<uint64_t>(ascendcPlatform.GetCoreNumAic());
    hardwareInfo.socVersion = ascendcPlatform.GetSocVersion();
    
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, hardwareInfo.l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, hardwareInfo.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, hardwareInfo.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, hardwareInfo.l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, hardwareInfo.l0cSize);
    hardwareInfo_ = hardwareInfo;

    ppmatmulw8a8DefaultTilingData_.is310pFlag = hardwareInfo.socVersion == platform_ascendc::SocVersion::ASCEND310P;
    return true;
}

bool PpMatmulW8A8Default::GetBestKernel() {
    std::unordered_map<platform_ascendc::SocVersion, uint32_t> archTypeMap = {{platform_ascendc::SocVersion::ASCEND310P, 0},
                                                                              {platform_ascendc::SocVersion::ASCEND910, 0},
                                                                              {platform_ascendc::SocVersion::ASCEND310B, 0},
                                                                              {platform_ascendc::SocVersion::ASCEND910B, 1}
                                                                             };

    std::unordered_map<ge::Format, uint32_t> formatMap = {{ge::Format::FORMAT_ND, 0}, {ge::Format::FORMAT_FRACTAL_NZ, 1}};
    std::unordered_map<ge::DataType, uint32_t> dtypeMap = {{ge::DT_INT8, 0},
                                                            {ge::DT_FLOAT16, 1},
                                                            {ge::DT_BF16, 2},
                                                            {ge::DT_FLOAT, 3}
                                                           };
    OP_TILING_CHECK(archTypeMap.find(hardwareInfo_.socVersion) == archTypeMap.end(),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "Unsupported platform."),
                    return false);
    OP_TILING_CHECK(formatMap.find(matMulInfo_.formatA) == formatMap.end(),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "Unsupported format of matrix A."),
                    return false);
    OP_TILING_CHECK(dtypeMap.find(matMulInfo_.dtypeA) == dtypeMap.end(),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "Unsupported dtype of matrix A."),
                    return false);
    OP_TILING_CHECK(formatMap.find(matMulInfo_.formatB) == formatMap.end(),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "Unsupported format of matrix B."),
                    return false);
    OP_TILING_CHECK(dtypeMap.find(matMulInfo_.dtypeB) == dtypeMap.end(),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "Unsupported dtype of matrix B."),
                    return false);
    kernelKey_ = archTypeMap[hardwareInfo_.socVersion];
    kernelKey_ = (kernelKey_ << DTYPE_BIT_COUNT) + dtypeMap[matMulInfo_.dtypeA];
    kernelKey_ = (kernelKey_ << DTYPE_BIT_COUNT) + dtypeMap[matMulInfo_.dtypeB];
    kernelKey_ = (kernelKey_ << DTYPE_BIT_COUNT) + dtypeMap[matMulInfo_.dtypeC];
    kernelKey_ = (kernelKey_ << FORMAT_BIT_COUNT) + formatMap[matMulInfo_.formatA];
    kernelKey_ = (kernelKey_ << FORMAT_BIT_COUNT) + formatMap[matMulInfo_.formatB];
    kernelKey_ = (kernelKey_ << FORMAT_BIT_COUNT) + formatMap[matMulInfo_.formatC];
    kernelKey_ = (kernelKey_ << QUANT_MODE_BIT_COUNT) + static_cast<uint32_t>(matMulInfo_.quantMode);
    OP_LOGD(context_->GetNodeName(), "kernelKey: %ld.", kernelKey_);
    return true;
}

bool PpMatmulW8A8Default::GetMatMulTilingData()
{
    ppmatmulw8a8DefaultTilingData_.SetBaseShape(matMulInfo_.batchSize, matMulInfo_.m, matMulInfo_.k, matMulInfo_.n);
    ppmatmulw8a8DefaultTilingData_.SetTilingKey(matMulInfo_, 0, 0); // init tilingkey with transA transB.
    OpShape opShape = ppmatmulw8a8DefaultTilingData_.opShape;
    if (opShape.m < opShape.n) {
        TilingFunc<false, OpShape, PpMatmulW8A8DefaultTilingData, HardwareInfo, MatMulInfo>(opShape, ppmatmulw8a8DefaultTilingData_, hardwareInfo_, matMulInfo_, matMulInfo_.isCompress, matMulInfo_.tilingN);
    } else {
        TilingFunc<true, OpShape, PpMatmulW8A8DefaultTilingData, HardwareInfo, MatMulInfo>(opShape, ppmatmulw8a8DefaultTilingData_, hardwareInfo_, matMulInfo_, matMulInfo_.isCompress, matMulInfo_.tilingN);
    }
    uint64_t direct = Swizzl<PpMatmulW8A8DefaultTilingData>(ppmatmulw8a8DefaultTilingData_);
    ppmatmulw8a8DefaultTilingData_.End(matMulInfo_);
    ppmatmulw8a8DefaultTilingData_.SetTilingKey(matMulInfo_, direct, 0);   
    return true;
}

ge::graphStatus PpMatmulW8A8Default::DoTiling() {
    std::map<ge::DataType, float> dTypeMap = {
        {ge::DT_INT8, 1.0}, {ge::DT_FLOAT16, 2.0}, {ge::DT_BF16, 2.0}};

    OP_TILING_CHECK(context_->GetInputDesc(0) == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "Desc of input matmul A should not be nullptr!"), return ge::GRAPH_FAILED);
    auto inputDType = context_->GetInputDesc(0)->GetDataType();
    matMulInfo_.inDtype = dTypeMap[inputDType];

    if (!(GetHardwareInfo() && GetMatMulInfo() && GetBestKernel() && GetMatMulTilingData())){
         return ge::GRAPH_FAILED;
    }
    PrintTiling();
    return ge::GRAPH_SUCCESS;
}

void PpMatmulW8A8Default::PrintTiling() {
    OP_LOGD(context_->GetNodeName(), "kernelKey: %ld.", kernelKey_);
    OP_LOGD(context_->GetNodeName(), "batchSize: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.batchSize);
    OP_LOGD(context_->GetNodeName(), "m: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.m);
    OP_LOGD(context_->GetNodeName(), "k: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.k);
    OP_LOGD(context_->GetNodeName(), "n: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.n);
    OP_LOGD(context_->GetNodeName(), "m0: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.m0);
    OP_LOGD(context_->GetNodeName(), "k0: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.k0);
    OP_LOGD(context_->GetNodeName(), "n0: %ld.", ppmatmulw8a8DefaultTilingData_.opShape.n0);
    OP_LOGD(context_->GetNodeName(), "mLoop: %ld.", ppmatmulw8a8DefaultTilingData_.mLoop);
    OP_LOGD(context_->GetNodeName(), "kLoop: %ld.", ppmatmulw8a8DefaultTilingData_.kLoop);
    OP_LOGD(context_->GetNodeName(), "nLoop: %ld.", ppmatmulw8a8DefaultTilingData_.nLoop);
    OP_LOGD(context_->GetNodeName(), "coreLoop: %ld.", ppmatmulw8a8DefaultTilingData_.coreLoop);
    OP_LOGD(context_->GetNodeName(), "swizzlCount: %ld.", ppmatmulw8a8DefaultTilingData_.swizzlCount);
    OP_LOGD(context_->GetNodeName(), "tilingKey: %d.", ppmatmulw8a8DefaultTilingData_.tilingKey);
    OP_LOGD(context_->GetNodeName(), "blockDim: %ld.", ppmatmulw8a8DefaultTilingData_.blockDim);
    OP_LOGD(context_->GetNodeName(), "swizzlDirect: %ld.", ppmatmulw8a8DefaultTilingData_.swizzlDirect);
    OP_LOGD(context_->GetNodeName(), "splitk: %ld.", ppmatmulw8a8DefaultTilingData_.splitk);
    OP_LOGD(context_->GetNodeName(), "enShuffleK: %ld.", ppmatmulw8a8DefaultTilingData_.enShuffleK);
    OP_LOGD(context_->GetNodeName(), "tilingK: %d.", ppmatmulw8a8DefaultTilingData_.tilingK);
    OP_LOGD(context_->GetNodeName(), "tilingN: %d.", ppmatmulw8a8DefaultTilingData_.tilingN);
    OP_LOGD(context_->GetNodeName(), "compressOverlapN: %d.", ppmatmulw8a8DefaultTilingData_.compressOverlapN);
    OP_LOGD(context_->GetNodeName(), "quantMode: %d.", static_cast<uint32_t>(ppmatmulw8a8DefaultTilingData_.quantMode));
}

ge::graphStatus PpMatmulW8A8Default::PostTiling() {
    context_->SetTilingKey(kernelKey_);
    context_->SetBlockDim(ppmatmulw8a8DefaultTilingData_.blockDim);

    PpMatmulW8A8TilingData tilingData;
    tilingData.set_batch(ppmatmulw8a8DefaultTilingData_.opShape.batchSize);
    tilingData.set_m(ppmatmulw8a8DefaultTilingData_.opShape.m);
    tilingData.set_k(ppmatmulw8a8DefaultTilingData_.opShape.k);
    tilingData.set_n(ppmatmulw8a8DefaultTilingData_.opShape.n);
    tilingData.set_m0(ppmatmulw8a8DefaultTilingData_.opShape.m0);
    tilingData.set_k0(ppmatmulw8a8DefaultTilingData_.opShape.k0);
    tilingData.set_n0(ppmatmulw8a8DefaultTilingData_.opShape.n0);
    tilingData.set_mLoop(ppmatmulw8a8DefaultTilingData_.mLoop);
    tilingData.set_kLoop(ppmatmulw8a8DefaultTilingData_.kLoop);
    tilingData.set_nLoop(ppmatmulw8a8DefaultTilingData_.nLoop);
    tilingData.set_coreLoop(ppmatmulw8a8DefaultTilingData_.coreLoop);
    tilingData.set_swizzlCount(ppmatmulw8a8DefaultTilingData_.swizzlCount);
    tilingData.set_tilingKey(ppmatmulw8a8DefaultTilingData_.tilingKey);
    tilingData.set_blockDim(ppmatmulw8a8DefaultTilingData_.blockDim);
    tilingData.set_swizzlDirect(ppmatmulw8a8DefaultTilingData_.swizzlDirect);
    tilingData.set_splitk(ppmatmulw8a8DefaultTilingData_.splitk);
    tilingData.set_enShuffleK(ppmatmulw8a8DefaultTilingData_.enShuffleK);
    tilingData.set_tilingK(ppmatmulw8a8DefaultTilingData_.tilingK);
    tilingData.set_tilingN(ppmatmulw8a8DefaultTilingData_.tilingN);
    tilingData.set_compressOverlapN(ppmatmulw8a8DefaultTilingData_.compressOverlapN);
    tilingData.set_quantMode(static_cast<uint32_t>(matMulInfo_.quantMode));
    
    OP_TILING_CHECK(context_->GetRawTilingData() == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), 
                    "context GetRawTilingData() should not be nullptr!"), return ge::GRAPH_FAILED);

    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                            context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace pp_matmul_w8a8
} // namespace optiling