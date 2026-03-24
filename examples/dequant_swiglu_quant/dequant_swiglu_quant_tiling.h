/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 * KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the
 * License.
 */

#ifndef __DSQ_TILING_H__
#define __DSQ_TILING_H__
#include <iostream>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "tiling/platform/platform_ascendc.h"
#include "op_kernel/dequant_swiglu_quant_tilingdata.h"

template <typename T>
inline auto AlignUp(T num, T rnd) -> decltype(num)
{
  return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}
// align num to multiples of rnd, round down
template <typename T>
inline auto AlignDown(T num, T rnd) -> decltype(num)
{
  return ((((rnd) == 0) || ((num) < (rnd))) ? 0 : ((num) / (rnd) * (rnd)));
}

template <typename T>
inline auto DivCeil(T num, T div) -> decltype(num)
{
  return (((div) == 0) ? 0 : (((num) + (div)-1) / (div)));
}


namespace ascend_ops_dsq {

enum DsqDataType {
    DT_FLOAT = 0,            // float type
    DT_FLOAT16 = 1,          // fp16 type
    DT_INT8 = 2,             // int8 type
    DT_INT32 = 3,            // int32 type
    DT_UINT8 = 4,            // uint8 type
    // reserved
    DT_INT16 = 6,            // int16 type
    DT_UINT16 = 7,           // uint16 type
    DT_UINT32 = 8,           // unsigned int32
    DT_INT64 = 9,            // int64 type
    DT_UINT64 = 10,          // unsigned int64
    DT_DOUBLE = 11,          // double type
    DT_BOOL = 12,            // bool type
    DT_STRING = 13,          // string type
    DT_DUAL_SUB_INT8 = 14,   // dual output int8 type
    DT_DUAL_SUB_UINT8 = 15,  // dual output uint8 type
    DT_COMPLEX64 = 16,       // complex64 type
    DT_COMPLEX128 = 17,      // complex128 type
    DT_QINT8 = 18,           // qint8 type
    DT_QINT16 = 19,          // qint16 type
    DT_QINT32 = 20,          // qint32 type
    DT_QUINT8 = 21,          // quint8 type
    DT_QUINT16 = 22,         // quint16 type
    DT_RESOURCE = 23,        // resource type
    DT_STRING_REF = 24,      // string ref type
    DT_DUAL = 25,            // dual output type
    DT_VARIANT = 26,         // dt_variant type
    DT_BF16 = 27,            // bf16 type
    DT_UNDEFINED = 28,       // Used to indicate a DataType field has not been set.
    DT_INT4 = 29,            // int4 type
    DT_UINT1 = 30,           // uint1 type
    DT_INT2 = 31,            // int2 type
    DT_UINT2 = 32,           // uint2 type
    DT_COMPLEX32 = 33,       // complex32 type
    DT_HIFLOAT8 = 34,        // hifloat8 type
    DT_FLOAT8_E5M2 = 35,     // float8_e5m2 type
    DT_FLOAT8_E4M3FN = 36,   // float8_e4m3fn type
    DT_FLOAT8_E8M0 = 37,     // float8_e8m0 type
    DT_FLOAT6_E3M2 = 38,     // float6_e3m2 type
    DT_FLOAT6_E2M3 = 39,     // float6_e2m3 type
    DT_FLOAT4_E2M1 = 40,     // float4_e2m1 type
    DT_FLOAT4_E1M2 = 41,     // float4_e1m2 type
    DT_HIFLOAT4 = 42,        // hifloat4 type
    DT_MAX                   // Mark the boundaries of data types
};

struct DsqTensorDescTiling {
    std::vector<int64_t> tShape;
    DsqDataType tDataType = DT_MAX;
    bool tIsNull = false;
};

struct DsqAttrTiling {
    bool activate_left = false;
    std::string quant_mode = "static";
    int64_t dst_type = 2;
    std::string round_mode = "rint";
    int64_t activate_dim = -1;
    int64_t swiglu_mode = 0;
    float clamp_limit = 7.0;
    float glu_alpha = 1.702;
    float glu_bias = 1.0;
};

inline bool GetLengthByType(DsqDataType dtype, uint32_t& dsize)
{
    switch (dtype) {
        case DT_FLOAT16:
        case DT_BF16:
            dsize = sizeof(int16_t);
            return true;
        case DT_FLOAT:
        case DT_INT32:
            dsize = sizeof(int32_t);
            return true;
        default:
            return false;
    }
}

const int64_t STATIC_FLOAT16_X = 10000;
const int64_t STATIC_BFLOAT16_X = 10001;
const int64_t STATIC_FLOAT16_XD = 10002;
const int64_t STATIC_BFLOAT16_XD = 10003;
const int64_t STATIC_INT_X_INT_BIAS_QUANT_ONE = 10004;
const int64_t STATIC_INT_X_INT_BIAS_QUANT_D = 10005;
const int64_t STATIC_INT_X_FLOAT16_BIAS_QUANT_ONE = 10006;
const int64_t STATIC_INT_X_FLOAT16_BIAS_QUANT_D = 10007;
const int64_t STATIC_INT_X_FLOAT32_BIAS_QUANT_ONE = 10008;
const int64_t STATIC_INT_X_FLOAT32_BIAS_QUANT_D = 10009;
const int64_t STATIC_INT_X_BFLOAT16_BIAS_QUANT_ONE = 10010;
const int64_t STATIC_INT_X_BFLOAT16_BIAS_QUANT_D = 10011;

const int64_t DYNAMIC_FLOAT16_X = 30009;
const int64_t DYNAMIC_BFLOAT16_X = 30011;
const int64_t DYNAMIC_FLOAT16_XD = 30010;
const int64_t DYNAMIC_BFLOAT16_XD = 30012;
const int64_t DYNAMIC_INT_X_INT_BIAS_QUANT_ONE = 30001;
const int64_t DYNAMIC_INT_X_INT_BIAS_QUANT_D = 30005;
const int64_t DYNAMIC_INT_X_FLOAT16_BIAS_QUANT_ONE = 30003;
const int64_t DYNAMIC_INT_X_FLOAT16_BIAS_QUANT_D = 30007;
const int64_t DYNAMIC_INT_X_FLOAT32_BIAS_QUANT_ONE = 30002;
const int64_t DYNAMIC_INT_X_FLOAT32_BIAS_QUANT_D = 30006;
const int64_t DYNAMIC_INT_X_BFLOAT16_BIAS_QUANT_ONE = 30004;
const int64_t DYNAMIC_INT_X_BFLOAT16_BIAS_QUANT_D = 30008;


constexpr uint32_t UB_RESERVED_BUFF = 0;          // reserve 0k
constexpr uint32_t PACK_UINT_IN_CACHE_512B = 512; // pack unit in cache 512B
constexpr uint32_t ALIGN_UINT_IN_CACHE_32B = 32;  // align unit in cache 32B
constexpr uint32_t ALIGN_UINT_IN_CACHE_64B = 64;  // align unit in cache 64B
constexpr uint32_t ALIGN_TYPE_INT32 = 8;          // int32 对齐32字节
constexpr uint32_t DEFAULT_BUFFER_NUM = 2;
constexpr uint32_t MAX_BLOCK_COUNT = 4095; // datacopy指令包含的连续传输数据块的最大个数
constexpr uint32_t MAX_BLOCK_LEN = 2097120; // 65535 * 32 datacopy指令每个连续传输数据块的最长长度为65535，单位为32bytes
constexpr uint32_t MAX_UINT32 = 4294967295;
constexpr uint32_t MAX_CORE_NUMBER = 64;
constexpr uint16_t DISCONTINE_COPY_MAX_BLOCKCNT = 4095;  // 非连续拷贝，blockCount最大值,AscendC接口限制
constexpr uint16_t DISCONTINE_COPY_MAX_BLOCKLEN = 65535; // 非连续拷贝，blockLen最大值,AscendC接口限制
constexpr uint16_t DISCONTINE_COPY_MAX_STRIDE = 65535; // 非连续拷贝，srcStride/dstStride最大值,AscendC接口限制

static const uint32_t DYNAMIC_BF16_TBUF_NUM_HALF = 11;
static const uint32_t DYNAMIC_BF16_INT16_TBUF_NUM_HALF = 6;
static const uint32_t STATIC_BF16_TBUF_NUM_HALF = 12;
static const uint32_t STATIC_BF16_INT16_TBUF_NUM_HALF = 7;
static const uint32_t DYNAMIC_INT16_TBUF_NUM_HALF = 2;

static const size_t INDEX_IN_WEIGHT_SCALE = 1;
static const size_t INDEX_IN_ACTIVATE_SCALE = 2;
static const size_t INDEX_IN_BIAS = 3;
static const size_t INDEX_IN_QUANT_SCALE = 4;
static const size_t INDEX_IN_QUANT_OFFSET = 5;
static const size_t NUMBER_OF_INPUT_SIZE = 10;
static const size_t USER_WORKSPACE = 16777216; // 16 * 1024 * 1024
constexpr uint32_t PERFORMANCE_COL_LEN = 1536;
constexpr uint32_t PERFORMANCE_ROW_LEN = 128;
constexpr uint32_t MIN_CORE = 12;
const int64_t DYNAMIC_INT_X_FLOAT32_BIAS_QUANT_D_PERFORMANCE = 30013;

// Tiling优选参数
struct GluSingleTilingOptParam {
    // Maximum amount of data that can be transferred by an operator UB at a time. Unit:element
    uint32_t maxTileLen = 0;
    uint32_t optBaseRowLen = 0;   // 最优的BaseRowLen
    uint32_t optBaseColLen = 0;   // 最优的BaseColLen
    uint64_t optTotalTileNum = 0; // 最优的分割后的数据块数量
    uint64_t optBaseSize = 0; // 最优的分割后的base shape数据块的大小， optBaseRowLen*optBaseColLen, Unit:element
    uint64_t optBaseTileNum = 0; // 最优的分割后的base shape数据块数量，不包含尾块

    uint32_t totalUsedCoreNum = 0; // 最终实际使用的核数
    uint64_t tileNumPerCore = 0;   // 每个核需要处理的TileNum，如果不均匀，按照多的计算
};

class DequantSwigluQuantTiling {
public:
    explicit DequantSwigluQuantTiling(SwiGluTilingData *tilingdata) {
        tilingData_ = tilingdata;
    }
    ~DequantSwigluQuantTiling() {}
    // bool DoTiling(int64_t rowLen, int64_t colLen, DsqDataType xDtype, bool isActivateLeftAttr, const std::string& quantModeStr,
    //     DsqDataType biasDataType, bool biasIsEmpty, bool activateScaleIsEmpty, bool quantScaleIsEmpty, uint64_t quantScaleShapeSize,
    //     uint64_t& tilingKey, uint64_t& workspaceSize, uint64_t& blockDim)
    bool DoTiling(const std::vector<DsqTensorDescTiling>& inTensors, const DsqAttrTiling& inAttrs, const std::vector<DsqTensorDescTiling>& outTensors,
        uint64_t& tilingKey, uint64_t& workspaceSize, uint64_t& blockDim)
    {
        bool ret = GetPlatformInfo();
        if (ret == false) {
            return ret;
        }

        ret = DoOpTiling(inTensors, inAttrs, outTensors);
        if (ret == false) {
            return ret;
        }
        ret = DoLibApiTiling();
        if (ret != true) {
            return ret;
        }
        ret = GetWorkspaceSize();
        if (ret != true) {
            return ret;
        }
        // ret = PostTiling();
        // if (ret != true) {
        //     return ret;
        // }
        tilingKey = GetTilingKey();
        workspaceSize = workspaceSize_;
        blockDim = totalUsedCoreNum_;
        // context_->SetTilingKey();
        // DumpTilingInfo();
        return true;
    }

    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    bool GetPlatformInfo()
    {
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();

        // auto platformInfo = context_->GetPlatformInfo();
        // OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(opName, "fail to get platform info"), return false);
        // auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        curShortSocName_ = ascendcPlatform->GetSocVersion();
        totalCore_ = ascendcPlatform->GetCoreNumAiv();
        // uint64_t ubSizePlatForm;
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        if (totalCore_ == 0 || ubSize_ == 0) {
            std::cout << "totalCore_:" << totalCore_ << " or ubSize_:" << ubSize_ << " cannot be zero" << std::endl;
            return false;
        }
        std::cout << "curShortSocName_:" << static_cast<int>(curShortSocName_) << " totalCore_:" << totalCore_ <<
            " ubSize_:" << ubSize_ << std::endl;
        // ubSize_ = ubSizePlatForm;
        return true;
    }

    // 2、获取INPUT/OUTPUT/ATTR信息
    bool GetShapeAttrsInfo()
    {
        return true;
    }

    // 3、计算数据切分TilingData
    // bool DoOpTiling(int64_t rowLen, int64_t colLen, bool isActivateLeftAttr, const std::string& quantModeStr,
    //     DsqDataType biasDataType, bool biasIsEmpty, bool activateScaleIsEmpty, bool quantScaleIsEmpty, uint64_t quantScaleShapeSize)
    bool DoOpTiling(const std::vector<DsqTensorDescTiling>& inTensors, const DsqAttrTiling& inAttrs, const std::vector<DsqTensorDescTiling>& outTensors)
    {
        if (GetShapeAttrsInfoInner(inTensors, inAttrs, outTensors) == false) {
            return false;
        }
        if (!CalcTiling(totalCore_, ubSize_, curShortSocName_)) {
            return false;
        }
        isPerfBranch_ = isPerformanceBranch();
        return true;
    }

    // 4、计算高阶API的TilingData
    bool DoLibApiTiling()
    {
        return true;
    }

    // 5、计算TilingKey
    uint64_t GetTilingKey()
    {
        if (quantMode_ == 0) { // static
            return getTilingKeyStatic(xInputDataType_, biasDataType_, quantScaleShapeSize_);
        } else { // dynamic
            return getTilingKeyDynamic(xInputDataType_, biasDataType_, quantScaleShapeSize_);
        }
    }

    // 6、计算Workspace 大小
    bool GetWorkspaceSize()
    {
        // 计算workspace大小，无需workspace临时空间，不存在多核同步，预留固定大小即可
        workspaceSize_ = USER_WORKSPACE;
        if (quantMode_ == 1 && (tilingData_->colLen > tilingData_->baseColLen)) {
            workspaceSize_ += (totalUsedCoreNum_ * tilingData_->colLen * sizeof(float));
        }
        return true;
    }

    // 7、保存Tiling数据
    // bool PostTiling();

private:
    // 当shape为空时返回1
    int64_t GetShapeSize(const std::vector<int64_t> &shape)
    {
        return std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<int64_t>());
    }
    void ShowTilingData();

    // bool checkInputShape(DsqDataType biasDataType, bool biasIsEmpty, bool activateScaleIsEmpty, bool quantScaleIsEmpty,
    //     uint64_t quantScaleShapeSize)
    bool checkInputShape(const std::vector<DsqTensorDescTiling>& inTensors)
    {
        if (xInputDataType_ == DT_INT32) {
            if (checkWeightBiasActivate(inTensors) != true) {
                return false;
            }
        }
        // quant_scale
        if (inTensors[4].tIsNull) {
            tilingData_->quantScaleIsEmpty = 1;
            return true;
        }
        // auto quantScaleShapePtr = context->GetOptionalInputShape(4); // 3: bias idx
        // if (quantScaleShapePtr == nullptr) {
        //     tilingData_->set_quantScaleIsEmpty(1);
        //     return true;
        // }
        if (inTensors[4].tDataType != DT_FLOAT) {
            std::cout << "ERROR input quantscale dtype must be float, but got:" << inTensors[4].tDataType << std::endl;
            return false;
        }
        quantScaleShapeSize_ = GetShapeSize(inTensors[4].tShape); // quantScaleShapeSize;
        if (quantScaleShapeSize_ != tilingData_->colLen && quantScaleShapeSize_ != 1) {
            std::cout << "ERROR quantScaleShapeSize_:" << quantScaleShapeSize_ << " not 1 or colLen:" << tilingData_->colLen << std::endl;
            return false;
        }
        // auto quantScaleInputDesc = context->GetOptionalInputDesc(4);
        // OP_CHECK_NULL_WITH_CONTEXT(context, quantScaleInputDesc);
        // ge::DataType quantScaleDataType = quantScaleInputDesc->GetDataType();
        // CHECK_FAIL(
        //     context, quantScaleDataType != ge::DT_FLOAT, "The dType of quantscale must be float. type: %d",
        //     quantScaleDataType);
        // quantScaleShapeSize_ = quantScaleShapePtr->GetStorageShape().GetShapeSize();
        // bool checkQuantScaleSize = (quantScaleShapeSize_ != tilingData_->get_colLen()) && (quantScaleShapeSize_ != 1);
        // CHECK_FAIL(
        //     context, checkQuantScaleSize,
        //     "The shape of the quant scale is not equal to the last dimension of the xshape.");

        if (quantMode_ == 0) {
            if (inTensors[5].tIsNull) {
                std::cout << "ERROR input quantOffset cannot be null while quantMode_ is 0" << std::endl;
                return false;
            }
            if (inTensors[5].tDataType != DT_FLOAT) {
                std::cout << "ERROR input quantOffset dtype must be float, but got:" << inTensors[5].tDataType << std::endl;
                return false;
            }
            int64_t quantOffsetShapeSize = GetShapeSize(inTensors[5].tShape);
            if (quantOffsetShapeSize != tilingData_->colLen && quantOffsetShapeSize != 1) {
                std::cout << "ERROR quantOffsetShapeSize:" << quantOffsetShapeSize << " not 1 or colLen:" << tilingData_->colLen << std::endl;
                return false;
            }
        }
        // TODO 校验
        // if (quantMode_ == 0) {
        //     auto quantOffsetShapePtr = context->GetOptionalInputShape(5);
        //     auto quantOffsetInputDesc = context->GetOptionalInputDesc(5);
        //     OP_CHECK_NULL_WITH_CONTEXT(context, quantOffsetInputDesc);
        //     ge::DataType quantOffsetDataType = quantOffsetInputDesc->GetDataType();
        //     CHECK_FAIL(context, quantOffsetDataType != ge::DT_FLOAT, "quant offset must be float.");
        //     uint64_t quantOffsetShapeSize = quantOffsetShapePtr->GetStorageShape().GetShapeSize();
        //     bool checkQuantOffsetSize = (quantOffsetShapeSize != tilingData_->get_colLen()) && (quantOffsetShapeSize != 1);
        //     CHECK_FAIL(
        //         context, checkQuantOffsetSize,
        //         "The shape of the quant offset is not equal to the last dimension of the xshape.");
        // }
        return true;
    }

    bool checkWeightBiasActivate(const std::vector<DsqTensorDescTiling>& inTensors) //DsqDataType biasDataType, bool biasIsEmpty, bool activateScaleIsEmpty)
    {
        // auto biasShapeShapePtr = context->GetOptionalInputShape(3);
        // if (biasShapeShapePtr != nullptr) {
        //     auto biasInputDesc = context->GetOptionalInputDesc(3);
        //     OP_CHECK_NULL_WITH_CONTEXT(context, biasInputDesc);
        //     biasDataType_ = biasInputDesc->GetDataType();

        //     uint64_t biasShapeSize = biasShapeShapePtr->GetStorageShape().GetShapeSize();
        //     CHECK_FAIL(
        //         context, biasShapeSize != tilingData_->get_colLen() * 2,
        //         "The shape of the bias is not equal to the last dimension of the xshape.");
        // }
        if (inTensors[3].tIsNull == false) {
            biasDataType_ = inTensors[3].tDataType;
            uint64_t biasShapeSize = GetShapeSize(inTensors[3].tShape);
            if (biasShapeSize != tilingData_->colLen * 2) {
                std::cout << "ERROR biasShapeSize:" << biasShapeSize << " not 2*colLen:" << tilingData_->colLen << std::endl;
                return false;
            }
        }
        tilingData_->biasIsEmpty = inTensors[3].tIsNull; // (biasShapeShapePtr == nullptr);
        // TODO andong --- 需要再传一个参数进来，表示 weightscale是否为空。
        // int32时 weight_scale为必选项
        if (inTensors[1].tIsNull) {
            std::cout << "ERROR input weight cannot be null while x is int32 type" << std::endl;
            return false;
        }
        if (inTensors[1].tDataType != DT_FLOAT) {
            std::cout << "ERROR input weight dtype must be float, but got:" << inTensors[1].tDataType << std::endl;
            return false;
        }
        uint64_t weightShapeSize = GetShapeSize(inTensors[1].tShape);
        if (weightShapeSize != tilingData_->colLen * 2) {
            std::cout << "ERROR weightShapeSize:" << weightShapeSize << " not 2*colLen:" << tilingData_->colLen << std::endl;
            return false;
        }
        // auto weightScaleShapePtr = context->GetOptionalInputShape(1);
        // OP_CHECK_NULL_WITH_CONTEXT(context, weightScaleShapePtr);

        // auto weightScaleInputDesc = context->GetOptionalInputDesc(1);
        // OP_CHECK_NULL_WITH_CONTEXT(context, weightScaleInputDesc);
        // ge::DataType weightScaleDataType = weightScaleInputDesc->GetDataType();
        // CHECK_FAIL(context, weightScaleDataType != ge::DT_FLOAT, "The dtype of weightscale must be float.");

        // uint64_t weightScaleShapeSize = weightScaleShapePtr->GetStorageShape().GetShapeSize();
        // CHECK_FAIL(
        //     context, weightScaleShapeSize != tilingData_->get_colLen() * 2,
        //     "The shape of the weight scale is not equal to the last dimension of the xshape.");

        // int32时 activate_scale为可选项
        if (inTensors[2].tIsNull == false) {
            if (inTensors[2].tDataType != DT_FLOAT) {
                std::cout << "ERROR input activateScale dtype must be float, but got:" << inTensors[2].tDataType << std::endl;
                return false;
            }
            uint64_t activateScaleShapeSize = GetShapeSize(inTensors[2].tShape);
            if (activateScaleShapeSize != tilingData_->rowLen) {
                std::cout << "ERROR activateScaleShapeSize:" << activateScaleShapeSize << " not rowLen:" << tilingData_->rowLen << std::endl;
                return false;
            }
        }
        // auto activateScaleShapePtr = context->GetOptionalInputShape(2);
        // if (activateScaleShapePtr != nullptr) {
        //     auto activateScaleInputDesc = context->GetOptionalInputDesc(2);
        //     OP_CHECK_NULL_WITH_CONTEXT(context, activateScaleInputDesc);
        //     ge::DataType activateScaleDataType = activateScaleInputDesc->GetDataType();
        //     CHECK_FAIL(context, activateScaleDataType != ge::DT_FLOAT, "The dtype of activateScale must be float");

        //     uint64_t activateScaleShapeSize = activateScaleShapePtr->GetStorageShape().GetShapeSize();
        //     CHECK_FAIL(
        //         context, activateScaleShapeSize != tilingData_->get_rowLen(),
        //         "The shape of the activat scale is not equal to xshape divided by the total number of the last "
        //         "dimensions.");
        // }
        tilingData_->activateScaleIsEmpty = inTensors[2].tIsNull; // (activateScaleShapePtr == nullptr);
        return true;
    }

    bool SetTotalShape(const std::vector<int64_t> inShape)
    {
        int64_t dimNum = inShape.size();
        if (dimNum <= 1) {
            std::cout << "ERROR The shape dim of x can not be less than 2" << std::endl;
            return false;
        }
        int64_t shapeAfter = inShape.back();
        int64_t shapeBefore = GetShapeSize(inShape) / shapeAfter;
        // int64_t splitDim = dimNum - 1; // inDim default -1
        // for (int64_t i = 0; i < splitDim; i++) {
        //     shapeBefore *= inShape.GetDim(i);
        // }
        // shapeAfter = inShape.GetDim(splitDim);
        // 如果shape不是2的倍数,返回
        // CHECK_FAIL(cont, shapeAfter % 2 != 0, "The shape dim of x dim must be even number");
        if (shapeAfter % 2 != 0) {
            std::cout << "ERROR The shape dim of x dim must be even number, but got:" << shapeAfter << std::endl;
            return false;
        }

        tilingData_->rowLen = shapeBefore;
        // colLen为原shape除以2
        tilingData_->colLen = shapeAfter / 2;
        return true;
    }

    // bool SetAttr(bool isActivateLeftAttr, const std::string& quantModeStr)
    bool SetAttr(const DsqAttrTiling& inAttrs)
    {
        // auto isActivateLeftAttr = *(attrs->GetBool(0));
        // auto str = attrs->GetStr(1);
        std::string quantModeAttr{inAttrs.quant_mode};
        std::transform(quantModeAttr.begin(), quantModeAttr.end(), quantModeAttr.begin(), ::tolower);

        if ((quantModeAttr != "static") && (quantModeAttr != "dynamic")) {
            std::cout << "quantModeAttr only support dynamic or static, but got:" << quantModeAttr << std::endl;
            return false;
        }
        activateLeft_ = (inAttrs.activate_left ? 1 : 0);
        quantMode_ = ((quantModeAttr == "static") ? 0 : 1);
        tilingData_->activateLeft = activateLeft_;
        return true;
    }

    bool CalcTiling(const uint32_t totalCores, const uint64_t ubSize, const platform_ascendc::SocVersion socVersion_)
    {
        totalAvailableCore_ = totalCores;
        if (!GetLengthByType(xInputDataType_, inputDTypeLen_)) {
            // OP_LOGI("DequantSwigluQuant", "CalcTiling Unsupported input data type %d", xInputDataType_);
            std::cout << "ERROR unsupported input datatype:" << xInputDataType_ << std::endl;
            return false;
        }
        ubMinBlockLen_ = ALIGN_UINT_IN_CACHE_32B / inputDTypeLen_; // min block size
        cacheLineLen_ = PACK_UINT_IN_CACHE_512B / inputDTypeLen_;  // bandwidth max efficiency
        alignPackLen_ = cacheLineLen_;                             // 默认512对齐，策略可调整
        std::cout << "CalcTiling GetLengthByType:" << inputDTypeLen_ << " ubMinBlockLen_:" << ubMinBlockLen_ << " cacheLineLen_:" \
            << cacheLineLen_ << " alignPackLen_:" << alignPackLen_ << std::endl;
        // OP_LOGI(
        //     "DequantSwigluQuant", "CalcTiling GetLengthByType:%u ubMinBlockLen_:%u cacheLineLen_:%u alignPackLen_:%u",
        //     inputDTypeLen_, ubMinBlockLen_, cacheLineLen_, alignPackLen_);
        // Is 32-byte aligned for split colLen?
        tilingData_->is32BAligned = tilingData_->colLen % ubMinBlockLen_ == 0;
        // tilingData_->set_is32BAligned(tilingData_->get_colLen() % ubMinBlockLen_ == 0);
        // 310p not support Non-64B
        const uint32_t blockSizeOf64B = ALIGN_UINT_IN_CACHE_64B / inputDTypeLen_;
        if (((socVersion_ == platform_ascendc::SocVersion::ASCEND310P)) &&
            (tilingData_->colLen % blockSizeOf64B != 0)) {
            // OP_LOGE("DequantSwigluQuant", "input shape is not support Non-64B aligned");
            std::cout << "[ERROR] input shape is not support Non-64B aligned" << std::endl;
            return false;
        }
        GluSingleTilingOptParam optTilingDb;
        if (!CalcOptTiling(ubSize, xInputDataType_, optTilingDb)) {
            return false;
        }
        const GluSingleTilingOptParam* const optTiling = &optTilingDb;
        // 记录最优的结果
        tilingData_->baseRowLen = (optTiling->optBaseRowLen);
        tilingData_->baseColLen = (optTiling->optBaseColLen);
        totalUsedCoreNum_ = optTiling->totalUsedCoreNum;
        tilingData_->usedCoreNum = (totalUsedCoreNum_);
        std::cout << "CalcTilingRES baseRowLen:" << optTiling->optBaseRowLen << " baseColLen:" << optTiling->optBaseColLen << std::endl;
        return true;
    }

    bool CalcOptTiling(const uint64_t ubSize, const DsqDataType dtype, GluSingleTilingOptParam& optTiling)
    {
        // 计算maxTilingLen
        if (!CalcUbMaxTileLen(ubSize, dtype, optTiling)) {
            return false;
        }
        // 计算最优的base块形状
        if (!CalcOptBaseShape(optTiling, dtype)) {
            return false;
        }
        return true;
    }

    bool CalcUbMaxTileLen(uint64_t ubSize, DsqDataType dtype, GluSingleTilingOptParam& optTiling)
    {
        // get buffernum and maxTileLen
        uint64_t maxTileLenPerUB = 1;
        if (!GetBufferNumAndDataLenPerUB(ubSize, dtype, maxTileLenPerUB)) {
            // OP_LOGE("DequantSwigluQuant", "CalcUbMaxTileLen Get maxTileLenPerUB %lu failed", maxTileLenPerUB);
            std::cout << "ERROR Get maxTileLenPerUB failed, value:" << maxTileLenPerUB << std::endl;
            return false;
        }
        optTiling.maxTileLen = AlignDown<uint64_t>(maxTileLenPerUB, ALIGN_UINT_IN_CACHE_32B); // 32个元素对齐
        // OP_LOGI("DequantSwigluQuant", "CalcUbMaxTileLen ubSize:%lu, maxTileLenPerUB:%u", ubSize, optTiling.maxTileLen);
        std::cout << "CalcUbMaxTileLen ubSize:" << ubSize << " maxTileLenPerUB:" << optTiling.maxTileLen << std::endl;
        return true;
    }

    bool GetBufferNumAndDataLenPerUB(uint64_t ubSize, DsqDataType dtype, uint64_t& dataLenPerUB)
    {
        uint32_t singleDataSize = 1;
        if (quantMode_ == 1) {
            if (dtype == DT_FLOAT16 || dtype == DT_BF16) {
                singleDataSize = DYNAMIC_BF16_INT16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(float)) +
                                static_cast<uint32_t>(sizeof(int8_t));
            } else if (dtype == DT_INT32) {
                if ((biasDataType_ == DT_INT32 || biasDataType_ == DT_FLOAT)) {
                    singleDataSize = DYNAMIC_BF16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(float)) +
                                    static_cast<uint32_t>(sizeof(int8_t));
                } else {
                    singleDataSize = DYNAMIC_BF16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(float)) +
                                    DYNAMIC_INT16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(int16_t)) +
                                    static_cast<uint32_t>(sizeof(int8_t));
                }
            }
        }
        if (quantMode_ == 0) {
            if (dtype == DT_INT32) {
                if ((biasDataType_ == DT_INT32 || biasDataType_ == DT_FLOAT)) {
                    singleDataSize = STATIC_BF16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(float)) +
                                    static_cast<uint32_t>(sizeof(int8_t)); /* 11 -> float 块数量 */
                } else {
                    singleDataSize = STATIC_BF16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(float)) +
                                    DYNAMIC_INT16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(int16_t)) +
                                    static_cast<uint32_t>(sizeof(int8_t)); /* 11 -> float 块数量 */
                }
            } else if (dtype == DT_FLOAT16 || dtype == DT_BF16) {
                singleDataSize = STATIC_BF16_INT16_TBUF_NUM_HALF * static_cast<uint32_t>(sizeof(float)) +
                                static_cast<uint32_t>(sizeof(int8_t));
            }
        }
        dataLenPerUB = ubSize / singleDataSize;
        return true;
    }

    bool CalcOptBaseShape(GluSingleTilingOptParam& optTiling, DsqDataType dtype)
    {
        uint32_t baseColLen_ = getBaseColLenUpBound(optTiling);
        uint32_t baseRowlen_ = 1;
        if ((quantMode_ == 1) && (dtype == DT_FLOAT16 || dtype == DT_BF16)) {
            baseRowlen_ = std::min(
                optTiling.maxTileLen / AlignUp<uint32_t>(baseColLen_, ALIGN_UINT_IN_CACHE_32B),
                static_cast<uint32_t>(tilingData_->rowLen));
            baseRowlen_ = std::min(DivCeil<uint32_t>(tilingData_->rowLen, totalAvailableCore_), baseRowlen_);
        }
        SaveOptBaseShape(baseRowlen_, baseColLen_, optTiling);
        return true;
    }

    uint32_t getBaseColLenUpBound(GluSingleTilingOptParam& optTiling)
    {
        uint32_t upBound = std::min(tilingData_->colLen, static_cast<uint64_t>(optTiling.maxTileLen));
        if (tilingData_->is32BAligned == 1) {
            upBound = std::min(upBound, static_cast<uint32_t>(DISCONTINE_COPY_MAX_BLOCKLEN));
        } else {
            upBound = std::min(upBound, static_cast<uint32_t>(DISCONTINE_COPY_MAX_BLOCKLEN / sizeof(xInputDataType_)));
        }

        if (upBound < tilingData_->colLen && upBound > cacheLineLen_) {
            // 该种场景，每一个colLen至少被切割成2块，需要保证baseColLen为512B整数倍才高效
            return AlignDown<uint32_t>(upBound, cacheLineLen_);
        } else {
            return upBound;
        }
    }

    void SaveOptBaseShape(uint32_t baseRowLen_, uint32_t baseColLen_, GluSingleTilingOptParam& optTiling)
    {
        uint64_t totalTileNum =
            std::min(static_cast<uint64_t>(tilingData_->rowLen), static_cast<uint64_t>(totalAvailableCore_));
        uint64_t baseSize = static_cast<uint64_t>(baseRowLen_ * baseColLen_);
        if (static_cast<int32_t>(baseRowLen_) == 0 || static_cast<int32_t>(baseColLen_) == 0) {
            std::cout << "SaveOptBaseShape zero warning. baseRowLen_:" << baseRowLen_ << " or baseColLen_:" << baseColLen_ << std::endl;
            return;
        }
        uint64_t baseTileNum = (baseRowLen_ == 0 ? 0 : (tilingData_->rowLen / baseRowLen_)) *
                            (baseColLen_ == 0 ? 0 : (tilingData_->colLen / baseColLen_));
        uint32_t totalUsedCoreNumTmp = std::min(totalTileNum, static_cast<uint64_t>(totalAvailableCore_));
        if(tilingData_->colLen < PERFORMANCE_COL_LEN
        && tilingData_->rowLen < PERFORMANCE_ROW_LEN) {
            totalUsedCoreNumTmp = std::min(totalUsedCoreNumTmp, static_cast<uint32_t>(MIN_CORE));
        }
        optTiling.optBaseRowLen = baseRowLen_;
        optTiling.optBaseColLen = baseColLen_;
        optTiling.optTotalTileNum = totalTileNum;
        optTiling.optBaseSize = baseSize;
        optTiling.optBaseTileNum = baseTileNum;
        optTiling.totalUsedCoreNum = totalUsedCoreNumTmp;
        optTiling.tileNumPerCore = DivCeil<uint64_t>(totalTileNum, totalUsedCoreNumTmp);
    }

    int64_t getTilingKeyDynamic(
        const DsqDataType inputDtype, const DsqDataType biasType, const int64_t scaleSize) const
    {
        if (inputDtype != DT_INT32) {
            if (inputDtype == DT_FLOAT16) {
                if (scaleSize == 1) {
                    return DYNAMIC_FLOAT16_X;
                } else {
                    return DYNAMIC_FLOAT16_XD;
                }
            } else {
                if (scaleSize == 1) {
                    return DYNAMIC_BFLOAT16_X;
                } else {
                    return DYNAMIC_BFLOAT16_XD;
                }
            }
        }
        if (scaleSize == 1) {
            if (biasType == DT_INT32) {
                return DYNAMIC_INT_X_INT_BIAS_QUANT_ONE;
            } else if (biasType == DT_FLOAT) {
                return DYNAMIC_INT_X_FLOAT32_BIAS_QUANT_ONE;
            } else if (biasType == DT_FLOAT16) {
                return DYNAMIC_INT_X_FLOAT16_BIAS_QUANT_ONE;
            } else {
                return DYNAMIC_INT_X_BFLOAT16_BIAS_QUANT_ONE;
            }
        } else {
            if (biasType == DT_INT32) {
                return DYNAMIC_INT_X_INT_BIAS_QUANT_D;
            } else if (biasType == DT_FLOAT) {
                if(isPerfBranch_) {
                    return DYNAMIC_INT_X_FLOAT32_BIAS_QUANT_D_PERFORMANCE;
                }
                return DYNAMIC_INT_X_FLOAT32_BIAS_QUANT_D;
            } else if (biasType == DT_FLOAT16) {
                return DYNAMIC_INT_X_FLOAT16_BIAS_QUANT_D;
            } else {
                return DYNAMIC_INT_X_BFLOAT16_BIAS_QUANT_D;
            }
        }
    }

    bool isPerformanceBranch()
    {
        if(tilingData_->is32BAligned == 1
        && tilingData_->colLen <= PERFORMANCE_COL_LEN
        && tilingData_->baseRowLen == 1
        && tilingData_->baseColLen == tilingData_->colLen
        && tilingData_->biasIsEmpty == 1
        && tilingData_->activateScaleIsEmpty == 0) {
            return true;
        }
        return false;
    }

    int64_t getTilingKeyStatic(
        const DsqDataType inputDtype, const DsqDataType biasType, const int64_t scaleSize) const
    {
        if (inputDtype != DT_INT32) {
            if (scaleSize == 1) {
                if (inputDtype == DT_FLOAT16) {
                    return STATIC_FLOAT16_X;
                } else {
                    return STATIC_BFLOAT16_X;
                }
            } else {
                if (inputDtype == DT_FLOAT16) {
                    return STATIC_FLOAT16_XD;
                } else {
                    return STATIC_BFLOAT16_XD;
                }
            }
        }
        if (scaleSize == 1) {
            if (biasType == DT_INT32) {
                return STATIC_INT_X_INT_BIAS_QUANT_ONE;
            } else if (biasType == DT_FLOAT) {
                return STATIC_INT_X_FLOAT32_BIAS_QUANT_ONE;
            } else if (biasType == DT_FLOAT16) {
                return STATIC_INT_X_FLOAT16_BIAS_QUANT_ONE;
            } else {
                return STATIC_INT_X_BFLOAT16_BIAS_QUANT_ONE;
            }
        } else {
            if (biasType == DT_INT32) {
                return STATIC_INT_X_INT_BIAS_QUANT_D;
            } else if (biasType == DT_FLOAT) {
                return STATIC_INT_X_FLOAT32_BIAS_QUANT_D;
            } else if (biasType == DT_FLOAT16) {
                return STATIC_INT_X_FLOAT16_BIAS_QUANT_D;
            } else {
                return STATIC_INT_X_BFLOAT16_BIAS_QUANT_D;
            }
        }
    }

    bool GetShapeAttrsInfoInner(const std::vector<DsqTensorDescTiling>& inTensors, const DsqAttrTiling& inAttrs, const std::vector<DsqTensorDescTiling>& outTensors)
    {
        // 获取输入shape
        // auto xShapePtr = context_->GetInputShape(0);
        // OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
        // const gert::Shape xShape = xShapePtr->GetStorageShape();
        // auto inputDesc = context_->GetInputDesc(0);
        // OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
        // xInputDataType_ = inputDesc->GetDataType();
        xInputDataType_ = inTensors[0].tDataType;
        if (SetTotalShape(inTensors[0].tShape) == false) {
            return false;
        }

        // 获取输入属性
        // const gert::RuntimeAttrs* attrs = context_->GetAttrs();
        // OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

        if (!SetAttr(inAttrs)) {
            return false;
        }

        if (checkInputShape(inTensors) == false) {
            return false;
        }

        if (outTensors[0].tIsNull) {
            std::cout << "ERROR output y cannot be null" << std::endl;
            return false;
        }
        if (outTensors[0].tShape.size() != inTensors[0].tShape.size()) {
            std::cout << "ERROR The shape of y:" << outTensors[0].tShape.size() << " must be equal to The shape of x:"
                << inTensors[0].tShape.size() << std::endl;
            return false;
        }
        if (outTensors[0].tShape.back() * 2 != inTensors[0].tShape.back()) {
            std::cout << "ERROR The shape of 2 * y:" << outTensors[0].tShape.back() << " must be equal to The shape of x:"
                << inTensors[0].tShape.back() << std::endl;
            return false;
        }

        if (outTensors[1].tIsNull) {
            std::cout << "ERROR output scale cannot be null" << std::endl;
            return false;
        }
        if (GetShapeSize(outTensors[1].tShape) != tilingData_->rowLen) {
            std::cout << "ERROR The scale shapesize:" << GetShapeSize(outTensors[1].tShape) << " must be equal to rowLen:"
                << tilingData_->rowLen << std::endl;
            return false;
        }

        // auto yShapePtr = context_->GetOutputShape(0);
        // OP_CHECK_NULL_WITH_CONTEXT(context_, yShapePtr);
        // const gert::Shape yShape = yShapePtr->GetStorageShape();

        // int32_t dimNum = xShape.GetDimNum();
        // CHECK_FAIL(context_, xShape.GetDimNum() != yShape.GetDimNum(), "The shape of y must be equal to The shape of x.");
        // CHECK_FAIL(
        //     context_, xShape.GetDim(dimNum - 1) != yShape.GetDim(dimNum - 1) * 2,
        //     "The last dimension of y must be half of x_shape last dim.");

        // auto scaleShapePtr = context_->GetOutputShape(1);
        // OP_CHECK_NULL_WITH_CONTEXT(context_, scaleShapePtr);
        // const gert::Shape scaleShape = scaleShapePtr->GetStorageShape();

        // CHECK_FAIL(
        //     context_, static_cast<uint64_t>(scaleShape.GetShapeSize()) != tilingData_->get_rowLen(),
        //     "scale shape must be row length.");
        return true;
    }

    uint32_t inputDTypeLen_ = 2;
    uint32_t activateLeft_ = 0; // false <-> 0: activate right
    int32_t quantMode_ = 0;
    // uint32_t maxTileLen = 0;
    // uint32_t optBaseRowLen = 0;   // 最优的BaseRowLen
    // uint32_t optBaseColLen_ = 0;   // 最优的BaseColLen
    // uint64_t optTotalTileNum = 0; // 最优的分割后的数据块数量
    // uint64_t optBaseSize_ = 0; // 最优的分割后的base shape数据块的大小， optBaseRowLen*optBaseColLen, Unit:element
    // uint64_t optBaseTileNum_ = 0; // 最优的分割后的base shape数据块数量，不包含尾块
    uint32_t ubMinBlockLen_ = 0;
    uint32_t cacheLineLen_ = 0;
    uint32_t alignPackLen_ = 0;
    uint32_t totalAvailableCore_ = 0;
    uint32_t totalUsedCoreNum_ = 0;
    uint32_t totalCore_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t workspaceSize_ = 0;

    DsqDataType xInputDataType_;

    bool isPerfBranch_ = false;

    DsqDataType biasDataType_ = DT_FLOAT;
    uint64_t quantScaleShapeSize_ = 0;
    platform_ascendc::SocVersion curShortSocName_;

    // const char* opName = "";
    SwiGluTilingData* tilingData_ = nullptr;
};

} // namespace optiling

#endif // __DSQ_TILING_H__
