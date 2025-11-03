/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATMUL_COMMON_OP_API_CUBE_UTIL_H_
#define MATMUL_COMMON_OP_API_CUBE_UTIL_H_

#include "aclnn/aclnn_base.h"
#include "op_api/op_api_def.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"

namespace Ops {
namespace NN {
// 校验针对cube tensor的dtype，cubeMathType的值是否符合预期
bool CheckCubeMathType(const op::DataType cubeTensorDtype, int8_t cubeMathType);

// 校验针对mm算子 tensor的dtype，cubeMathType的值是否符合预期
bool CheckCubeMathTypeForMm(const op::DataType cubeTensorDtype, int8_t cubeMathType);

// 返回芯片对应支持的数据类型
const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion();
const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion4ConvBackward(bool transposed);

// 根据promote type + cubemathtype的组合算出最终算子应用的dtype
op::DataType CalcPromoteTypeCubemathtype(const op::DataType cubeTensorPromoteType, int8_t cubeMathType);
op::DataType CalcUseFp16PromoteType(const op::DataType cubeTensorPromoteType);
op::DataType CalcUseHf32PromoteType(const op::DataType cubeTensorPromoteType);
op::DataType CalcAllowFp32DownPrecisionPromoteType(const op::DataType cubeTensorPromoteType);
op::DataType CalcKeepDtypePromoteType(const op::DataType cubeTensorPromoteType);
op::DataType CalcPromoteTypeCubeMathTypeNew(const op::DataType cubeTensorPromoteType, int8_t cubeMathType);

// 根据promoteType + cubeMathType 判断是否要走HF32分支
bool NeedCubeGoHF32(const op::DataType cubeTensorPromoteType, int8_t cubeMathType);

// 检查针对x芯片，cube算子是否支持FP32
inline bool IsCubeSupportFp32() {
    if (op::GetCurrentPlatformInfo().GetSocVersion() != op::SocVersion::ASCEND910B &&
        op::GetCurrentPlatformInfo().GetSocVersion() != op::SocVersion::ASCEND910_93 &&
        op::GetCurrentPlatformInfo().GetSocVersion() != op::SocVersion::ASCEND910_95) {
        return false;
    }
    return true;
}

// 检查针对x芯片，cube算子是否支持HF32
inline bool IsCubeSupportHf32() {
    if (op::GetCurrentPlatformInfo().GetSocVersion() != op::SocVersion::ASCEND910B &&
        op::GetCurrentPlatformInfo().GetSocVersion() != op::SocVersion::ASCEND910_93 &&
        op::GetCurrentPlatformInfo().GetSocVersion() != op::SocVersion::ASCEND910_95) {
        return false;
    }
    return true;
}

bool CheckUnSupportDtype(const aclTensor *input, const aclTensor *weight);

// ============================================================================================

// SoC规则基类：抽象不同SoC的校验和数据类型推导逻辑
class SocMatMulRuleBase {

protected:
    static const op::DataType FP16 = op::DataType::DT_FLOAT16;
    static const op::DataType FP32 = op::DataType::DT_FLOAT;
    static const op::DataType BF16 = op::DataType::DT_BF16;
    
    // 存储SoC版本
    op::SocVersion socVersion;

    // 保护构造函数：禁止直接实例化基类（只能通过派生类构造）
    explicit SocMatMulRuleBase(op::SocVersion ascendSocVersion) : socVersion(ascendSocVersion) {};

public:
    // 虚析构函数：确保派生类析构正常调用
    virtual ~SocMatMulRuleBase() = default;

    // 校验规则接口：检查当前输入是否符合SoC的约束
    // 返回：校验通过返回true，否则返回false
    virtual bool CheckInput(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out, int8_t cubeMathType) const = 0;

    // 返回计算时的数据类型MmOpInfo
    virtual aclnnStatus PromoteDtype(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out, int8_t cubeMathType, struct MmOpInfo& mmOpInfo) const = 0;

    // 获取支持的类型列表
    virtual std::initializer_list<op::DataType> GetSupportedDTypes() const = 0;

    // 初步推导后的类型及是否记录告警
    struct PromoteResult {
        op::DataType type;
        bool isError;
        std:string logMessage;

        constexpr PromoteResult(op::DataType dataType, bool err, const char* msg) : type(dataType), isError(err), logMessage(msg) {}
    }

protected:
    // CheckInputTensorDtypeValid
    bool CheckInputTensorDtypeValid(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out) {
        auto dtypeList = GetSupportedDTypes();
        OP_CHECK_DTYPE_NOT_SUPPORT(matA, dtypeList, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(matB, dtypeList, return false);

        OP_CHECK_DTYPE_NOT_SUPPORT(out, dtypeList, return false);

        if (bias != nullptr) {
            OP_CHECK_DTYPE_NOT_SUPPORT(bias, dtypeList, return false);
        }
        return true;
    }

    inline int GetIndexByDataType(op::DataType dataType) {
        static const std::map<op::DataType, int> typeIndexMap = {
            {op::DataType::DT_FLOAT, 0}, 
            {op::DataType::DT_FLOAT16, 1}, 
            {op::DataType::DT_BF16, 2}
        };
        return typeIndexMap[dataType];
    }

    // 获取两个input的组合形式
    inline int GetInputCase(const op::DataType& typeA, const op::DataType& typeB) {

        int indexA = GetIndexByDataType(typeA);
        int indexB = GetIndexByDataType(typeB);

        static const int intputCaseTable[][] = {
            /*        Fp32 FP16 BF16 */
            /*FP32*/ {0,   1,   3},
            /*FP16*/ {1,   2,   4},
            /*BF16*/ {3,   4,   5}
        };

        int inputCase = intputCaseTable[indexA][indexB];
        return inputCase;
    }

    virtual PromoteResult GetUpperDtypeByLookUpTable(int inputCase, int8_t cubeMathType) {} const = 0;

    aclnnStatus GetUpperDtype(const aclTensor* matA, const aclTensor* matB, int8_t cubeMathType, op::DataType& upperDtype){
        op::DataType typeA = matA -> GetDataType();
        op::DataType typeB = matB -> GetDataType();    
        OP_LOGD("The input dtype is %s and %s", op::ToString(typeA).GetString(), op::ToString(typeB).GetString());
        OP_LOGD("The cubeMathType is %d", static_cast<int32_t>(cubeMathType));
        int inputCase = GetInputCase(typeA, typeB);

        PromoteResult result = GetUpperDtypeByLookUpTable(inputCase, cubeMathType);
        
        // process result
        if (result.isError) {
            // 打印报错日志
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, result.logMessage);
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (!result.logMessage.empty()){
            // 打印告警日志
            OP_LOGW(result.logMessage);
        }
        // 返回推导类型
        upperDtype = result.type;
        return ACLNN_SUCCESS;
    }

};

// 适用soc: ASCEND910B, ASCEND910_93, ASCEND910_95,
class Ascend910BMatMulRule : public SocMatMulRuleBase {
public:
    explicit Ascend910BMatMulRule(op::SocVersion soc_version) 
        : SocMatMulRuleBase(soc_version) {}

    bool CheckInput(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out, int8_t cubeMathType) const override {
        bool dtypeVaild = CheckInputTensorDtypeValid(matA, matB, bias, out);
        if (!dtypeVaild) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported data types for Cube");
        }
        return dtypeVaild;
    }

    aclnnStatus PromoteDtype(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out, int8_t cubeMathType, struct MmOpInfo& mmOpInfo) const override {
        // 输入数据类型
        mmOpInfo.ori_info.self_dtype = matA->GetDataType();
        mmOpInfo.ori_info.mat2_dtype = matB->GetDataType();
        mmOpInfo.ori_info.output_dtype = out->GetDataType();
        if (bias != nullptr){
            mmOpInfo.ori_info.bias_dtype = bias->GetDataType();
        }

        // 获取推导类型
        op::DataType upperDtype = op::DataType::DT_FLOAT;
        aclnnStatus checkDtype = GetUpperDtype(matA, matB, cubeMathType);
        if(checkDtype != ACLNN_SUCCESS) {
            return checkDtype;
        }

        // 更新 kernel support outputDtype
        mmOpInfo.support_info.output_dtype = UpdateOutputDtype(upperDtype, out->GetDataType());

        // 更新 inputDtype, 包含matA, matB
        mmOpInfo.support_info.self_dtype = upperDtype;
        mmOpInfo.support_info.mat2_dtype = upperDtype;

        // 更新 biasDtype
        if (bias != nullptr){
            mmOpInfo.support_info.bias_dtype = UpdateBiasDtype(upperDtype, bias->GetDataType());
        }

        return ACLNN_SUCCESS;
    }

    std::initializer_list<op::DataType> GetSupportedDTypes(){
        static constexpr std::initializer_list<op::DataType> dtypeSupportList = {
            op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
        return dtypeSupportList;
    }

private: 

    PromoteResult GetUpperDtypeByLookUpTable(int inputCase, int8_t cubeMathType){
        static const std:string  WARN0 = "The cubeMathType USE_HF32 will be ignored when the input dtype is FP16 or BF16.";
        
        static const std:string  WARN1 = "The cubeMathType KEEP_DTYPE will be ignored when the inputs dtype are BF16 and FP16.";
        
        static const std:string  WARN2 = "The cubeMathType USE_FP16 will be ignored when all inputs dtype are BF16.";

        static const std:string  WARN3 = "The inputs are BF16 and FP16 with cubeMathType USE_FP16.";
        
        static const std:string  WARN4 = "The inputs are BF16 and FP16 with cubeMathType USE_HF32.";

        static const std:string  WARN5 = "The inputs are BF16 and FP16 with cubeMathType ALLOW_FP32_DOWN_PRECISION.";

        static const std:string  WARN6 = "The inputs are BF16 and FP32 with cubeMathType USE_FP16, BF16 will be cast to FP16 for computation.";

        static constexpr PromoteResult promoteResultTable[][] = {
            /* cubeMathType:   KEEP_DTYPE,            ALLOW_FP32_DOWN_P,    USE_FP16,              USE_HF32,     */
            /*0: FP32+FP32*/ {{FP32, false, ""},     {FP32, false, ""},    {FP16, false, ""},     {FP32, false, ""}    },
            /*1: FP32+FP16*/ {{FP32, false, ""},     {FP32, false, ""},    {FP16, false, ""},     {FP32, false, ""}    },
            /*2: FP16+FP16*/ {{FP16, false, ""},     {FP16, false, ""},    {FP16, false, ""},     {FP16, false, WARN0} },
            /*3: FP32+BF16*/ {{FP32, false, ""},     {FP32, false, ""},    {FP16, false, WARN6},  {FP32, false, ""}    },
            /*4: FP16+BF16*/ {{FP32, false, WARN1},  {FP32, false, WARN5}, {FP16, false, WARN3},  {FP32, false, WARN4} },
            /*5: BF16+BF16*/ {{BF16, false, ""},     {BF16, false, ""},    {BF16, false, WARN2},  {BF16, false, WARN0} }                       
        };
        
        return promoteResultTable[inputCase][cubeMathType];
    }

    op::DataType UpdateOutputDtype(op::DataType upperDtype, op::DataType outOriDtype) {
        if((socVersion == SocVersion::ASCEND910B || socVersion == SocVersion::ASCEND910_93) && outOriDtype == DataType::DT_FLOAT) {
            // 支持FP32的类型的out参与计算, out可以保持输入要求的类型,不需要做cast
            return outOriDtype;  
        }
        return upperDtype;
    }
    
    op::DataType UpdateBiasDtype(op::DataType upperDtype, op::DataType biasOriDtype) {
        // 
        if (biasOriDtype == DataType::DT_FLOAT) {
            return biasOriDtype;
        }
        if ((socVersion == SocVersion::ASCEND910B || socVersion == SocVersion::ASCEND910_93) && upperDtype == DataType::DT_BF16){
            // 
            return DataType::DT_FLOAT;
        }
        return upperDtype;
    }

};

// 
class Ascend310AMatMulRule : public SocMatMulRuleBase {
public:
    explicit Ascend310AMatMulRule(op::SocVersion soc_version) 
        : SocMatMulRuleBase(soc_version) {}

    bool CheckInput(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out, int8_t cubeMathType) const override {
        bool dtypeVaild = CheckInputTensorDtypeValid(matA, matB, bias, out);
        
        if (dtypeVaild == false) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported data types for Cube");
            return false;
        }
        bool isFp32TypeExist = matA->GetDataType() == op::DataType::DT_FLOAT || matB->GetDataType() == op::DataType::DT_FLOAT;
        if(isFp32TypeExist && (cubeMathType == USE_HF32 || cubeMathType == KEEP_DTYPE)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The soc version does not support FP32 for calculations when the cubeMathType is KEEP_DTYPE or USE_HF32, "
                                        "please change the setting of cubeMathType or the Dtype of input tensor.");
            return false;
        }
        return true;
    }

    aclnnStatus PromoteDtype(const aclTensor* matA, const aclTensor* matB, const aclTensor* bias, const aclTensor* out, int8_t cubeMathType, struct MmOpInfo& mmOpInfo) const override {
        // 输入数据类型
        mmOpInfo.ori_info.self_dtype = matA->GetDataType();
        mmOpInfo.ori_info.mat2_dtype = matB->GetDataType();
        mmOpInfo.ori_info.output_dtype = out->GetDataType();
        if (bias != nullptr){
            mmOpInfo.ori_info.bias_dtype = bias->GetDataType();
        }

        // 获取推导类型
        op::DataType upperDtype = op::DataType::DT_FLOAT;
        aclnnStatus checkDtype = GetUpperDtype(matA, matB, cubeMathType);
        if (checkDtype != ACLNN_SUCCESS) {
            return checkDtype;
        }

        // 更新 kernel support outputDtype
        mmOpInfo.support_info.output_dtype = UpdateOutputDtype(upperDtype, out->GetDataType());

        // 更新 inputDtype, 包含matA, matB
        mmOpInfo.support_info.self_dtype = upperDtype;
        mmOpInfo.support_info.mat2_dtype = upperDtype;

        // 更新 biasDtype 与 outputDtype
        if (bias != nullptr){
            op::DataType upperOutputAndBiasDtype = PromoteOutputAndBiasDtype(mmOpInfo.support_info.output_dtype, bias->GetDataType());
            mmOpInfo.support_info.bias_dtype = upperOutputAndBiasDtype;
            mmOpInfo.support_info.output_dtype = upperOutputAndBiasDtype;
        }

        return ACLNN_SUCCESS;
    }

    std::initializer_list<op::DataType> GetSupportedDTypes(){
        static constexpr std::initializer_list<op::DataType> dtypeSupportList = {
            op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};
        return dtypeSupportList;
    }

private: 

    PromoteResult GetUpperDtypeByLookUpTable(int inputCase, int8_t cubeMathType){
        static const std:string  WARN0 = "The cubeMathType is USE_HF32. For input FP16, it will not be enabled.";
        
        static const std:string  Err0 = "The soc version does not support FP32 for calculations when the cubeMathType is KEEP_DTYPE or USE_HF32, "
                                        "please change the setting of cubeMathType or the Dtype of input tensor.";

        static constexpr PromoteResult promoteResultTable[][] = {
            /* cubeMathType:   KEEP_DTYPE,            ALLOW_FP32_DOWN_P,    USE_FP16,              USE_HF32,     */
            /*0: FP32+FP32*/ {{FP16, true,  Err0},    {FP16, false, ""},    {FP16, false, ""},     {FP16, true, Err0}   },
            /*1: FP32+FP16*/ {{FP16, true,  Err0},    {FP16, false, ""},    {FP16, false, ""},     {FP16, true, Err0}   },
            /*2: FP16+FP16*/ {{FP16, false, ""},      {FP16, false, ""},    {FP16, false, ""},     {FP16, false, WARN0} }                    
        };
        
        return promoteResultTable[inputCase][cubeMathType];
    }

    op::DataType UpdateOutputDtype(op::DataType upperDtype, op::DataType outOriDtype) {
        if(outOriDtype == op::DataType::DT_FLOAT) {
            // 支持FP32的类型的out参与计算, out可以保持输入要求的类型,不需要做cast
            return outOriDtype;  
        }
        return upperDtype;
    }
    
    op::DataType PromoteOutputAndBiasDtype(op::DataType outputDtype, op::DataType biasOriDtype) {
        // 
        if (biasOriDtype == op::DataType::DT_FLOAT || outputDtype == op::DataType::DT_FLOAT) {
            return op::DataType::DT_FLOAT;
        }
        return op::DataType::DT_FLOAT16;
    }

};

// 单例
class SocMatMulRule {
public:
    static std::unique_ptr<SocMatMulRuleBase> getInstance() {
        if(instance == nullptr) {
            instance = BuildRule();
        }
        return instance;
    }

private:
    static std::unique_ptr<SocMatMulRuleBase> instance;

        static std::unique_ptr<SocMatMulRuleBase> BuildRule() {
        op::SocVersion soc_version = GetCurrentPlatformInfo().GetSocVersion();
        if (soc_version == op::SocVersion::ASCEND910B || 
            soc_version == op::SocVersion::ASCEND910_93 ||
            soc_version == op::SocVersion::ASCEND910_95) {
            return std::make_unique<Ascend910BMatMulRule>(soc_version);
        } else {
            return std::make_unique<Ascend310AMatMulRule>(soc_version);
        }
    }
};

} // namespace NN
} // namespace Ops

#endif
