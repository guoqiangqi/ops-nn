/**
 * MaskedScatter 算子原型定义
 * 
 * 定义算子的输入输出接口和属性
 */

#ifndef MASKED_SCATTER_OP_H
#define MASKED_SCATTER_OP_H

#include "register/op_impl_registry.h"
#include "register/operator_impl_registry.h"

CANN_OP_IMPL_REG("MaskedScatter",  // 算子类型名
    CANN_OP_API {
        // 验证输入
        CANN_OP_API_CHECK_NULL(input, "input");
        CANN_OP_API_CHECK_NULL(mask, "mask");
        CANN_OP_API_CHECK_NULL(output, "output");
        
        // 获取输入 shape
        std::vector<int64_t> inputShape = input->GetShape();
        std::vector<int64_t> maskShape = mask->GetShape();
        
        // 验证输入维度
        CANN_OP_API_CHECK_TRUE(inputShape.size() == 1, "input must be 1D");
        CANN_OP_API_CHECK_TRUE(maskShape.size() == 1, "mask must be 1D");
        
        // 验证数据类型
        CANN_OP_API_CHECK_TRUE(input->GetDataType() == DT_INT64 || 
                              input->GetDataType() == DT_DOUBLE, 
                              "input must be int64 or double");
        CANN_OP_API_CHECK_TRUE(mask->GetDataType() == DT_BOOL, 
                              "mask must be bool");
        
        // 验证 input 长度足够
        CANN_OP_API_CHECK_TRUE(inputShape[0] >= 1, "input length must be >= 1");
    })
    
    CANN_OP_MEMORY_API {
        // 设置输出 shape 与 mask 相同
        std::vector<int64_t> maskShape = mask->GetShape();
        output->SetShape(maskShape);
        
        // 设置输出数据类型与 input 相同
        output->SetDataType(input->GetDataType());
        
        // 分配输出内存
        output->AllocateBuffer();
    })

#endif // MASKED_SCATTER_OP_H
