#include "aclnn/acl_op_compiler.h"
#include "common/util/error_manager.h"

extern "C" {
apex_status_t aclnnMedian(...)
{
    // 对外接口
    return APEX_SUCCESS;
}

apex_status_t aclnnMedianDim(...)
{
    // 按维度求中位数
    return APEX_SUCCESS;
}
}