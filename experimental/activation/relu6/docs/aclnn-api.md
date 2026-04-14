# aclnnRelu6 接口文档

## 产品支持情况

| 产品 | 是否支持 |
|------|---------|
| Ascend 950PR/Ascend 950DT | 支持 |

---

## 功能说明

按元素对输入张量执行 Relu6 激活函数计算，计算公式如下：

```
y = min(max(x, 0), 6)
```

将输入张量中的每个元素值限制在 `[0, 6]` 区间内。

---

## 函数原型

### 第一段：计算 workspace 大小

```cpp
extern "C" aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

### 第二段：执行计算

```cpp
extern "C" aclnnStatus aclnnRelu6(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

---

## 参数说明

| 参数名 | 输入/输出 | 描述 |
|-------|----------|------|
| x | 输入 | 输入张量，数据类型支持 float16/float/int32/bfloat16 |
| y | 输入 | 输出张量，数据类型与输入 x 一致，shape 与输入 x 相同 |
| workspaceSize | 输出 | 返回执行 aclnnRelu6 所需的 workspace 大小 |
| executor | 输出 | 返回执行器指针，供第二段接口使用 |
| workspace | 输入 | workspace 内存地址（第二段接口） |
| stream | 输入 | ACL 运行流（第二段接口） |

---

## 约束说明

### 数据类型约束

- 输入 x 和输出 y 的数据类型必须一致
- 支持的数据类型：float16 (half), float, int32, bfloat16

### Shape 约束

- 输入 x 和输出 y 的 shape 必须相同
- 最高支持 8 维张量

### 通用约束

- LocalTensor 起始地址需要 32 字节对齐
- 输入和输出 GM 地址不可重叠
- 输入和输出格式不支持私有 format

### 边界情况

- 输入为 0 元素张量时，workspaceSize 返回 0，直接成功返回

---

## 调用示例

### ACLNN 两段式调用

```cpp
#include "aclnn_relu6.h"
#include "acl/acl.h"

void call_aclnn_relu6(aclrtStream stream, const aclTensor* x, aclTensor* y) {
    // 第一段：获取 workspace 大小
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(
        x, y, &workspaceSize, &executor);
    if (status != ACLNN_SUCCESS) {
        // 错误处理
        return;
    }

    // 分配 workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 第二段：执行计算
    status = aclnnRelu6(workspace, workspaceSize, executor, stream);
    if (status != ACLNN_SUCCESS) {
        // 错误处理
    }

    // 释放资源
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
}
```

---

## 算子原型定义（OpProto）

```cpp
// op_host/relu6_def.cpp
namespace ops {
class Relu6 : public OpDef {
public:
    explicit Relu6(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig950;
        aicoreConfig950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "relu6_arch35");
        this->AICore().AddConfig("ascend950", aicoreConfig950);
    }
};
OP_ADD(Relu6);
} // namespace ops
```

---

## 推理函数（InferShape）

```cpp
// op_host/relu6_infershape.cpp
namespace ops {

static ge::graphStatus InferShape4Relu6(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输出 shape 与输入 shape 相同（逐元素计算）
    *output_shape = *input_shape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Relu6).InferShape(InferShape4Relu6);

} // namespace ops
```

---

## aclnn 接口函数签名

### L2 API 头文件

```cpp
// op_api/aclnn_relu6.h
#ifndef ACLNN_RELU6_H_
#define ACLNN_RELU6_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnRelu6(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_RELU6_H_
```

### L0 API 头文件

```cpp
// op_api/relu6.h
#ifndef OP_API_INC_LEVEL0_RELU6_H_
#define OP_API_INC_LEVEL0_RELU6_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* Relu6(const aclTensor* x, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_RELU6_H_
```
