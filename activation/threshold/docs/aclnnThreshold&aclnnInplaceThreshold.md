# aclnnThreshold&aclnnInplaceThreshold

## 支持的产品型号

- Atlas A2 训练系列产品/Atlas 800I A2 推理产品
- Atlas A3 训练系列产品/Atlas A3 推理系列产品

## 接口功能

`aclnnThreshold` 与 `aclnnInplaceThreshold` 对齐 `ops_legacy/threshold.py` 的 TBE 语义：对输入 `self` 的每个元素与 scalar `threshold` 做逐元素比较，输出同 shape、同 dtype 的 0/1 mask。

```text
out_i = 1, if self_i > threshold
out_i = 0, otherwise
```

等于阈值时输出 0。该接口只接受一个 scalar 阈值参数，不接受额外替换标量。

- `aclnnThreshold`：将计算结果写入单独的输出张量 `out`。
- `aclnnInplaceThreshold`：将计算结果原地写回 `selfRef`。
- 每个算子分为两段式接口：先调用 `aclnnThresholdGetWorkspaceSize` 或 `aclnnInplaceThresholdGetWorkspaceSize` 获取 workspace 和 executor，再调用 `aclnnThreshold` 或 `aclnnInplaceThreshold` 执行。

## 函数原型

```cpp
aclnnStatus aclnnThresholdGetWorkspaceSize(
    const aclTensor* self,
    const aclScalar* threshold,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```cpp
aclnnStatus aclnnThreshold(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

```cpp
aclnnStatus aclnnInplaceThresholdGetWorkspaceSize(
    aclTensor* selfRef,
    const aclScalar* threshold,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```cpp
aclnnStatus aclnnInplaceThreshold(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## 参数说明

### aclnnThresholdGetWorkspaceSize

| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| self | const aclTensor* | 输入张量，支持 FLOAT、FLOAT16、BFLOAT16；支持非连续 Tensor；数据格式支持 ND。 |
| threshold | const aclScalar* | host scalar，数据类型需可转换为 FLOAT，用于逐元素比较。 |
| out | aclTensor* | 输出张量，shape、dtype、format 需与 `self` 一致。输出元素为同 dtype 的 0 或 1。 |
| workspaceSize | uint64_t* | 返回执行所需 workspace 大小。 |
| executor | aclOpExecutor** | 返回执行器，第二段接口使用。 |

### aclnnThreshold

| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| workspace | void* | Device 侧 workspace 起始地址。 |
| workspaceSize | uint64_t | workspace 大小，由第一段接口返回。 |
| executor | aclOpExecutor* | 第一段接口返回的执行器。 |
| stream | aclrtStream | ACL stream。 |

### aclnnInplaceThresholdGetWorkspaceSize

| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| selfRef | aclTensor* | 输入/输出张量，支持 FLOAT、FLOAT16、BFLOAT16；shape 不变，结果原地写回。 |
| threshold | const aclScalar* | host scalar，数据类型需可转换为 FLOAT，用于逐元素比较。 |
| workspaceSize | uint64_t* | 返回执行所需 workspace 大小。 |
| executor | aclOpExecutor** | 返回执行器，第二段接口使用。 |

## 约束说明

- `self`/`selfRef` 的维度数量不超过 8。
- `out` 必须与 `self` 的 shape、dtype、format 一致。
- `threshold` 是 scalar 参数，不是输入 Tensor。
- 空 Tensor 支持，workspace 返回 0。
- 不支持 INT、BOOL、DOUBLE、COMPLEX 等数据类型。

## 返回值

返回 `aclnnStatus`：

- `ACLNN_SUCCESS`：接口执行成功。
- `ACLNN_ERR_PARAM_NULLPTR`：必选参数为空。
- `ACLNN_ERR_PARAM_INVALID`：参数 dtype、shape 或维度不满足约束。
- 其他错误码：执行器创建、内部算子调用或运行时执行失败。

## 调用示例

```cpp
std::vector<float> selfHostData = {-2.0f, 0.0f, 1.0f, 1.0001f, 3.0f, -1.5f, 4.0f, 0.9999f};
std::vector<float> outHostData(8, 0.0f);
float thresholdVal = 1.0f;

aclTensor* self = nullptr;
aclTensor* out = nullptr;
aclScalar* threshold = aclCreateScalar(&thresholdVal, aclDataType::ACL_FLOAT);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
auto ret = aclnnThresholdGetWorkspaceSize(self, threshold, out, &workspaceSize, &executor);
if (ret != ACL_SUCCESS) {
    return ret;
}

void* workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
}

ret = aclnnThreshold(workspace, workspaceSize, executor, stream);
```

输入示例中阈值为 1.0，期望输出为：

```text
{0, 0, 0, 1, 1, 0, 1, 0}
```
