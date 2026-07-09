# ACLNN接口：quant_matmul_activation_quant

## 接口定义

### 函数原型

```cpp
aclnnStatus QuantMatmulActivationQuantGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *x1Scale,
    const aclTensor *x2Scale,
    const aclTensor *bias,
    bool             transposeX1,
    bool             transposeX2,
    char            *activationType,
    int64_t          axis,
    char            *roundModeOptional,
    int64_t          scaleAlg,
    double           dstTypeMax,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor);

aclnnStatus QuantMatmulActivationQuant(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## 参数说明

### 输入参数

| 参数名 | 类型 | 说明 | 约束 |
|--------|------|------|------|
| x1 | aclTensor* | 左矩阵 | FP8/FP4/HIFLOAT4，至少2D，非空 |
| x2 | aclTensor* | 右矩阵 | FP8/FP4/HIFLOAT4，至少2D，非空 |
| x1Scale | aclTensor* | 左矩阵scale (可选) | FP32/BF16/E8M0/HIFLOAT4_SCALE |
| x2Scale | aclTensor* | 右矩阵scale (可选) | FP32/BF16/E8M0/HIFLOAT4_SCALE |
| bias | aclTensor* | 偏置 (可选) | FP32 |

### 属性参数

| 参数名 | 类型 | 说明 | 取值范围 |
|--------|------|------|---------|
| transposeX1 | bool | x1是否转置 | true/false |
| transposeX2 | bool | x2是否转置 | true/false |
| activationType | char* | 激活函数类型 | "gelu_tanh"/"gelu_erf" |
| axis | int64_t | 量化轴 | -1 (默认) |
| roundModeOptional | char* | 舍入模式 | "rint" (默认) |
| scaleAlg | int64_t | 量化算法 | 0(OCP)/1(cuBLAS)/2(custom FP4) |
| dstTypeMax | double | 输出最大值 | 6.0~12.0 |

### 输出参数

| 参数名 | 类型 | 说明 | 约束 |
|--------|------|------|------|
| yOut | aclTensor* | 输出矩阵 | 与x1/x2相同类型，非空 |
| yScaleOut | aclTensor* | 输出scale | E8M0/HIFLOAT4_SCALE，非空 |

### workspace相关

| 参数名 | 类型 | 说明 |
|--------|------|------|
| workspaceSize | uint64_t* | 返回所需workspace大小 |
| workspace | void* | workspace内存指针 |
| executor | aclOpExecutor** | 返回执行器对象 |

## 约束与限制

### 数据类型约束

**输入数据类型**:
- x1/x2: 
  - ACL_FLOAT8_E4M3FN
  - ACL_FLOAT8_E5M2
  - ACL_FLOAT4_E2M1
  - ACL_FLOAT4_E1M2
  - ACL_HIFLOAT4

- x1Scale/x2Scale (可选):
  - ACL_FLOAT
  - ACL_BF16
  - ACL_FLOAT8_E8M0
  - ACL_HIFLOAT4_SCALE

- bias (可选): ACL_FLOAT

**输出数据类型**:
- yOut: 与x1/x2相同类型
- yScaleOut: 
  - ACL_FLOAT8_E8M0
  - ACL_HIFLOAT4_SCALE

### Shape约束

**非转置场景**:
- x1 shape: `[M, K]`
- x2 shape: `[K, N]` (K维度必须匹配)
- yOut shape: `[M, N]`

**转置场景**:
- transposeX1=true: x1 shape `[K, M]`
- transposeX2=true: x2 shape `[N, K]`

### scaleAlg约束

| 值 | 说明 | Block Size |
|----|------|------------|
| 0 | OCP实现 | 32 |
| 1 | cuBLAS实现 | 32 |
| 2 | 自定义FP4量化 | 16 |

### dstTypeMax约束

- 取值范围: **6.0 ~ 12.0**
- 默认值: 6.0
- 用于控制量化后的最大值范围

### 平台约束

- 仅支持 Ascend950 (arch35)

## 使用示例

### 示例1: FP8 E4M3FN + GELU_TANH + OCP量化

```cpp
// 创建输入tensor
aclTensor* x1 = CreateAclTensor({128, 512}, ACL_FLOAT8_E4M3FN);
aclTensor* x2 = CreateAclTensor({512, 1024}, ACL_FLOAT8_E4M3FN);
aclTensor* x1_scale = CreateAclTensor({128, 16}, ACL_FLOAT8_E8M0);  // K/32
aclTensor* x2_scale = CreateAclTensor({16, 1024}, ACL_FLOAT8_E8M0); // K/32

// 创建输出tensor
aclTensor* y = CreateAclTensor({128, 1024}, ACL_FLOAT8_E4M3FN);
aclTensor* y_scale = CreateAclTensor({128, 32}, ACL_FLOAT8_E8M0);   // N/32

// 设置属性
bool transposeX1 = false;
bool transposeX2 = true;
char activationType[] = "gelu_tanh";
int64_t axis = -1;
char roundMode[] = "rint";
int64_t scaleAlg = 0;  // OCP
double dstTypeMax = 6.0;

// 获取workspace大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus status = QuantMatmulActivationQuantGetWorkspaceSize(
    x1, x2, x1_scale, x2_scale, nullptr,
    transposeX1, transposeX2, activationType,
    axis, roundMode, scaleAlg, dstTypeMax,
    y, y_scale, &workspaceSize, &executor);

// 分配workspace
void* workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_ONLY);

// 执行算子
aclrtStream stream;
aclrtCreateStream(&stream);
QuantMatmulActivationQuant(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 清理资源
aclrtFree(workspace);
aclrtDestroyStream(stream);
```

### 示例2: FP4 E2M1 + GELU_ERF + 自定义量化

```cpp
// 创建输入tensor (FP4)
aclTensor* x1 = CreateAclTensor({128, 512}, ACL_FLOAT4_E2M1);
aclTensor* x2 = CreateAclTensor({512, 1024}, ACL_FLOAT4_E2M1);

// 设置属性
char activationType[] = "gelu_erf";
int64_t scaleAlg = 2;  // 自定义FP4量化
double dstTypeMax = 8.0;

// 其他步骤相同...
```

## 计算公式

### 完整计算流程

```
temp = quant_matmul(x1, x2, x1_scale, x2_scale, bias, transposeX1, transposeX2)
temp2 = activation(temp, activation_type)  // gelu_tanh 或 gelu_erf
(y, y_scale) = dynamic_quant(temp2, axis, round_mode, scale_alg, dst_type_max)
```

### GELU公式

**GELU_TANH近似**:
```
GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
```

**GELU_ERF精确**:
```
GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
```

### 量化算法

**OCP (scaleAlg=0)**:
- Block Size: 32
- Scale格式: E8M0
- 计算方式: `scale = ceil(log2(max_val / dst_type_max))`

**cuBLAS (scaleAlg=1)**:
- Block Size: 32
- Scale格式: E8M0
- 计算方式: `scale = floor(log2(max_val))`

**Custom FP4 (scaleAlg=2)**:
- Block Size: 16
- Scale格式: E8M0
- 计算方式: `scale = ceil(log2(max_val / 6.0))`

## 性能特点

- ✅ **多数据类型支持**: FP8/FP4/HIFLOAT4
- ✅ **灵活量化算法**: OCP/cuBLAS/自定义
- ✅ **可选Scale输入**: 支持per-tensor/per-block量化
- ✅ **可选Bias**: 支持带偏置的矩阵乘法
- ✅ **两种GELU实现**: tanh近似和erf精确版本

## 错误码

| 错误码 | 说明 |
|--------|------|
| ACLNN_SUCCESS | 执行成功 |
| ACLNN_ERR_PARAM_NULLPTR | 参数为空指针 |
| ACLNN_ERR_PARAM_INVALID | 参数值不合法 |
| ACLNN_ERR_INNER_ERROR | 内部错误 |

## 版本支持

- CANN 8.5.0+
- Ascend950 (arch35)