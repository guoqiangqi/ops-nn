# aclnnGemmSyrk

## 产品支持情况

<!-- npu="950" id10 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id5 -->

## 功能说明

- 算子功能：实现对称秩k更新（syrk，参考 cublas `?syrk`）计算，计算 $\alpha$ 乘以
  A 与其转置的乘积，再与 $\beta$ 和 C 的乘积求和，结果原地写回 C。
- 计算公式：

  $$
  C = \alpha \times (A @ A^T) + \beta \times C
  $$

- C 为对称矩阵，输入输出为同一地址（原地更新）；算子内部将计算结果完整输出到
  整个矩阵（上三角和下三角均写出），而非只写单个三角。
- $k = 0$ 时 $A @ A^T$ 为零矩阵，接口自动路由为逐元素计算 $C = \beta \times C$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnGemmSyrkGetWorkspaceSize”接口获取入参并根据计算流程计算所需workspace大小，再调用“aclnnGemmSyrk”接口执行计算。

```cpp
aclnnStatus aclnnGemmSyrkGetWorkspaceSize(
  const aclTensor *a,
  aclTensor       *cRef,
  const aclScalar *alphaOptional,
  const aclScalar *betaOptional,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnGemmSyrk(
  void          *workspace,
  uint64_t      workspaceSize,
  aclOpExecutor *executor,
  aclrtStream   stream)
```

## aclnnGemmSyrkGetWorkspaceSize

- **参数说明**：

  | 参数名 | 输入/输出 | 说明 |
  | ------ | ------ | ------ |
  | a | 输入 | 输入矩阵A，shape为(m, k)或(batch, m, k)，数据类型FLOAT16/BF16，格式ND。 |
  | cRef | 输入&输出 | 对称矩阵C，shape为(m, m)或(batch, m, m)，最后两维相等且等于a的m轴，batch轴与a一致；结果原地写回该tensor。 |
  | alphaOptional | 输入 | 矩阵乘结果缩放系数，支持FLOAT/FLOAT16/BF16标量，为nullptr时默认1.0。 |
  | betaOptional | 输入 | C缩放系数，支持FLOAT/FLOAT16/BF16标量，为nullptr时默认1.0。 |
  | workspaceSize | 输出 | 用户需要在NPU侧申请的workspace大小。 |
  | executor | 输出 | 返回的op执行器。 |

- **约束**：
  - a与cRef的数据类型必须一致（FLOAT16或BFLOAT16），格式仅支持ND。
  - cRef必须为方阵且m轴与a一致，batch轴与a一致（原地更新不支持广播）。
  - 仅支持Ascend 950/350（DAV_3510）。

## aclnnGemmSyrk

- **参数说明**：

  | 参数名 | 输入/输出 | 说明 |
  | ------ | ------ | ------ |
  | workspace | 输入 | 在NPU侧申请的workspace内存地址。 |
  | workspaceSize | 输入 | 在NPU侧申请的workspace大小，由第一段接口获取。 |
  | executor | 输入 | op执行器。 |
  | stream | 输入 | acl stream流。 |

## 调用示例

参见 `examples/arch35/test_aclnn_gemm_syrk.cpp`。
