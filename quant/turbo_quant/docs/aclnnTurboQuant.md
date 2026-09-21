# aclnnTurboQuant

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/quant/turbo_quant)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

TurboQuant 将 MLA 的 KV latent 按 token 归一化，并根据 16 个升序 Lloyd-Max codebook 中心点生成 4bit 量化索引；同时输出每个 token 的 L2 norm `scale`。

对输入 `latent` 的第 `i` 行，计算过程为：

$$
scale_i = \sqrt{\sum_d latent_{i,d}^2 + 10^{-16}}
$$

$$
u_{i,d} = latent_{i,d} / scale_i
$$

$$
nibble_{i,d} = \sum_{b=0}^{14} [u_{i,d} \ge (centroids_b + centroids_{b+1}) / 2]
$$

$$
y_{i,k} = nibble_{i,2k} | (nibble_{i,2k+1} \ll 4)
$$

`y` 的逻辑索引宽度为 4bit。由于 ACLNN/CANN Tensor 没有 `UINT4` 数据类型，物理输出 dtype 为 `UINT8`，每个字节保存两个索引，低 nibble 在前。当前仅支持 `headDim=512`，因此输出 shape 为 `[numTokens, 256]`；`scale` 的 shape 为 `[numTokens]`、dtype 为 `FLOAT16`。

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用 `aclnnTurboQuantGetWorkspaceSize` 获取 workspace 大小和执行器，再调用 `aclnnTurboQuant` 执行计算。

## 函数原型

```cpp
aclnnStatus aclnnTurboQuantGetWorkspaceSize(
    const aclTensor *latent,
    const aclTensor *centroids,
    const aclTensor *y,
    const aclTensor *scale,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

```cpp
aclnnStatus aclnnTurboQuant(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## aclnnTurboQuantGetWorkspaceSize

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `latent` (`aclTensor*`) | 输入 | 待压缩的 KV latent | 支持空 Tensor；必须为 FLOAT32、2D，最后一维为 512 | FLOAT32 | ND | `[numTokens, 512]` | 不支持 |
| `centroids` (`aclTensor*`) | 输入 | Lloyd-Max codebook 中心点 | 必须为 1D、正好 16 个 FLOAT32 元素，且按升序排列 | FLOAT32 | ND | `[16]` | 不支持 |
| `y` (`aclTensor*`) | 输出 | 打包后的 4bit 索引 | 必须预先创建；低 nibble 保存偶数维索引 | UINT8 | ND | `[numTokens, 256]` | 不支持 |
| `scale` (`aclTensor*`) | 输出 | 每个 token 的 L2 norm | 必须预先创建 | FLOAT16 | ND | `[numTokens]` | 不支持 |
| `workspaceSize` (`uint64_t*`) | 输出 | 所需 workspace 字节数 | 由接口写回 | - | - | - | - |
| `executor` (`aclOpExecutor**`) | 输出 | 算子执行器 | 由接口创建并写回 | - | - | - | - |

### 返回值

返回 `aclnnStatus`。常见参数校验错误如下：

| 返回码 | 错误码 | 描述 |
| --- | ---: | --- |
| `ACLNN_ERR_PARAM_NULLPTR` | `161001` | 必选 Tensor、`workspaceSize` 或 `executor` 为空指针 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | dtype、rank、shape、headDim、codebook 元素数量或输出 shape 不满足约束 |
| `ACLNN_ERR_RUNTIME_ERROR` | `361001` | 当前运行平台不在算子支持范围内 |

## aclnnTurboQuant

### 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `workspace` | 输入 | Device workspace 地址；当 `workspaceSize` 为 0 时可为空 |
| `workspaceSize` | 输入 | 由 `aclnnTurboQuantGetWorkspaceSize` 返回的 workspace 大小 |
| `executor` | 输入 | 由第一段接口创建的算子执行器 |
| `stream` | 输入 | 指定算子执行的 ACL stream |

### 返回值

返回 `aclnnStatus`。接口使用第一段接口创建的 `executor` 执行计算；执行完成后由调用方按需同步 `stream` 并读取 `y`、`scale`。

## 约束说明

- `latent` 仅支持 FLOAT32；FLOAT16 和 BFLOAT16 不支持。
- `centroids` 固定为 FLOAT32、1D `[16]`，并且必须按升序排列；不会自动排序。
- 当前仅支持 `headDim=512`，`numTokens` 不得超过 UINT32 Tiling 字段的最大值。
- 输出 `y` 为物理 UINT8，而不是 UINT4；每个字节存储两个逻辑 4bit 索引。
- 算子默认提供确定性计算。
- 正常模型输入的 L2 norm 通常远小于 `65504`。算子不会裁剪超范围值；极端输入转换到 FLOAT16 后可能得到 `+INF`，此时读取侧无法仅凭 `scale` 还原原始幅值。

## 调用示例

完整的 ACL 初始化、Tensor 创建、workspace 申请和资源释放代码请参考：[test_aclnn_turbo_quant.cpp](../examples/test_aclnn_turbo_quant.cpp)。核心调用如下：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnTurboQuantGetWorkspaceSize(
    latent, centroids, y, scale, &workspaceSize, &executor);
CHECK_RET(ret == ACL_SUCCESS, return ret);

void *workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
}

ret = aclnnTurboQuant(workspace, workspaceSize, executor, stream);
CHECK_RET(ret == ACL_SUCCESS, return ret);
```
