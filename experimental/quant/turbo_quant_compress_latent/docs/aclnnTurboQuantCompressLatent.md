# aclnnTurboQuantCompressLatent

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/experimental/quant/turbo_quant_compress_latent)

## 产品支持情况

| 产品 | 是否支持 |
|:-------------------------|:----------:|
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 接口功能：把 MLA（Multi-head Latent Attention）的 KV latent 按 token 压缩成 TurboQuant 4bit 量化索引，并单独输出每个 token 的 float16 L2 scale，用于降低长序列推理的 KV cache 显存占用。
- 输入 `latent` 应已完成 signed Hadamard 旋转，但不应预先归一化。
- 输出 `y` 为打包后的 4bit 量化索引，输出 `scale` 为每个 token 的 L2 范数。
- 输入类型为 `float32`；当前不支持 `float16` 或 `bfloat16` 的 `latent`。`centroids` 固定使用 `float32`，无需与 `latent` 做 dtype 对齐。

- 计算公式：
  - 对每个 token 求 L2 范数：

    $$
    scale_i = norm_i = \sqrt{\sum_d latent_{i,d}^2 + \epsilon}, \quad \epsilon = 10^{-16}
    $$

  - 按范数归一化：

    $$
    u_{i,d} = latent_{i,d} \times \frac{1}{norm_i}
    $$

  - 量化到最近的码本中心，等价于计数该值越过多少条相邻中心的中点边界：

    $$
    nibble_{i,d} = \sum_{b=0}^{14} \left[ u_{i,d} \ge \frac{centroids_b + centroids_{b+1}}{2} \right]
    $$

  - 相邻两个维度的 4bit 索引打包进一个字节，低 nibble 对应偶数维：

    $$
    y_{i,k} = nibble_{i,2k} \;|\; (nibble_{i,2k+1} \ll 4), \quad 0 \le k < headDim/2
    $$

## 接口原型

```Cpp
aclnnStatus aclnnTurboQuantCompressLatentGetWorkspaceSize(
  const aclTensor* latent,
  const aclTensor* centroids,
  const aclTensor* y,
  const aclTensor* scale,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor);

aclnnStatus aclnnTurboQuantCompressLatent(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream);
```

## 参数说明

| 参数 | 输入/输出 | 说明 | 数据类型 | shape |
| --- | --- | --- | --- | --- |
| latent | 输入 | 待压缩 KV latent，仅支持 FLOAT32，不支持 FLOAT16 或 BFLOAT16。 | FLOAT32 | `[numTokens, headDim]` |
| centroids | 输入 | 16 个升序 Lloyd-Max 码本中心。 | FLOAT32 | `[16]` |
| y | 输出 | 打包后的 4bit 量化索引，低 nibble 在前。 | UINT8 | `[numTokens, headDim / 2]` |
| scale | 输出 | 每 token 的 L2 norm。 | FLOAT16 | `[numTokens]` |

`headDim` 当前仅支持 512。两个输出均支持空 Tensor。

## 约束说明

- `centroids` 元素总数必须为 16，且按升序排列。
- `latent` 仅支持 FLOAT32；FLOAT16 和 BFLOAT16 输入不受支持。
- `centroids` 固定使用 FLOAT32，不要求与 `latent` 的 dtype 对齐。
- `scale` 使用 float16。若输入 L2 norm 超过 65504，scale 为 `+INF`。
- 算子默认确定性实现。

## 调用示例

以下为完成 ACL 初始化、输入输出 Tensor 创建和 stream 创建后的核心两段式调用。
其中 `y` 和 `scale` 必须已经分别按 `[numTokens, headDim / 2]`/`ACL_UINT8` 和
`[numTokens]`/`ACL_FLOAT16` 创建，不能传入空指针。完整可编译样例请参考
[test_aclnn_turbo_quant_compress_latent.cpp](../examples/test_aclnn_turbo_quant_compress_latent.cpp)。

```Cpp
constexpr int64_t numTokens = 2;
constexpr int64_t headDim = 512;
constexpr int64_t packedBytes = headDim / 2;
std::vector<int64_t> yShape = {numTokens, packedBytes};
std::vector<int64_t> scaleShape = {numTokens};

// latent、centroids、y、scale 和 stream 已完成创建。

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnTurboQuantCompressLatentGetWorkspaceSize(
    latent, centroids, y, scale, &workspaceSize, &executor);
CHECK_RET(ret == ACL_SUCCESS, return ret);

void *workspaceAddr = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
}

ret = aclnnTurboQuantCompressLatent(workspaceAddr, workspaceSize, executor, stream);
CHECK_RET(ret == ACL_SUCCESS, return ret);
ret = aclrtSynchronizeStream(stream);
CHECK_RET(ret == ACL_SUCCESS, return ret);
```
