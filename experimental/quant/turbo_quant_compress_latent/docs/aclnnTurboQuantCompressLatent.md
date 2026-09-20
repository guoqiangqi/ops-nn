# aclnnTurboQuantCompressLatent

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

## 功能说明

将 MLA KV latent 按 token 量化为 TurboQuant 4bit 索引，并输出每 token 的 float16 L2 scale。

`latent` 要求已完成 signed Hadamard 旋转且未归一化。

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
