# WeightQuantBatchMatmulV2 MXFP4 N 尾块覆写问题总结

## 背景

问题算子路径：

- 算子：`matmul/weight_quant_batch_matmul_v2`
- 数据流：`a16w4`
- A 矩阵：`float16`
- weight/B 矩阵：`float4_e2m1`
- antiquantScale：`float8_e8m0`
- antiquantScale shape：`(7, 5368)`
- `transA=false`
- `transB=false`
- shape：`M=33207, K=224, N=5368`
- group size：`32`
- AICore：问题在 28 核上出现

现象：

- 输出第一行基本正常。
- 从第二行开始，每一行的前 8 个输出值全部为 0。

## 关键结论

这个问题不是有效区域的 cube 计算错误，也不是 vec 反量化主逻辑错误。

更准确的结论是：

**NZ / MXFP4 场景下，N 维按 16 对齐后，28 核分块刚好让最后 8 个 padding 列落进 main block。main block 原先没有按真实 N 做裁剪，导致搬出/写回 GM 时把 padding 列也写出，覆盖下一行开头 8 个元素。**

内部为了 16 对齐处理 256 列本身可以接受；真正造成可见错误的是输出写回时没有只写真实有效的 248 列。

## Shape 推导

原始 N：

```text
N = 5368
```

按 16 对齐：

```text
CeilAlign(5368, 16) = 5376
padding = 5376 - 5368 = 8
```

最后一个 256 列 N tile：

```text
coordN = 5120
真实有效列 = 5368 - 5120 = 248
内部对齐列 = 256
padding 列 = 8
```

如果写回时从 `row0,col5120` 连续写 256 个元素，那么：

```text
前 248 个元素 -> row0,col5120..5367
后 8 个元素  -> row1,col0..7
```

对后续行同理：

```text
row0 padding 8 -> 覆盖 row1 前 8 个
row1 padding 8 -> 覆盖 row2 前 8 个
row2 padding 8 -> 覆盖 row3 前 8 个
...
```

padding 区域的 weight/scale 通常为 0 或无效补零，所以表现为从第二行开始前 8 个值全为 0。

## 为什么和 28 核强相关

在 `weight NZ + transA=false + transB=false + MXFP4` 高性能路径下，28 核通常切为：

```text
cubeNumBlocksM = 4
cubeNumBlocksN = 7
```

NZ 场景里 N 先转成 n1 粒度：

```text
nSize = CeilDiv(5368, 16) = 336
mainL1SizeDefault = 256 / 16 = 16
mainBlockCountDefault = 336 / 16 = 21
```

28 核下：

```text
336 % (16 * 7) == 0
```

因此 tiling 侧容易判断为没有尾块，最后一个 N block 被归到 main block。

main block 的最后一个 tile：

```text
coordN = 5120
tileN = 256
```

但真实有效 tileN 应该是：

```text
tileN = 5368 - 5120 = 248
```

32 核通常切为：

```text
cubeNumBlocksM = 4
cubeNumBlocksN = 8
```

对应：

```text
336 % (16 * 8) = 80
```

这种情况下不会被误判为无尾块，更可能走 tail clamp 路径，所以不一定复现同样问题。

## 关键代码路径

### Host tiling 侧

文件：

```text
matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp
```

相关逻辑在 `ResplitTail()`：

```cpp
if (IsWeight4Nz()) {
    mainL1SizeDefault = l1NMaxSize_ / static_cast<uint64_t>(BLOCK_CUBE);
    nSize = ops::CeilDiv(matmulInfoPtr_->nSize, static_cast<uint64_t>(BLOCK_CUBE));
}
```

这里 NZ 场景把真实 N 转成 n1 粒度，所以 `5368` 会变成 `336`。

随后：

```cpp
if (nSize % (mainL1SizeDefault * tilingData_->cubeNumBlocksN) == 0) {
    tilingData_->mainBlockCount = mainBlockCountDefault;
}
```

28 核下满足整除，导致最后一个含 padding 的 tile 被归入 main block。

### Kernel 侧

文件：

```text
matmul/common/cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h
```

原 main-block AIV/AIC 逻辑使用固定 `blockScheduler.n0Tile`：

```cpp
auto tileN = blockScheduler.n0Tile;
```

tail block 中有 clamp：

```cpp
tileN = coordN + blockScheduler.n1Tile > blockScheduler.n1Stop
            ? blockScheduler.n1Stop - coordN
            : blockScheduler.n1Tile;
```

但 main block 原先没有类似裁剪，因此当最后一个 N block 被归到 main block 时，会按 256 列继续处理和写回。

## 当前修改

当前修改在新分支：

```text
fix/wqbmmv2-mxfp4-n-tail
```

worktree：

```text
/tmp/ops-nn-wqbmmv2-mxfp4-n-tail
```

修改文件：

```text
matmul/common/cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h
```

修改思路：

**main block 也按真实 N 做 clamp，让 AIV 和 AIC 看到的有效 tileN 都不超过真实输出 N。**

修改后 main block 逻辑：

```cpp
auto nSize = Get<1>(params.problemShape);
...
if (coordN >= nSize) {
    break;
}
auto tileN = Min(nSize - coordN, blockScheduler.n0Tile);
```

这个修改分别加在：

- AIV prologue 路径：避免搬入/反量化时把超出真实 N 的 padding 列当有效列。
- AIC matmul/write C 路径：避免 C 写回 GM 时写出 padding 列。

对于问题 shape：

```text
coordN = 5120
原 tileN = 256
修复后 tileN = Min(5368 - 5120, 256) = 248
```

因此不会再写出最后 8 个 padding 列，也就不会覆盖下一行前 8 个元素。

## 为什么这是搬出/写回语义问题

cube/vec 内部按 16 对齐处理数据不是问题核心。

只要最终输出只写真实有效列：

```text
rowX,col5120..5367
```

padding 列就不会影响 GM 输出。

问题出现是因为 main block 把有效 tileN 传成了 256，导致后续 `GetTile(tensorC, ...)` 和 `blockMmad(...)` 都认为输出范围是 256 列，从而写回时覆盖下一行。

## 验证建议

建议验证以下 case：

1. 原始问题 case：

```text
M=33207, K=224, N=5368, AICore=28
transA=false, transB=false
A=float16, weight=float4_e2m1, antiquantScale=float8_e8m0
antiquantScale shape=(7,5368)
```

预期：修复后第二行及后续行前 8 个不再全部为 0。

2. N 变为 5376：

```text
N=5376
```

因为 N 已 16 对齐，原本 padding 为 0，应无该问题。

3. 其他非 16 对齐 N：

观察异常列数是否和：

```text
CeilAlign(N, 16) - N
```

一致。修复后应不再出现对应列数的行首覆盖。

4. 32 核对照：

32 核原本更可能走 tail clamp 路径，不一定复现。修复后应保持正确。

## 当前验证状态

已完成：

- `git diff --check` 通过。
- 静态模拟 28 核最后 N block：

```text
nDim=6 coordN=5120 patchedTileN=248 spill=8
```

说明修复后 main block 只处理真实 248 列。

未完成：

- 尚未运行完整 CANN build / runtime UT。
- 完整构建需要先确认 ops-tensor 来源和 CANN 环境。

## 需要另一个 AI 重点关注的问题

1. 当前修复是在 kernel main loop 层做 clamp，不是只改最后一行 DataCopy。
2. AIV 和 AIC 两边都必须 clamp，否则可能出现 prologue 和 matmul 同步轮次或处理 shape 不一致。
3. 如果另一个实现选择只改 host tiling，也需要保证所有包含真实 N padding 的 main block 都被转入 tail clamp 路径。
4. 如果底层 `mmObj_.GetTensorC(GlobalTensor)` 对尾 N 的语义依赖传入 shape，那么必须保证传入的 `tileN` 是真实有效 N，而不是对齐后的 N。
