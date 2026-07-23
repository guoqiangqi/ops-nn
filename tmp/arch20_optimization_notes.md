# arch20 kernel 优化点备忘

## 优化点 1：exp 重复计算

**现状：** `ReduceSumWithAddsAndExpImpl` 和 `CumSumWithAddsAndExpImpl` 各算一次 exp(value - max)，同一个 chunk 的数据算了两遍 exp。

**原因：** softMaxRes（= tmpLocal）是共享 UB buffer，ReduceSum 算完后被后续 chunk 覆盖，exp 值丢失。

**优化方向：** 如果 UB 空间允许，可缓存 exp 结果避免重算。或在 ReduceSum 阶段同时保存 cumsum，省掉 ScatterFromFirstKLoop 阶段的 exp + Muls + CumSum。

**代价：** 需要额外 UB 空间存放 exp 结果，当前 UB 已较满。

## 优化点 2：用 pValue × sum 代替每 chunk × reduceSumValueInvert

**现状：** 每个 chunk 都做 `Muls(softMaxRes, softMaxRes, reduceSumValueInvert)` 归一化，再比较 `cumsum ≤ pValue`。

**优化方向：** 只算一次 `pValueScaled = pValue * reduceSumValue`，每个 chunk 跳过 Muls，直接用未归一化的 cumsum 比较 `cumsum_raw ≤ pValueScaled`。

**数学等价性：**
```
cumsum(exp(v-max) / sum) ≤ pValue
⟺ cumsum(exp(v-max)) ≤ pValue × sum
```

**收益：** 每个 chunk 省一次 Muls（V 管线向量乘）。

**精度影响：** exp(v-max) ∈ (0, 1]，cumsum_raw ≤ sum（元素个数级别），pValueScaled ≤ sum，均在 fp32 安全范围内，无精度问题。

## 优化点 3：用 cutoff 阈值 + masked_fill 回避 scatter

**现状：** 路径 3（vocab > 8192）scatter 逐个 SetValue 到随机 GM 位置，O(V) 次随机写，vocab 越大越慢。

**优化方向：** 不 scatter 回原位，改为：
1. softmax 原始 logits → probs
2. sort probs → 找 top-k cutoff 和 top-p cutoff（标量阈值）
3. `masked_fill(probs < cutoff, -inf)` 向量化过滤原始 logits

**收益：** 将 O(V) 次随机 GM 写替换为 O(V) 连续向量化比较 + 2 次连续 masked_fill，路径 3 性能大幅提升。

**算法差异：** softmax 时机不同（原实现先 top-k 过滤再 softmax，新方案先 softmax 再找 cutoff），被 top-k 过滤的小值参与 cumsum 但贡献极小，结果几乎一致。

**参考实现：** vLLM 的 `apply_top_k_top_p_pytorch` 函数。

## 优化点 4：非对齐尾部用 overlap 技巧替代逐个 SetValue 写 GM

**现状：** 路径 1/2 remainder 和路径 2 ProcessRemainderPass 中，非对齐尾部逐个 `mGmOut_.SetValue()` 写 GM（S 管线，慢）。

**优化方向：** 借鉴 layer_norm_v4_transpose_310p.h 的 overlap 技巧：
1. 在 UB 里用 SetValue 组装一个完整 32B 块（从 outTensor 读最后 X_NUM_PER_BLOCK 个元素）
2. 用一次 DataCopy 写到 GM 的最后一个对齐位置（和前面 DataCopy 有 overlap，覆盖无害）
3. 把 N 次 S→GM 写替换为 N 次 UB 读写 + 1 次 MTE3→GM 写

**前提条件：** `remTotal >= X_NUM_PER_BLOCK`（即 `remBatches_ * dataNumInit_ >= BLOCK_BYTES / sizeof(outputT)`）。路径 1 里 `dataNumInit_ = min(vocab, 1024)`，只要 `vocab >= X_NUM_PER_BLOCK`（fp16=16, fp32=8）即可。极端小 vocab 回退 SetValue。

**收益：** 尾部 GM 写从 N 次 S 管线（cache 操作）变为 1 次 MTE3（DMA），数量少时差异不大，batch 多时累积明显。

**适用范围：** 路径 1/2 的连续输出尾部。路径 3 的随机 scatter 不适用（位置不连续）。

**参考实现：** ops-nn `norm/layer_norm_v4/op_kernel/layer_norm_v4_transpose_310p.h` 的 `CopyOutY` + `GetLastBlockTensor`。
