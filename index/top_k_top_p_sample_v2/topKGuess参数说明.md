# topKGuess 参数说明

`topKGuess` 是一个**性能提示参数**，只在“只做 topP、不做 topK”的采样路径上生效，用来避免对整行词表做全排序。

## 1. 参数定义与数据类型

| 层次 | 位置 | 类型 | 默认值 |
|---|---|---|---|
| 对外 API | `docs/aclnnTopKTopPSampleV2.md` | `int64_t` | 示例中填 `32` |
| host 侧读取 | `op_host/top_k_top_p_sample_v2_tiling.cpp` | `int32_t` | 0（随后被 tiling 覆盖） |
| kernel 成员 | `op_kernel/top_k_top_p_sample_v2.h` | `int32_t` | `TOPP_K_FIX = 32` |

相关常量定义在 `op_kernel/top_k_top_p_sample_v2.h`：

- `TOPP_K_FIX = 32` —— kernel 默认值
- `TOPK_MAX = 1024` —— `topKGuess` 的上限

## 2. 它到底在干什么

官方语义是：**在 topP 遍历采样时，每个 batch 尝试使用的候选 logits 数量**（对应公式里的 `GuessK`）。

核心判断：

```cpp
const bool doTopKSample = (this->k > 0 && this->k <= AscendC::Std::min(this->rowLen, this->ksMAX));
const bool doTopPSample = (fp32P > 0 && fp32P < TOPP_MAX);   // TOPP_MAX = 1.0
const bool doGuessTopK = !doTopKSample && doTopPSample;      // 只有 topP、没有 topK
```

也就是说，只有满足 **`topK` 无效（k≤0 或 k > min(rowLen, ksMax)）且 `0 < topP < 1`** 时，`topKGuess` 才会被用到。其他情况（正常 topK、或 topK+topP 联合、或 topP 无效）它完全被忽略。

## 3. “猜测”的执行流程

进入 `doGuessTopK` 分支后：

1. 取候选数：`kCount = min(topKGuess, rowLen)`。
2. 只对前 `kCount` 个元素做 `TopKLoopProcess`（局部 top-k 排序），再算 softmax 和 topP 累计。
3. 判断“是否猜中”由 `TopPCompute` 完成：从大到小累加 softmax 概率，一旦累计达到 `topP`，就置 `ifFind = 1` 并记录 `topPNum`。
4. **猜中了**（`ifFind == 1`）：直接用这 `topPNum` 个候选，省掉了对整行（可能高达 1,048,576 列）的全排序。
5. **没猜中**（`ifFind == 0`）：走 fallback，对整行做 `SortAll` 全排序再求 topP，结果保证正确。

所以 `topKGuess` 本质上是一个**代价换正确的猜测**：猜大了更可能一次命中（少走 fallback），但局部排序开销更大；猜小了局部排序快，但更容易 miss 从而退回全排序。

## 4. 有效取值范围（边界行为）

| 取值 | 实际效果 |
|---|---|
| `0 < topKGuess < rowLen` 且 ≤1024 | 正常“猜前 topKGuess 个”路径 |
| `topKGuess > rowLen` | 钳到 `rowLen`，等于整行排序，基本必命中 |
| `topKGuess <= 0` | `kCount = 0`，`if (kCount > 0)` 被跳过，直接 fallback 全排序 |
| `topKGuess > 1024` | 在 `InitTilingParams` 中被钳到 `TOPK_MAX = 1024` |

注意 `ksMax` 是另一回事——它钳制的是 `topK` 本身，跟 `topKGuess` 无直接关系。

## 5. 小结

- **作用**：仅当 `topK` 无效而 `topP` 有效时，猜测“取前多少个最大候选就能让 topP 累计概率达标”，从而用局部排序替代整行全排序。
- **默认 32**，**上限 1024**（`TOPK_MAX`），内核会再做一次 `min(topKGuess, rowLen)` 钳制。
- **不保证正确性边界**：猜错会自动 fallback 到全排序，因此结果永远正确，`topKGuess` 只影响性能。
