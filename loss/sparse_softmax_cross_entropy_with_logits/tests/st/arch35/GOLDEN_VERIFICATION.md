# SparseSoftmaxCrossEntropyWithLogits golden 验证报告

本报告记录 `sparse_softmax_cross_entropy_with_logits` 正式 golden 的实现与逐算子验证。

- 硬件：Ascend950PR NPU（`Ascend950PR_9579`，Device 0）
- CANN 9.2.0-beta.1 / TTK 3.0.0 Rev 40f91a7 / Python 3.12.9
- **NumPy 1.26.4 / TensorFlow 2.19.0**（golden 依赖）
- 仅新增/修改测试资产，未改动任何生产 Host/Kernel/Tiling/InferShape/def

---

## 1. golden 实现（正式）

`tests/assets/golden.py` 的 `sparse_softmax_cross_entropy_with_logits_golden`
**直接调用框架标准算子**：

```python
loss_f32, backprop_f32 = tf.raw_ops.SparseSoftmaxCrossEntropyWithLogits(
    features=x, labels=y)
```

替换了此前自写的 softmax / log-sum-exp / 梯度实现，使 golden 严格对齐
`SparseSoftmaxCrossEntropyWithLogits` 的标准契约。框架算子在 CPU 上运行，独立于被测 NPU 算子。

标准契约（`tf.raw_ops.SparseSoftmaxCrossEntropyWithLogits`）：
```
loss_n         = logsumexp(features_n) - features_{n, labels_n}
backprop_{n,c} = softmax(features)_{n,c} - 1{c == labels_n}
```

---

## 2. 参数映射与契约核对

| IR（`..._def.cpp`） | golden 形参 | 说明 |
|---|---|---|
| Input `features` (FLOAT/FLOAT16/BF16) | `features` | logits，类别维=**末轴** C |
| Input `labels` (INT32/INT64) | `labels` | 类别索引，值须 ∈ [0, C) |
| Output `loss` | 返回 `[0]` | shape == labels shape，dtype == features dtype |
| Output `backprop` | 返回 `[1]` | shape == features shape，dtype == features dtype |

- **类别维**：取 `features` 末轴为 `num_classes`。
- **形状适配**：`tf.raw_ops` 要求 2-D features `[N,C]` 与 1-D labels `[N]`；golden 先按末轴展平
  （`features→[-1,C]`、`labels→[-1]`）再调用，输出按 IR 顺序 reshape 回 labels/features 原形状。
- **labels 合法范围**：调用前校验 `0 ≤ labels < C`，越界抛 `ValueError`（不吞异常）。
- **输出顺序**：严格 `[loss, backprop]`，不只返回 loss，不加任何额外归约。
- **低精度计算与回写策略**：TTK 自定义 golden 路径不自动 fp16/bf16→fp32 提升，故 golden
  **显式 upcast 到 float32** 调用框架算子（高精度稳定参考），再把两路输出
  **回写为 features 的原始 dtype**（fp16/bf16/fp32），与 IR 输出 dtype 一致。

---

## 3. 逐算子验证结果

### 3.1 离线自检（golden vs 独立 fp64 参考，不经 NPU）

| dtype | labels | shape | 输出数 | loss 形状 | backprop 形状 | loss maxabs | backprop maxabs |
|---|---|---|---|---|---|---|---|
| float32 | int32 | (4,) | 2 | (4,) | (4,5) | 2.86e-07 | 3.63e-08 |
| float16 | int64 | (8,) | 2 | (8,) | (8,16) | 1.86e-03 | 2.19e-04 |
| bfloat16 | int32 | (6,) | 2 | (6,) | (6,10) | 1.44e-02 | 1.76e-03 |
| float32(多批) | int64 | (3,4) | 2 | (3,4) | (3,4,7) | 8.30e-07 | 9.96e-08 |

（低精度偏差为对应量级正常量化 ULP；输出数、顺序、形状、dtype 全部符合契约。labels 越界用例正确抛错。）

### 3.2 TTK 集成（真实 NPU，既有受控 CSV，seed=0）

```
python3 -m ttk kernel \
  -i .../ttk_kernel_sparse_softmax_cross_entropy_with_logits_st.csv \
  --plugin .../tests/assets --dev 0 --seed 0
=> Total 68, PASS 68, FAIL 0  (PassRate 100.00%)   DYN_GOLD: PASS,PASS
```

- TTK 能发现并**实际调用** golden（`DYN_GOLD: PASS,PASS` 表明 loss 与 backprop 两路均由 golden 计算并参与比较）。
- 该 CSV（68 用例，含 inf/nan/±65504/subnormal 等特殊浮点值）为既有受控用例，未改动，未删除任何失败场景。

---

## 4. 合规声明

- 正式 golden 调用 `tf.raw_ops.SparseSoftmaxCrossEntropyWithLogits`，返回 `[loss, backprop]`，替换不符合标准的自写实现。
- 未删除失败场景、未吞异常、未擅自放宽容差、未修改生产 Host/Kernel。
- 未发现生产侧缺陷，不新建生产 issue。
