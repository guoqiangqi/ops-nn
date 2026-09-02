# L2Normalize公式与属性语义歧义

## 状态

待CP1人工确认；不阻塞需求文档生成。

## 背景

canndev权威`L2Normalize`头文件注释宣称兼容PyTorch Normalize，但实际TBE公式、`eps`所在位置和默认`axis={}`行为与PyTorch不同。该差异若未显式锁定，会导致950实现和Golden在小范数、缺省axis场景产生系统性错误。

## 一手证据

### canndev公开原型

`/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h`

- `axis`：`ListInt`，默认`{}`。
- `eps`：`Float`，默认`1e-4f`。
- 注释宣称兼容PyTorch Normalize，但没有给出完整公式。

### canndev实际实现

`/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/impl/l2_normalize.py`和`impl/dynamic/l2_normalize.py`依次执行：

```text
x_square = x * x
x_square_sum = reduce_sum(x_square, axis, keepdims=true)
denominator = sqrt(max(x_square_sum, eps))
y = x / denominator
```

`/workspace/cannbot-debug/L2Normalize/canndev/auto_schedule/python/tbe/dsl/compute/reduce.py`在`axis=[]`时返回`vmuls(input, 1)`，所以缺省空axis是不归约，不是全轴归约。

`/workspace/cannbot-debug/L2Normalize/canndev/auto_schedule/python/tbe/dsl/classifier/norm_classifier.py`会对axis执行`list(set(axis))`去重，并按rank把负轴转正。

### 官方框架语义

- [PyTorch `F.normalize`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html)：$x/\max(\sqrt{\sum x^2},eps)$，默认`dim=1`。
- [TensorFlow `tf.math.l2_normalize`](https://www.tensorflow.org/api_docs/python/tf/math/l2_normalize)：$x/\sqrt{\max(\sum x^2,epsilon)}$，默认`axis=None`。

canndev实际公式与TensorFlow式公式匹配，但默认axis仍不同于TensorFlow。

## 锁定建议

1. 依据用户红线，以canndev实际公式作为950实现和FP64 Golden唯一真值，不采用PyTorch公式。
2. `axis={}`保持不归约的逐元素语义，不替换为reduce-all或dim=1。
3. 支持单轴、多轴和负轴；重复轴保持去重后的实际结果，但不作为公开宣传能力。
4. `eps`保持任意Float属性，不新增`eps > 0`、有限值或其他Host校验；默认字面值精确为`1e-4f`。
5. CP1必须人工查看并确认以上四项；确认后该issue可关闭。

## 影响范围

- `docs/REQUIREMENTS.md`数学公式、边界和Golden规则。
- 后续`spec.yaml`中的formula、axis normalization、boundary和oracle。
- Host参数校验、Kernel运算顺序、ST/白盒用例与README表述。
