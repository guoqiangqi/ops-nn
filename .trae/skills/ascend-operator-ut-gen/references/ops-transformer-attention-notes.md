# ops-transformer attention 算子经验

仅在当前算子确认属于 ops-transformer attention 类时使用。

## 常见 attr 命名风险

同系列算子可能混用 snake_case 与 camelCase。必须从 `_def.cpp` 逐字复制：

- `scale_value` vs `scaleValue`
- `head_num` vs `headNum`
- `input_layout` vs `inputLayout`

## TND / actualSeqLen

即使 `_def.cpp` 把 `actualSeqQLen` / `actualSeqKvLen` 标为 optional，tiling 正例也可能强制需要两路序列长。

prefix-sum 类型序列长一般要求：

- 单调非递减。
- 最后一个元素等于 T 维总和。
- 对应 optional index 的 `IrInstanceNum=1`。

## mask / pse shape

不要从兄弟 attention 算子猜 mask 或 PSE 维度。读取当前算子的：

```bash
rg 'Check.*Shape|should be|PSE|Mask|actualSeq' <op_root>/op_host
```

日志里的 `should be (...)` 是构造 shape 的权威来源。

## attention tilingKey

很多 attention 算子使用 `op_kernel/*_template_tiling_key.h` 和 `GET_TPL_TILING_KEY(...)`。正例 key 必须匹配实际 dtype/layout/sparse/dropout/pse/mask/模板分支，不能默认 `0UL`。
