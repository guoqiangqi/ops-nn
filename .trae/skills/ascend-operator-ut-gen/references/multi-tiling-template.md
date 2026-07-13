# host 多 tiling 模板

有些算子没有 kernel 模板 key 头，但 op_host 注册多套 tiling 模板。写 UT 前必须确认实际命中哪个模板。

## 必查

```bash
rg 'REGISTER_OPS_TILING_TEMPLATE|REGISTER_TILING_DATA_CLASS' <op_root>/op_host
rg 'IsCapable|GetTilingKey' <op_root>/op_host
```

## 规则

- 模板选择由 registry 与 `IsCapable()` 共同决定，通常是第一个 capable 的模板。
- 小 shape、默认 attr、单核参数可能命中 basic 模板，而非常规模板。
- `REGISTER_TILING_DATA_CLASS(Op_10, ...)` 的后缀常与 tiling key 有关，但仍以 `GetTilingKey()` 和首跑日志为准。

## UT 设计

- 每个正例写清楚它期望命中的模板。
- 如果一个负例是为了覆盖某模板不可用，确保有后续模板可接住或明确期望失败。
- key 断言失败时，先确认是否命中了另一个模板。
