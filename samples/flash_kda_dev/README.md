# FlashKDA Dev

优化实现位于本目录，原版对照位于 `samples/flash_kda`。

公开入口使用 `flash_kda_dev`：

```python
from flash_kda_dev.flash_kda_dev import flash_kda_dev
from flash_kda_dev.flash_kda_metadata_dev import flash_kda_metadata_dev

metadata = flash_kda_metadata_dev(q, v, initial_state, layout_qkv, template="auto")
out, final_state = flash_kda_dev(
    q, k, v, g, beta, scale, initial_state,
    A_log, dt_bias, lower_bound, layout_qkv, metadata,
)
```

`metadata` 选择 persistent、staged 或 warped 模板。可通过配套 metadata 接口指定模板；实际选择以解码结果为准。TND 布局还需传入有效的 `cu_seqlens`。

Torch 注册名分别为：

| 入口 | 注册名 |
| --- | --- |
| 统一入口，含 warped | `cannbotdsl_dev_flash_kda::flash_kda_dev` |
| staged 直接入口 | `cannbotdsl_dev_staged_flash_kda::flash_kda_dev` |
| persistent 直接入口 | `cannbotdsl_dev_persistent_flash_kda::flash_kda_dev` |

三个模块均提供 `flash_kda_dev` 与 `flash_kda_dev_op`。既有 Python 调用名继续指向同一实现；dev namespace 中只注册 `flash_kda_dev`。原版 `flash_kda` 的注册和源码保持独立。

输入、输出、metadata 和精度约束沿用各模块接口文档。此处的注册名调整不改变模板计算、native 导出标签或编译参数。

配套 metadata 的公开入口为 flash_kda_metadata_dev，使用本目录的 Python/AICPU 调度实现；原 Python 函数名作为同一函数的兼容入口保留。
