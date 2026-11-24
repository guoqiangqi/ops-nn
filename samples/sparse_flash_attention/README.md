# Sparse Flash Attention

Ascend 950 上的非量化 SFA。正式入口为 `sparse_flash_attention.py::sparse_flash_attention`，支持 N64/N96/N128、BF16/FP16、TND 或 BSND 的 Q，以及 PA_BSND 的 KV。

| 输入 | 形状 |
|---|---|
| TND Q | `[T, N, 576]` |
| BSND Q | `[B, S1, N, 576]` |
| PA_BSND KV | `[P, page, 1, 576]` |

Q 和 KV 的末维均按 `[512 NoPE, 64 RoPE]` 排列，由调用方传入已合并张量。独立的 `query_rope` 和 `key_rope` 可省略或传 `None`。`value=None`，PV 使用每个 KV token 的前 512 维，输出末维为 512。sinks 为可选的 FP32 `[N]`，开启 `return_softmax_lse` 时返回 max 和 sum。支持 `sparse_mode=0/3`，稀疏索引遵循 ASC 的有效窗口和负数尾部约定。

向量化 PA 在主 kernel 内从 block table 计算每个 token 的一个字节偏移，使用真实页 stride，并按地址跨度自动选择 PA32 或 PA64。PA 预处理结束后回收其 UB。主流水中，双行快路径按 1152 字节整行搬运，无法配对时按单行搬运。V0 每 16 行交替发射 gather 与转换，使用三个 16 行 raw UB 槽位和两个 16 行 NZ 输出槽位。

## 出包与测试

`export_sfa()` 为 `sfa` 导出 36 个 Native 配置。N64/N96/N128 各 12 个，覆盖两种 dtype、有无 sinks 和三种寻址模式。使用 `net/native_package/run-build.sh --operator sfa --target dav-3510` 单独出包。

加载 CANN 和 DSL 后，从仓库根目录运行公开精度用例与 ACLGraph 验证。使用 `SFA_ASC_GOLDEN_DIR` 指向 ASC SFA 的 `tests/pytest` 目录。CLI 测试的结果写入 `SFA_TEST_OUTPUT_DIR`。

```bash
python -m pytest -q test/sparse_flash_attention
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 96 --case suite
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 96 --case wide_span
```

调试 PA 可使用 `SFA_PA_MODE`、`SFA_PA_OFFSET_WIDTH` 和 `SFA_PA_WINDOW`。
