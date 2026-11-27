# Sparse Flash Attention

Ascend 950 上的非量化 SFA。正式入口为 `sparse_flash_attention.py::sparse_flash_attention`，支持 N64/N96/N128、BF16/FP16、TND 或 BSND 的 Q，以及 PA_BSND 的 KV。

| 输入 | 分离 RoPE：`key.shape[-1] == 512` | 合并 RoPE：`key.shape[-1] == 576` |
|---|---|---|
| TND Q | `[T, N, 512]` | `[T, N, 576]` |
| BSND Q | `[B, S1, N, 512]` | `[B, S1, N, 576]` |
| PA_BSND KV | `[P, page, 1, 512]` | `[P, page, 1, 576]` |
| `query_rope`、`key_rope` | 与 Q、KV 配套的末维 64 张量 | `None` |

Host 只用 `key` 的末维选择 RoPE 格式，再校验相应的 Q 和 RoPE 张量。合并格式由调用方按 `[512 NoPE, 64 RoPE]` 排列 Q 和 KV，`value=None`。两种格式的 PV 都使用 KV 的前 512 维，输出末维为 512。sinks 为可选的 FP32 `[N]`。开启 `return_softmax_lse` 时返回 max 和 sum。支持 `sparse_mode=0/3`，稀疏索引遵循 ASC 的有效窗口和负数尾部约定。

两种格式共用主流水。合并格式每个 token 预计算一个字节偏移，gather 按 1152 字节整行搬运。分离格式每个 token 预计算 NoPE 和 RoPE 两个字节偏移，gather 分别搬运 1024 和 128 字节到同一 UB 行。向量化 PA 预计算在主 kernel 内进行，按真实页 stride 和地址跨度选择 PA32 或 PA64，完成后回收预计算使用的 UB。

## 出包与测试

`export_sfa()` 为 `sfa` 导出 72 个 Native 配置，每种 RoPE 格式 36 个。N64/N96/N128 各覆盖两种 dtype、有无 sinks 和三种寻址模式。自定义配置可用布尔字段 `split_rope`，省略时导出合并格式。使用 `net/native_package/run-build.sh --operator sfa --target dav-3510` 单独出包。

加载 CANN 和 DSL 后，从仓库根目录运行公开精度用例与 ACLGraph 验证。使用 `SFA_ASC_GOLDEN_DIR` 指向 ASC SFA 的 `tests/pytest` 目录。CLI 测试的结果写入 `SFA_TEST_OUTPUT_DIR`。

```bash
python -m pytest -q test/sparse_flash_attention
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 96 --case suite
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 96 --case wide_span
```

调试 PA 可使用 `SFA_PA_MODE`、`SFA_PA_OFFSET_WIDTH` 和 `SFA_PA_WINDOW`。
