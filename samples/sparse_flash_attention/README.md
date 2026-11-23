# Sparse Flash Attention (QSFA based)

This replaces the previous SFA implementation. The initial N64/N128 implementation passed 32/32 ASC precision cases in `08_sfa_qsfa_rebase`. The current optimized baseline is experiment `15_reduce_gather_unroll`, variant A.

Current supported stage: N64/N96/N128, FP16/BF16, BSND/TND Q, PA_BSND KV, separate 512 NoPE and 64 RoPE inputs, sparse mode 0/3, optional sinks and max/sum outputs. Other head counts are rejected. Internal Q/K storage remains merged 576; PA preprocessing is inside the same kernel and rewinds its UB before the main loop. Sparse indices must obey the ASC visible-mask contract; no extra filtering/compaction is performed.

Entry: `samples/sparse_flash_attention/sparse_flash_attention.py::sparse_flash_attention`.
Tests use the unchanged ASC golden and comparator. Set `SFA_ASC_GOLDEN_DIR` to the ASC `attention/sparse_flash_attention/tests/pytest` directory, and `SFA_TEST_OUTPUT_DIR` to an experiment directory for results.

Run in the zwh_dsl container after sourcing CANN and activating zwh_2, from the repository root:

```bash
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 64 --case suite
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 128 --case suite
python -m pytest test/sparse_flash_attention/test_sparse_flash_attention.py -q
```

Additional CLI cases: extended, wide_span, kv128k. PA controls: SFA_PA_MODE, SFA_PA_OFFSET_WIDTH, SFA_PA_WINDOW. Prior experimental precision results are not performance measurements. See the experiment record for all 32 cases and buffer details.

N96 keeps QSFA 2x48 head grouping, uses three `[16,576]` BF16 raw slots and two `[36,17,16]` BF16 NZ output slots, and disables cross-tile raw prefetch. Gather handles four tokens (two pairs) per runtime chunk to reduce instruction-cache pressure. V0 processes 16 rows per call.

On Ascend950DT_9584 with weekly.20261112.01, the optimized N96 BF16 baseline measured 53.5075 us mean Task Duration and 0.61% AIV icache miss for B1/S1=8/S2=131072/K2048/page128, TND Q + PA KV, mode0, sinks/max+sum enabled. Sampling: 10 warmups and 10 measured calls, each preceded by 8 GB zero-fill. Six targeted cases and the exact benchmark output passed unchanged ASC golden/comparator. These measurements retain all GM-to-UB transfers and both NoPE/RoPE PA address computations; ablation experiments are excluded.


## Native 预编译与精度看护

`export_sfa` 默认导出 36 个静态 profile。每个 N64/N96/N128 包含
BF16/FP16、有/无 sinks，以及标量 PA、向量 PA 32 位偏移、向量 PA 64 位偏移。
标量 PA 不读地址表，因此两个偏移宽度共用一个缓存键。Q 布局、
max/sum 开关、B、实际序列长度、K、页大小和地址窗口仍由运行时传入。

按 QSFA 的方式登记到 native K3 组。单算子构建命令为
`net/native_package/run-build.sh --operator sfa --target dav-3510`。
可通过 `CANNBOTDSL_DS41_PROFILES` 指定 JSON，其中 `sfa` 是配置列表，
字段为 `heads`、`dtype`、`has_sink`、`mode`、`narrow`。

`test/sparse_flash_attention/test_sfa_public_precision.py` 覆盖三种 head 数的
BSND causal 小用例和 B1/S1=8/S2=128K/K2048/page128 的 TND+PA decode。
后者比较 eager 及 ACLGraph 三次 replay 的输出、max 和 sum。
黄金计算函数来自 ASC SFA，输入由测试直接生成。

要进一步缩减特化，第一步可将 sinks 改成固定 TensorSpec 加运行时标志，
并在无 sinks 路径继续使用现有初始化与 softmax 语义。这样可减到 18 项，
每个 head 6 项。若还要减少 32/64 位地址特化，需要让向量地址表消费
支持运行时宽度，或统一 64 位存储并重新量化 UB 占用和性能。
Q dtype 和 head tiling 继续保留为静态项。改动这些路径前需分别测
无 sinks 和宽地址精度、ACLGraph 及主力 shape 的 Task Duration。

## 合并 Q/KV 的实现

两个入口均接收预先拼好的 Q 和 PA_BSND KV。每行按 `[512 NoPE, 64 RoPE]` 排列，`query_rope` 和 `key_rope` 传 `None`。Q 支持 TND 和 BSND，PA 页表与实际序列长度的传参方式与原 SFA 一致。

| 入口 | 编译方式 | 支持的 profile |
|---|---|---|
| `sparse_flash_attention_mergeKvRope.py::sparse_flash_attention_mergeKvRope` | A+C+D 由 DSL 编译 | N64/N96/N128，BF16/FP16，有或无 sinks，标量 PA 或向量 PA |
| `sparse_flash_attention_capi.py::sparse_flash_attention_capi` | 直接编译实测 AscendC 源码，进程内按 PA 位宽缓存 | Ascend 950，N96 BF16，必须提供 FP32 sinks 并走向量 PA，自动选择 32 位或 64 位偏移 |

从样例目录导入上述入口，或通过 `samples.sparse_flash_attention` 命名空间导入对应模块。将正式 SFA 的 split 输入在最后一维拼接，再把原调用中的两路 RoPE 参数置为 `None` 即可运行。返回值同正式 SFA，包括开启 `return_softmax_lse` 时的 max 和 sum。两个入口独立于原 `sparse_flash_attention` 和 `export_sfa`。

CAPI 源文件为 `sparse_flash_attention_pa32_capi.asc` 与 `sparse_flash_attention_pa64_capi.asc`。满 16 行且全部配对成功时，8 次双行 DMA 共用一对 MTE2 锁。尾片段或有任一对无法配对时，沿用 A+C+D 的 4 行判断和回退路径。随源码提供 `sparse_flash_attention_capi.json`，用于校验 Host ABI 和传参约定。ACLGraph 捕获前先在图外正常调用一次，完成选定 profile 的编译。
