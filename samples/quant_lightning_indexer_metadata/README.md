# quant_lightning_indexer_metadata 当前接口

独立 AICPU 实现，公开 Python 名称为 `quant_lightning_indexer_metadata`；
AICPU 符号为 `metadata_kernel`。完整 Tensor 例子见 [主算子调用示例](../quant_lightning_indexer/README.md)。

```python
def quant_lightning_indexer_metadata(
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    causal_seqlens_kv_global=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q=32,
    num_heads_k=1,
    head_dim=128,
    topk,
    mask_mode=0,
    layout_q="TND",
    layout_k="PA_BBND",
    cmp_ratio=1,
    enable_dcp=False,
    cp_world=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=1,
):
    ...
```

`cu_seqlens_q`、`seqused_k` 必填；`topk` 必须作为关键字传入。
cu 为同设备连续 int32 `[B+1]`，seqused_k 为 `[B]`；非空 seqused_q 为 `[B]` 有效前缀长度。
None/空 seqused_q 表示 cu 定义的全部物理 Q 有效。有效 Q 必须位于每请求前缀，padding 在末尾。
CP 且 mask_mode=3 时，必须提供同设备 int32 `[B]` 的 causal_seqlens_kv_global。

`cu_seqlens_k`、`cmp_residual_k` 保留 ASC 顺序，只接受 None 或空 Tensor；`cmp_ratio` 只接受整数 1。
`num_heads_q=32`、`num_heads_k=1`、`head_dim=128`、TND/PA_BBND 是当前约束。
batch_size 可省略；若填写必须等于 cu.numel()-1。
max_seqlen_q/k 只接受 -1 或非负值，实际有效长度始终来自 cu、seqused_q/k，不用 max 参数替代。

该接口与主算子的公共属性保持一致，但没有 quant_mode、return_value 或输出偏移参数。
Python 调用示例：

```python
metadata = quant_lightning_indexer_metadata(
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=None,
    seqused_q=seqused_q,
    seqused_k=seqused_k,
    cmp_residual_k=None,
    causal_seqlens_kv_global=causal_ends,
    topk=2048,
    mask_mode=3,
    cmp_ratio=1,
    enable_dcp=True,
    cp_world=2,
    cp_rank=1,
    cp_kv_cache_interleave_size=128,
)
```

返回同设备 int32 `[1024]` LI/LD 表。实际可用 Cube 数由当前 stream 的 get_platform_info 查询，
主算子与 metadata 必须在相同核数配额下使用。跨 stream 调用需先建立完成依赖。

分组成本使用组内最后有效 Q 的可见 K 长度估计 CV tile 数；是否存在短 LD 片段使用首个有效 Q
的真实可见长度判断；归约再按每个 Q 的真实长度处理。这些用途不同，均按请求自己的 Q/K/CP 属性计算。
Q 全 padding 的请求不生成 CV/TopK 任务，主算子将其输出写为 -1/-inf。

表以 8 个 int32 为一条记录，LI 从记录 0 开始，LD 从记录 36 开始，尾部 metadata[1023] 标记存在可见 K 长度为0的有效 Q 组；全 padding 请求没有有效 Q 组，不要求该标记为1。即使没有CV工作量，也会保留一条空LI初始化记录；padding输出由主算子单独初始化。
LI enable 的 bit0 表示有效，bit1/bit2 表示首/尾片段紧凑输出；LD bit1 表示紧凑合并，
LD 字段下标7是首个生产核编号加一。LI 同下标仍是局部 workspace 偏移。
本版本 AICPU Args 包含内部 topk；主算子与 metadata 必须成套出包，不能混用原 DS4.1 或旧版 metadata。

None/空/非空 seqused_q、B/T/S2 和核数不新增独立静态轴；默认 TopK2048 的 AICore 出包配置仍为12种。
迁移来源及精度验证说明见 [主算子精度说明](../quant_lightning_indexer/README.md)。

## 本次替换验证（2026-11-11）

DSL 0.8.0、NPU1、32 Cube/64 Vector：主算子58项快速精度和metadata 7项接口检查共65项通过。
源码README的None、空Tensor和padding三种调用全部通过，均检查return_value=False/True。
迁移阶段未运行的13项耗时典型场景，已在下述后续验收中补齐；3000条随机泛化尚未在重命名版本重跑。

独立CI接口检查保留在 `test/quant_lightning_indexer_metadata/test_quant_lightning_indexer_metadata.py`；完整CPU Golden与输出校验仍统一在主算子单文件test中。

```bash
python3 -m pytest test/quant_lightning_indexer_metadata -v
```

## 性能场景精度补充验收（2026-11-11）

13个正式性能输入及B8/S8/K4K冻结输入共14例、130920行，全部通过全量CPU Golden和ASC返回值对照，两种return_value均验证。输入与原性能冻结PT逐Tensor哈希一致，沿用原容差；没有用抽样行代替验收。日志与逐case结果保存在工程外归档，test未增加批量泛化入口。
