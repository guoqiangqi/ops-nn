# tilingkey_logs

白盒执行走 **kernel 直调 `<<<>>>`** 路径（tests/st/real 的真实 NsApplyAdamD 内核类），该路径
**不经过 host op tiling 运行时**，故不产生 `plog` 中的 `Tiling Key: N` 行，`compute_tilingkey_coverage.py`
的 plog 解析对本路径不适用（输出为空覆盖）。

因此 `S6_tilingkey_coverage.json` 改由 `wb_exec.py::build_coverage` 从每个**真机已执行 case** 的
`(var.dtype × use_nesterov)` 模板实例化键（kernel 真实使用的 TilingKey）直接统计真实覆盖：
6/6 TilingKey 全覆盖（0/1/27/256/257/283），per_group 各 100%。

此目录留空（无 plog 副本）属预期。
