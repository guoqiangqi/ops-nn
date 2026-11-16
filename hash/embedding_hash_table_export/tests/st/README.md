# EmbeddingHashTableExport ST（系统测试）

针对导出输出防泄漏行为的设备级回归用例（`export_output_st.py`），覆盖：

- **部分导出尾清**：表非空（lookup 插入 N 个 key）但 `table_sizes` 大于 N，导出后断言前 N 条为有效数据、其余全 0
- **零条 new 导出尾清**：`export_mode="new"` 且全部条目已导出过，实际导出 0 条，断言输出全 0
- **截断**：`table_sizes` 小于实际条目数，断言只导出前 `table_sizes` 条且进程存活

运行依赖：Ascend 950PR 设备、CANN 环境（`ge`/`es_nn` Python 包）、root 或设备可用用户。

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 tests/st/export_output_st.py
```

说明：尾清逻辑位于 kernel（`ClearOutputTail`），op_host UT 不覆盖执行路径，本用例供设备环境手动/CI-with-device 回归。历史 A/B 验证记录见 PR #14452 描述。
