# 材料清理说明

## 保留

- 最终 FullK B1 跳零设计、实施计划和结果报告；
- 48 例原始输入、独立 CPU golden、冻结 baseline、candidate、逐例 comparison、summary、执行命令和原始 TTK 输出；
- 4 例最终冒烟结果；
- strict sync 与热替换恢复清单；
- 生成 comparison/summary 的脚本。

## 清理

以下内容已证明不属于最终方案或可由源码/命令重新生成，不再保留：

- direct-invoke 的 build、data、actual、golden 和临时二进制；
- V4/V5、pure-AIV、mixed-AIC/AIV 及其精度诊断；
- split-K、atomic、cast/reset、A1 hole-fill、group32 等淘汰候选；
- 重复的红测/失败报告、临时 prefill/probe、无效日志；
- CMake 中间目录、`__pycache__`、profiling 临时产物；
- hotpatch 的大体积 `.so/.o` 备份（恢复结果和哈希已由 JSON 留存）。

源码本身仍按仓库标准目录存放；除源码外，本任务交付材料统一位于本目录。
