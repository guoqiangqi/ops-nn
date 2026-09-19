# 950DT 调优验证

本轮结论见 [REPORT_TUNING_950DT.md](REPORT_TUNING_950DT.md)，详细实验过程见 [REPORT_WORKING.md](REPORT_WORKING.md)。重点集合、固定 tiling 对照与全量 2400 例分别报告，不能直接比较不同集合的回退例数。

统计同时保留：逐例耗时、相对 CMCT 前后轮均值的变化、逐例百分比的算术平均、总耗时变化、超过 +3% 的例数及绝对增加微秒数。旧报告 `small_kn` 的 K/N 均不超过 1024 不等同于原始 576 例集合。最新验收采用 `evaluate_tiered_gates.py`：K、N 均严格小于 1024 且 CMCT ≤12µs 时看绝对 +2/+3µs；max(K,N)≥10000 且 CMCT ≥100µs 时看相对 +5/+8%；其它用例保留 +3%。这三个具体边界是可配置的分析约定，不是 kernel 分支条件。三个主网络仍要求不回退。

`bench_focus_hashes.py` 默认每例预热 30 次，测量 5 组、每组 60 次，计时来自 profiler 的设备 Task。完整 FP16/BF16 输出以 uint16 原始位哈希和前置参考比较，另以 CPU 参考检查全部 M 行、完整 K、抽样 N 列。报告记录输入、库、用例及脚本哈希，逐批保留原始 Task 和 kernel-details CSV 的压缩文件。

临时 profiler 数据库可通过 `--profile-scratch /path/to/scratch` 或环境变量 `QBMM_PROFILE_SCRATCH` 放到独立文件系统。此选项只改变临时数据库位置；压缩 CSV、校验信息与报告仍保存在 `--output` 对应目录，临时数据库在校验并保存结果后删除。临时目录需预先存在，并有足够空间容纳一批 profiling 数据。使用内存盘时，应在所有测试及解析结束后再卸载。

2026-09-18 的一次后置 CMCT 测试因共享磁盘普通可用空间降至零而解析失败，失败数据已单独保留；改用本任务独立的 1 GB 临时内存盘后，从头重跑完整后置轮。对应报告必须保留恢复事件记录及不同的 runner 哈希，失败的部分轮次不参与性能结论。

同地址固定 tiling 实验用于分离模型排序与内核性能：它们不能替代标准包的自动 tiling 验证、CMCT 对照及最终 2400 + 583 例验证。任何新候选的局部收益都不自动构成全量达标结论。

## 本轮代码和包复现

冻结候选为 `evidence_fractional`，包含 ops-nn 的 solver/header/UT，以及同级 ops-tensor 的 block、kernel wrapper、W4 转换头文件。构建会优先读取 `../ops-tensor`，因此需保留两个仓库的配套修改。

```bash
source /home/sunduiyang/mxa8w4-dt/env.sh
cd /home/sunduiyang/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=quant_batch_matmul_v4
```

本轮标准包保存在 `/home/sunduiyang/mxa8w4-tune-20260918/downloads/evidence_fractional.run`；包哈希和构建日志见该目录上级的 `delivery_manifest.json`。按通用 ascend950 目标构建，实测设备为 Ascend950DT_9582；不能据此声称新增修改已通过 950PR 性能验证。

完整 CMCT/v4 基线保持不变。新增独立集在首次测量前因 dtype/对齐覆盖审计重新封存，原封存版位于 `heldout_256_initial_seal`，变更记录在 `heldout_256/coverage_amendment.json`。新数据没有用于修改冻结模型。
