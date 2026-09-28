# 950DT：8 组 × 300 例 MXA8W4 泛化

已完成实机测试，结果见[性能报告](REPORT.md)、[Excel](results/analysis/mxa8w4_950DT_generalization_2400.xlsx)
和[逐例 CSV](results/analysis/comparison.csv)。精度全部通过；八组平均耗时下降，但存在明显的局部性能回退。

按用户指定的 M 范围，decode 为 **1～256**，prefill 为 **256～1024**，两者有意共同覆盖 M=256。
分组为 `decode/prefill × ND/NZ × 无 bias/有 bias`，共 8 组，每组 300 例。
每组内部 FP16/BF16 各 150 例，分析结果另按 dtype 拆成 16 个子集。
同一数据也按 `decode/prefill × ND/NZ × FP16/BF16` 提供八组汇总，每组 300 例、有无 bias 各 150 例；
见 `dtype_layout_groups.csv`。完整四因素组合各 150 例，两种八组视角都不重复计入总数。
FP16/BF16 指输出 dtype，bias 存在时与输出 dtype 相同；输入仍为 MX FP8 × FP4。
ND/NZ 指权重 B 的存储布局，A 为 ND，权重按转置路径调用。
本 SDK 下 ND 的实际 format 编号为 2，NZ 的 packed FP4 存储为编号 50
（`ACL_FORMAT_FRACTAL_NZ_C0_16`，16 个 packed byte 对应逻辑 K0=32）；结果逐例记录并核验。

## 覆盖设计

- 固定种子 `20260918`，共 2,400 例。四种 layout/bias 组合共享每个 phase 的 300 个 M/K/N/dtype，便于比较。
- decode 前 256 例覆盖全部 M=1～256，另补充 M=1、奇数及 16/32/64/128/192/256 附近的边界。
- prefill 覆盖 M=256/257、511/512/513、767/768/769、1021/1023/1024 等边界与固定种子随机 M，共 156 个 M 值。
- K/N 均为 8 的倍数，范围 8～36,864，覆盖小/中/大 K、小/中/大 N 的组合。
  大尺寸包含 10,000/10,008、16,384、24,576、30,000/30,008、32,760/32,768/32,776 等。
- 每组前 256 例穷举 `(K % 128, N % 128)` 的全部 16×16=256 个联合余数组合。
- 每组**每种 dtype** 的 K 和 N 分别覆盖模 64/128/256/512/1024 的全部 8 对齐余数；
  模 1024 各有 128 个余数。这是更大模数的边际覆盖，不声称穷举其全部联合组合。
- `coverage.json` 记录尺寸范围、M 个数、余数覆盖、dtype 和尺寸分层数量；生成器用断言核验。

## 运行

在本目录执行，先激活可使用 torch/torch_npu/profiler 的环境。
包路径必须指向 vendor 根目录。设备串行测试，每次运行只加载一个版本的 custom 库。

```bash
source /home/sunduiyang/mxa8w4-dt/env.sh
python3 generate_cases.py --output /absolute/path/new_experiment/cases
python3 run_suite.py \
  --work /absolute/path/new_experiment \
  --cases /absolute/path/new_experiment/cases/cases2400.json \
  --cmct /absolute/path/cmct/vendors/custom_nn \
  --v4 /absolute/path/v4/vendors/custom_nn
python3 analyze.py \
  --work /absolute/path/new_experiment \
  --cases /absolute/path/new_experiment/cases/cases2400.json \
  --output /absolute/path/new_experiment/analysis
```

`generate_cases.py` 要求输出目录不存在。`run_suite.py` 可跳过已完整成功的版本继续执行；
部分完成或数值失败的版本会停止，保留证据，不能自动重跑覆盖。
只有创建首份结果前发生的 `507033 / TsdOpen / E39007` 设备启动超时允许有限重试，所有尝试分别记日志。

## 测量和核验

每组以 CMCT-before → v4 → CMCT-after 顺序执行，三个版本使用独立进程、相同用例顺序与驻留批次。
每批最多 24 例，按输入及输出尺寸估算不超过 4 GiB；实际框架内存分配另有缓存和工作区开销。
每例预热 30 次，再采集 60×5=300 个设备 Task；预热不计入耗时均值。
逐例参考值取前后 CMCT 均值，`change_pct = 100 × (v4 / CMCT - 1)`，负值为加速。
组均值变化使用 `sum(v4_us) / sum(CMCT_us) - 1`，同时提供几何平均和逐例百分比算术平均。

计时只包含 QuantBatchMatmulV4 设备 kernel，不包含 host tiling、Python 调度、输入生成、ND/NZ 预转换及 CPU 精度参考。
profiler 全部 kernel 行均核验为目标算子，防止漏计额外的设备 kernel。
设备 Task 从每批 profiler 中按精确时间排序，然后按固定调用数对应到用例。
同组前后 CMCT 间隔覆盖整组测试，结果记录逐例漂移；接近波动幅度的微小百分比差异不视为稳定收益。

每次执行都检查全 M、全 K、32 个分散 N 列的 CPU 数值参考（N<32 时检查全 N），
并以初始 CMCT 完整输出逐位比较 v4 和后侧 CMCT。
若不逐位一致，另用原 bench.py 数值容差判断，并单独报告；不能混同“数值通过”和“逐位一致”。
相同 shape_id 的输入随机种子固定，输入、输出、case 文件、实际加载库均保存 SHA256。

每批保留原始 `kernel_details.csv.gz` 和归一化 `tasks.csv.gz`，无损压缩后删除本次产生的大型 profiler 数据库。
每组三版本成功并完成全输出比较后，只删除本实验可重建的 `.npy` 参考数组，保留输出指纹、比较结果和参考元数据。
`analyze.py` 仅需 Python 标准库，核验压缩文件与原始内容哈希、原始/归一化 Task 一致性、
样本数、输入一致性、实际库版本及全输出对照记录，并从 Task 重算每个均值。
完整测试应有 24 份成功报告、2,376,000 个含预热 Task、2,160,000 个计时 Task、4,800 次全输出对照。

输出 `comparison.csv`、`group_summary.csv`、`dtype_layout_groups.csv`、`matched_variants.csv`、`cuts_summary.csv` 和 `summary.json`。
切片包括 phase、dtype、layout、M 区间、K/N 大小分层及对齐余数。
原始 583 例验收与本次广泛泛化集合分别统计；本集合的 decode 定义不能回套到历史报告。

归档完成后，可执行 `python3 verify_archive.py`。仅依赖 Python 标准库，不初始化 NPU，
核对全部归档文件哈希、重新生成用例、重算 Task 统计，并与归档的 CSV/JSON 完整比较。
