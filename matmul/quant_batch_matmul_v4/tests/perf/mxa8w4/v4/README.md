# update v4：583例950PR结果与950DT复现

本目录包含 **576个原始用例 + 3个主网络用例 + 4个专项用例**。
输入为MX A8W4、转置NZ weight、无bias，输出dtype逐例记录。
`decode_perf`沿用输入表的标签，该组也包含M=1024，不能据此认为576例全部是memory bound。

950PR结果：576例平均耗时比新测CMCT降低3.159%，最差回退3.942 µs；583例输出全部一致。
最终三轮夹测的主网络M=1仍平均回退2.095 µs，**整体目标尚未全部达标**。
DT目前只有平台参数及CPU资源检查，没有DT硬件性能结论。
完整统计和局限见[报告](REPORT_950PR.md)及[逐例Excel](results_950pr/mxa8w4_950PR_final_comparison.xlsx)。

## 配对构建

- ops-nn：包含本目录的 `update v4` 提交，基于 `9438f6cc0`。
- ops-tensor：`849e9301578a01d0d32b06aea4970092472a2198`（`update v4`）。
- 两仓必须使用上述配对版本构建候选custom包，不能只更新tiling `.so` 而继续使用旧kernel。
- 对照包使用原CMCT版本；PR基线对应ops-nn `e4ea5642b`，详细版本记录见[versions.json](versions.json)。

本目录不包含custom二进制包。以下路径应指向实际vendor包根目录，根目录内须有
`op_api/lib/libcust_opapi.so`、`op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so`。
原PR构建为x86_64、CANN 9.2.0、ascend950；目标环境不兼容时，请用匹配的两仓源码重新构建。

## 在950DT执行

需要可工作的 `torch`、`torch_npu`、`numpy` 和profiler功能。
脚本以本目录定位数据及相邻的 `../bench.py`，不依赖原PR服务器路径。
从本目录运行，保持设备空闲，两条命令顺序执行：

```bash
# 七个重点用例，三轮 CMCT -> candidate -> CMCT 夹测。
python3 run_validation.py \
  --cmct /absolute/path/to/cmct/vendor \
  --candidate /absolute/path/to/v4/vendor \
  --suite focus --rounds 3 --device 0 --output /tmp/mxa8w4_dt_focus

# 全部583例；保持原始PR批次顺序，分13批，每批最多48例。
python3 run_validation.py \
  --cmct /absolute/path/to/cmct/vendor \
  --candidate /absolute/path/to/v4/vendor \
  --suite full --rounds 1 --device 0 --output /tmp/mxa8w4_dt_full
```

输出目录必须不存在，避免混入旧结果。默认环境脚本是
`/usr/local/Ascend/cann/set_env.sh`，可以通过 `CANN_ENV_SCRIPT` 指定实际位置。
每个包启动独立进程，设置 `ASCEND_CUSTOM_OPP_PATH` 并检查实际加载的动态库；不覆盖系统OPP。

如需只运行某一包的单个或若干用例：

```bash
bash run_python.sh /absolute/path/to/v4/vendor batch_bench.py \
  --version v4 --package /absolute/path/to/v4/vendor \
  --cases MAIN01 MAIN16 MAIN64 DT01 DT02 DT03 DT04 \
  --check-cols 256 --output /tmp/mxa8w4_dt_v4_only.json
```

此单包命令只对照CPU数值参考，不产生相对CMCT的性能结论。
完整对照使用 `run_validation.py`，它会先保存目标机器CMCT全量输出，再检查候选。

## 测量约定

- `cases583.json`为机器输入，`cases583.csv`方便查看；`batches.json`保留原始批次与顺序。
  随机种子固定为 `20260914 + crc32(tag)`，并记录输入SHA256。
- 每例30次预热、60×5=300个设备Task样本；计时排除Python和host tiling。
  CPU参考检查全部M行、完整K和16个分散N列；与CMCT比较完整输出。
- 每批的全部输入保持驻留。七例夹测与48例批次的驻留集合不同，尤其M=1曾表现出测试上下文敏感性。
  请保留两种结果，不只取最优单轮，也不要直接混合它们的均值。
- PR全量保存的是候选583例和之后新CMCT583例；重点七例另做三轮夹测。
  DT脚本将每个批次也按CMCT/候选/CMCT夹测，以减少时间漂移。
- 负差值表示候选更快。验收检查576例平均不退化、最差回退<5 µs，以及三主网络均值不回退。
  `summary.json`同时保留逐例、逐轮数据和整体指标。
- 原始JSON保留测量机器绝对路径，仅用于来源追溯；执行代码不使用这些历史路径。

复测后保存 `summary.json`、`jobs.json`、各 `batch_*.json` 和对应日志；profiler目录包含每个Task明细。
所有运行都会保留设备名称、软件版本、输入/输出指纹及实际加载库的SHA256。

## 离线检查已保存的950PR结果

```bash
python3 verify_results.py
```

只需Python标准库，不需要NPU。该命令核对583例及批次覆盖、文件SHA256、压缩Task数量和均值，
并重算576例平均耗时与最差回退。`results_950pr`保留40份原始JSON、相应的无损压缩Task CSV，
以及历史四版本/新CMCT/v4的汇总；未保存大型profiler数据库或临时构建文件。

SDK中32核DT9583的HBM/L2参数与PR不同；代码使用目标compile info，不按固定带宽比例外推PR结果。
CPU平台差异记录位于 `results_950pr/cpu_validation`，不能替代DT实机验收。
