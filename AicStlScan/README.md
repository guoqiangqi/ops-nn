# AicStlScan 电压扫描诊断工程

独立于 SoftmaxAndAll/Conv3D 测试工程, 仅依赖 CANN 包中的 asys 工具与 lptest 调压工具, 用于在不同 aic 电压档位下循环执行 `asys diagnose -r aicore_stl_detect` 并统计 Warn 信息, 定位电压相关的 aicore 异常.

提供两种压测模式(其余流程/参数/日志结构完全一致):

| 脚本 | 模式 | 适用 |
|---|---|---|
| `aic_stl_scan.sh` | 固定轮次(每档 LOOP_COUNT 次) | 各档压测轮数一致 |
| `aic_stl_scan_timed.sh` | **固定时长**(每档 DURATION_SEC 秒) | stl 检测发现 Warn 即停、Warn 轮耗时短于 Pass 轮, 固定时长使各档压测时间一致, Warn 计数按时间归一, 跨档对比更公平 |

固定时长模式的行为细节:
- 时间窗耗尽后**不再起新轮**, 已开始的轮次跑完为止(实际时长 = 窗 + 至多 1 轮溢出, 不硬杀 asys);
- 每档 **do-while 保底**: 至少完整执行一轮(即使单轮耗时超过时间窗), 避免空档;
- 统计表列: `voltage | duration_s | asys_runs | warn_count`, 其中轮数为**实测值**(Warn 多的档轮数多, 轮数差异本身是有价值数据);
- `DURATION_SEC` 建议设为 >= 单轮 Pass 最大耗时(先跑一轮观察再定值).

## 流程

```
调压到 START_VOLT -> 每档(步进 VOLT_STEP, 上界含 MAX_VOLT):
    LOOP_COUNT 次 asys diagnose --output=logpath/v<volt>(累计统计 Warn 行数)
    -> grep -rn AML ${AML_LOG_DIR} 抓取 Warn 信息
    -> rm -rf ${AML_LOG_DIR}/plog
-> 恢复 RESTORE_VOLT -> 输出各档位 Warn 统计表
```

## 用法

```bash
source /path/to/cann/set_env.sh     # asys 从 CANN 包定位
# 按脚本头部常量区修改 TOOL_DIR(lptest 工具目录)等实际路径
cd /path/to/AicStlScan
bash aic_stl_scan.sh                # device 默认 0, 整体循环 1 次
bash aic_stl_scan.sh -d 1           # 指定 device id(asys -d= 与 lptest<device_id>d0/d1 联动)
bash aic_stl_scan.sh --run 3        # 整体流程循环 3 次(各档位 asys 次数与 Warn 计数跨循环累计)
bash aic_stl_scan_timed.sh -d 1     # 固定时长模式(每档 DURATION_SEC 秒), 参数与轮次模式一致
```

双 CANN 环境: `dual_cann_run.sh` 默认调用 `aic_stl_scan.sh`, 若需时长模式, 将其常量区下方 `SCAN_SH` 中的脚本名改为 `aic_stl_scan_timed.sh` 即可.

注意: **asys diagnose 不能在 VM/docker 中执行, 需在物理机环境运行**.

## 常量配置(脚本头部)

| 常量 | 默认值 | 说明 |
|---|---|---|
| `START_VOLT` / `VOLT_STEP` / `MAX_VOLT` | 750 / 10 / 820 | 电压档位(含上界, 共 8 档) |
| `LOOP_COUNT` | 20 | 每档 asys diagnose 执行次数(轮次模式 aic_stl_scan.sh) |
| `DURATION_SEC` | 300 | 每档压测时长秒数(时长模式 aic_stl_scan_timed.sh) |
| `DEVICE_ID` | 0 | device id(可被 -d 覆盖) |
| `RESTORE_VOLT` | 840 | 结束/失败/中断恢复电压 |
| `TOOL_DIR` | /path/to/tool | lptest<device_id>d0/d1 目录(前置存在性检查) |
| `LOG_PATH` | ./logpath | 主 log 与 asys 输出根目录 |
| `AML_LOG_DIR` | /root/ascend/log/debug | AML grep 对象, 其下 plog 每档删除 |
| `WARN_PATTERN` | Warn | asys 输出中 Warn 行匹配模式 |

## 产物

- `logpath/aic_stl_scan_<时间戳>.log`: 主日志(调压信息、每次 asys 完整输出与 Warn 计数、grep 抓取的 AML 信息、流程信息、最终统计表)
- `logpath/v<volt>/`: 各档位 asys 诊断输出目录
