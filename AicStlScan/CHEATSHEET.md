# 压测脚本速查手册

各工程脚本常用命令速查. dvfs 与 stl 压测通常挂后台执行, 相关命令均给出后台形式.

## 0. 通用约定

```bash
# 环境前置(每个新终端窗口都要先做, 否则脚本环境自检报错退出):
source /path/to/cann/set_env.sh

# 后台挂起标准形式(nohup + 输出重定向):
nohup bash <脚本> [参数] > <console日志> 2>&1 &

# 看进度:
tail -f <console日志>          # Ctrl+C 只退出 tail, 不影响任务

# 通用参数(几乎所有脚本支持):
#   -d <device_id>     device 号(默认 0; 联动 lptest<device_id>d0/d1 命名与 asys -d=)
#   -c <case_id>       用例编号(默认 0; 仅 SoftmaxAndAll/Conv3D 两工程)
#   --run <count>      整体循环次数(默认 1; dvfs/stl 扫描类脚本)
#   --core-list "<id...>"  指定候选核列表(仅 loop_run)
```

---

## 1. run.sh —— 用例单跑(SoftmaxAndAll / Conv3D)

```bash
cd /path/to/Conv3Dcase && source /path/to/cann/set_env.sh
bash run.sh -d 1 -c 0                 # 前台跑一次完整用例(编译+执行+比对)
bash run.sh -d 1 -c 0 --fail-fast     # 发现首个 FAIL 即停(可选)
```

- **用途**: 单次一致性验证; 也是 loop/dvfs 每轮测试的底层入口
- **产物**: `run_<时间戳>.log`(完整打屏落盘); FAIL 时 `err.log`(全部不一致条目)
- **退出码**: 0=PASS, 1=FAIL

## 2. loop_run.sh —— 逐核屏蔽定位坏核(SoftmaxAndAll / Conv3D)

```bash
cd /path/to/Conv3Dcase && source /path/to/cann/set_env.sh
nohup bash loop_run.sh -d 1 -c 0 > loop_console.log 2>&1 &
# 小规模验证/指定候选核:
bash loop_run.sh -d 0 --core-list "0 2 5"
```

- **用途**: 逐个屏蔽 ai core 定位 weak 核. 多轮自动收敛: 每轮收集"屏蔽后不复现"的核作下一轮候选, 收敛到 1 个输出 `BAD CORE LOCKED`, 上限 `MAX_LOOP_NUM`(默认 4) 轮
- **常量区**: `MAX_LOOP_NUM`(收敛轮数上限)、`FAIL_FAST`(默认开, 发现 FAIL 即停该核剩余轮次)、`CASE_TIMEOUT`(每核超时, 默认 1800s)
- **产物**: `loop_run_<时间戳>.log`(全部轮次记录+SUMMARY); FAIL 核明细 `err_core-<N>.log`
- **注意**: 容器内需 `MSN_EXTRA_ARGS="--docker" bash loop_run.sh ...`(物理机不需要)

## 3. dvfs_run.sh —— 电压顺序扫描(SoftmaxAndAll / Conv3D)【常挂后台】

```bash
# 常量区先改: CASE_DIR / TOOL_DIR / MIN_VOLT / VOLT_STEP / LEVEL_COUNT / RESTORE_VOLT
# 档位数 LEVEL_COUNT = (最高电压 - MIN_VOLT) / VOLT_STEP + 1
cd /path/to/Conv3Dcase && source /path/to/cann/set_env.sh
nohup bash dvfs_run.sh -d 1 -c 0 --run 3 > dvfs_console.log 2>&1 &

# 看进度(执行期间 console 静默属正常, 看底层逐行日志):
tail -f $(ls -t CASE_DIR/run_*.log 2>/dev/null | head -1)    # iter 逐行推进
pgrep -f dvfs_run.sh                                          # 进程存活确认
```

- **用途**: 电压从低到高逐档递增调压执行用例, `--run N` 整体循环 N 遍(各档计数跨循环累计)
- **执行期间 console 卡在某档不动是正常的**(输出被捕获, 单档 100 轮约 1.5~2 分钟)
- **产物**(全部集中在 `dvfs_log_<时间戳>/`):
  - `dvfs.log`: 每档 RESULT 记录 + 每 RUN 小结 + 最终累计表(哪档 FAIL/失败迭代数)
  - `run.run<N>.v<volt>.log`: 各档完整控制台日志
  - `err.run<N>.v<volt>.log`: FAIL 档的全部不一致条目(error 点明细)
- **终止**: `pkill -f dvfs_run.sh` 先停调度(EXIT trap 自动恢复电压), 再 `pkill -f conv3d_test`(或 softmax_and_all); 勿用 `kill -9`(电压停在当前档)

## 4. aic_stl_scan.sh / aic_stl_scan_timed.sh —— stl 电压扫描压测【常挂后台】

```bash
# 常量区先改: TOOL_DIR / START_VOLT / VOLT_STEP / MAX_VOLT 等
cd /path/to/AicStlScan && source /path/to/cann/set_env.sh
# 轮次模式(每档固定 LOOP_COUNT 次):
nohup bash aic_stl_scan.sh -d 1 --run 2 > stl_console.log 2>&1 &
# 时长模式(每档固定 DURATION_SEC 秒, Warn 计数按时间归一, 推荐):
nohup bash aic_stl_scan_timed.sh -d 1 --run 2 > stl_console.log 2>&1 &

tail -f stl_console.log        # 看 "asys diagnose run N (elapsed Xs / window Ys)" 推进
```

- **用途**: 各电压档循环执行 `asys diagnose -r aicore_stl_detect` 统计 Warn(每档后 grep AML 并删 plog)
- **时长模式核心参数**: `DURATION_SEC`(每档压测秒数, 建议 >= 单轮 Pass 最大耗时; 每档至少完整 1 轮); 每档累计压测时长 = DURATION_SEC × run 次数
- **产物**: `logpath/aic_stl_scan_<时间戳>.log`(主日志: 调压/诊断输出/AML/各级统计) + `logpath/v<volt>/`(asys 诊断输出)
- **注意**: asys 不能在 docker/VM 执行(仅物理机); 进程列表中的 python3 即 asys(诊断期间占卡属正常)
- **终止**: `pkill -f aic_stl_scan`(EXIT trap 恢复电压); 保底 `lptest<id>d0/d1 dvfsaic 0 0 1650 <RESTORE_VOLT>`

## 5. dual_cann_run.sh —— 双 CANN 环境各跑一遍 stl(AicStlScan)

```bash
# 常量区先改: CANN1_HOME / CANN2_HOME / RUN_DIR1 / RUN_DIR2
cd /path/to/AicStlScan
nohup bash dual_cann_run.sh -d 1 --run 2 > dual_console.log 2>&1 &
```

- **用途**: 两个子 shell 分别 source 各自 CANN 环境后执行同一份扫描脚本(环境隔离互不污染), 产物分别落在 RUN_DIR1/RUN_DIR2
- 默认调用 `aic_stl_scan.sh`, 需时长模式改脚本内 `SCAN_SH` 为 `aic_stl_scan_timed.sh`
- 第一遍失败不中止第二遍(便于对比), 双成功才返回 0

## 6. fix_err_coord.py —— 旧 err 日志坐标修正(临时工具, 用后删除)

```bash
cd /path/to/CASE_DIR/dvfs_log_<时间戳>
python3 fix_err_coord.py                 # 批量修正当前目录全部 err*.log(输出 *_fixed.log)
```

- **用途**: 修正 Conv3D 旧版坐标 bug 的历史 err 日志(以 idx 列为基准重算 n/c/d/h/w, 附交叉校验; 排除 _fixed 幂等)
- `d0c3f6900` 修复合入后新跑的日志坐标已正确, 本工具仅用于翻旧账

---

## 附: 参数与产物速查表

| 脚本 | 参数 | 关键产物 |
|---|---|---|
| run.sh | `-d` `-c` `--fail-fast` | `run_<ts>.log`, `err.log` |
| loop_run.sh | `-d` `-c` `--core-list` | `loop_run_<ts>.log`, `err_core-<N>.log` |
| dvfs_run.sh | `-d` `-c` `--run` | `dvfs_log_<ts>/`(dvfs.log + run/err 备份) |
| aic_stl_scan[_timed].sh | `-d` `--run` | `logpath/`(主日志 + v<volt>/) |
| dual_cann_run.sh | 透传参数至扫描脚本 | RUN_DIR1/2 各自 logpath |

| 常量(脚本头部) | 默认 | 说明 |
|---|---|---|
| `MIN_VOLT/VOLT_STEP/LEVEL_COUNT`(dvfs) | 750/30/6 | 档位 = MIN + i*STEP, 共 LEVEL_COUNT 档 |
| `START_VOLT/VOLT_STEP/MAX_VOLT`(stl) | 750/10/820 | 含上界 |
| `DURATION_SEC`(stl timed) | 300 | 每档压测时长 |
| `LOOP_COUNT`(stl 轮次 / 用例) | 20 / 100 | 每档次数 / 用例迭代数 |
| `MAX_LOOP_NUM` `FAIL_FAST`(loop) | 4 / 开 | 收敛上限 / 快速失败 |
| `RESTORE_VOLT` | 840 | 结束/中断恢复电压 |
| `CASE_TIMEOUT`(loop) | 1800s | 每核测试超时 |
