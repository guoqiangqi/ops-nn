# SoftmaxAndAll 压力测试用例工程

**多 case 支持**: 命令行参数 `-c <case_id>` 选择用例(默认 case 0), 不同 case 的 shape、dtype 与数据分布由 `src/main.cpp` 中的 `kCaseTable` 配置表定义(含 `pattern` 分布模式与一组分布参数). 比对所有 dtype 均按**位级精度**(按 dtype 字节宽度逐字节比较). 已定义:

| case | 名称 | dtype | 分布 | 与 case0 差异 |
|---|---|---|---|---|
| 0 | case0_fp16_uniform | float16 | 均匀 U(-10,10) | 基准 |
| 1 | case1_fp16_gaussian | float16 | 高斯 N(0,1) | 仅数据分布不同, dtype/shape 完全相同 |

dtype 框架支持 float16 / float32 / bfloat16 / hifloat8 四种, 但 **aclnnAll 不支持 hifloat8 输入**(其 dtype 校验列表无此类型), 配置 case 时须保证 dtype 兼容; 新增 case 只需在 `kCaseTable` 追加一行配置.

## 功能说明

在 NPU 上以 **aclnn 直调**方式双 stream 并发执行两个接口, 循环 100 次:

| 接口 | 所在 stream | 角色 | 输入 | 输出 |
|---|---|---|---|---|
| `aclnnSoftmax` | streamSoftmax | 关注对象, 结果参与比对 | (9216, 13312) fp16 | (9216, 13312) fp16 |
| `aclnnAll` | streamAll | 背景加压用例, 结果不关注 | (9216, 13312) fp16 | (1, 13312) bool |

执行逻辑:

1. 首轮执行结束后 dump `aclnnSoftmax` 结果到 host 作为**基线**;
2. 后续每轮执行结束后 dump 该轮 `aclnnSoftmax` 结果, 在 host 上与基线做**位级比对**(按 uint16 位模式比较);
3. 全部一致输出 `FINAL: PASS`; 任一轮不一致输出 `FINAL: FAIL`, 并打印不一致元素的线性索引、(row, col)、基线值与当前值(hex + 16 位二进制位串, 默认最多 10 条).

## 环境要求

- Ascend NPU(已在 Ascend950PR + CANN 9.3.0 上验证)
- CANN 路径**不硬编码**于工程中, 运行前先加载目标 CANN 环境(本机示例):
  ```bash
  source /workspace/chengziyang/Ascend/cann/set_env.sh
  ```
  加载后工程从环境变量 `ASCEND_TOOLKIT_HOME` 获取 CANN 路径, 换机器/换 CANN 版本无需改动任何文件.

## 编译与运行

```bash
cd /workspace/chengziyang/code/ops-nn/SoftmaxAndAll
# 方式1(推荐): 先 source 目标 CANN 环境, 再运行
source /path/to/cann/set_env.sh && bash run.sh [-d <device_id>] [-c <case_id>]
# 方式2: 将 CANN 安装路径作为参数传入, 脚本自动 source 其下的 set_env.sh
bash run.sh /path/to/cann [-d <device_id>] [-c <case_id>]
# 也可直接运行可执行文件
./build/softmax_and_all [-d <device_id>] [-c <case_id>]
```

case id 选项: `-c <id>`, 不传默认 case 0; 非法值报错并列出支持的 case 范围; 打屏 INFO 与 FINAL/err.log 均带 `case_id=N(名称)` 标识.

fail-fast 开关: 用例还支持 `--fail-fast`(比对发现首个 FAIL 即停止剩余轮次, FINAL 显示实际执行轮数 N/M), 可经 run.sh 透传使用(如 `bash run.sh --fail-fast -c 1`), 默认关闭; loop_run.sh 找坏核场景默认启用.

device id 选项: `-d <id>` 或 `--device <id>`, 不传默认 0(如 `bash run.sh -d 3` 表示在 3 号卡上执行; 已 source CANN 环境时选项直接透传给可执行文件).

`run.sh` 会自动完成: 检测 CANN 环境(缺失则报错提示) → cmake 编译 → 链接库归属自检(实际加载的 `libopapi.so` 必须来自编译所用 CANN) → 上板运行(完整打屏输出同时落盘到 `run_<时间戳>.log`, 退出码透传用例退出码).

## 关键参数

`src/main.cpp` 顶部集中定义, 修改后重新编译即可:

| 宏/常量 | 默认值 | 说明 |
|---|---|---|
| `SOFTMAX_DIM` | `-1` | aclnnSoftmax 的 dim 参数(最后一维) |
| `kLoopCount` | `100` | 循环执行次数 |
| `kCaseTable` | 见代码 | case 配置表(名称/dtype/pattern/分布参数/shape), 用例选择用 `-c` 参数 |
| `kMaxDiffPrint` | `10` | FAIL 时终端最多打印的不一致条目数(全部条目仍会写入 err.log) |
| `kErrLogPath` | `err.log` | 全部不一致条目的落盘文件(相对运行目录) |

## 输出示例

```
[INFO] SoftmaxAndAll stress case start
[INFO] device=0, loop=100, softmax dim=-1, shape=(9216,13312), dtype=fp16, elems=122683392 (233.69 MB per tensor)
[2026-10-30 14:44:48.123] iter 000: baseline dumped (first execution result)
[2026-10-30 14:44:48.150] iter 001: PASS
...
[2026-10-30 14:44:51.032] iter 099: PASS
 ============================= RESULT =============================
 FINAL: PASS, 100 iterations executed, 99 compared with baseline, all consistent
```

失败时(示意):

```
[2026-10-30 14:45:02.664] iter 042: FAIL, inconsistent element count = 3
  diff[0]: idx=12345678 (row=928, col=2790): baseline=0x3C00(0b0011110000000000) current=0x3C01(0b0011110000000001)
  ...
  all 3 inconsistent elements written to err.log
 FINAL: FAIL, case_id=0(case0_fp16_uniform), 100/100 iterations executed, failed iters: 42
 FINAL: all inconsistent elements of failed iters are listed in err.log
```

若以 `--fail-fast` 运行(比对发现首个 FAIL 即停止剩余轮次), FAIL 行显示实际执行轮数: `FINAL: FAIL, case_id=..., 37/100 iterations executed (fail-fast), failed iters: 42`.

iter 行带毫秒级时间戳前缀(格式 `[YYYY-MM-DD HH:MM:SS.mmm]`), 便于与电压/功耗采样日志按时间轴对齐.

同时将**所有**不一致条目(CSV 格式: `idx,row,col,baseline_hex,baseline_bits,current_hex,current_bits`, 按轮次分段, 含每轮 diff 总数)写入运行目录下的 `err.log`; 全 PASS 时不生成该文件, 程序每次启动自动清理上次残留.

不一致值以 16 位二进制位串直接呈现(不做数值转换), 位翻转位置一目了然.

进程退出码: `0` = PASS, `1` = FAIL.

## 逐核屏蔽验证(loop_run.sh)

按以下流程逐个屏蔽 ai core 执行用例, 用于定位问题核:

```
全核执行 -> 屏蔽 core 0 -> 执行 -> 开 core 0 + 关 core 1 -> 执行 -> ... -> 开 core 34 + 关 core 35 -> 执行 -> 开 core 35 -> 结束
```

核屏蔽/恢复命令(`--aic_switch 0`=屏蔽, `1`=打开):

```bash
msnpureport config --set -d 1 --aic_switch 0 --coreid=0   # 屏蔽 device 1 的 core 0
msnpureport config --set -d 1 --aic_switch 1 --coreid=0   # 打开 device 1 的 core 0
```

用法(目标环境, 先设置 CANN 环境变量):

```bash
source /path/to/cann/set_env.sh
cd /workspace/chengziyang/code/ops-nn/SoftmaxAndAll
bash loop_run.sh                            # device id 默认 0, 核列表默认 0..35, case 默认 0
bash loop_run.sh -d 0                      # 指定 device id(msnpureport 与用例共用)
bash loop_run.sh -c 1                      # 指定用例编号(透传给可执行文件)
bash loop_run.sh --core-list "0 2 5"       # 指定第一轮候选核列表(默认全核 0..CORE_MAX)
```

行为说明:

- 所有日志(含每轮用例输出与 err.log 全部不一致条目)统一记录在 `loop_run_<时间戳>.log`; 每轮 err.log 另存为 `err_core-<N>.log`;
- 结束时汇总每个配置的 FINAL 结果, 并列出屏蔽哪些核时 PASS / FAIL / SKIP;
- 某轮 FAIL 不中止流程(正是待捕获的现象); 某核屏蔽失败(如 pg down 核不支持屏蔽)记 SKIP 并继续; 恢复失败或环境异常才中止;
- 脚本中断(EXIT trap)自动恢复当前被屏蔽的核; 每轮用例有超时保护(`CASE_TIMEOUT`, 默认 1800s);
- 完整流程 = 1 次全核 + 36 次屏蔽测试, 建议在 tmux/nohup 下执行;
- 容器内执行时需 `MSN_EXTRA_ARGS="--docker" bash loop_run.sh`(msnpureport 要求, 物理机不需要);
- 本地小规模验证可用 `CORE_LIST="0 1" bash loop_run.sh` 或 `--core-list` 覆盖核列表;
- **多轮自动收敛**(定位 weak 核场景): 每轮结束收集"屏蔽后不复现(PASS)"的核作为下一轮候选, 自动迭代,
  候选收敛到 1 个核时输出 `BAD CORE LOCKED`, 最多迭代 `MAX_LOOP_NUM`(常量, 默认 4)轮防止死循环,
  未收敛时报告剩余候选; SKIP 核(屏蔽失败)不进入候选;
- **fail-fast**(常量 `FAIL_FAST`, 默认开): 每核测试发现首个 FAIL 即停止该核剩余轮次(向用例传 `--fail-fast`),
  复现核快速排除, 不复现核跑满全程确认.

## 电压随机扫描(dvfs_run.sh)

按最低电压/步长/档位数计算待测档位(等差数列, 含最低档), 每轮从档位集合中**独立随机抽取**一个电压, 调压后执行用例, 将各档位分散到不同时间段, 避免同一档位集中在某段时间测试:

```
MIN_VOLT=780, VOLT_STEP=30, LEVEL_COUNT=5 -> 档位 780 810 840 870 900
随机轮 x TEST_COUNT: 抽档 -> lptest1d0/1d1 调压 -> 执行用例 -> 记录 -> 下一轮
结束: 恢复 RESTORE_VOLT, 输出各档位统计表
```

用法(先按脚本头部常量区修改 `CASE_DIR`/`TOOL_DIR` 等实际路径, 再设置 CANN 环境变量):

```bash
source /path/to/cann/set_env.sh
cd /workspace/chengziyang/code/ops-nn/SoftmaxAndAll
bash dvfs_run.sh                     # 前台执行(case 默认 0, device 默认 0)
bash dvfs_run.sh -d 0 -c 1          # 指定 device id 与用例编号
nohup bash dvfs_run.sh -d 0 -c 1 > dvfs_console.log 2>&1 &   # 后台执行(总轮数多时建议)
```

行为说明:

- 每轮调压执行两个命令(参数一致): `./lptest1d0 ${LPTEST_FIXED_ARGS} <volt>` && `./lptest1d1 ${LPTEST_FIXED_ARGS} <volt>`;
- 单次测试迭代数由 `src/main.cpp` 的 `kLoopCount` 控制(自行修改控制单次时长);
- 每次运行创建独立日志目录 `dvfs_log_<时间戳>/`, 其中 `dvfs.log` 记录每轮 RESULT(带轮次与电压标注)与结束统计表, FAIL 轮的不一致条目备份为 `err.round.N.log`;
- 结束统计表: 各档位的选中轮数 / 总迭代次数 / 失败迭代次数(从每轮 RESULT 解析 `N iterations executed` 与 `failed iters` 列表按档位累加)及总计行;
- 某轮 FAIL 不中止流程; 调压失败则恢复 `RESTORE_VOLT` 并跳过该轮(单独计数 set-voltage skipped); 脚本中断(EXIT trap)自动恢复 `RESTORE_VOLT`;
- `RANDOM_SEED` 默认 0(每次序列不同), 设为 >0 可复现轮次序列;
- 固定其它域(如 aic)电压仅扫描目标域(如 bus)时: 外部手动固定 aic 电压, 将 `LPTEST_FIXED_ARGS` 改为 `dvfsbus 0 0 1650` 即可(注意结束时脚本只恢复扫描域的电压).

## 迁移与可移植性

迁移到新机器/新 CANN 版本后, 直接 `source /path/to/cann/set_env.sh && bash run.sh` 即可一键执行, 工程内无任何 CANN 路径硬编码. 已内置的迁移处理:

- **CANN 路径**: 仅从 `ASCEND_TOOLKIT_HOME`(source set_env.sh 后自动设置)或 `-DCANN_HOME=` 获取;
- **build 缓存**: 若 build 目录中缓存的 CANN_HOME 与当前环境不一致(如整目录拷贝迁移), `run.sh` 自动清理重编, 避免旧 rpath/链接残留;
- **库归属自检**: 运行前用 realpath 规范化比对实际加载的 `libopapi.so` 与编译所用 CANN 一致, 防多版本 CANN 环境串扰(链接选项 `--disable-new-dtags` 生成旧式 DT_RPATH, 优先级高于 `LD_LIBRARY_PATH`);
- **编译器**: fp16 转换使用 CANN 官方标准类型 `op::fp16_t`(`aclnn/opdev/fp16_t.h`, 实现位于 libnnopbase.so), 不依赖编译器 `_Float16` 扩展; 要求 GCC 7+ (C++17) 与 cmake 3.16+, 无其他特殊依赖;
- **设备号**: 通过 `-d <id>` / `--device <id>` 命令行选项指定, 不传默认 0(run.sh 与可执行文件均支持, 选项透传给用例);
- **跨平台说明**: `aclnnAll` 的 fp16 输入在 910B/910_93/950PR(DAV_3510) 上直通归约; 其他平台自动经 Cast 转 BOOL 后归约(功能等价, 仅性能路径不同).

## 备注

- `aclnnAll` 在 CANN 9.3.0 + Ascend950PR(DAV_3510) 上支持 float16 输入(op_api 层 fp16 直通 ReduceAll, arch35 tiling 有 `ReduceAllDagFloat<half>` 分支);
- 本机默认 shell 环境存在旧版本 CANN(cann-9.0.0-beta.2) 的环境变量, 直接运行可能加载错误版本的 `libopapi.so` 导致 aclnnAll fp16 调用失败(错误码 561103), 必须先 source 目标 CANN 的 `set_env.sh` 再运行;
- 工程做了三重防环境串扰保护: ① CANN 路径仅从 `ASCEND_TOOLKIT_HOME`/`-DCANN_HOME` 获取; ② 链接选项 `--disable-new-dtags` 生成旧式 DT_RPATH(优先级高于 `LD_LIBRARY_PATH`), 强制运行时加载编译时所用 CANN 的库; ③ `run.sh` 运行前自检实际加载的 `libopapi.so` 归属, 不符则中止;
- 每轮循环重新走两段式接口(重建 executor), workspace 按需复用, 更贴近真实调用压力.
