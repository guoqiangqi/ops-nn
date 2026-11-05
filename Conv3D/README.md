# Conv3D 一致性验证用例工程

与 SoftmaxAndAll 同一验证框架的**单接口无加压**版本: 单独调用 `aclnnConvolution`(aclnn 直调), 不叠加背景压力用例, 用于在无干扰条件下对比验证计算结果一致性.

**多 case 支持**: 命令行参数 `-c <case_id>` 选择用例(默认 case 0), 不同 case 的输入/输出 shape、dtype、format 与数据分布由 `src/main.cpp` 中的 `kCaseTable` 配置表定义(当前各 case 均为 NCDHW 五维, 卷积属性保持固定). 比对所有 dtype 均按**位级精度**(按 dtype 字节宽度逐字节比较). 已定义:

| case | 名称 | dtype | 分布 | 与 case0 差异 |
|---|---|---|---|---|
| 0 | case0_fp16_uniform | float16 | 均匀 U(0,1) | 基准 |
| 1 | case1_fp16_gaussian | float16 | 高斯 N(0,1) | 仅分布不同 |
| 2 | case2_bfloat16 | bfloat16 | 高斯 N(0,1) | dtype 改为 bfloat16(其余同 case1) |

dtype 框架支持 float16 / float32 / bfloat16 / hifloat8 四种(CANN 官方 `op::fp16_t` / `op::bfloat16` / `op::HiFloat8` 标准转换), 新增 case 只需在 `kCaseTable` 追加一行配置.

## 功能说明

| 接口 | 所在 stream | 输入 | 输出 |
|---|---|---|---|
| `aclnnConvolution` | streamConv(单流, 无加压) | input (4,64,16,224,224) fp16 NCDHW + weight (128,64,3,3,3) fp16 | (4,128,16,224,224) fp16 NCDHW |

卷积属性(按输入 shape 推导):

| 参数 | 取值 | 说明 |
|---|---|---|
| stride | [1,1,1] | 输入 5 维, 长度 = 5-2 = 3 |
| padding | [1,1,1] | kernel 3 + stride 1 + padding 1 → 输出 D/H/W 与输入一致(16,224,224) |
| dilation | [1,1,1] | |
| transposed | false | |
| groups | 1 | |
| bias | 不使用(nullptr) | |
| cubeMathType | 0 (KEEP_DTYPE) | 保持 fp16 计算 |

执行逻辑(与 SoftmaxAndAll 相同):

1. 循环执行 100 次, 每轮重新走两段式接口(重建 executor), workspace 按需复用;
2. 首轮 dump 结果到 host 作为**基线**;
3. 后续每轮 dump 本轮结果, 在 host 上与基线做**位级比对**(按 uint16 位模式比较);
4. 全部一致输出 `FINAL: PASS`; 任一轮不一致输出 `FINAL: FAIL`, 终端打印前 10 条明细(五维坐标 n/c/d/h/w + hex + 16 位二进制位串), **全部**不一致条目以 CSV 格式(`idx,n,c,d,h,w,baseline_hex,baseline_bits,current_hex,current_bits`)按轮次分段写入运行目录 `err.log`(全 PASS 不生成, 每次启动自动清理残留).

输入数据分布: input 为标准高斯分布 N(0,1), weight 为 [-0.2, 0.2] 均匀分布(固定随机种子, 每次运行逐位一致; 1728 项累加控制在 fp16 安全范围内).

## 环境要求

- Ascend NPU(已在 Ascend950PR + CANN 9.3.0 上验证)
- CANN 路径不硬编码于工程中, 运行前先加载目标 CANN 环境(本机示例):
  ```bash
  source /workspace/chengziyang/Ascend/cann/set_env.sh
  ```

## 编译与运行

```bash
cd /workspace/chengziyang/code/ops-nn/Conv3D
# 方式1(推荐)
source /path/to/cann/set_env.sh && bash run.sh [-d <device_id>] [-c <case_id>]
# 方式2
bash run.sh /path/to/cann [-d <device_id>] [-c <case_id>]
# 也可直接运行可执行文件
./build/conv3d_test [-d <device_id>] [-c <case_id>]
```

device id 选项: `-d <id>` 或 `--device <id>`, 不传默认 0(如 `bash run.sh -d 3` 表示在 3 号卡上执行; 已 source CANN 环境时选项直接透传给可执行文件).

case id 选项: `-c <id>`, 不传默认 case 0; 非法值报错并列出支持的 case 范围. 打屏 INFO 与 FINAL/err.log 均带 `case_id=N(名称)` 标识.

fail-fast 开关: 用例还支持 `--fail-fast`(比对发现首个 FAIL 即停止剩余轮次, FINAL 显示实际执行轮数 N/M), 可经 run.sh 透传使用(如 `bash run.sh --fail-fast -c 1`), 默认关闭; loop_run.sh 找坏核场景默认启用.

`run.sh` 上板运行时完整打屏输出(含 iter 时间戳行)同时落盘到 `run_<时间戳>.log`, 退出码透传用例退出码. iter 行带毫秒级时间戳前缀(格式 `[YYYY-MM-DD HH:MM:SS.mmm]`, 与 SoftmaxAndAll 一致):

```
[INFO] Conv3D consistency case start (no stress)
[INFO] device=0, loop=100, dtype=fp16, format=NCDHW
[2026-10-30 14:44:48.505] iter 000: baseline dumped (first execution result)
[2026-10-30 14:44:48.617] iter 001: PASS
...
 ============================= RESULT =============================
 FINAL: PASS, case_id=0(case0_fp16), 100 iterations executed, 99 compared with baseline, all consistent
```

失败时(示意): `FINAL: FAIL, case_id=..., 37/100 iterations executed (fail-fast), failed iters: 42`(完整跑满则为 `100/100`, 不带 fail-fast 标注), 全部不一致条目在 err.log.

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
cd /workspace/chengziyang/code/ops-nn/Conv3D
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

## 电压顺序扫描(dvfs_run.sh)

按最低电压/步长/档位数计算待测档位(等差数列, 含最低档), 每个**整体循环**内**从低到高逐档递增**调压并执行用例; 整体循环次数由 `--run` 控制(默认 1), 各档位迭代数与失败数跨循环累计:

```
MIN_VOLT=750, VOLT_STEP=30, LEVEL_COUNT=3 -> 档位 750 780 810
RUN n: 750 -> 780 -> 810 (低到高逐档: lptest 调压 -> 执行用例 -> 记录)
结束: 恢复 RESTORE_VOLT, 每个 RUN 有当轮小结, 最终输出跨 run 累计统计表
```

用法(先按脚本头部常量区修改 `CASE_DIR`/`TOOL_DIR` 等实际路径, 再设置 CANN 环境变量):

```bash
source /path/to/cann/set_env.sh
cd /path/to/Conv3Dcase
bash dvfs_run.sh                          # 前台执行(case 默认 0, device 默认 0, 单轮)
bash dvfs_run.sh -d 0 -c 1 --run 3       # 指定 device/case/整体循环次数
nohup bash dvfs_run.sh -d 0 --run 3 > dvfs_console.log 2>&1 &   # 后台执行
```

case 选择: 命令行选项 `-c <case_id>`(默认 0), 透传给 run.sh; 打屏与 dvfs.log 均带 case 标识; 非法格式在脚本入口拦截, 超范围编号由用例首轮报错体现(WARN + 无 RESULT).

device 选择: 命令行选项 `-d <device_id>`(默认 0), 透传给 run.sh; 调压工具按 device_id 动态命名(`lptest<device_id>d0` / `lptest<device_id>d1`), 执行前检查二者是否存在于 `TOOL_DIR` 且可执行, 缺失则报错并列出现存工具后退出.

整体循环: `--run <count>`(默认 1, 正整数校验), 每个循环完整从低到高扫描一遍, 各档位累计统计随循环叠加(轮数列 = 执行次数 = run 数).

行为说明:

- 每轮调压执行两个命令(参数一致): `./lptest1d0 ${LPTEST_FIXED_ARGS} <volt>` && `./lptest1d1 ${LPTEST_FIXED_ARGS} <volt>`;
- 单次测试迭代数由 `src/main.cpp` 的 `kLoopCount` 控制(自行修改控制单次时长);
- 每次运行创建独立日志目录 `dvfs_log_<时间戳>/`, 其中 `dvfs.log` 记录每轮 RESULT(带轮次与电压标注)与结束统计表, FAIL 轮的不一致条目备份为 `err.round.N.log`;
- 结束统计表: 各档位的选中轮数 / 总迭代次数 / 失败迭代次数(从每轮 RESULT 解析 `N iterations executed` 与 `failed iters` 列表按档位累加)及总计行;
- 某轮 FAIL 不中止流程; 调压失败则恢复 `RESTORE_VOLT` 并跳过该轮(单独计数 set-voltage skipped); 脚本中断(EXIT trap)自动恢复 `RESTORE_VOLT`;
- `RANDOM_SEED` 默认 0(每次序列不同), 设为 >0 可复现轮次序列;
- 固定其它域(如 aic)电压仅扫描目标域(如 bus)时: 外部手动固定 aic 电压, 将 `LPTEST_FIXED_ARGS` 改为 `dvfsbus 0 0 1650` 即可(注意结束时脚本只恢复扫描域的电压).

## 头文件说明

`inc/aclnn_convolution.h` 拷贝自本仓库 `conv/convolution_forward/op_host/op_api/aclnn_convolution.h`(仅接口声明),
使工程自包含、可单独下载到任意位置执行; 算子实现链接 CANN 安装包 `libopapi.so` 中的 `aclnnConvolution` 符号,
若仓库源码更新该头文件, 需同步更新本工程拷贝.

## 关键参数

`src/main.cpp` 顶部集中定义, 修改后重新编译即可: `kLoopCount`(100)/`kMaxDiffPrint`(10)/`kErrLogPath`(err.log)/输入输出 shape/卷积属性(stride/padding/dilation/groups 等).

## 迁移与可移植性

与 SoftmaxAndAll 相同: CANN 路径仅从环境变量获取、build 缓存不一致自动清理重编、DT_RPATH + libopapi 归属自检防多版本 CANN 环境串扰、fp16 转换使用 CANN 官方 `op::fp16_t`. 唯一额外注意: 本工程 `inc/` 已内置算子头文件拷贝, 单独下载目录即可执行, 不依赖 ops-nn 仓库其他内容.
