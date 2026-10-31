# SoftmaxAndAll 压力测试用例工程

## 功能说明

在 NPU 上以 **aclnn 直调**方式双 stream 并发执行两个接口, 循环 100 次:

| 接口 | 所在 stream | 角色 | 输入 | 输出 |
|---|---|---|---|---|
| `aclnnSoftmax` | streamSoftmax | 关注对象, 结果参与比对 | (9216, 13312) fp16 | (9216, 13312) fp16 |
| `aclnnAll` | streamAll | 背景加压用例, 结果不关注 | (9216, 13312) fp16 | (1, 13312) bool |

执行逻辑:

1. 首轮执行结束后 dump `aclnnSoftmax` 结果到 host 作为**基线**;
2. 后续每轮执行结束后 dump 该轮 `aclnnSoftmax` 结果, 在 host 上与基线做**位级比对**(按 uint16 位模式比较);
3. 全部一致输出 `FINAL: PASS`; 任一轮不一致输出 `FINAL: FAIL`, 并打印不一致元素的线性索引、(row, col)、基线值与当前值(hex + 数值, 默认最多 10 条).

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
source /path/to/cann/set_env.sh && bash run.sh [-d <device_id>]
# 方式2: 将 CANN 安装路径作为参数传入, 脚本自动 source 其下的 set_env.sh
bash run.sh /path/to/cann [-d <device_id>]
# 也可直接运行可执行文件
./build/softmax_and_all [-d <device_id>]
```

device id 选项: `-d <id>` 或 `--device <id>`, 不传默认 0(如 `bash run.sh -d 3` 表示在 3 号卡上执行; 已 source CANN 环境时选项直接透传给可执行文件).

`run.sh` 会自动完成: 检测 CANN 环境(缺失则报错提示) → cmake 编译 → 链接库归属自检(实际加载的 `libopapi.so` 必须来自编译所用 CANN) → 上板运行.

## 关键参数

`src/main.cpp` 顶部集中定义, 修改后重新编译即可:

| 宏/常量 | 默认值 | 说明 |
|---|---|---|
| `SOFTMAX_DIM` | `-1` | aclnnSoftmax 的 dim 参数(最后一维) |
| `kLoopCount` | `100` | 循环执行次数 |
| `kRows` / `kCols` | `9216` / `13312` | 输入 shape |
| `kMaxDiffPrint` | `10` | FAIL 时终端最多打印的不一致条目数(全部条目仍会写入 err.log) |
| `kErrLogPath` | `err.log` | 全部不一致条目的落盘文件(相对运行目录) |

## 输出示例

```
[INFO] SoftmaxAndAll stress case start
[INFO] device=0, loop=100, softmax dim=-1, shape=(9216,13312), dtype=fp16, elems=122683392 (233.69 MB per tensor)
iter 000: baseline dumped (first execution result)
iter 001: PASS
...
iter 099: PASS
 ============================= RESULT =============================
 FINAL: PASS, 100 iterations executed, 99 compared with baseline, all consistent
```

失败时(示意):

```
iter 042: FAIL, inconsistent element count = 3
  diff[0]: idx=12345678 (row=928, col=2790): baseline=0x3C00(0b0011110000000000) current=0x3C01(0b0011110000000001)
  ...
  all 3 inconsistent elements written to err.log
 FINAL: FAIL, 100 iterations executed, failed iters: 42
 FINAL: all inconsistent elements of failed iters are listed in err.log
```

同时将**所有**不一致条目(CSV 格式: `idx,row,col,baseline_hex,baseline_bits,current_hex,current_bits`, 按轮次分段, 含每轮 diff 总数)写入运行目录下的 `err.log`; 全 PASS 时不生成该文件, 程序每次启动自动清理上次残留.

不一致值以 16 位二进制位串直接呈现(不做数值转换), 位翻转位置一目了然.

进程退出码: `0` = PASS, `1` = FAIL.

## 逐核屏蔽验证(loop_run.sh)

与 Conv3D 工程同款脚本: 按 `全核执行 -> 屏蔽 core 0 -> 执行 -> 开上一核+关下一核连续切换 -> ... -> 开 core 35 结束` 流程逐个屏蔽 ai core 执行用例(msnpureport 命令, 核列表默认 0..35), 用于定位问题核. 所有日志记录在 `loop_run_<时间戳>.log`, 结束汇总每个配置的 FINAL 结果(PASS/FAIL/SKIP 清单), FAIL 轮的 err.log 备份为 `err_core-<N>.log`. 用法与行为细节参见脚本头部注释, 与 Conv3D/loop_run.sh 一致.

## 电压随机扫描(dvfs_run.sh)

与 Conv3D 工程同款脚本: 按最低电压/步长/档位数计算待测档位, 每轮独立随机抽取一档调压(lptest1d0/1d1)后执行用例, 将各档位分散到不同时间段. 每次运行创建独立日志目录 `dvfs_log_<时间戳>/`(存放 dvfs.log 与 err.round.N.log 备份), 结束输出各档位选中轮数/总迭代数/失败迭代数统计表. 用法与行为细节参见脚本头部注释, 与 Conv3D/dvfs_run.sh 一致.

## 迁移与可移植性

迁移到新机器/新 CANN 版本后, 直接 `source /path/to/cann/set_env.sh && bash run.sh` 即可一键执行, 工程内无任何 CANN 路径硬编码. 已内置的迁移处理:

- **CANN 路径**: 仅从 `ASCEND_TOOLKIT_HOME`(source set_env.sh 后自动设置)或 `-DCANN_HOME=` 获取;
- **build 缓存**: 若 build 目录中缓存的 CANN_HOME 与当前环境不一致(如整目录拷贝迁移), `run.sh` 自动清理重编, 避免旧 rpath/链接残留;
- **库归属自检**: 运行前用 realpath 规范化比对实际加载的 `libopapi.so` 与编译所用 CANN 一致, 防多版本 CANN 环境串扰(链接选项 `--disable-new-dtags` 生成旧式 DT_RPATH, 优先级高于 `LD_LIBRARY_PATH`);
- **编译器**: fp16 转换使用 CANN 官方标准类型 `op::fp16_t`(`aclnn/opdev/fp16_t.h`, 实现位于 libnnopbase.so), 不依赖编译器 `_Float16` 扩展; 要求 GCC 7+ (C++17) 与 cmake 3.16+, 无其他特殊依赖;
- **设备号**: 固定使用 device 0, 如需更换修改 `src/main.cpp` 中 `kDeviceId`;
- **跨平台说明**: `aclnnAll` 的 fp16 输入在 910B/910_93/950PR(DAV_3510) 上直通归约; 其他平台自动经 Cast 转 BOOL 后归约(功能等价, 仅性能路径不同).

## 备注

- `aclnnAll` 在 CANN 9.3.0 + Ascend950PR(DAV_3510) 上支持 float16 输入(op_api 层 fp16 直通 ReduceAll, arch35 tiling 有 `ReduceAllDagFloat<half>` 分支);
- 本机默认 shell 环境存在旧版本 CANN(cann-9.0.0-beta.2) 的环境变量, 直接运行可能加载错误版本的 `libopapi.so` 导致 aclnnAll fp16 调用失败(错误码 561103), 必须先 source 目标 CANN 的 `set_env.sh` 再运行;
- 工程做了三重防环境串扰保护: ① CANN 路径仅从 `ASCEND_TOOLKIT_HOME`/`-DCANN_HOME` 获取; ② 链接选项 `--disable-new-dtags` 生成旧式 DT_RPATH(优先级高于 `LD_LIBRARY_PATH`), 强制运行时加载编译时所用 CANN 的库; ③ `run.sh` 运行前自检实际加载的 `libopapi.so` 归属, 不符则中止;
- 每轮循环重新走两段式接口(重建 executor), workspace 按需复用, 更贴近真实调用压力.
