# Conv3D 一致性验证用例工程

与 SoftmaxAndAll 同一验证框架的**单接口无加压**版本: 单独调用 `aclnnConvolution`(aclnn 直调), 不叠加背景压力用例, 用于在无干扰条件下对比验证计算结果一致性.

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
source /path/to/cann/set_env.sh && bash run.sh [-d <device_id>]
# 方式2
bash run.sh /path/to/cann [-d <device_id>]
# 也可直接运行可执行文件
./build/conv3d_test [-d <device_id>]
```

device id 选项: `-d <id>` 或 `--device <id>`, 不传默认 0(如 `bash run.sh -d 3` 表示在 3 号卡上执行; 已 source CANN 环境时选项直接透传给可执行文件).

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
bash loop_run.sh            # device id 默认 1, 核列表默认 0..35
bash loop_run.sh -d 0      # 指定 device id(msnpureport 与用例共用)
```

行为说明:

- 所有日志(含每轮用例输出与 err.log 全部不一致条目)统一记录在 `loop_run_<时间戳>.log`; 每轮 err.log 另存为 `err_core-<N>.log`;
- 结束时汇总每个配置的 FINAL 结果, 并列出屏蔽哪些核时 PASS / FAIL / SKIP;
- 某轮 FAIL 不中止流程(正是待捕获的现象); 某核屏蔽失败(如 pg down 核不支持屏蔽)记 SKIP 并继续; 恢复失败或环境异常才中止;
- 脚本中断(EXIT trap)自动恢复当前被屏蔽的核; 每轮用例有超时保护(`CASE_TIMEOUT`, 默认 1800s);
- 完整流程 = 1 次全核 + 36 次屏蔽测试, 建议在 tmux/nohup 下执行;
- 容器内执行时需 `MSN_EXTRA_ARGS="--docker" bash loop_run.sh`(msnpureport 要求, 物理机不需要);
- 本地小规模验证可用 `CORE_LIST="0 1" bash loop_run.sh` 覆盖核列表.

## 头文件说明

`inc/aclnn_convolution.h` 拷贝自本仓库 `conv/convolution_forward/op_host/op_api/aclnn_convolution.h`(仅接口声明),
使工程自包含、可单独下载到任意位置执行; 算子实现链接 CANN 安装包 `libopapi.so` 中的 `aclnnConvolution` 符号,
若仓库源码更新该头文件, 需同步更新本工程拷贝.

## 关键参数

`src/main.cpp` 顶部集中定义, 修改后重新编译即可: `kLoopCount`(100)/`kMaxDiffPrint`(10)/`kErrLogPath`(err.log)/输入输出 shape/卷积属性(stride/padding/dilation/groups 等).

## 迁移与可移植性

与 SoftmaxAndAll 相同: CANN 路径仅从环境变量获取、build 缓存不一致自动清理重编、DT_RPATH + libopapi 归属自检防多版本 CANN 环境串扰、fp16 转换使用 CANN 官方 `op::fp16_t`. 唯一额外注意: 本工程 `inc/` 已内置算子头文件拷贝, 单独下载目录即可执行, 不依赖 ops-nn 仓库其他内容.
