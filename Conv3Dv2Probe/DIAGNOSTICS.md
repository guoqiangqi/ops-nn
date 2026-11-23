# Conv3Dv2Probe 诊断手册

排障决策树 + 判读口径速查。探针表与设计原理见 `README.md`。

## 0. 总原则：双判据分离软硬件

每轮每核同时比对两份参照：

| 参照 | 回答的问题 | 硬件嫌疑条件 |
|---|---|---|
| **golden**（host 精确计算） | 软件逻辑/布局假设是否成立 | golden 错 **且** 各轮错法一致 → 是**软件口径问题**，排除硬件 |
| **基线**（第 0 轮输出） | 结果是否逐轮稳定 | 基线漂移（同输入不同轮结果翻转）→ **硬件不稳的直接证据** |

**只有"基线漂移"是硬件结论；golden 不一致单独出现永远先怀疑软件。**

## 1. 第一层：编译期失败 → 风险清单速查

| 编译报错关键词 | 处置 |
|---|---|
| `PipeBarrier` 报 range [4,6] | 该架构 barrier 仅限 V/M 等计算流水；FIX 排序靠 unitFlag 翻转协议（已按 conv 口径默认开启） |
| `ACL_DEV_ATTR_AI_CORE_NUM` 未定义 | 已修复：改用 `PlatformAscendCManager::GetInstance()->GetCoreNumAic()`（查询失败退回默认 28，`--cores` 覆盖） |
| `LoadDataPermuteParam` 未定义/无 setter | 已修复：统一改用 `Load2DBitModeParam`（若再报错走 Load3D 路径） |
| `KERNEL_TASK_TYPE_DEFAULT` / `SetSysWorkspace` 未定义 | 删除这两行（`probe_mmad_k.asc`/`probe_nd2nz_k.asc` 入口处） |
| `Nd2NzParams` 字段名报错 | 对照 `conv/conv3d_v2/op_kernel/arch35/conv3d_v2_instr_base_impl.h:281-299` 核对字段 |
| `CFG_ROW_MAJOR_UB`/`QuantMode_t` 未定义 | 已修复：用 CANN 内置 `AscendC::CFG_ROW_MAJOR`（`kernel_struct_fixpipe.h:103`）与全局枚举 `QuantMode_t::NoQuant`（`cce_aicore_intrinsics.h:224`，无 `AscendC::` 前缀） |
| TBufHandle/LocalTensor 转换错误 | CANN 环境串扰：确认 `ASCEND_HOME_PATH` 唯一，重新 source set_env.sh（demo_addop README 已知坑） |

## 2. 第二层：运行期四象限判读（每个 case 通用）

终端 `FINAL:` 行与逐核 `golden=xxx baseline=xxx` 明细：

| 终端输出 | 含义 | 下一步 |
|---|---|---|
| `FINAL: PASS` | 全核全轮双判据通过 | 该通路硬件 OK，换下一 case |
| `golden=MISMATCH baseline=DRIFT` | 错且不稳 | 先走第 3 层定位通路；若 case0/1 也错，优先查环境（驱动/CANN 版本） |
| `golden=MISMATCH baseline=OK`（全核一致地错） | 布局假设/口径问题 | 走第 1 层 + 第 4 层"布局排查"，**不是硬件** |
| `golden=OK baseline=DRIFT`（个别核） | **该核硬件不稳（核心目标信号）** | 走第 5 层收证 |

## 3. 第三层：case 组合 → 硬件通路定位

| case 结果组合 | 硬件通路结论 |
|---|---|
| case0 FAIL | GM↔UB 搬运（MTE2/MTE3，vector 核侧） |
| case0 OK, case1 FAIL | Vector ALU（Cast/Mul/Add） |
| case0/1 OK, case3 FAIL | L1→L0 装载（MTE1）或 L0C→GM（FIX） |
| case3 OK, case2 FAIL | **Cube 阵列乘累加（Mmad）** |
| case3 OK, case4 FAIL | **Nd2Nz 布局转换电路** |
| 单 case 内仅个别核 FAIL | 该核（逻辑核号）问题 → 第 5 层 |

## 4. 第四层：布局排查（golden 一致地错时）

`err.log` 的 diff 分布模式判读：

| diff 分布特征 | 结论 | 动作 |
|---|---|---|
| 全核**同样位置**错，错值 = 转置/换位的正确值 | 分形排布假设错（ZZ/ZN 转置关系） | host 侧改 B 构造为 `[k][n]` 排布重试；或 `--variant 1` 换分支 |
| 全核错，错值集中在特定列/行（如 n≥16 全错） | 分形内 stride/对齐假设错 | 核对 `Load2DBitModeParam` 的 srcStride/dstStride；`--fix-dstride` 切口径 |
| 错值是正确值 ±256/±65536 量级 | int8/int16/int32 符号扩展假设错 | 核对 golden 的符号扩展逻辑 |
| 仅最后几个元素错 | DataCopyPad 尾块对齐 | 检查 blockLen 是否 32B 对齐 |

## 5. 第五层：硬件嫌疑确认后的收证动作

```bash
# 1) 锁定嫌疑核复现: 健康矩阵 FAIL 列表给出逻辑核号 N(blockIdx)
#    blockIdx 由 launch 顺序分配, --cores k 时输出区分片为 blockIdx 0..k-1;
#    复现核 N => 跑 --cores <N+1>, 观察矩阵中 core[N] 行; 高 repeat 提高翻转概率
./build/conv3dprobe -c 2 --cores 1 -r 200 --repeat 1000   # 单核(blockIdx=0)高压复现
./build/conv3dprobe -c 2 --cores 24 -r 200 --repeat 1000  # 前 24 个核并行复现

# 2) 电压敏感扫描: 逐档调压跑同一 case, 漂移率随电压变化 => 电压敏感核
#    (衔接 dvfs_run.sh: 换其中二进制名为 conv3dprobe, 调压档位看其头部常量区)

# 3) 采集现场证据
grep -a "AICORE ERROR" ~/ascend/log/run/device-*/device-*.log | tail -5   # kernel 侧错误
npu-smi info -t current-fault-event -i 0                                   # 告警事件
cp err.log err_$(date +%Y%m%d_%H%M%S).log                                  # 保全 diff 明细

# 4) 物理核定位(当前口径为逻辑核, 需物理核时): msnpureport 屏蔽物理核 N 后重跑,
#    观察健康矩阵中哪个 blockIdx 的 FAIL 消失 => 建立 blockIdx<->物理核 映射
```

## 6. 快速命令速查

```bash
bash run.sh -c 0                          # 搬运通路(先跑, 零风险)
bash run.sh -c 1 -r 20                    # Vector 计算
bash run.sh -c 3 --cores 1 -r 1           # 装载环回(单核最小化)
bash run.sh -c 2 --variant 1 --fix-dstride 1   # 切分支排障
bash run.sh -c 4 --cores 1 -r 1           # Nd2Nz 转换
PREBUILT=1 bash run.sh -c 0               # 目标机免编译
./build/conv3dprobe -c 2 --cores 1 -r 200 --repeat 1000   # 单核高压复现
```

exit code：0 = 全核全轮双判据通过；1 = 存在 FAIL（供 dvfs/循环脚本统计）。
