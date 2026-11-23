# Conv3Dv2Probe 诊断手册

排障决策树 + 判读口径速查。探针表与设计原理见 `README.md`。

## 0. 总原则：单判据——逐轮基线二进制比对（电路稳定性）

每轮每核与**第 0 轮输出基线**全量逐位比对，就是唯一判据：

| 结果 | 含义 |
|---|---|
| 全部核全部轮一致 | 电路稳定（在该 case 的通路上） |
| 任一核任一轮偏离基线 | **该核电路不稳（SDC/时序/电压敏感）** —— 唯一硬件信号 |

不做软件正确性判定：golden、host 数学、信任机全部移除（固定输入固定 kernel，
错也错得一致；硬件问题才表现为逐轮翻转）。软件逻辑的正确性由 conv 源码同款 API
组合 + 已验证的 demo 直调机制背书。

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

## 2. 第二层：运行期判读（每个 case 通用）

终端 `FINAL:` 行与逐核矩阵：

| 终端输出 | 含义 | 下一步 |
|---|---|---|
| `FINAL: STABLE` | 全核全轮与第 0 轮逐位一致 | 该通路电路稳定，换下一 case |
| 逐核 `baseline=DRIFT`（个别核） | **该核电路不稳（核心目标信号）** | 走第 5 层收证 |
| **全核** `baseline=DRIFT`（第 1 轮起就全漂） | 环境级问题（驱动/CANN/时钟）或 kernel 软件不稳 | case0 先验证环境；全核漂移不是单核电路问题 |

## 3. 第三层：case 组合 → 硬件通路定位

| case 结果组合 | 硬件通路结论 |
|---|---|
| case0 DRIFT | GM↔UB 搬运（MTE2/MTE3，vector 核侧） |
| case0 稳, case1 DRIFT | Vector ALU（Cast/Mul/Add） |
| case0/1 稳, case3 DRIFT | L1→L0 装载（MTE1）或 L0C→GM（FIX） |
| case3 稳, case2 DRIFT | **Cube 阵列乘累加（Mmad）** |
| case3 稳, case4 DRIFT | **Nd2Nz 布局转换电路** |
| 单 case 内仅个别核 DRIFT | 该核（逻辑核号）问题 → 第 5 层 |

## 4. 第四层：全核漂移的环境排查（非单核电路问题）

全核第 1 轮起即漂移时按序排查（与"个别核电路不稳"区分）：

| 排查项 | 命令 |
|---|---|
| 环境 sanity | case0（纯搬运环回）先跑，case0 都漂 → 环境问题（驱动/CANN 版本/时钟） |
| kernel 软件稳定性 | `--variant 1` 切分支、`--fix-dstride 1` 切口径各跑一遍 |
| 中间态错乱（case2/3/4） | unitFlag 翻转协议参数核对（README 风险清单） |
| 反复同位置漂移 | 看 err.log：漂移元素位置固定 → 可能是已知软件问题；位置随机 → 偏硬件 |

## 5. 第五层：硬件嫌疑确认后的收证动作

```bash
# 1) 锁定嫌疑核复现: 健康矩阵 DRIFT 列表给出逻辑核号 N(blockIdx)
#    blockIdx 由 launch 顺序分配, --cores k 时输出区分片为 blockIdx 0..k-1;
#    复现核 N => 跑 --cores <N+1>, 观察矩阵中 core[N] 行; 高 repeat 提高翻转概率
./build/conv3dprobe -c 2 --cores 1 -r 200 --repeat 1000   # 单核(blockIdx=0)高压复现
./build/conv3dprobe -c 2 --cores 24 -r 200 --repeat 1000  # 前 24 个核并行复现

# 2) 电压敏感扫描: 逐档调压跑同一 case, 漂移率随电压变化 => 电压敏感核
#    (衔接 dvfs_run.sh: 换其中二进制名为 conv3dprobe, 调压档位看其头部常量区)

# 3) 采集现场证据
grep -a "AICORE ERROR" ~/ascend/log/run/device-*/device-*.log | tail -5   # kernel 侧错误
npu-smi info -t current-fault-event -i 0                                   # 告警事件
cp err.log err_$(date +%Y%m%d_%H%M%S).log                                  # 保全漂移明细

# 4) 物理核定位(当前口径为逻辑核, 需物理核时): msnpureport 屏蔽物理核 N 后重跑,
#    观察健康矩阵中哪个 blockIdx 的 DRIFT 消失 => 建立 blockIdx<->物理核 映射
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

exit code：0 = 全核全轮基线一致（电路稳定）；1 = 存在漂移（供 dvfs/循环脚本统计）。
