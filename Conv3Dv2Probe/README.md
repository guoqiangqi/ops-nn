# Conv3Dv2Probe 说明

> **排障时先看 [DIAGNOSTICS.md](DIAGNOSTICS.md)**：编译失败/运行失败/err.log 解读/
> 硬件嫌疑收证的完整决策树与速查命令。

## 1. 工程定位

conv3dv2 通路拆解探针工程：**AscendC `<<<>>>` kernel 直调**（不经 aclnn/libopapi，
规避公共 so 依赖与版本串扰），把 conv3dv2 (int8 dequant, arch35) 的数据流拆成独立
观测点，用于硬件电路问题定位（SDC / 电压敏感 / 坏核筛查）。

设计原则（与 `Conv3Dv2Quant` aclnn 直调工程的区别）：

| 维度 | Conv3Dv2Quant (aclnn) | Conv3Dv2Probe (kernel 直调) |
|---|---|---|
| 调用方式 | aclnnQuantConvolution 两段式 | `<<<>>>` 直接 launch kernel |
| 依赖 | libopapi/libopapi_nn + 新包 | 仅 ascendcl + 驱动（无算子包依赖） |
| 观测粒度 | 整算子黑盒 | 搬入 / 装载 / 计算 / 搬出 分别观测 |
| 核维度 | 共享输出难以归因 | **每核独立数据区**，一次 launch 全核并行，逐核健康矩阵 |
| 核号口径 | — | **逻辑核 blockIdx**（物理核映射暂不做） |

工程模板：`AicStlPort/demo_addop`（已在 950PR + CANN 9.3.0 验证）；cube 直调先例：
`examples/fast_kernel_launch_example/csrc/conv3d_custom/`（launch 语法同形）。

## 2. 探针表（5 个，分层观测）

| case | 探针 | 观测通路 | API 组合（复刻自 conv3d_v2 arch35 源码） | golden |
|---|---|---|---|---|
| 0 | dma_loopback | MTE2/MTE3 搬运 | `DataCopyPad` GM→UB→GM 环回，零计算 | 输入原样（字节精确） |
| 1 | vector_dequant | Vector 计算 | `Cast<int32→fp32>` → `Mul`(scale 广播) → `Add`(bias) → `Cast<fp32→fp16>` | host 同序浮点 + fp16_t |
| 2 | cube_mmad | Cube 乘累加 | `DataCopy` GM→L1 → `LoadData`(A2/B2) → `Mmad`(int8) → `Fixpipe`，A/B 任意 | host 整数精确 |
| 3 | cube_load_echo | MTE1 装载 + FIX 搬出 | 同 case2 但 **B=单位矩阵**：Mmad 退化为恒等读出 C=A，与乘累加解耦 | A 符号扩展（精确） |
| 4 | nd2nz_load | ND→NZ 布局转换电路 | 同 case3 但 **A 的 GM→L1 改走 `DataCopy+Nd2NzParams`**（硬件转换） | 同 case3 |
| 5 | strided_copyout | MTE3 地址生成 + 搬出通路 | UB→GM 行跳转 `DataCopyPad`：blockCount=16、blockLen=32B、**dstStride=32B**（复刻 conv NDHWC 搬出，:245-288） | 基线自比对（写入区+间隙区） |
| 6 | ncdhw_copyout | L0C→GM 列主序直出电路 | `Fixpipe CFG_COLUMN_MAJOR` 直出（复刻非反量化 NCDHW 路径，m_mode_impl.h:333-348：dstStride=orgDo×HoWo、dn/nz 成员组、unitFlag=3） | 同 case3（B=I，基线自比对） |
| 7 | conv3dv2_direct | **整算子**（int8 反量化全链） | 直调真实 `conv3dv2_template` + `ExtendParams(scale)`（conv3dv2_template.h 原版不传 scale，仿 quant_conv3d.cpp:60-67 七参调用）+ host 侧 tiling 引擎三件套（fast_kernel 950 先例） | 整输出基线自比对（tiling 自主分核） |
| 8 | conv_mini_dequant | 反量化数据流最小闭环（MIX kernel） | AIC：`DataCopy+Dn2NzParams`→`Load3DBitModeParam` 滑窗→`Load2D`→`Mmad`(k=288×3)→`Fixpipe CFG_ROW_MAJOR_UB`+CrossCore 握手；AIV：scale/bias 装载→`CrossCoreWaitFlag`→dequant 链→strided NDHWC 搬出（conv3d_v2_dequant_impl.h 全文复刻） | 基线自比对（写入区+间隙区双观测） |

分层技巧：case3 用 B=I 把 Mmad 变成"装载数据的读出器"——装载/搬出错误会直接暴露为
C≠A，而乘累加被恒等映射旁路；case2 与 case3 的差集就是纯乘累加问题；case4 与 case3
的差集就是纯 Nd2Nz 转换问题。单分形（16×32/16×16）使所有 stride 退化，规避参数推断风险。

### 诊断矩阵（组合判读）

| 现象组合 | 结论 |
|---|---|
| case0 DRIFT | GM↔UB 搬运通路（MTE2/MTE3，vector 侧） |
| case1 DRIFT | Vector ALU（Cast/Mul/Add） |
| case3 DRIFT（case0/1 不受影响） | L1→L0 装载（MTE1）或 L0C→GM 搬出（FIX） |
| case3 稳 + case2 DRIFT | **Cube 阵列乘累加（Mmad 计算）** |
| case3 稳 + case4 DRIFT | **Nd2Nz 硬件布局转换电路** |
| case0 稳 + case5 DRIFT：仅写入区错 | 搬出数据通路（MTE3 数据位） |
| case0 稳 + case5 DRIFT：间隙区错 | **MTE3 地址生成/行跳转电路**（数据落错位置） |
| case3 稳 + case6 DRIFT | **L0C→GM 列主序搬出电路**（非反量化 NCDHW Fixpipe） |
| case7 DRIFT（整算子漂移） | 用 case0-6/8 逐个分解定位通路（定位链顶层） |
| case0/1 稳 + case8 DRIFT | 反量化数据流全链问题 → 用 case3/2/5 进一步二分（装载/Mmad/搬出） |
| 全部 OK 但某核逐轮漂移 | 该核硬件不稳（电压/时序敏感），配 dvfs/逐核屏蔽定位 |

## 3. 判定口径（电路稳定性，单机自闭环）

**唯一判据 = 逐轮基线二进制比对**：第 0 轮输出为基线，后续每轮全核全量逐位比对。
不做软件正确性判定（golden/host 数学/信任机全部移除）——固定输入固定 kernel，软件错
也错得一致；**只有"逐轮漂移"是电路不稳的证据**。

| 现象 | 结论 |
|---|---|
| 全核全轮一致（`FINAL: STABLE`） | 该通路电路稳定 |
| 个别核逐轮漂移（`baseline=DRIFT`） | **该核电路不稳**——电压扫描/坏核定位的直接信号 |
| 全核第 1 轮起就漂 | 环境级问题（驱动/CANN/时钟）或 kernel 软件不稳，先跑 case0 验环境 |

全部漂移明细（按 round/core/元素，含基线与当前 hex）落盘 `err.log`。

## 4. 实现分支（排障免重编）

| 参数 | 作用 | 取值 |
|---|---|---|
| `--variant` | cube 分支（case2/3） | 0=unitFlag 翻转协议（**conv 口径默认**，Mmad→Fixpipe 的硬件同步即靠此协议）/ 1=关闭翻转（实验分支，M/FIX 无同步可能 hang/错值） |
| `--fix-dstride` | Fixpipe dstStride 口径（case2/3/4） | 0=32B 块单位 / 1=元素单位 |

unitFlag 翻转协议是 **Mmad(M 流水)→Fixpipe(FIX 流水) 的同步机制**（conv 同款），
非可选优化——关闭后两流水访问 L0C 无排序保障。注意该架构 `PipeBarrier` 合法参数
范围 [4,6]（V/M 等计算流水），**FIX 不在内**，即不能对 FIX 做 barrier。分支是
编译期模板双入口（`probe_mmad_kernel` / `probe_mmad_kernel_al2`），host 参数选择
launch 对象；dstStride 口径为运行时 tiling 字段。A2 装载已统一为 `Load2DBitModeParam`
（原 LoadDataPermuteParam 形态在该 CANN 版本不存在，编译错误已实证）。

## 5. 编译与运行

```bash
# 编译机(有完整 CANN + cmake >= 3.16 + ASC 编译器)
source /path/to/cann/set_env.sh
bash run.sh -c 0                       # ① DMA 环回(零风险, 先建立环境信心)
bash run.sh -c 1 -r 20                 # ② Vector dequant
bash run.sh -c 3 --cores 1 -r 1        # ③ 装载环回: 先单核单轮最小化
bash run.sh -c 3 -r 20                 #    通过后放开全核
bash run.sh -c 2 --cores 1 -r 1        # ④ 全链乘累加: 先单核
bash run.sh -c 2 -r 20                 #    通过后放开
bash run.sh -c 4 --cores 1 -r 1        # ⑤ Nd2Nz 转换: 先单核
# 目标机(无编译器): 编译机拷走 build/conv3dprobe + run.sh 后
PREBUILT=1 bash run.sh -c 0
```

参数：`-d <device>`（默认 0）、`-c <0..4>`、`-r <rounds>`（默认 10）、
`--repeat <n>`（kernel 内重复，默认 100）、`--cores <n>`（小规模验证覆盖核数）。

case 0/1 跑 Vector 核（`ACL_DEV_ATTR_VECTOR_CORE_NUM`），case 2/3/4 跑 AI/Cube 核
（`ACL_DEV_ATTR_AI_CORE_NUM`）。

## 6. Cube 探针（case2/3/4/6/8）已知风险清单（上机首验关注）

1. ~~`ACL_DEV_ATTR_AI_CORE_NUM`~~ **已实证不存在**：已改用 `PlatformAscendCManager::GetInstance()->GetCoreNumAic()`
   （`conv3d_v2_torch.cpp:293-299` 同款直调先例，`#include "tiling/platform/platform_ascendc.h"`，
   libplatform 已链接）；查询失败时退回 950PR 默认 28，`--cores <n>` 可覆盖
2. ~~A2 普通装载 `LoadDataPermuteParam`~~ **已实证不存在**：已统一改用 `Load2DBitModeParam`
3. `Fixpipe` dstStride 两种口径已做成 `--fix-dstride 0/1` 分支
4. case8 `Load3DBitModeParam` 的 `SetLoadDataRepeatWithStride/SetConfig0/SetConfig1`（devkit≥9.0.0 分支）
   与 xt/xm 位域打包按 conv 源码逐字复刻，但**未经编译验证**——若 setter 名不对，编译报错后查
   `conv_instr_m_mode_impl.h:83-162` 的实际调用形态
5. case8 CrossCore 模式 4（CV_ENHANCE_MODE）为仓库反推语义，无官方文档；握手计数两侧配平已核对
   （每轮各 N 次 set/wait + 首轮放行），但模式 4 的 per-AIV flag 空间切分是否如预期需上板验证
6. case8 B1 镜像布局假设 `[d][k 分形][n][k0]`（FZ 口径 k-外层）；若 golden 全核一致地错（自一致）
   → 优先怀疑 B 布局假设，交换 `[n][k]` 内层序重试
7. case7 `conv3dv2_template` 包一层 `ExtendParams(scale)` 后**首次编译预期有 1-3 轮符号/头文件
   迭代**（include 路径广列在 CMakeLists，缺哪个补哪个）；模板常量组合硬编码 (2,2,0,3,1)，
   若 hang/输出空 → 换 fast_kernel 示例其他组合
8. cube 探针首验一律 `--cores 1 -r 1` 单核单轮，比对输出定位布局问题后再放开全核
9. case7 需要 **9 个 conv tiling 引擎源**编译进可执行（CMakeLists 已加，仓库根相对路径）——
   编译机必须把整个 ops-nn 仓（至少 conv/ common/ common/inc/ 部分）随工程放好

## 7. 后续扩展（未实现，规划）

- probe_conv_mini 的 B 侧 Dn2Nz/FZ3D DataCopyPad 装载变体（当前 B1 为 host 预排镜像线性装载）
- bias→BT 装载
- 物理核映射校准：`msnpureport` 逐核屏蔽 × blockIdx 消失关系（复用 loop_run 思路）
