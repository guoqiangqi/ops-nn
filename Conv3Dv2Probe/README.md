# Conv3Dv2Probe 说明

> **排障时先看 [DIAGNOSTICS.md](DIAGNOSTICS.md)**：编译失败/运行失败/err.log 解读/
> 硬件嫌疑收证的完整决策树与速查命令。

## 1. 工程定位

conv3dv2 通路拆解探针工程：**AscendC `<<<>>>` kernel 直调**（不经 aclnn/libopapi，
规避公共 so 依赖与版本串扰），把 conv3dv2 (arch35) 的数据流拆成独立观测点——
int8 反量化小形状（case0-8）与 **ST 压测暴露形态（fp16/bf16/fp32 大形状，case9-11）**，
用于硬件电路问题定位（SDC / 电压敏感 / 坏核筛查）。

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

## 2. 探针表（12 个，分层观测；case9-11 为 ST 形态复现主力）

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
| 9 | st_fp16 | **ST 形态整算子**（大形状非量化 fp16） | 直调真实 `Conv3dV2Base` 非量化分支（extendParams=nullptr，conv3d_v2.cpp:145-152）+ 模板 `<2,0,2,3,1,0,0>`；`Mmad<L0cT,half,half>`+Fixpipe VDEQF16/F322F16(L0cT 随 conv_config.h:117-125 宏分支, 本环境实证 float+F322F16)；形状 x[4,64,16,224,224]/y[4,128,16,224,224]；独立 TU conv3dv2_st_direct.asc + tiling 引擎三件套 + tiling key 交叉校验 | 整输出基线自比对 + **逐核 region 归因** |
| 10 | st_bf16 | 同 9，bf16 | `Mmad<float,bf16,bf16>`+Fixpipe **F322BF16**，模板 `<2,0,2,3,1,0,0>` | 同 9 |
| 11 | st_fp32 | 同 9，fp32 | `Mmad<float,float,float>`+Fixpipe **NoQuant**，模板 `<2,2,3,3,1,0,0>`（k0=8 权重 L1 不整载，kBL1=144×12 轮） | 同 9 |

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
| case9/10/11 DRIFT（ST 形态漂移） | ST 暴露形态复现成功 → 按 "ST 复现工作流" 用 case2 --dtype 分解 |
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
| `--dtype` | cube 链 dtype 变体（case2/3/4） | int8（默认，与原版一致）/ fp16 / bf16 / fp32（见下表） |
| `--gauss` | host 输入生成高斯模式 | mean=0.5, sigma=0.16 截断 [0,1]（ST GAUSS_ZERO_ONE 语义）；仅影响 fp 输入构造，int8/字节型忽略；无 golden，判据不变 |
| `--sample` | case9/10/11 快速档 | N=0（默认全量逐位比对）/ N≥1：每轮仅比对每核 N 个随机 64KB 窗口（牺牲灵敏度换 D2H 速度） |

### case2/3/4 的 dtype 变体 API 形态表（分解定位用，先例出处）

| dtype | Mmad | L0C | Fixpipe 输出 | quantPre | deqScalar | k0（Load2D KStep=32/k0） | 输出区 |
|---|---|---|---|---|---|---|---|
| int8（原版） | `Mmad<int32_t,int8_t,int8_t>` | int32 | `Fixpipe<int32,int32>` | NoQuant | 不设 | 32（KStep=1） | 16×16 int32 |
| fp16 | `Mmad<L0cT,half,half>` | **宏条件**(`__DAV_35_FAMILY__`→int32+VDEQF16; 否则 float+F322F16, **本环境实证 float**) | 同 L0cT | VDEQF16 或 F322F16 | DEQ_SCALAR_ONE | 16（KStep=2） | 16×16 half |
| bf16 | `Mmad<float,bfloat16_t,bfloat16_t>` | float | `Fixpipe<bf16,float>` | **F322BF16** | DEQ_SCALAR_ONE | 16（KStep=2） | 16×16 bf16 |
| fp32 | `Mmad<float,float,float>` | float | `Fixpipe<float,float>` | NoQuant | DEQ_SCALAR_ONE | 8（KStep=4） | 16×16 fp32 |

先例出处：Mmad/L0C dtype——`conv/common/op_kernel/arch35/conv_config.h:113-135`（GetDstType，`__DAV_35_FAMILY__` 下 half→int32）；Fixpipe quantPre——`conv/common/op_kernel/arch35/conv_instr_impl.h:253-273`（GetQuantPreInt32→VDEQF16）与 `:300-307`（GetQuantPreFp32→F322BF16/NoQuant）；deqScalar——`conv_instr_m_mode_impl.h:385-387`（hasScale==0→DEQ_SCALAR_ONE）与 `conv2d_v2/op_kernel/arch35/full_mn_kernel/full_mn_kernel_tile_ops.h:250-265`（VDEQF16/F322BF16/NoQuant 三档同款赋值形态）；k0——`conv_template_utils.h:181-183,295-315`（CUBE_MKN_MAP）与 `conv3d_v2.h:79`（k0=SINGLE_BLOCK_SIZE/sizeof(T)）。case3 载荷 B=单位矩阵、case4 Nd2Nz 装载随 dtype 同步泛化（Nd2NzParams 元素口径 dtype 无关，`conv3d_v2_instr_base_impl.h:281-299`）。

fp 变体默认输入为整数区域（[-8,8]，任何累加口径下乘累加精确非零，保证装载/Mmad 错误可观测的强信号）；`--gauss` 切到 ST 语义的 (0,1) 高斯——注意 fp16+int32 累加口径下小数载荷的恒等读出数值语义会弱化（判据仍是基线 bit-exact，不受影响）。

unitFlag 翻转协议是 **Mmad(M 流水)→Fixpipe(FIX 流水) 的同步机制**（conv 同款），
非可选优化——关闭后两流水访问 L0C 无排序保障。注意该架构 `PipeBarrier` 合法参数
范围 [4,6]（V/M 等计算流水），**FIX 不在内**，即不能对 FIX 做 barrier。分支是
编译期模板双入口（`probe_mmad_kernel` / `probe_mmad_kernel_al2`），host 参数选择
launch 对象；dstStride 口径为运行时 tiling 字段。A2 装载已统一为 `Load2DBitModeParam`
（原 LoadDataPermuteParam 形态在该 CANN 版本不存在，编译错误已实证）。

## 4.5 ST 复现工作流（case9/10/11 → case2 --dtype 分解）

ST 压测暴露问题的用例是 **fp16/bf16/fp32 通路 + 大形状**，与 case0-8 的 int8 反量化小形状
完全错开；case9/10/11 把探针与 ST 用例的 kernel 路径对齐（同 dtype 通路、同形状、同 tiling 引擎、
直调同一 `Conv3dV2Base` 模板），是复现主力：

```bash
# ① 复现定位(对齐 ST RunTurn=100 口径; 先快速档再全量档):
bash run.sh -c 9  -r 100 --sample 8     # st_fp16 快速档(每轮每核 8 个 64KB 窗口)
bash run.sh -c 9  -r 100                # st_fp16 全量档(漂移确认/逐核归因收证)
bash run.sh -c 10 -r 100 --sample 8     # st_bf16
bash run.sh -c 11 -r 100 --sample 8     # st_fp32(device ~2.5GB, 注意内存)
bash run.sh -c 9  -r 100 --gauss        # 需要对齐 ST 高斯输入语义时加 --gauss

# ② 复现成功(出现 DRIFT)后, 用 case2 --dtype 分解定位通路:
bash run.sh -c 2 --dtype fp16 -r 100    # fp16 全链(装载+Mmad+VDEQF16 搬出)
bash run.sh -c 3 --dtype fp16 -r 100    # B=I 恒等读出: 分离 装载/搬出 vs Mmad
bash run.sh -c 4 --dtype fp16 -r 100    # Nd2Nz 转换电路(fp16 口径)
# ③ 判读走 DIAGNOSTICS.md 决策树(case2/3/4 差集逻辑与 int8 相同, dtype 维度新增 VDEQF16/F322BF16 变体)
```

case9/10/11 机制：独立 TU `op_host/conv3dv2_st_direct.asc` 复刻 case7 的 tiling 三件套
（ConvBaseDeci→Conv3dTiling→Conv3dV2BaseTilingKey）+ 真实 kernel 入口直调，但：
- 形状用 ST 常量（probe_tiling.h `ST3D_*`），dtype 三档对应 950 注册行的非量化 NCDHW 组合；
- 模板组合硬编码（fp16/bf16 `<2,0,2,3,1,0,0>`、fp32 `<2,2,3,3,1,0,0>`），launch 前
  用 `Conv3dV2BaseTilingKey` 推导值交叉校验，不一致直接报错退出（不 launch 错模板）；
- 逐轮基线比对保留逐核 region 归因：blockIdx 分解复刻 kernel 侧
  `conv3d_v2.h:190-232 InitSingleCoreData` + `conv_common.h:141-179 CalcDimData/CalcNDimDataAlign`
  公式，漂移字节 → (b,co,do,m) → 归属 blockIdx，直接进 err.log 与汇总行；
- `--sample N` 快速档：第 0 轮仍全量 D2H 留存基线副本，后续轮仅窗口 D2H+比对
  （窗口采样为确定性种子）；窗口总量 ≥ 输出大小时自动回退全量档。

### 内存预算表（执行机要求）

| 档位 | device 峰值 | host 峰值（全量档） | host 峰值（--sample 8） |
|---|---|---|---|
| case9 st_fp16 | x 411MB + y 822MB + w 0.4MB + workspace ≈ **1.3GB** | 基线 822MB + current 822MB ≈ **1.7GB** | 基线 822MB + 64KB ≈ **0.9GB** |
| case10 st_bf16 | 同 fp16 ≈ **1.3GB** | 同 fp16 ≈ **1.7GB** | ≈ **0.9GB** |
| case11 st_fp32 | x 822MB + y 1.64GB + w 0.9MB + workspace ≈ **2.5GB** | 基线 1.64GB + current 1.64GB ≈ **3.3GB** | 基线 1.64GB + 64KB ≈ **1.7GB** |

注：元素数 x=205,520,896 / y=411,041,792 / w=221,184；fp16/bf16 2B、fp32 4B。
（x/w host 构造缓冲在 H2D 后立即释放，不计入峰值。）**建议执行机 host 内存 ≥ 8GB**；
device 不足时 `aclrtMalloc` 报错并打印预算行。每轮 kernel 数秒（ST 口径），-r 100 全程约 10+ 分钟/case。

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
bash run.sh -c 2 --cores 1 -r 1 --dtype fp16   # ④b fp16 变体先单核首验(同理 bf16/fp32)
bash run.sh -c 4 --cores 1 -r 1        # ⑤ Nd2Nz 转换: 先单核
bash run.sh -c 9  -r 2 --sample 8      # ⑥ ST 形态: 先小轮数快速档(确认 tiling/内存/通路)
bash run.sh -c 9  -r 100               #    再对齐 ST RunTurn=100 口径(见 4.5 节)
# 目标机(无编译器): 编译机拷走 build/conv3dprobe + run.sh 后
PREBUILT=1 bash run.sh -c 0
```

参数：`-d <device>`（默认 0）、`-c <0..11>`、`-r <rounds>`（默认 10；ST 复现用 100）、
`--repeat <n>`（kernel 内重复，默认 100；case7/9/10/11 真实 kernel 无此概念，忽略）、
`--cores <n>`（小规模验证覆盖核数）、`--dtype`（case2/3/4）、`--gauss`、`--sample <N>`（case9/10/11）。

case 0/1 跑 Vector 核（`ACL_DEV_ATTR_VECTOR_CORE_NUM`），case 2/3/4/6/8 跑 AI/Cube 核
（`ACL_DEV_ATTR_AI_CORE_NUM`），case 7/9/10/11 的 block 数由 tiling 引擎结果决定。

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
10. case2/3/4 fp 变体与 case9/10/11 依赖 `bfloat16_t`（与现有 `half` 同出自 kernel_operator.h
    的 fp16_t.h 类型族）。若编译报 bfloat16_t 未定义——检查 kernel_operator.h include 顺序
    （fp16_t.h 必须在其后由它统一引入，勿单独先 include fp16_t.h），与坑清单同源
11. case9/10/11 **首次上机预期 1-3 轮迭代**：(a) tiling key 交叉校验若报 mismatch（引擎推导
    组合 ≠ 硬编码模板），按报错行提示调 conv3dv2_st_direct.asc 模板常量重编；(b) 大形状
    malloc 失败按内存预算表核算；(c) 首验一律 `-r 2 --sample 8` 小轮数
12. case9/10/11 逐核归因的 blockIdx 分解公式复刻自 conv3d_v2.h:190-232 +
    conv_common.h:141-179（M 模式 NCDHW）；若引擎给出的切分与预期不符（keyMatch 已通过但
    归因可疑），以 err.log 中 elem 坐标反推核对
13. `--gauss` 仅改变 host 侧输入位型（ST GAUSS_ZERO_ONE 语义），fp16+int32 累加口径下
    小数载荷弱化 case3 恒等读出的数值语义——判据仍是基线 bit-exact，不受影响

## 7. 后续扩展（未实现，规划）

- probe_conv_mini 的 B 侧 Dn2Nz/FZ3D DataCopyPad 装载变体（当前 B1 为 host 预排镜像线性装载）
- bias→BT 装载
- 物理核映射校准：`msnpureport` 逐核屏蔽 × blockIdx 消失关系（复用 loop_run 思路）
