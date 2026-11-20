# Issue: 950 自定义算子包 MIX kernel 的 AIV 分区不执行（迭代一 A1-Main 阻塞）

- **编号**: issue_20261121_mix_aiv_partition_not_executing_1
- **类型**: 运行时阻塞（算子功能不可用）
- **创建**: 2026-11-21
- **状态**: ✅ 已解决（2026-11-21 攻关闭合，见「根因与修复」节）
- **算子**: fused_linear_cross_entropy_loss_grad（A5 / DAV_3510 / arch35）
- **环境**: 容器 w30038782，CANN 9.0.1 x86_64，Ascend950PR_958b（aic=32 / aiv=64）
- **阻塞的验收项**: NPU 冒烟正确性（L0 主线用例）；P-1 运行面闭合；P-3 端到端编排验证

## 现象

单 kernel MIX 编排（KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)）下：
- AIC 分区正常执行（GEMM 真实计算、tiling/workspace 链路正常）；
- AIV 分区**从未执行**：U 物化、BT=0 weightGradOut 清零、置于最早可执行位置的 64B 心跳探针
  （[0]=0xC0DEC0DE [1]=GetRuntimeUBSize() [2]=GetBlockIdx() [3]=GetTaskRation()）全部未落盘。

## 定界实验（4 形态全复现）

| # | 任务类型 | auto-sync | GEMM 形态 | AIV 心跳 |
|---|---|---|---|---|
| 1 | MIX_AIC_1_1 | off | 直连 matmul::MatmulImpl @ `if ASCEND_IS_AIC` | （未布置） |
| 2 | MIX_AIC_1_1 | on | 同上 | （未布置） |
| 3 | MIX_AIC_1_2 | on | 直连 MatmulImpl + 轮转映射 | ❌ |
| 4 | MIX_AIC_1_2 | on | KFC（REGIST_MATMUL_OBJ + AscendC::Matmul 别名 + AIV client 驱动） | ❌ |

## 已排除

1. 分区编译/注册缺失——ELF `.ascend.meta.*_mix_aic/_mix_aiv` 双分区存在；运行时
   `FindAndProcMixKernel: mixType1=1, mixType2=2, final mixType=3, shareMemSize=8192` 注册成功。
2. 二进制选择错误——`SelectBin` 日志命中正确 dtype bin（fp16/uint8/int64），tilingKey=0 匹配。
3. host 链路——arch35 tiling 运行正常（plog：blockDim=32、workspace=16MB+U）。
4. op_api/装载——官方 .run 安装器 + set_env.bash 后 aclnn 两段式调用成功。
5. AIV 核内早期中止（如 InitBuffer 超预算）——心跳已置于 REGIST 之后、vecStage.Init 之前，
   最小资源（64B TBuf + 4 SetValue + 1 DataCopyPad）仍未执行 → 分区级未发射/未进入用户入口。

## 运行时侧观测线索

- `StreamLaunchKernelV2: coreDim=32, taskRation=1, funcType=4, kernelVfType=2, dynamicSmSize=0`
- ELF meta（mix_aiv）：`ration[0]=1, ration[1]=1, isSupportMix=1, shareMemSize=8192, dynUBufSize=0,
  isSupportFuncEntry=1, functionEntryFlag=0, functionEntry=0`
- `ConvertTaskRation(functionType=4) → ratioValue=2`（ELF 解析）与 launch `taskRation=1` 不一致
- 对照：built-in conv3d_transpose_v2（同 MIX 形态）在 opp/built-in 装载路径可正常运行；
  本容器内未见 custom 包 + 950 MIX AIV 成功先例（并行探针 A1-p 采用直调双 kernel 形态规避）。

---

## 根因与修复（2026-11-21 攻关闭合）

### 根因 1（主根因）：vendors 目录躺着旧版 ration=1:1 的 kernel 产物，与源码/构建产物不一致

**差分证据链**（攻关路线 1，built-in conv3d_transpose_v2 对照）：

| 产物 | ELF meta `ration`（offset 0x0C，TLV tag=3） | kernel json `taskRation` | md5 |
|------|------|------|------|
| built-in conv3d_transpose_v2（正常对照） | `01 00 02 00`（1:2） | `1:2` | - |
| 本仓重编产物（build/binary + CPack staging + .run 内嵌 payload 三处一致） | `01 00 02 00`（**1:2**） | `1:2` | `7d5759d0…` |
| **vendors 安装目录旧产物（故障时）** | **`01 00 01 00`（1:1）** | **`1:1`** | `61b84827…`（与 .run 内嵌不一致！） |

- 源码声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`（与 built-in conv3d_transpose_v2 同款用法），
  重跑 asc_opc 编译（入口 `build/tbe/dynamic/fused_linear_cross_entropy_loss_grad.py`）产出 ration **1:2 正确**。
- makeself 安装日志（/root/log/makeself/makeself.log）：17:22:41 打包的正确 .run **从未经过安装器安装**
  （当日最后一次安装器记录为 10:26）；vendors 目录里的 1:1 产物为早前实验轮次的旧部署残留。
- **机理**：1:1 编排的 kernel 装载到 1:2 硬件（aic=32/aiv=64）上，运行时按 `ConvertTaskRation(funcType=4)
  → ratioValue=2` 推导 AIV 分区派发，而 ELF meta `ration[1]=1` 使 launch `taskRation=1`——
  AIV 分区核组映射错位，用户入口从未被派发（心跳全灭）。运行时观测到的
  `functionEntryFlag=0/functionEntry=0` 为非 MIX 入口注册的正常形态（built-in 对照同样为 0），非根因。
- **修复**：用官方 .run 安装器重新部署（`--install-path=/usr/local/Ascend/ascend-toolkit/latest --quiet`），
  安装后 vendors md5 与 .run 内嵌一致（`7d5759d0…`），ration=1:2。**部署验证：AIV 心跳立即落盘**
  （`magic=c0dec0de, taskRation=2, ubSize=253952`，AIV PARTITION ALIVE）。

### 根因 2（次生 bug A）：ProcessTile 写出段 V→MTE3 跨 pipe 同步缺失（BT=8 首 tile row0 丢失）

- 现象（ration 修复后暴露）：BT=1/13 U 正确、golden PASS；BT=8 的 U **仅 row0 未落盘**
  （首跑为 0，二跑为上一 case 残留值——证明"从未写出"而非"写出 0"），row1-7 正确。
- 根因：原代码 `Cast(outTile, …)（V pipe）→ DataCopyPad(…, outTile, …)（MTE3）` 直接发起搬运后
  才 `EnQue/DeQue`——EnQue 时序在 DataCopyPad 之后，未建立 V→MTE3 同步点，MTE3 可读到
  未写完的 Cast 数据（api-pipeline「跨 pipe 依赖必须用事件同步」生产踩坑条款）。
- **修复**（flceg_stage_vector.h，对齐 api-pipeline 完整流水线模板）：
  `Cast → EnQue(outTile)（标记 V 生产完成）→ DeQue（等 V 完成）→ DataCopyPad → FreeTensor`。

### 根因 3（次生 bug B）：BT=0 空 tensor 短路使 kernel 不发射，weightGradOut 未清零

- 现象：BT=0 case 输出完全是宿主 junk 填充（fp16 bits 全 `7cff`）——AIV 清零路径从未执行。
- 根因（共享 op_api 层）：`if (input->IsEmpty() || weight->IsEmpty()) { *workspaceSize = 0; return; }`
  ——BT=0 时 input [0,H] 空即短路，kernel 不发射；但 weightGradOut [V,H] 非空、数学结果为全 0
  （对 0 行求和，spec boundary 首条），必须有人写 0。
- **修复**（共享层最小修改，沿 convolution_backward `CalculateConvolutionTbcBackwardWithEmpty` 先例）：
  空输入短路分支内对非空 weightGradOut 增加 `l0op::Fill(0) + ViewCopy` host 侧清零；
  **平台无关**（同时规避 arch35 kernel 防御路径与共享 A2/3 tiling 对 BT=0 的 uint64 下溢
  `(BT-1)/x` 路径——不引入 910b 回归）。arch35 kernel 的 BT=0 清零路径保留为防御代码
  （同步补齐 `SetFlag/WaitFlag<V_MTE3>` 硬事件，消除 Duplicate→DataCopyPad 竞争）。

### 修复清单（4 文件）

| 文件 | 改动 |
|------|------|
| `op_kernel/arch35/flceg_stage_vector.h` | ProcessTile 写出段 EnQue/DeQue 时序修正（V→MTE3 同步） |
| `op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp` | FlcegZeroWeightGradOut 补 `SetFlag/WaitFlag<V_MTE3>`；移除调试心跳探针（其 U 尾写入曾污染 GEMM 输入面） |
| `op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.cpp` | 空输入短路分支补 weightGradOut Fill 清零（+`#include "level0/fill.h"`）——共享层最小修改，提请 DESIGN.md §2.1 评审 |
| `probe/test_flceg_a5_smoke.cpp` | 移除心跳/探针回读；保留 BT=0 输出位指纹诊断 |

### 验证结果（终验，2026-11-21）

**连续 3 轮全量冒烟（容器 w30038782 NPU，官方安装链路）：4 用例 × 2 输出全 PASS，3 轮结果逐位一致（确定性输出）**

| Case | inputGradOut | weightGradOut | 备注 |
|------|-------------|---------------|------|
| BT=8 V=128 H=4 | PASS（maxAbsErr 5.0e-4） | PASS（maxAbsErr 5.8e-4） | U 8 行全量正确物化（ws scan FOUND @16MB） |
| BT=1 | PASS（1.7e-4） | PASS（1.4e-4） | U 正确 |
| BT=13（位图尾块） | PASS（4.8e-4） | PASS（4.3e-4） | U 正确（onehot −1 定位写生效：row5[1]=−1.0） |
| BT=0 | PASS（空输出） | PASS（全 0，Fill 清零生效） | - |

容差口径：atol=rtol=2^-9、matched_ratio≥0.99、max_abs_error≤0.1（spec fp16）。

诊断证据（探针 v2，已随修复移除）：AIV 分区 64 核全部进入用户入口并完成 vecStage
（`blockIdx∈[0,64)、ration=2、ubSize=253952B、done=YES`）；KFC GEMM 服务端/客户端链路正常。

### 对 POC_CONCLUSIONS.md 的修订

- P1-14「MIX AIV 分区执行」：❌ → **✅ 闭合**（根因为部署产物陈旧 + 两处次生 bug，非 custom 包路径
  机制限制；「custom 包 + 950 MIX 无成功先例」的推断不成立——本算子即为先例）。
- P1-11「MIX 任务类型定稿 KERNEL_TYPE_MIX_AIC_1_2」：确认正确，但需补充部署纪律（见下）。
- P3-5「端到端编排正确性」：❌ → **✅ 闭合**（4 用例 golden 全过）。
- **新增部署纪律**：每次重编后必须经官方 .run 安装器部署并校验 vendors 产物 md5 与构建产物一致
  （makeself.log 只记录安装器动作，手工拷贝/伪安装不留下记录；本 issue 即因此旧产物滞留翻车）。

## 重试记录（攻关过程存档）

1. **R1 差分实验**（路线 1）：dump built-in conv3d_transpose_v2 与本算子 vendors 产物的 ELF meta +
   kernel json——锁定 ration 1:2 vs 1:1 差异；进一步比对 .run 内嵌 payload md5 与 vendors md5 不一致
   → 根因 1 定位（约 17:38-17:44）。
2. **R2 重新部署 + 冒烟**：官方安装器重装 → AIV 心跳落盘、BT=1 U 物化 + golden PASS；暴露 BT=8/13
   U 部分丢失、BT=0 未清零（17:44-18:08）。
3. **R3 探针 v2 定界**：U 后余量区 8-slot 分片探针（入口/完成双标记）→ BT=8 仅 row0 未写出
   （首跑 0、二跑残留）→ 指向写出侧竞争；BT=0 输出全 junk → 指向 kernel 未发射（18:08）。
4. **R4 API 纪律比对**：api-pipeline「跨 pipe 事件同步」条款命中 → 根因 2；op_api 空短路分支分析 +
   convolution_backward 先例 → 根因 3（18:10-18:20）。
5. **R5 修复 + 终验**：三处修复 + 探针移除 → 全链重编 → 官方安装 → **连续 3 轮 4 用例全 PASS**
   （18:21-18:45）。

## 复现工程

- 代码：本仓 `matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/`（修复后版本）
- 冒烟：`probe/test_flceg_a5_smoke.cpp`（含 U 位模式全 workspace 扫描 + BT=0 位指纹诊断）
- 步骤：见 `probe/POC_CONCLUSIONS.md`「冒烟测试基线」节（含日志开关）
