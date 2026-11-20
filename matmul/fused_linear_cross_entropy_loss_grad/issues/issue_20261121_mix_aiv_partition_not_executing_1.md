# Issue: 950 自定义算子包 MIX kernel 的 AIV 分区不执行（迭代一 A1-Main 阻塞）

- **编号**: issue_20261121_mix_aiv_partition_not_executing_1
- **类型**: 运行时阻塞（算子功能不可用）
- **创建**: 2026-11-21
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

## 嫌疑方向（待续查）

1. custom 包路径下 MIX kernel 的 AIV 分区发射条件（functionEntryFlag/VF 入口注册缺失？）
2. taskRation 解析不一致（ELF 2 vs launch 1）对设备侧 dispatch 的影响
3. shmem/dynUBuf 配置（shareMemSize=8192 / dynUBufSize=0）是否使 vec 分区无法进入用户态

## 复现工程

- 代码：本仓 `matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/`（含心跳探针的当前版本）
- 冒烟：`probe/test_flceg_a5_smoke.cpp`（含 AIV 心跳回读 + U 位模式全 workspace 扫描）
- 步骤：见 `probe/POC_CONCLUSIONS.md`「冒烟测试基线」节（含日志开关）

## 建议后续

1. 最小复现工程向 CANN 运行时侧咨询 custom 包 950 MIX 的 AIV 发射条件（附本 issue 证据链）；
2. 差分 built-in conv3d_transpose_v2 与本 kernel 的 launch/ELF 元数据（functionEntryFlag 等）；
3. 若确认 custom 路径不支持：评估 TPL 非模板入口重试 / 双 kernel 编排（需 op_api 共享层修改评审）/
   AIC_ONLY + Cube 向量化兜底。
