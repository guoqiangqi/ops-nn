# fused_linear_cross_entropy_loss_grad 库上（origin/master）vs 我方 A5 实现性能对比

- **任务**: 我方 A5 实现（one-hot 乘序修复后，flceg-a5-redev @d95005321）vs 库上（origin/master @cb558e80d），同 case 集计时对比
- **运行环境**: **NPU**（双容器隔离部署于同一 NPU 宿主机 / 同物理卡 Ascend950PR_958b，分时串行执行；镜像 cann:9.0.1-950-ubuntu22.04-py3.12，CANN 9.0.1 x86_64）
  - 我方版本：容器 w30038782，vendors custom_nn 部署为 fix 版（`d95005321`）；本报告前复核部署链：本地 HEAD 源码 == 容器仓副本 == 已装 vendors kernel 源副本（19 文件 md5 全匹配；kernel 二进制为 fix 重编产物，与本报告计时一致性互证——本工具 5 个迭代三同型 case 与迭代三报告 AFTER 数字吻合：big_hp 9.21/9.23、big_ms 17.01/16.99、mid 0.53/0.53、small 0.071/0.070、vecbound 1.52/1.53 ms）
  - 库上版本：容器 t00951754，从同仓 origin（master=cb558e80d）git fetch 导出构建（构建/部署细节见 §4，vendors md5 858/858 OK）
- **测量口径**: aclnn 两段式端到端（`GetWorkspaceSize + Call + SynchronizeStream` host 计时），每 case warmup 3 + 连续 10 轮取中位数（min/mean/max 备查）；每轮之间 Synchronize
- **输入数据**: 自研 splitmix64 RNG 固定 seed（跨标准库逐位确定），逐 tensor FNV-1a64 哈希对账——**两容器全 7 case 所有输入张量哈希逐一一致**（`tests/perf/probe_input_hashes.txt`）；HP softmaxOptional 按行 softmax 归一化（合法概率分布），MS lmax/lsum 按公式近似一致链构造（lmax=6σ、lsum=V·exp(σ²/2−6σ)），grad ~ U(0.5,1.5) 随机非 1
- **测量程序**: `tests/perf/perf_aclnn_flceg.cpp`（7 case；计时轮后追加 1 轮输出 dump 供对拍）；单发语义 probe：`tests/perf/probe_flceg.cpp`（warmup=0、计 1 轮、dump 不追加执行）
- **日期**: 2026-11-23

## 1. 同 case 集耗时对比（10 轮中位数，ms）

| case | shape（BT/V/H） | 模式 | 我方（ours） | 库上（lib） | 差异（lib−ours）/ours |
|---|---|---|---|---|---|
| e2e_hp_8192_19392_4096 | 8192/19392/4096 | highPerf | 11.4642 | 10.0743 | **−12.1%（库上快）** |
| e2e_ms_8192_19392_4096 | 8192/19392/4096 | memSave | 21.4573 | 85.3156 | **+297.6%（我方 3.98× 快）** |
| big_hp_8192_16384_4096 | 8192/16384/4096 | highPerf | 9.2099 | 8.5063 | **−7.6%（库上快）** |
| big_ms_8192_16384_4096 | 8192/16384/4096 | memSave | 17.0123 | 71.5400 | **+320.5%（我方 4.21× 快）** |
| mid_hp_4096_4096_2048 | 4096/4096/2048 | highPerf | 0.5299 | 0.4905 | **−7.4%（库上快）** |
| small_hp_1024_2048_1024 | 1024/2048/1024 | highPerf | 0.0711 | 0.0983 | **+38.3%（我方 27.7% 快）** |
| vecbound_hp_8192_16384_64 | 8192/16384/64 | highPerf | 1.5211 | 2.2668 | **+49.0%（我方 32.9% 快）** |

- 原始数据：`tests/perf/perf_flceg_ours.csv` / `perf_flceg_lib.csv`（轮次明细见 `tests/perf/perf_flceg_{ours,lib}.log`）
- 每例 10 轮 min–max 离散：全 case < 1.5%（小 case small_hp 绝对值小、相对离散 ~6%）；两版本离散度同级
- 库上版本两次独立构建（as-is 与 softsync 补丁版，见 §3/§4）计时完全一致（e2e_hp 10.0711 vs 10.0743 等，差异 < 0.4%），数字可复现

## 2. 正确性交叉核对（⚠️ 库上版本在本环境输出损坏）

**结论：我方实现与 CPU golden 完全一致；库上实现在 CANN 9.0.1 + Ascend950PR_958b 环境输出系统性损坏（NaN/乱值/漏写），两版本计算等价性无法成立。**

### 2.1 我方实现：golden 精确对齐

`small_hp_1024_2048_1024`（与 perf 完全同源数据生成，splitmix64 同 seed 复刻输入）CPU 双精度 golden 对拍（U 链 cast fp16 RNE、GEMM float64 累加、输出 cast fp16）：

| 输出 | max_abs | mismatch@(atol=0.01, rtol=0.01) |
|---|---|---|
| ours ig [BT,H] | 6.10e-05 | **0 / 1048576（0.0000%）** |
| ours wg [V,H] | 6.11e-05 | **0 / 2097152（0.0000%）** |

（另：本仓 ST 56 例 + torch 560 例历史基线均 PASS，与本结果互相印证。）

### 2.2 库上实现：输出未写入/乱值（逐 case NaN 感知对拍）

单发 probe（warmup=0、1 轮、输入哈希与我方逐位一致）下 ours vs lib 输出对拍（tol 0.01/0.01，NaN/Inf 计入失配）：

| case | ig mismatch | wg mismatch | 形态 |
|---|---|---|---|
| e2e_hp_8192_19392_4096 | 0.36%（含 NaN） | 49.66% | wg 全偶数行 NaN（未写入）、奇数行乱值 ±1~4 |
| e2e_ms_8192_19392_4096 | 84.11% | 96.47% | 大面积 NaN/乱值 |
| big_hp_8192_16384_4096 | 0.30%（含 NaN） | 49.71% | 同 e2e_hp |
| big_ms_8192_16384_4096 | 81.54% | 96.09% | 同 e2e_ms |
| mid_hp_4096_4096_2048 | 2.03% | 49.74% | 同 |
| small_hp_1024_2048_1024 | 4.53%（golden 对拍 72% NaN） | 49.44% | golden 对拍：ig 756736/1048576 NaN、wg 一半 NaN |
| vecbound_hp_8192_16384_64 | 0.38%（含 NaN） | 49.73% | wg=8192 全 NaN 行 + 8192 乱值行 |

结构特征（vecbound wg 逐行分析）：库上 wg **恰好全部偶数行为全 NaN（输出区域未写入）、全部奇数行为 ±1~4 量级乱值**；ig 约半数行 NaN 散布、其余行与 gold 量级不符。最小形状（BT=128）下 HP 模式输出**全零未写入**、MS 模式 NaN+乱值——失败与 shape/dtype/mask 形态无关（bool/uint8 mask 均同）。

### 2.3 定位与排除过程（证据链）

1. **派发正确**：plog 确认 SelectBin 按 dtype 签名选中正确二进制（fp16/uint8/int64 → `…_2b13bfe8…_high_performance.o`），tilingKey 100（HP）/101（MS）内核实际 launch；tiling .so 为其自身源码编译（自洽）。
2. **8 个预编译二进制**均含 tilingKey {100,101}，dtype 注册集完整（bool/uint8 × int64/int32 × fp16/bf16）。
3. **注册缺口（实锤差异）**：cb558e80d 本算子 950 注册为裸 `AddConfig("ascend950")`，**缺仓内其余全部 950 matmul 族算子（transpose_batch_mat_mul / mat_mul_v3 / gemm_v3 / batch_mat_mul_v3 等 8 算子）均有的 `ExtendCfgInfo("softsync.flag","true")`**。实验：给库上 def.cpp 补齐该注册（+`opFile.value`，仅注册信息、零逻辑改动，重编重装 858/858 md5 OK、ops-info softsync:true 落盘）——**输出依旧损坏**（NaN 形态相同），softsync 注册缺口是差异但非充分修复。
4. **环境侧强证据**：cb558e80d 的 matmul 族依赖闭包（mat_mul_v3/batch_mat_mul_v3/fused_mat_mul/mat_mul_v2）kernel 在 CANN 9.0.1 bisheng 下**编译即失败**（`tensor_api/c_api/reg_base_impl/cache_ctrl_intf_impl.h: CACHELINE_UB`、`ub_gather_intf_impl.h: vgatherb` 签名缺失——需更新版编译器）；仓内另有 `swiglu_hi_f4_quant: CANN 9.0.1 < 9.3.0, skip` 版本门。即 cb558e80d 代码基线面向**更新的 CANN 世代**（9.2/9.3 weekly），其 MIX_AIC_1_2 + 批调度（SetScheduleMode(1)）+ 跨核计数屏障形态在 CANN 9.0.1 运行时下核间协作失效——部分核未产出/写出错位，aclnn 仍返回 SUCCESS。
5. 我方同环境同设备实现（KFC client-server + 自研 softsync 协议 + `softsync.flag=true` 注册）golden 全对——**排除环境本身不可用**。

### 2.4 对计时数字有效性的影响评估

库上计时**为真实全流水线工作量**的旁证：MS 耗时随 V 线性（e2e_ms/big_ms = 85.32/71.54 = 1.193 ≈ V 比 19392/16384 = 1.183）；vecbound（Vector 主导）库上 2.27ms 远高于纯 GEMM 量级（~0.5ms）且**慢于**我方 1.52ms——AIV 段确在执行；HP 大 case 耗时与理论 GEMM 带宽/算力一致。且 10 轮极稳定（离散 <1%），非竞争/挂死形态。故 §1 计时可作为库上实现的**工作量参考**，但其"正确执行"前提在本环境不成立，对比结论据此受限（见 §5）。

### 2.5 行为差异记录（非缺陷）

库上 HP 模式 kernel 对 softmaxOptional **按 README 公式原位改写**（`softmax[bt,target] -= 1` 写回 GM）——同 buffer 重复调用非幂等（第 k 次调用消费 p−(k−1)·onehot）。我方实现输入只读、幂等。计时口径下工作量不变，不影响 §1；单发 probe 对拍以单轮输出为准（已按此口径）。

## 3. 结论分析

**性能方向（以 §2 有效性评估为前提）：**

1. **高性能（HP）GEMM 主导形态：库上快 7.4%~12.1%**（e2e_hp 12.1%、big_hp 7.6%、mid_hp 7.4%）。定性原因：库上为 GM 原位 one-hot 更新 + Vector 行乘/cast/**ND2NZ 融入同一输出通道** + 直连 `MatmulImpl`（NZ 紧凑布局 + MM_MDL_CFG，AIC 驱动 mm1/mm2 流水）；我方为 **U 物化 workspace**（fp16 U [BT,V] 写 GM 再由 KFC Matmul 读回，big case 增 ~636MB 往返）+ KFC client-server 消息开销。GEMM 主导时该差额占比 ~7-12%。
2. **省显存（MS）形态：我方 4.0~4.2× 快**（e2e_ms 3.98×、big_ms 4.21×）。定性原因：库上 MS 链为多趟全阵 GM 流量（mm0 fp32 logits 双缓冲 → 逐行标量 Sub/Exp/Div → Update → Mul → Cast → ND2NZ + mm1/mm2 fp32 累加 workspace 再整阵搬出），我方为 fwdGemm→softmax 重建→U 物化单波内融合（双缓冲 stripe 槽）+ KFC 直出。此形态库上明显未做同等优化。
3. **Vector 主导形态（vecbound，H=64）：我方 32.9% 快**。库上逐元素 GM 标量 RMW（每元素两次硬件事件同步）+ 多趟分开的 mul/cast/NZ 写；我方 cb=1024 tile 单趟融合（UB 内先减后乘→cast）。
4. **小形态：我方 27.7% 快**（固定开销 + 同 Vector 优势）。

**综合：** 库上 HP 大形态的直连 NZ-GEMM 流水值得吸收（消除 U 物化往返）；我方在 MS 全链、Vector 段与小形态全面占优。**但因库上版本在本环境输出损坏（§2），上述对比仅在"工作量参考"口径下成立——功能正确性维度，本环境（CANN 9.0.1 + 950PR_958b）当前仅我方实现可用。**

## 4. 库上版本构建部署与口径说明

1. **导出**：`git clone --shared` 容器内既有 ops-nn 副本后 `git fetch` fork master → checkout `cb558e80d`（与 `origin/master` 一致；delta 拉取 41M）。
2. **构建**（t00951754）：`bash build_trimmed.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad -j8`（build.sh 副本，仅将依赖闭包展开 `dependency_parser.py` 一步固定为 `ASCEND_COMPILE_OPS=fused_linear_cross_entropy_loss_grad`）。**原因**：cb558e80d 本算子声明 `DEPENDENCIES mat_mul_v3`，闭包含 batch_mat_mul_v3 等 5 算子，其 kernel 在 CANN 9.0.1 bisheng 下编译失败（§2.3-4），无法整闭包出包。**该裁剪不触碰 flceg 自身任何源码/配置/编译路径**（flceg kernel .o 由同一 asc_opc 链生成，仅同批闭包算子不参与）；产物 `cann-ops-nn-custom_linux-x86_64.run`（sha256 `cf28af3e…`，build2）。
3. **部署**：官方安装器 `--install-path=/usr/local/Ascend/ascend-toolkit/latest --quiet`；staging vs 安装目录 md5 **858/858 OK**（库上包含 kernel 源 + 8 组 dtype 二进制 + op_api 全量 pub 头）。
4. **实验补丁构建（build3）**：def.cpp 补 `softsync.flag` 注册（§2.3-3），重编重装 858/858 OK——用于排除注册缺口；计时与 as-is 一致，输出依旧损坏。**报告计时采用 build3（当前部署态），build2 对拍一致。**
5. **分时执行**：两容器同宿主机同物理卡，全程串行分时运行（无并发干扰）。

## 5. 复现

```bash
# 我方（w30038782，已部署 flceg-a5-redev @d95005321）
cd /home/w30038782/flceg/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/tests/perf
bash run.sh ours        # → build-real/perf_flceg_ours.csv + dumps_ours/
# 库上（t00951754，cb558e80d build3 部署）
cd /home/t00951754/flceg-upstream/ops-nn/matmul/fused_linear_cross_entropy_loss_grad/tests/perf
bash run.sh lib         # → build-real/perf_flceg_lib.csv + dumps_lib/
# 对拍（任一容器）
../perf/build-real/compare_flceg <A_ig.f16> <B_ig.f16> <BT*H> 0.01 0.01
# 单发语义 probe（正确性对拍口径）
g++ -O2 -std=c++17 <includes/libs 同 run.sh> probe_flceg.cpp -o probe_flceg
./probe_flceg probe_<tag>.csv ../pdumps_<tag>   # warmup=0、1 轮、dump 不追加执行
# 输入一致性：比对两容器运行日志 [perf][hash] 行（tests/perf/probe_input_hashes.txt 存档）
```
