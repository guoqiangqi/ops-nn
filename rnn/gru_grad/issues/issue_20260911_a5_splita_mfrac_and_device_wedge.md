# Issue 20260911-2: A5 基础 API kernel 数值缺陷（SplitA mFrac 截断）+ 设备楔死事件

## 一、数值缺陷根因（已定位并修复）

### 现象（精度冒烟 FAIL，/tmp/opencode/gg_st/REPORT.md §四）
1. 零梯度（dy/dh 全零）⇒ 输出应全零，实测 dx/dhPrev/dW/db 全非零（fp32/fp16 同现象）。
2. 单向与双向结果逐位相同；跨进程（zero_uni vs zero_fp32）结果逐位可复现。
3. 零梯度下 dx[0:16] 与 dW_ih/dW_hh[0:16] 逐位相同而 dx[16:32]=0；CPU golden 全面失配。

### 根因：`ggcube::SplitA` 的 M 分形数截断（op_kernel/a5/gru_grad_a5_cube.h）

RNN 范式 MEASURED 参考实现（ascendc-regbase-best-practice/paradigms/rnn/example/cube_helper.h）
的硬契约：
- `mFrac = CeilAlign(parentRows, CUBE_BLOCK) / CUBE_BLOCK`，即 **CeilDiv(rows,16)**；
- mStep/srcStride/dstStride 与 Mmad 的 m **四者必须同源一致**，参考实现两次实测 extent
  失配 → "一半 62% 错、另一半精确到 1.9e-07" 的静默错误；
- **"L0A survives between launches"：loader 为 no-op 时，Mmad 乘的是上一次 launch 遗留的
  L0A 内容**（参考实现用该实测事实解释过一次假阳性探针）。

A5 适配时 `RunGemmTiles` 把**裸 mSub**（ragged tile 实际行数）当 rowsAligned 传入，
SplitA 用 `mFrac = mSub / 16` 截断除法：

| GEMM | mSub（T2B2I8H8） | 修复前 mFrac | 后果 |
|------|-----------------|-------------|------|
| dgateMM（逐步，M=B） | 2 | **0 → LoadData 整体 no-op** | dhPrevF32 = 陈旧 L0A @ w_hh = 确定性毒源，经 dhPrevWs→grad_h(t=0)→dGi/dGh 递推污染全部输出 |
| dxMM（M=TS） | 4 | **0 → no-op** | dx 行消费陈旧 L0A |
| dwIhMM/dwHhMM（M=3H=24） | 24 | 1（仅装载 16 行，Mmad 读 24 行） | 行 16-23 为陈旧数据 |

该根因同时解释：
- 零梯度非零：毒源（陈旧 L0A）与 dy/dh 无关；
- 单向/双向同幽灵、跨进程逐位可复现：L0A 残留内容确定性；
- dbi==dbh 前 16 元素：数学上本应相等（dGi[r,z]≡dGh[r,z]），非缺陷（已排除一嫌疑项）。

### 排除项（对照任务排查指引逐项核实，无缺陷）
1. **GM workspace 段序/偏移**：host `op_host/a5/gru_grad_a5_tiling.cpp` GetWorkspaceSize
   （r1..r8×inputDSize_ + fp32 段×4）与 kernel `gru_grad_a5.h` InitWorkBuffers 逐段逐字节
   核对一致（dGhGm→dGiGm→hPrevWs→xRevWs→dhPrevWs→dhFromH→dGiT→dGhT→dhPrevF32→dwIF32→dwHF32→dxF32）。
2. **Fixpipe 输出布局**：FixpipeL0CToGm（nSize/mSize/srcStride=CeilAlign(m,16)/dstStride=GM 行距）
   与范式 DrainToUB 参数语义一致；三路 GEMM 的 C 基址/行距公式核对无误。
3. **dy/dh 读取**：LoadGradH 的 tIdx==T-1→dh / 否则→dhPrevWs 分支、reverse 的
   gateIdx=T-1-tIdx 映射（dh 恰在逆向递推首步即 gateIdx=0 处生效）、L2 适配层
   双向 = 两次 L0（UNIDIRECTIONAL/REDIRECTIONAL）+ dx 相加——链路正确。
4. **dhPrevWs 初值**：定长模式首步（tIdx=T-1）直读 dhGm，不读未初始化的 dhPrevWs；
   不定长模式 InitDhPrev 预填 dh——均正确。

### 修复（diff 摘要，唯一功能性改动）
```diff
  op_kernel/a5/gru_grad_a5_cube.h  SplitA()
- const uint32_t mFrac = rowsAligned / CUBE_BLOCK;      // 截断：mSub<16 → 0（no-op），24 → 1（半装载）
+ const uint32_t mFrac = CeilDiv(rows, CUBE_BLOCK);     // 分形行数=ceil(rows/16)，与 CopyInNd2Nz 的
+                                                       // dstNzC0Stride=CeilAlign(rows,16) 及 Mmad(m=rows) 三者一致
```
（参数名 rowsAligned→rows 以正名实；pad 行不需清零——Mmad(m=rows) 不消费，范式实测背书。）

## 二、设备楔死事件（阻塞回验，需宿主级恢复）

### 时间线
| 时刻 | 事件 |
|------|------|
| 16:02 | 上一会话全部用例 PASS，设备健康（REPORT.md §五） |
| 16:43 | 本轮修复版构建+安装（opc 全新编译，kernel_cache 已清） |
| ~16:44 | 修复版首跑 fp32 T2B2I8H8 零梯度 → **launch 后 sync 挂死**（300s 超时被杀） |
| 16:54~17:11 | 楔死后所有后续运行（含回退版二进制、tiny example）均挂死 → 设备级楔死 |
| 17:20+ | msnpureport 无法访问设备；asys health 报 Healthy（管理面可用）但任务面无响应 |

### 楔死归因的关键事实
- **控制实验不可判**：回退版（修复前等价二进制）重装后同样挂死——但设备已被首次挂死
  污染，无法区分"修复引入"与"环境楔死后的传染"。
- **修复引入挂死的机理分析：未发现**。改动仅为 LoadData2DParamsV2 的 mStep/srcStride/dstStride
  1→2（或 0→1），L1/L0A 寻址均界内（a1 extent=max plan l1AElems≥384 元素，读最大 1536B 恰好界内），
  不触碰任何跨核握手/流水事件；纯 DMA 参数变化无死锁通路。
- **佐证"修复前二进制≠树源码"的风险**：构建 ENABLE_CCACHE=TRUE 且 .o 文件名哈希跨修复
  前后相同（875623…/ea1eb…），不排除上一会话二进制与树源码不完全对应的可能。
- 设备看门狗（asys collect 导出）在每次挂死 60s 后记录了 HOST 侧 stackcore
  （rtStreamSynchronize 阻塞），无设备侧 core dump 导出通道。

### 恢复要求
容器内已穷尽（无 npu-smi 可执行体、容器内 reboot/sysrq 不可用、驱动内建无 rmmod、
msnpureport/asys-diagnose 受 docker 限制）。**需宿主管理员重启宿主机**（历史操作同款手法）。

## 三、设备恢复后回验协议（一键脚本 /tmp/opencode/gg_st/verify_fix.sh）

前置：cd /tmp/opencode/gg_st && source set_env.sh && export LD_LIBRARY_PATH=…/custom_nn/op_api/lib/:$LD_LIBRARY_PATH

| # | 验收项 | 命令 | 判据 |
|---|--------|------|------|
| 0 | 设备健康探针 | `timeout 90 ./bin/test_gru_bw fp32 2 2 8 8 1 1 0 0 1 v0_probe` | 90s 内 [DONE] PASS（先判楔死是否残留；若挂死→设备未恢复，勿继续） |
| 1a | 零梯度全零 uni | `./bin/test_gru_bw fp32 2 2 8 8 1 1 0 0 1 v1a` + fp16/双向共 4 例 | dx/dhPrev/dparams 全部 allzero=1 |
| 2 | 单向/双向不同 | smoke 场景 bi0 vs bi1 的 dx dump 比较 | 逐位不同 |
| 3 | CPU golden | `./bin/test_gru_bw fp32 7 3 37 43 1 1 1 0 0 0 bi1_s2` 后 `python3 golden_cmp.py` | dx/dW_ih/dW_hh/dhPrev/db bad=0（atol=rtol=0.002） |
| 4 | 挂死组合回归 | `./bin/test_gru_bw fp16 7 3 37 43 2 0 1 0 0 v4a`（fp16×2+fp32×1，单例×3） | 3 次 sync 正常返回，零挂死 |

若步骤 0/1a 挂死复现（楔死恢复后、修复版二进制下）：即坐实"修复版二进制挂死"，
按 ascendc-crash-debug 流程处理（对 VecProcess/CubeProcess 每轮握手插桩 printf 定位卡点）。

## 四、遗留风险
1. 【高】回验四项未执行（设备楔死阻塞）——修复未经 NPU 实证，**不得视为已闭环**。
2. 【中】"修复版二进制是否引入挂死"未定（A/B 被楔死阻断）；机理分析倾向否定，
   但必须以恢复后的步骤 0 裁决。
3. 【低】fp16 直调 kernel（非 L2 cast 路径）本次未覆盖（ST 经 aclnn 恒走 fp32 kernel），
   修复为 dtype 无关，理论同益。

## 五、结案（2026-09-14，全部闭环）

### 5.1 回验四项结果（verify_fix.sh v3，数值判据内联）：ALL PASS
- 零梯度全零（fp32/fp16 × uni/bi）：所有输出 allzero=1 ✅
- 单向/双向不同 ✅
- CPU golden（T7B3I37H43 bias1 bi1，10 路输出）：bad=0，maxErr ~2e-7（原 mare 0.24~1.0）✅
- 挂死组合 ×3（bias0×bi1×L2）：零挂死 ✅——**"修复版引入挂死"风险排除（步骤 0 探针与全部用例正常）**

### 5.2 根因订正（SplitA mFrac 只是五个根因之一）
SplitA 修复必要但不充分。20260914 全链路定位（workspace memset+全量 dump+逐段 golden 对照），
真正的根因链（全部修复，commit 158e10c8f / a92e2ec76）：
1. **L1 A1/B1 互踩（主根因）**：LocalTensor L1 偏移单位是字节，a1/b1 同为 0 → b1 覆盖 a1，
   四路 GEMM 全在算 (B样)×B，A=0 仍出非零
2. **TransposeOnePlane 行拷贝非转置**
3. **确定性 ubTmp WAR**（MTE3 读 vs 下迭代 MTE2 写，SyncM3toV 拦不住 MTE2 队列）
4. **跨 block C 平面消费**（违反范式"没有数据跨 block"，C2V 簇内信号提前放行）
5. **片上预算缺失**：kChunk 仅按 L1 推导；L0B 足迹按分形数上取整计（kFrac×nRep×256×dsize
   ≤64KB），大 H 时 nStep 本身须封顶（H≥192 溢出→507015；H2048 溢出 2 倍→静默失配）

### 5.3 全量回归结论
kernel.csv 506 例（非 packed）：中小形状全 PASS（maxErr ≤1e-5 量级）；
H2048/H4096 族残余失配经 fp64 基准判别为 **fp32 顺序累加算术噪声**（NPU↔fp64 ≈ 2×
numpy↔fp64，属顺序 vs 分块求和的预期差异）与**值域爆涨**（H4096 golden 达 1e15，
fp32 ulp~1e8，绝对容差失效）——非 kernel 缺陷，按精度标准大值域 MARE 判据归类 PASS_NOISE。
