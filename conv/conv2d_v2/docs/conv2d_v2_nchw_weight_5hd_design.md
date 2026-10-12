# conv2d_v2 NCHW 场景 Weight 5HD 数据通路设计方案

- 版本：v1.0
- 目标芯片：Ascend 950PR / 950DT（dav-3510，非融合核，MIX_AIC_1_2）
- 范围：NCHW fmap + NCHW filter + M 模式（outputOrder = M_MODE）的 weight 预处理通路改造

---

## 1. 背景与目标

### 1.1 目标用例（验收标准）

```bash
cd /home/z00620166/ops-test-kit
python3 -m ttk kernel -i 8_8_v2.csv \
    --plugin /home/z00620166/ops-nn/conv/conv2d_v2/tests/assets/golden.py \
    -t Conv2dV2_test_09_22 -d false -c
```

| 项     | 值                                                                |
| ------ | ----------------------------------------------------------------- |
| x      | (1, 256, 80, 80) NCHW fp16                                        |
| filter | (256, 256, 3, 3) NCHW fp16                                        |
| y      | (1, 256, 80, 80) NCHW fp16                                        |
| 属性   | strides=1x1, pads=1, dilations=1, groups=1, pad_mode=SPECIFIC     |
| 派生量 | COUT=256, CIN=256, KH=KW=3, HW=9, C0=k0=16, C1=16, K=CIN×HW=2304 |

该用例当前在旧路径（WeightUbTrans vgather / AIC Dn2Nz）上已 PASS。本任务为**数据通路架构改造**：
weight 先由 vector 转成 5HD（NC1HWC0）落 GM，cube 再从 GM Nd2Nz 搬到 L1。验收 = 新路径下同一用例
PASS 且精度达标（mix_tolerance）。

### 1.2 参考工程

| 参考工程                           | 复用内容                                                                                                                                             |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `121_test/nchw25hd`              | AIV 侧 NCHW→5HD 转换三段流水（MTE2 DataCopyPad 32B 超读 + TransDataTo5HD + MTE3 strided 写出）、UB 双缓冲、地址公式                                 |
| `121_test/conv2d_weight_mix_5hd` | AIC 侧 Nd2Nz（5HD→L1 FZ）参数推导、V→C mode-2 同步挂 PIPE_MTE3                                                                                     |
| `121_test/mix12_multiround_sync` | 多轮同步协议：round id=g&1、V→C/C→V 同 id 双向、信用量 2、mode-0 全核 barrier（固定 id）、AIC 单 Wait 聚合 2 个 AIV subblock、flag id 槽位碰撞规则 |

---

## 2. 现状分析（已核实结论）

1. **BL1 布局契约**（由 `WeightND2NZTools::TransND2NZ` 的 dst strides 与 `LoadBL1Data` Dn2Nz 参数双向验证）：

   ```
   BL1 = [k1 = ci1*HW + hw][n][c0 = ci%16]
   ```

   即 k1 分形 = 固定 (c1, hw)，c0 维是 16 个 ci。conv2d_weight_mix_5hd 产出的 FZ 布局
   `fz[c1, hw, n, c0] = weight[n, c1*16+c0, hw]` 与此**逐位一致**——本设计正确性的基石。
2. NCHW filter 当前 3 条路径：small-kernel（AIC_ONLY）、WeightUbTrans（AIV vgather ND→NZ 直写 L1，
   MIX_AIC_1_2）、通用 Dn2Nz（AIC MTE1 随路转换）。本测试 shape（kh*kw=9、K 放不进 BL1、pbBL1=2）
   命中 WeightUbTrans M 模式 SEL。
3. Kernel 入口的 `GM_ADDR workspace` 目前完全未使用；host 固定分配 16MB
   （`GetWorkspaceSize`，conv2d_v2_base_tiling.cpp:533，MIN_WORKSPACE_SIZE=16MB）。
4. tiling key 由 kernel/host 共用的 `ASCENDC_TPL_ARGS_DECL`（conv_tilingkey.h）决定；
   `WeightUbTrans` 为 1 bit（CLOSE/OPEN），其 OPEN SEL 仅在 `FORMAT_X==NCHW && FORMAT_FILTER==NCHW`
   下编译。
5. M 模式 AIC 嵌套（conv_iterate_m_mode_impl.h）：
   `mL0 → nL0 → mAL1 → batch → nBL1 → k-sweep(kBL1Iter)`，
   `ReduceK` 中 `kIter % multiKBL1 == 0` 每个 k-sweep 都触发 BL1 装载 →
   **cube 装载次数 S = R × k-sweep 次数 ≥ R（R = 真实 chunk 数），重访是常态**。
6. block 的 weight N 偏移：`weightStartAddr = nIdxStart * CIN * HW`（conv_common.h:252），
   nIdxStart 在 ctx 可得。

---

## 3. 总体数据流

M 模式，MIX_AIC_1_2，32 block = 32 AIC + 64 AIV：

```
filter GM (NCHW [COUT,CIN,KH,KW])
   │  每轮 = 第 g 个 kBL1 chunk（c1 ∈ [g*c1Cnt, +c1Cnt)）
   │  [64 AIV 全体分摊 N(COUT) 方向] aivIdx = GetBlockIdx() (0..63)，各转 COUT/64 个 n
   │    MTE2 DataCopyPad → UB → TransDataTo5HD → MTE3 → GM 5HD 第 g 轮 c1 切片
   │  CrossCoreSetFlag<0, PIPE_MTE3>(BARRIER_ID=2)   ← 本 AIV 本轮落盘完成（到达）
   │  CrossCoreWaitFlag<0>(2)                        ← 等 launch 内全部 64 AIV 到达
   │  CrossCoreSetFlag<2, PIPE_MTE3>(s&1)            ← 通知本 block AIC（s = 装载序号）
   ▼
GM workspace + 16MB：完整 5HD weight [COUT, C1, HW, C0]，各轮写互不相交的 c1 切片，永不覆写
   │  [AIC] CrossCoreWaitFlag<2>(s&1)   （聚合本组 2 AIV 的 Set；Set 在全核 barrier 后 → 全 N 已落盘）
   │  [AIC] MTE1 Nd2Nz（每 c1 一次）：本 block n-slice × 第 g 轮 c1 → L1 BL1 slot（FZ 契约布局）
   │  [AIC] CrossCoreSetFlag<2, PIPE_MTE1>(s&1)      ← 回执（流控：信用量 2）
   ▼
L1 BL1(NZ) → LoadBL0 → L0B → Mmad → fixpipe（全部不变）
```

要点：

- **全核协同转换**：每轮全部 N 方向由 launch 内全部 64 AIV 分摊转换，全核 barrier 之后才允许
  cube 搬运（AIC 的 n-slice 由其它 block 的 AIV 转换，必须全核同步）。
- **5HD 区域永不覆写**：完整 5HD weight 常驻 workspace，AIC 重访旧 chunk 无需任何数据同步。

---

## 4. Workspace 设计

- Host `GetWorkspaceSize`（conv2d_v2_base_tiling.cpp）修改为：

  ```
  workspaces[0] = MIN_WORKSPACE_SIZE + orgCo × C1 × HW × C0 × sizeof(WeightT)
  ```

  本用例 = 16MB + 256×16×9×16×2B ≈ 17.2MB。
- Kernel 侧 5HD 基址 = `workspace + MIN_WORKSPACE_SIZE`。
- 5HD 全局布局：`addr(n, c1, hw, c0) = ((n*C1 + c1)*HW + hw)*C0 + c0`，n 行距 = `C1*HW*C0`。
- 第 g 轮写入切片：c1 ∈ [g*c1Cnt, +c1Cnt)，各轮互不相交。

---

## 5. Vector 侧设计

### 5.1 轮次与转换量（vector 只感知 kBL1）

```
cExtentPerRound = kBL1 / (kh*kw)          // 每轮通道数（kBL1 使用前先除 kh*kw）
c1CntPerRound   = cExtentPerRound / k0    // 每轮 c1 tile 数
R               = CeilDiv(CIN × HW, kBL1) // 真实转换轮数（尾轮 c1Cnt 收敛）
```

AIV 不需要 kAL1/nBL1/multiNBL1 等 L1 tiling 细节，只需 kBL1、kernelHxkernelW、COUT/CIN/HW
及自身 aivIdx。

### 5.2 N 方向分摊

```
aivIdx = GetBlockIdx()                    // 0..63（MIX_AIC_1_2 官方语义）
nShare = COUT / 64（尾数均摊），本核 n ∈ [nStart, nStart + nCnt)
```

### 5.3 转换三段流水（每个 (n, c1 块)，nchw25hd 语义）

| 阶段    | 指令与参数                                                                                                                                                                                            |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CopyIn  | `DataCopyPad` GM→UB：源 = `n*CIN*HW + (g*cExtentPerRound)*HW`；`blockCount=c1Cnt*16, blockLen=HW*sizeof(T), srcStride=0, dstStride=0`（MTE2 32B 超读，超读列转置后落入无效行，CopyOut 不写出） |
| Compute | `TransDataTo5HD`：`repeatTimes≤8` 分批（每批 c1PerCall≤8 tile），`src/dstRepStride=16` DataBlock，`GetPhyAddr()` 构造 uint64 地址列表                                                       |
| CopyOut | `DataCopyPad` UB→GM 5HD：目标 = `5hdBase + n*C1*HW*C0 + (g*c1Cnt)*HW*C0`；`blockCount=c1Cnt, blockLen=HW*C0*sizeof(T), srcStride=C0-HW（跳 tile 尾垃圾行）, dstStride=0`                       |

- UB 预算：in/out 双缓冲 ≤ 8~16KB（c1PerCall×512B×4），TQue depth=2 三段流水。
- 约束：HW ≤ 16（单 tile 覆盖全部 HW）、CIN % k0 == 0（整分形）、dtype fp16/bf16。

---

## 6. Cube 侧设计

**hook 点**：`LoadBL1BaseModule`（conv_iterate_base_impl.h）新增 `weight5HDMode` 分支——
唯一漏斗，覆盖 FirstIterate 预取与所有 ReduceK 变体。

```
g = kBL1Iter                                  // 本轮装载的 chunk 号
CrossCoreWaitFlag<2>(s & 1)                   // 每次装载都等（与 AIV Set 序 1:1 配对）
bl1 = queueBL1.AllocTensor()                  // 标准 TQue（AIC 是唯一 L1 写者）
LoadBL1From5HD(g, nBL1Iter):                  // Nd2Nz，每 c1 一次调用
    src  = 5hdBase + (nIdxStart + nBL1Iter*nBL1)*C1*HW*C0 + c1Local*HW*C0
    nValue = currentNBL1（尾轮感知）
    dValue = HW*C0,  srcDValue = C1*HW*C0（全局 n 行距）
    dstNzC0Stride = nBL1,  dstNzNStride = 1
    dst 偏移 = c1Local*HW*nBL1*C0             // 产出 BL1 契约 [k1=c1*HW+hw][n][c0]
queueBL1.EnQue(bl1)
CrossCoreSetFlag<2, PIPE_MTE1>(s & 1)         // 每次装载都回执
s++                                           // 装载计数器（新增 ctx 字段）
```

- 产出布局与现有 Dn2Nz / WeightUbTrans 的 BL1 布局逐位一致，LoadBL0/Mmad/fixpipe 全部不动。
- L1 slot 复用安全：MTE1 管道内 Nd2Nz(s) 与 LoadBL0(s−2) 按序执行，同管道保序。

---

## 7. 多轮同步协议（核心）

### 7.1 计数配对原则

- **vector 总循环次数 = cube weight 装载次数 S**（含空转轮）。cube 装载次数多于 vector 真实
  转换次数（S ≥ R，L0/L1 嵌套重访），vector 做完后仍须继续发送通知消息。
- AIV 端序列骨架**复用 `WeightUbTransIterInit/IterUpdate`**（在现有 OPEN 模式同一套 SEL 约束下
  已与 AIC 装载序列 1:1 配对），去掉 vecId/pingPong 分摊门控；`g = 骨架当前 kBL1Iter`。

### 7.2 AIV 主循环（64 核全体）

```
nextChunk = 0
for s in 0..S-1:                                  // 骨架迭代 = cube 装载次数
    g = 骨架当前 kBL1Iter
    if (s >= 2) CrossCoreWaitFlag<2>(s & 1)       // 信用量 2：等 AIC 第 s-2 次装载回执
    if (g == nextChunk):                          // chunk 首次被需要 → 真实转换
        转换 chunk g（§5：全 N 分摊本核份额）
        nextChunk++
        CrossCoreSetFlag<0, PIPE_MTE3>(BARRIER_ID)   // 全核到齐（真实轮才需要）
        CrossCoreWaitFlag<0>(BARRIER_ID)
    // else：空转轮——chunk 已在 GM，跳过转换与 barrier
    CrossCoreSetFlag<2, PIPE_MTE3>(s & 1)         // 无论是否转换，通知必发
```

- **真实/空转全局一致**：骨架序列只由 tiling 决定，64 个 AIV 判定结果相同 → 空转轮跳过
  barrier 安全。
- chunk 首次出现必在第 0 个 k-sweep 内按 0,1,…,R−1 单调排列 → `g == nextChunk` 判重正确。
- 空转轮开销 = 1 次 Wait + 1 次 Set。

### 7.3 flag id 分配

| 通道                  | id                    | 语义                                                                                                 |
| --------------------- | --------------------- | ---------------------------------------------------------------------------------------------------- |
| mode-0 全 AIV barrier | 固定**2**       | 真实轮到达挂 PIPE_MTE3（GM 可见性，mix12 已验证）；避开 mode-2 轮 id 0/1、本地事件与框架保留槽 11-14 |
| mode-2 V→C 就绪      | s&1（0/1 交替）       | AIC 单次 Wait 聚合本组 2 个 AIV subblock 的 Set                                                      |
| mode-2 C→V 回执      | s&1（同 id 双向）     | 信用量 2：AIV 第 s 轮先等 s−2 回执                                                                  |
| 本地 HardEvent        | `pipe.FetchEventID` | MTE2_V / V_MTE3 等转换流水（框架分配）                                                               |

### 7.4 配对与无死锁论证

- 每 id 通道严格交替：`Set(V,s) → Wait(AIC,s) → Set(AIC,s) → Wait(V,s+2) → Set(V,s+2)…`，
  同 id pending ≤ 1（结构性免疫 pending 塌缩，mix12 P2）。
- AIC 在装载 s 时必已完成装载 s−2（程序序）→ AIV 所等回执已发出，无环。
- 全核 barrier 传递性：AIC b 的 Wait(s) 通过 ⟹ 本组 2 AIV 在 barrier 后 Set ⟹ 全部 64 AIV
  第 s 轮（若为真实轮）数据已落盘。
- 末尾残留回执（s=S−2/S−1）无人消费：与 barrier id=2 不撞槽，mix12 已验证无挂起。

---

## 8. 模式路由（零 tiling key 布局变更）

复用 `WeightUbTrans=OPEN` 语义：`OPEN + OutputOrder==M_MODE` → 新 5HD-GM 实现；
`OPEN + HW_MODE` → 保留旧 vgather 实现（`if constexpr (Intf::isMMode)` 分流）。
不改 key 位宽、不影响存量 binary，SEL 家族复用现有 5 个 CONV2D_WEIGHT_UB_*。

Host `SetUbTiling` 的 `weightUbFlag` 条件（新条件加粗）：

- `groups == 1`、weight 格式 NCHW、**M 模式（mSplitModeFlag）**
- **dtype ∈ {fp16, bf16}**（fp32 回退）
- **2 ≤ kh*kw ≤ 16**（TransDataTo5HD 单 tile 覆盖 HW；1x1 走既有连续 Nd2Nz 快路径）
- **CIN % k0 == 0**（5HD 整分形）
- `kBL1 != weightKSize`、`pbBL1 == DOUBLE_BUFFER_NUM`（维持）
- `bUbKStep = kBL1/(kh*kw)`（每轮通道数）、`bUbNStep = COUT/aivNum`（复用现有字段作模式
  标记与参数，`GetWeightUbTrans` 逻辑不变）；加一条 5HD 模式选中日志便于确认路由。

条件不满足自动回退现有路径（HW 模式 vgather / Dn2Nz），存量行为不变。

---

## 9. 修改文件清单

### Kernel（op_kernel/）

| 文件                                         | 修改                                                                                                  |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `conv2d_v2.cpp`                            | workspace 入参传入`RunConv2dKernel` → ctx                                                          |
| `arch35/conv2d_v2_weight_5hd_impl.h`（新） | AIV 轮循环（骨架复用 + nextChunk 判重 + 空转通知）+ 转换三段流水（§5）+ AIC`LoadBL1From5HD`（§6） |
| `arch35/conv2d_v2_api_impl.h`              | ctx 增`weight5hdGm / nIdxStart / loadSeqIdx`；`weight5HDMode` constexpr；工具挂载                 |
| `common/arch35/conv_iterate_impl.h`        | Iterate 的 AIV 分支：`weightUbTrans && isMMode` → 新 VecImpl                                       |
| `common/arch35/conv_iterate_base_impl.h`   | `LoadBL1BaseModule` 新分支（§6）                                                                   |
| `common/arch35/conv_common_func_arch35.h`  | InitBuffer 存 5HD workspace 基址（AIV/AIC 共用）                                                      |

### Host（op_host/）

| 文件                                                     | 修改                                                   |
| -------------------------------------------------------- | ------------------------------------------------------ |
| `op_tiling/arch35/conv2d_v2_base_tiling.cpp`           | `GetWorkspaceSize`：16MB + 5HD 尺寸                  |
| `op_tiling/arch35/conv2d_v2_api_tiling.cpp`            | `SetUbTiling` 新条件 + bUb 字段重定义 + 5HD 模式日志 |
| `op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | 无需改（key 复用）                                     |

---

## 10. 约束与回退

- **范围**：仅 M 模式 + NCHW/NCHW + fp16/bf16 + groups=1 + 2≤kh*kw≤16 + CIN%16==0。
- 条件不满足自动回退现有路径，存量行为不变。
- 继承约束：TransDataTo5HD repeatTimes≤8（分批）、dstList 32B 连续、HW≤16。

---

## 11. 风险与缓解

| 风险                                                    | 缓解                                                                              |
| ------------------------------------------------------- | --------------------------------------------------------------------------------- |
| MTE2 32B 超读越过 filter GM 末尾（最后 n 尾行）         | 实测确认；必要时尾行特殊处理（pad 模式或标量补拷）                                |
| 每真实轮全核 barrier × R 的同步开销                    | 信用量 2 下与 cube 计算重叠；若成为瓶颈，增大 kBL1 减少轮数                       |
| mode-2 id 0/1 与框架 FetchEventID 撞槽                  | round id 常量化可配，实测冲突则换槽                                               |
| AIV 骨架与 AIC 装载序列错位（漏装载点/多装载点）→ 挂死 | 骨架复用已验证的 WeightUbTransIterUpdate + AIC 端单一漏斗 hook 计数；SEL 约束不变 |
| 残留回执 / flag 槽位串扰                                | 遵守 mix12 槽位规则（barrier=2 独占、轮 id 0/1、避开 11-14）                      |

---

## 12. 验证流程

```bash
# 1. 构建（--jit --pkg：出不含 kernel bin 的 run 包，运行时 JIT 编译，无需 --ops）
cd /home/z00620166/ops-nn && bash build.sh --soc=ascend950 --jit --pkg

# 2. 安装 run 包到 CANN 环境（vendors 包优先级高于 built-in）
bash build_out/*.run

# 3. 跑目标用例（cst 编译流程 JIT 编出新 kernel）
cd /home/z00620166/ops-test-kit
python3 -m ttk kernel -i 8_8_v2.csv \
    --plugin /home/z00620166/ops-nn/conv/conv2d_v2/tests/assets/golden.py \
    -t Conv2dV2_test_09_22 -d false -c
```

**通过标准**：

1. 结果 PASS（mix_tolerance：rtol/atol 0.001953125，required_matched_ratio 0.99）。
2. tiling 日志确认命中 5HD 模式（新增日志）。
3. 无挂死、无 flag 串扰。
4. 回归：CSV 内其它 NCHW / HW 模式用例不受影响（回退路径行为不变）。

**精度论证**：TransDataTo5HD 为纯数据重排（无算术），weight 数值 bit-exact；Mmad 路径不变，
精度与基线一致。

---

## 13. 挂死定位经验总结（2026-09-23 ~ 09-28 实战复盘）

> 详细过程见 `conv2d_v2_nchw_weight_5hd_debug_20260923/20260924.md`。最终结论：Sep 23~24
> 挂死系列为**设备环境劣化**（error-95 硬件异常起点 + 数十次挂死循环渐进污染同步 fabric），
> 非同步协议死锁；设备重启后干净窗口原始协议 3/3 PASS、精度 100%。

### 13.1 核心教训（按代价排序）

1. **硬件异常后设备状态不可信**：AIC_ERROR（error-95 MTE DDR 越界类）后，mode-0 全核
   barrier 可用规模渐进劣化（本机 32 block → 9 block），**任务级自愈（~10 min）不清除、
   闲置 3.5 天不自愈，仅完全重启可清**。硬件异常发生后必须先重启设备再继续归因。
2. **归因实验前先验环境基线**：多核同步阶梯探针（mix12 直调 1/4/9/32 block）应作为共享
   设备标准前置检查；**单核探针 PASS ≠ 多核同步健康**（本例 8 次探针恢复 0/8 还原 barrier）。
3. **污染设备上会收敛出高度自洽的伪根因**：本例两次（"flag 通路双向失效"、"barrier ×
   5HD 路径必要条件"），单变量实验矩阵完全一致，各耗 10+ 轮。当"所有对照组都挂死"时，
   先怀疑环境，再做代码归因。
4. **挂死 task 残留设备**：杀 host 进程不清设备侧（核自旋占用），后续 launch 排队假挂死；
   每轮挂死实验后必须等待自愈 + 探针校准，再跑下一轮。
5. **结果判读必须自证**：PASS 记录核时间戳/PID 归属（防旧记录误读）；STATUS 缺失 = 未完成；
   **编译失败会伪装成运行 FAIL**（ttk 尾部同样打 FAIL 汇总，须显式查 compile failure）；
   设备侧 printf 有 ~16KB 缓冲尾部截断（计数打印 ≤2 行/核）。
6. **共享设备纪律**：实验前 `ps` 查并发用户；探针选**单核直调**工程（MIX ttk 探针在残留期
   排队假挂、无法与真挂区分）；kill 残留进程注意 `pkill -f` 自匹配（用 `[b]uild/demo`
   字符类写法）。

### 13.2 挂死定位有效路径

```
稳定复现 + 保留现场（plog/产物身份）
  → 单变量二分（同步原语形态/管道/次数/路径逐一排除）
  → 独立最小载体移植复现（mix12 直调工程：脱离 TTK/JIT/大 kernel，可控变量矩阵）
  → 设备重启对照（同代码：污染窗口 100% 挂 vs 干净窗口 100% 过）
      ——环境类问题的最终判别器，本例由此定案
```

关键点：实验代码用编译期常量选择器 + 安装目录热同步（每轮 ~2 min，含 JIT ~40s）；
载体移植时参数逐项复刻（Nd2Nz/DataCopyPad 参数、写入量、flag id 方案）而非语义近似。

### 13.3 本案例沉淀的技术事实

1. **flag 机制**：mode-0 / mode-2 / 本地 HardEvent 共享每核 16 槽（11-14 框架保留）；
   Set/Wait 须严格配对（本设计 fullload 单轮不发回执——AIV 无消费者，未配对 pending
   违反配对约束，已加门控）；mode-0 到达消息挂 PIPE_MTE3 = 含 GM 落盘可见性。
2. **dav_3510 GM→L1 Nd2Nz 走 cube MTE2 队列**（`set_mte2_nz_para`，CANN 9.1.0 头文件），
   非 MTE1；AIC 侧跨核 Wait/Set 挂 PIPE_MTE2 可与装载同队列保序。
3. **kernel workspace 参数即用户区起始**（16MB 系统保留区由 runtime 传参时剥离，偏移=0）。
4. **FmapPreload + BL1 fullload + MIX 组合会真挂死**（平台缺陷），5HD 通路必须强制走
   ReduceKPreload——与设备劣化无关的真实约束。
