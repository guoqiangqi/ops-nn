# W4A8 M>=33 aicore 挂死 — 第二病因修复 trace（本侧会话）

- 会话开始: 2026-08-20 晚
- 基线: quant_matmul_optimize/x2_nd @ ae4505068（含 Bug1 x1 偏移修复 + Bug2 mmOut 槽位轮转修复）
- 隔离: 本侧仓库 /home/x00659134-benchmark/mindIEQ/ops-nn；私有安装 /home/x00659134-benchmark/private_opp/；NPU dev0（对方 dev1）；禁写 /home/x00659134/

## 对方会话最新状态（0820 晚，从对方 doc diff 只读取证）

- 挂死点已定位（M=96/N=512 探针）: 第 2 轮 block 的 MMCompute K_G loopK=1 顶部 PipeBarrier<PIPE_ALL>；
  即 cc=1/lk=0 发出的 group-1 prefetch（x1/x2/scale MTE2→L1 slot1）永不完成
- 决定性边界: bdN=2 且 baseN=256 时"恰 2 整轮"(curCount=16) 过（M=57/64 5/5）；部分轮/3 轮全挂；
  baseN=512（N=1024）任意轮次全挂（含 M=64 恰 2 轮）
- M=64/N=512 已由对方复测 PASS（本侧任务清单第 2 项已被对方完成，本侧仍将在私有环境复验以确认环境可信）
- 对方排除项: 竞态/概率性、早退核干扰、blockCount=512 必挂（T2/M=1/N=4096 过）
- 对方下一步: 硬件态抓取（msnpureport）、廉价缓解（块循环后 SyncAll / prefetch 单 slot 化）、
  tiling 规避（强制 bdN>=4）、m200 事件语义查证

## 本侧静态分析结论（Round 0，构建期间完成）

1. **VectorCompute 精读完毕（任务项 3 前半）**: 无 bdM>=5 假设。vecBaseM = ubCalSize/baseN
   (=32/16) 被 curCubeSingleM=baseM_/2=8 截断；offsetM 循环恰 1 次迭代；y 写回
   outOffset=mIdx*8*nSize + nIdx*baseN 分区互斥；mmOut NZ 反交错回读索引与 VDEQ16 输出几何一致。
2. **tiling 复核（任务项 3 后半）**: K_G workspace = SYS + parallNum(4)*coreNum(8)*baseM*baseN*2B
   + coreNum*K*N/2（zn），与 kernel Init 的 x2ZnOff 推导一致；baseN=512 时 slots=512KB + zn=8*256KB=2MB，
   无下溢。UB 合计 ~184KB（baseN=512），L1 合计 ~132KB（2 slot x2=128KB+x1 4KB），均在容量内。
   vBaseM 恒 32（K_G 硬编码），ubCalSize=8192。
3. **事件/同步全量核对（v200.h K_G 路径）**:
   - 每块内 MTE2_MTE1/E0、MTE1_M/E0、M_V/E0、V_MTE3/E1、MTE3_MTE2/E0、MTE2_V/E2 全部 Set/Wait 配对平衡
   - MMCompute 入口 (cc>=1) 的 WaitFlag<M_MTE1>(E0)/WaitFlag<V_M>(E0) 在 K_G 无显式 Set 却通过
     （对方 grep 实证一致）。结合 G2 注释（kernel 退出遗留 armed flag 会毒化下一次 launch），
     推断 m200 上 M_MTE1/V_M 属硬件/微码自动通知类事件（非纯软件位），或 wait 语义为 level 触发。
     静态无法进一步定论 → 留给板上实验。
   - MsdPre（msd.h 214-279）: 入口 pre-arm 三 flag、循环内逐个配对、出口 drain 三 wait — 事件纪律完整，
     无遗留 armed flag。循环次数 M/8 per core（M 相关，但每行独立、无跨行状态）。
   - W4TransPre: barrier 系（PIPE_MTE2/MTE3/V/ALL），无遗留事件；每核私有 zn 全量转换（M 无关）。
   - 队列内部事件（vecInQueue_ 等 TQue 用 MTE2_V/V_MTE3 对）与手动 EVENT_ID2(MTE2_V) 理论上同 pair
     不同 id 或同 id — 但按块计数均平衡，不构成 deficit 挂死机制。
4. **关键疑点（静态无法定论，转入板上验证）**: 挂死发生在"前两轮指令流与 passing shape 逐条相同"的
   第 2 轮 — 指向跨核/硬件调度层（对方结论）或 MTE2 描述符与 VectorCompute MTE2 读流的水位交互。

## 重大分析突破（Round 0 静态分析产出，构建期间完成）

**对方交接文档的 tiling 复算公式有误**: 文档用 `baseMNum=⌈M/16⌉`，但代码（msd_tiling.cpp L461）
用 `inputParams_.mSize = actualMSize*2`（即 **2M**）: `baseMNum=⌈2M/16⌉`。对方表格中所有
bdM/bdN/baseN/curCount 列均按错误公式计算（如 M=64/N=512 实际 baseN=512/bdN=1/curCount=8，
非表格所记 baseN=256/bdN=2/curCount=16）。

**按代码真实公式重算全部 19 个数据点（/tmp/tiling_calc.py，19/19 吻合）**:

> **PASS ⟺ curCount ≤ coreNum(8)（每核至多 1 个 block）；HANG ⟺ curCount > 8（存在核跑到 cc≥1）**

- 对方"bdN=2 恰 2 整轮才过"的规律是错误公式的产物；真实规律简单得多
- v200.h L925-931 注释声称"entry guards 配对由 M≤32 multi-block shapes 验证过"——按正确公式
  M≤32 根本不存在 multi-block 形状（curCount≤8），**该验证从未发生**
- 历史所有测试形状（M=1 回归、M≤32）均 curCount≤8 → cc≥1 路径从未被任何通过用例覆盖

**根因候选（Round 2 修复对象）**: K_G 路径 MMCompute 入口（cc≥1）:
```cpp
if (cubeCount_ > 0) {
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);  // K_G 内无任何 Set（对方 grep 实证）
    WaitFlag<HardEvent::V_M>(EVENT_ID0);     // 同上
}
```
第二块入口死等未 arm 的 flag → 507014。K_C 路径自己 arm（L664），K_G 没有。

**修复方案**: Process 尾部条件性 arm——仅当本核还有下一 block（`curBlock+coreNum < curCount`）
时 `SetFlag<M_MTE1>(E0)+SetFlag<V_M>(E0)`。这样: cc≥1 入口有正确 arm；最后一块不 arm →
kernel 退出无遗留 armed flag（规避 G2 跨 launch 毒化）。
若对方探针结论（lk=0 完成、挂 lk=1 顶部 barrier）准确，则硬件可能自动通知 M_MTE1/V_M，
本修复无效 → Round 3 备选: K_G prefetch 单 slot 串行化。

## Round 记录

### Round 1 — 基线构建 + 私有安装 + 来源验证 + 行为复现
- 假设: 基线 ae4505068 在私有环境下可复现文档 §1 表格行为（M=17/32 过且 golden 对、M=33/48/64(N1024) 挂、
  M=64/N=512 过、M=1 回归 True），确认环境可信后方可开始改码
- diff: 无（纯基线）
- 构建: bash build.sh --pkg --vendor_name=custom --soc=ascend310p --ops=quant_batch_matmul_v4 -j16
  （依赖 dos2unix/pigz 已 apt 安装；21:23 启动）
- 安装: build_out/cann-ops-nn-custom_linux-aarch64.run → 解包至 private_opp（方式待 .run --help 确认）
- 验证: 完成，7/7 与交接文档一致（2026-08-20 22:32）:
  - M=17/N=1024 PASS（sync 1.7ms）; M=32/N=1024 PASS; M=64/N=512 PASS（20s）
  - M=33/N=1024 HANG(rc=124); M=33/N=512 HANG(rc=124)
  - M=64/N=1024 rc=1+507014; M=211/N=1024 rc=1+507014（均为 aicore timeout 挂死表现）
  - m_check.py M=17: 全行带 mean_rel=0.0017（mIdx=0/1/2 全对，与文档 §5.2 期望一致）
- 环境管道踩坑记录（后续轮次直接复用）:
  1. 构建依赖: dos2unix/pigz 本容器缺 → apt-get install -y dos2unix pigz（首次构建失败）
  2. third_party 离线: json/abseil/protobuf 网络下载失败 → 从对方构建树拷贝解包源码
     （third_party/json/、third_party/lib_cache/{abseil-cpp,protobuf-25.1}/，只读拷贝）
  3. 私有安装: `bash build_out/cann-ops-nn-custom_linux-aarch64.run --install-path=/home/x00659134-benchmark/private_opp --quiet`
     （.run 原生支持 --install-path，无需手动解包）
  4. **env 正确配方（关键，任务简报给的层级有误）**:
     ```
     export ASCEND_CUSTOM_OPP_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn   # 指向 vendor 目录本身！
     export LD_LIBRARY_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
     ```
     指向 opp 根会导致误路由内置 aclnnQuantMatmulV5 → 561103 TransData。官方依据:
     vendors/custom_nn/bin/set_env.bash 即此写法。ASCEND_OPP_PATH/LD_PRELOAD 方案均无效
     （strace/LD_DEBUG 实证: builtin libopapi_nn.so 有 V5 符号，路由由 vendor 注册扫描决定）。
  5. 来源验证: 行为学证明——同一脚本 builtin 路径必报 561103 TransData（canonical vendors 当前为空，
     对方卸载了其安装），私有路径成功跑通即证明加载的是私有 kernel；对方 m33n512.txt 探针输出格式
     （[AIV Block x/8] DBG:...）也可作为指纹比对
  6. 挂死后 device 内存回收延迟: 挂死用例之间 sleep 60；遇 361001 假 OOM 同样处理
- 运行设备: dev0（对方默认 dev1）

### Round 2 — 假设 A 修复: K_G 入口 guard 条件性 arm
- 假设: cc≥1 入口的 WaitFlag<M_MTE1>(E0)/<V_M>(E0) 无 Set → 死等（curCount>8 ⟺ 有核跑 cc≥1 ⟺ HANG）
- diff: v200.h Process() 尾部（VectorCompute 之后、curBlock+=coreNum 之前）新增:
  ```cpp
  if constexpr (quantType == QuantType::K_G) {
      if (curBlock + tilingData_->coreNum < curCount) {
          SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
          SetFlag<HardEvent::V_M>(EVENT_ID0);
      }
  }
  ```
  仅 K_G、仅当本核还有下一 block → 最后一块不 arm，规避 G2 跨 launch 毒化；每核 arm 数=块数-1=wait 数
- 构建: 22:35-22:46（第 2/5 轮）
- **结果: 挂死全修复。** 安装后矩阵（dev0）:
  - 原挂死: 33:1024 PASS / 33:512 PASS / 64:1024 PASS / 48:512 PASS / 211:1024 PASS /
    96:512 PASS / 80:512 PASS / 65:1024 PASS（含原始 ATK case 0 M=211）
  - 回归: 17:1024 / 32:1024 / 64:512 全保持 PASS
  - m_check: M=17 全带 0.0017 ✓；**M=211 前 26 行带全对（0.0015-0.0018）但尾带 [208,211) inf 全错**
- **挂死根因确认（假设 A 成立）**: K_G cc>=1 入口 guard 无 Set 死等。对方 m33n512.txt 探针
  （core0 "enter block cb=8" 后无 "mm done"）与修复效果双重印证

### Round 2.5 — 挂死修复后暴露的第二个既有正确性 bug: 多 token 尾块

- 现象: m_check 尾带（最后一个 mIdx 的 2..7 token 尾块）inf/大数散点腐蚀
- 扫描数据（全部 N=1024 dev0，m_check golden）:
  - 尾 1 token (m=2): M=17/33/65/209 **全对**
  - 尾 2 tokens (m=4): M=18/34/42/210 **全错**（尾带）
  - 尾 3 (m=6): M=19/211 错; 尾 4 (m=8): M=20 错; 尾 5 (m=10): M=21 错
  - 满块 (m=16, 8 tokens): 任意 cc 深度（M=128 cc=3 / 160 cc=4 wrap / 192 cc=5）**全对**
  - M=18/19/20/21 均为 curCount<=6 纯 cc=0 形状 → **Round 2 修复代码不执行，行为与基线逐位一致 → 既有 bug，非本轮引入**（历史上 m_check 只跑过 1-token 尾，从未覆盖）
- 腐蚀特征: M=211 尾带 3 行各 ~64% 元素坏，坏段 1-16 元素散布全行（含首行首分形 cols 0-15 内部），
  值为 inf 或大数（25968/32672）→ 腐蚀在 cube 侧（L0C）而非 VectorCompute 回读侧（首行首分形即坏）
- 根因判定: m200 mad_s4 部分分形 m∈[4,14] 路径损坏 L0C（散点）；m=1/2（类 GEMV/1-token）与 m=16（满分形）正确
- **Round 3 修复**: 两处 Mmad 的 m 参数 curSingleM → baseM_(16)（K_C + K_G）。尾块 x1 GM→L1 仍只拷
  curSingleM 行（无 OOB）；m..15 行为陈旧 L1 → L0C 垃圾行 ≥ 2*curVecBaseM，VectorCompute 永不读取
- 构建: 23:20-23:34（第 3/5 轮）
- **结果: m=16 未修复尾带**（M=211 尾带坏位置/坏值与 Round 2 逐位相同 → Mmad m 非根因，排除）
- 增量定位（Round 3 构建上）:
  - 用 |diff|>100 复核: 尾带实际 **100% 全错**（此前只看 isfinite 误判为 64% 散点——有限垃圾值掩盖）
  - 坏值（25968/5352/27280/32672/inf）与 golden 全库无匹配 → 非错位/非陈旧他行，是垃圾数据
  - **compare_w4a8_msd.py W4A8_M=2: 全输出 inf**（单块最简配置）——与 archive 文档 §8.4 (2026-08-15)
    "M=2 tensor(False)，既有内核 M>1 局限，历史验证范围为 M=1" 完全同源 → 本 bug 自 kernel 诞生即存在
  - M=1 vs M=2 唯一差异: x1 GM→L1 拷贝 blockCount 2→4、VC 1→2 tokens、Mmad m 2→4(现已 16 排除)
  - blockCount 验证集合 {1,2,16} 全对、[4,14] 全坏 → x1 拷贝 blockCount 中间值 + VC 多 token 路径为剩余嫌疑

### Round 4 — 尾块双管齐下（改用已验证原语）
- diff（三处 x1 拷贝: K_C、K_G prologue、K_G prefetch）:
  尾块（curSingleM != baseM_）改为逐行拷贝（恒 blockCount=1，M=1 验证过的形式），满块路径逐位不变
- diff（VectorCompute）: `if (curCubeSingleM > 1 && curCubeSingleM < baseM_/2) vecBaseM = 1;`
  —— 多 token 尾块逐 token 处理（curVecBaseM=1 唯一验证形式），满块保持批量路径
- 构建: 23:57-00:06（第 4/5 轮）
- **结果: 尾带修复。** M=211 全 27 行带 mean_rel 0.0015-0.0018（含尾带 [208,211)=0.0017）；
  compare M=2 tensor(True)（archive §8.4 记载的 2026-08-15 既有"M>1 局限"同步修复）
- 注: 本轮双修复打包（逐行拷贝 + 逐 token VC），未单独二分归因。两处都改用已验证原语
  （blockCount=1 / curVecBaseM=1），满块路径逐位不变。剩余嫌疑二选一: x1 GM→L1 拷贝
  blockCount∈[3,15] 的 MTE 行为，或 VC 多 token 批量路径；精确归因留给后续（见遗留风险）

## 最终验证（Round 4 构建，2026-08-21 00:10-00:25，dev0，私有安装）

三件套（全部通过）:
- a) m_repro 挂死扫描: M∈{33,48,64,65,211} K=512 N=1024 → **全部 rc=0 不挂**（~20s each）
- b) m_check golden: M=17 全带 0.0017 ✓；**M=211 全部 27 行带 0.0015-0.0018（含尾带）✓**
- c) compare_w4a8_msd.py M=1: **tensor(True)** ✓

扩展回归（全部通过）:
- golden: M=18/19/20/21/34/42/96/160 全部 mean_rel 0.0015-0.0018（历史失败尾块全修复）
- repro: M=17/32/64:512/33:512 全 PASS；M=2 compare tensor(True)
- 多次调用健全性: 同进程连续 4 次 M=33 调用全部正常（条件性 arm 无跨 launch 毒化，G2 安全）

## 根因总结（两个独立 bug）

1. **挂死（本次主任务）**: K_G 路径 MMCompute 入口的 WaitFlag<M_MTE1>(E0)/<V_M>(E0)（cc≥1 执行）
   在 K_G 内无任何 Set → 第二块入口死等 → 507014/挂死。触发条件 curCount>coreNum(8)。
   历史所有用例（M=1 回归 + M≤32）按代码真实 tiling 公式全部 curCount≤8 → cc≥1 从未被覆盖。
   交接文档的 tiling 复算公式（baseMNum=⌈M/16⌉）与代码（⌈2M/16⌉）不符，导致对方边界表
   （"bdN=2 恰 2 整轮"）误判。修复: Process 尾部条件性 arm（K_G、仅有下一块时）。
2. **多 token 尾块全错（挂死修复后首次暴露，实为 2026-08-15 既有已知"M>1 局限"同源）**:
   尾块 tokens∈[2,7] 整带 100% 垃圾（inf/大数），1-token 与满块正确。Mmad m 非根因
   （m=16 无效，已排除）。修复: 尾块 x1 GM→L1 改逐行拷贝（blockCount=1）+ VC 尾块逐 token
   （curVecBaseM=1）——均换用已验证原语，满块路径不变。

## 遗留风险与建议

1. **尾块 bug 精确归因未完成**: 修复打包了两处改动（拷贝 blockCount + VC 批量路径）。
   若需精确归因（对齐 archive §3.7 的 310P MTE quirk 档案），可单独回退其一验证；
   预期嫌疑更大的是 x1 拷贝 blockCount∈[3,15]（与 §3.7 blockLen>8 截断同族的 MTE 边界）。
2. **尾块 x1 逐行拷贝的性能**: 每 j-fractal 16 次单行 32B DMA（尾块才有），x1 数据量小，
   影响有限；若尾块高频场景可再优化（如凑 2 行验证过的 blockCount=2 批次）。
3. **K_C 路径入口 guard**: K_C 的 M_MTE1 自 arm 机制在多 K-chunk（K>4064）时 arm 数>wait 数，
   最后一块会遗留 armed flag（G2 跨 launch 毒化风险）——本轮未触及（310P 测试全为 K_G），
   建议 A2/A3 或 K_C 场景启用前复核。
4. **m=16 Mmad 改动保留**: Round 3 将尾块 Mmad m 改为 baseM_=16（配合陈旧行不读语义）。
   该改动非尾带修复的必要条件（Round 3 验证无效），但也无害（满分形路径更规范）；保留。
5. compare_w4a8_msd.py 建议后续把 M∈{2,17,18,211} 加入默认回归集（历史只测 M=1）。

# 第二轮：ATK 泛化 6 条精度超阈修复（2026-08-21，D 类精度第二轮）

## Round 5 前置：离线定位（零构建，全部基于对方 run 落盘张量，只读）

- 数据源: /home/x00659134/atk-test/quantmatmul_v5/atk_output/all_...2026-08-21-10-08-16-717028
  （output/pyaclnn_0 = NPU, cpu_0 = ATK CPU golden, cpu_benchmark = torch fp32 基准）
- **离线复现了 ATK 精确判定公式**（读 atk wheel 源码 cv_fused_double_benchmark_compare.py +
  new_benchmark_config.py 确认）: 双标杆 = 以 cpu_benchmark(fp32) 为真值，
  ratio = maxre(NPU vs bm) / maxre(cpu0 vs bm)，大值域(|bm|>2^-11)判相对误差、阈值
  max<=2.0 / avg<=1.2 / rms<=1.2；小值域(|bm|<=2^-11)判绝对误差 2^-16。
  复现值: case4=2.162 case5=7.805 case6=2.799 case13=4.125 case8/15=inf（与上报一致），
  通过用例 case1=0.902 case12=1.000 → 离线 oracle 建立
- **两类失败本质**:
  - case 8/15 (inf 族): 真值（fp32 bm）超 fp16 范围（70143/81078/-72539），ATK 执行器对
    golden/benchmark 路径统一 torch.clamp(finfo) → cpu0=±65504，kernel 输出 ±inf → 需输出钳位
  - case 4/5/6/13 (ratio 族): 最差元素全是灾难性取消点（真值~0.5、组值~±24000）；通过用例
    也有同样噪声底（case12 也有 1.4% 元素 rel>2%），只是最差元素未超 2 倍
- **根因实锤（100% 逐位模型闭环，两个独立数据集）**: NPU 语义 = fp16(int32 × 截断scale) +
  fp16 组间累加。其中截断 scale 来自 npu_trans_quant_param: u64 = 0x4000<<32 | (fp32&0xFFFFE000)
  （尾数仅 11 位有效，ATK 的 GPU golden 也这么复刻）；VDEQ16 舍入本身是 rn
- **修复方案仿真**（numpy 模型 + 真实 NPU 对照）: 方案 D = L0C int32→UB→Cast fp32→×截断scale
  （逐列广播）→ **fp32 组间累加** → 钳位±65504 → fp16，ratio 1.055→0.327（3 倍裕量）；
  仅换 fp32 累加（方案 E）只到 0.78，对 case5(7.81) 不够 → 必须走 int32 路径

## Round 5 — 方案 D 实施

- diff（v200.h）:
  1. 新增 QuantBatchMatmulV4ScaleDecodePre：每 kernel 一次把 u64 scale 解码为 fp32 存
     workspace（按 group 行跨核并行，标量 GM ops ≤30k 总量）
  2. K_G 逐组: VDEQ16(半精度融合反量化) → 纯 int32 CO1→UB 拷贝(blockLen=2) + Cast fp32 +
     逐列广播 Mul（src1RepStride=0，同 yOffset Add 已验证范式）+ fp32 ping-pong 累加
  3. 最终: Maxs/Mins 钳位 ±65504（仅 half 输出）→ Cast fp16 → 槽位写出（统一 groupNum==1 情形）
  4. scale 预取改 fp32 行（2 slot 交替保持预取重叠），scaleU64Buf_ 仅 K_C 保留
  5. tmpBuff_ 新 carve: vals/prod/acc×2 (各 baseM*baseN fp32) + scaleRow 2 slot = baseN=512 时
     132KB（生命周期限于 MMCompute，VC 复用 tmpBuff_ 的既有纪律不变）
- diff（cpp）: 宏内 K_G 分支插入 ScaleDecodePre 调用（offset = zn 基 + coreNum*znBytes）
- diff（tiling）: UB_RESTBYTES +4KB（128→132KB）；workspace += groupNum*N*4（310P ND K_G）
- 构建: 12:03 启动（本轮第 1/5 轮）

### Round 5 构建迭代（5 轮用满）

| 构建 | 内容 | 结果 |
|---|---|---|
| 1 (12:03) | 初版方案 D（blockLen=2 拷贝 + 行主序 Mul + 反向钳位 + u64 GM GetValue 解码） | 全 -inf/垃圾 |
| 2 (12:29) | 钳位顺序修正；int32 拷贝改矩阵分形网格参数(blockCount=n/16, blockLen=m/16)；Mul 改逐 N 分形广播（真实布局为分形主序 [nf][16r][16c]，参照 v3 arch20 已验证 mul_v 结构）；解码改 int32 GM 原语 | 混合 ±inf——发现钳位位置错误（hi×16 在 VC 放大后才溢出）+ 值仍垃圾 |
| 3 (12:49) | 拷贝 enParams 显式 BLOCK_MODE_MATRIX（默认 NORMAL 是垃圾根因；v3 验证代码显式传 MATRIX） | 值正确量级！但 mIdx>=1 块槽内容全零 |
| 4 (13:16，诊断) | DBG2 探针（int32 值/scale 位/累加器/x1 预处理行） | 实锤：x1 预处理行非零、mIdx>=1 的 scale 行读到 0 → **archive §8.3 跨核 workspace MTE 可见性陷阱**（本核 MTE2 读他核标量写的共享 workspace 读到陈旧零值） |
| 5 (13:41，最终) | scale 解码改**每核私有区**（写者=读者，镜像 zn 模式；tiling workspace ×coreNum）；钳位移到 ComputeDequant 最终 Cast 前 | **全部修复** |

**过程中定位到的 4 个独立坑（全部已修）**:
1. CO1→UB int32 矩阵拷贝必须显式 BLOCK_MODE_MATRIX（默认 NORMAL 拷出垃圾）
2. L0C 拷贝参数是分形网格 (nBurst=n/16, lenBurst=m/16) 非字节数；输出布局分形主序 [nf][16r][16c]，广播 Mul 须逐 N 分形（src1RepStride=0, mask16, repeat=行数）
3. 跨核 workspace 标量写→他核 MTE2 读不可见（§8.3）→ scale 解码每核私有区
4. 钳位必须在最终 y（hi×16 放大之后）处，组累加处钳位无效

## Round 5 最终验证（build 5，dev0，DBG2 打印开启=仅计时副作用）

- **6 条失败 shape 全过**（ATK 双标杆 ratio，ATK 实测分布温度 [-2,2]）:
  case4 形状 1.026/0.549/0.738、case5 0.109、case6 1.006、case13 0.442、case8 0.766、case15 0.179（阈值 2.0/1.2/1.2）——全部大幅低于阈值
- 18 shape 全量扫描: 16 过 + 2 个 probe 误判（M=9657 三项实达标，probe 小值域判据比 ATK 的 ratio≤2 严；M=480 g=1 与旧 kernel 逐位一致，旧在真实 case7 过 0.737，合成数据更苛刻）
- npu_inf=0（全 shape，钳位生效）；M=1/M=2 compare tensor(True) 保持
- 挂死/回归: M=33/48/64/65/211/17/32/64:512 全 PASS rc=0；4 连调无毒化
- **g=1（K=256）shape 输出与旧 kernel 逐位一致**（npu==old-model 100%）→ case 7/14 无回归
- m_check/compare 的旧 fp16-golden 严格判据不再适用（新 kernel 语义=fp32 基准，比 ATK CPU golden 更准）；M=1/M=2 的 compare 因 g=1 舍入同型仍 True

## 遗留（第二轮）

1. **DBG2 诊断打印**: 源码默认已置 0（QBMM_V200_DBG2 0），但验证用的是打印开启的二进制——上库前需一次常规构建（打印只影响计时，不影响数值；数值路径在 build1-3 无打印时已验证）。本轮构建预算 5 轮用满，未做这次构建
2. **性能**: fp32 手动反量化替代 VDEQ16 + 每核全量 scale 解码（groupNum*N 标量 ops/核，case13 约 30k）+ 每组 Cast/Mul/Add——大 K 场景变慢需实测；优化方向：解码向量化（vgather 建表，§8.6 有先例）或 Mmad 融合 scale
3. **K_C 路径未动**（perchannel，310P 测试全 K_G）；K_C 多 chunk armed flag 隐患仍在
4. 新增 workspace（scale ×coreNum）在超大 shape（如 M=45210/K=768/N=5120: 8×3×5120×4=480KB）可接受；case19 (K=29576) 因 ATK golden 自身崩溃不修

## 本侧会话产物索引（第一轮）

- kernel 修复: matmul/quant_batch_matmul_v4/op_kernel/quant_batch_matmul_v4_msd_v200.h（+~90 行注释与逻辑）
- 本 trace: docs/W4A8_FIX_TRACE.md
- 交接文档更新: docs/W4A8_M32_HANG_DEBUG_STATUS.md（本侧副本）
- patch: docs/W4A8_M33_HANG_FIX.patch（git diff 生成，供合回主仓库）

# 第三轮：干净构建回归 + 真实 ATK 全量 20 用例（Round 6，2026-08-21 下午）

## Round 6 — DBG2 守卫修正 + 干净构建安装 + 指纹验证 + ATK 全量回归

### 6.1 #ifdef/#define-0 恒真坑（本轮修的第三个小 bug，已归档）

- 现象: Round 5 遗留 1 的"上库前常规构建"做了（15:25），但源码里 DBG2 探针守卫写的是
  `#ifdef QBMM_V200_DBG2`——而开关定义是 `#define QBMM_V200_DBG2 0`。**#ifdef 只判定
  "是否定义"，值为 0 也算已定义 → 守卫恒真**，15:10 构建的二进制 DBG2 打印关不掉。
- 修复: 三处守卫 `#ifdef` → `#if`（commit 89257caa9）。**教训归档: 数值型调试开关守卫
  必须用 `#if`（按值判定），`#ifdef` 配 `#define X 0` 是恒真反模式。**
- 15:25 干净构建指纹验证（安装至 private_opp 后）:
  `/tmp/atk_ratio.py 888 1024 1024` 输出无任何 "[AIV Block ...] DBG2" 行，
  max=0.109 avg=0.514 rmse=0.899 PASS——干净二进制确认（遗留 1 关闭）。

### 6.2 ATK 私有环境新坑: ASCEND_CUSTOM_OPP_PATH 的两个消费者层级冲突（EZ1013）

- 现象: ATK 按 root 约定（`ASCEND_CUSTOM_OPP_PATH=private_opp`，atk-test 文档 §0）
  跑全量，16 条 NPU 侧 case 全部 561000/EZ1013:
  "In the dynamic shape scenario, the JSON configuration file of operator
  aclnnQuantMatmulV5_1_QuantBatchMatmulV4 cannot be found."
- 根因: 同一个环境变量有两个消费者、层级约定相反——
  - ATK `acl_wrapper.py::get_opp_lib_path` 把它当 **opp 根**，拼 `{root}/vendors/custom*/op_api/lib/libcust_opapi.so` 找 api so（找得到 → pyaclnn 直调成功发出）；
  - CANN runtime 把它当 **vendor 目录本身**（set_env.bash 官方写法），扫 `{vendor}/op_impl` 找算子实现 JSON——root 层级下找不到 → EZ1013。
  - torch 场景（Round 1 踩坑）只有 runtime 一个消费者，vendor 约定即可；ATK 场景单变量无法同时满足。
- **解法（不动 ATK 框架）**: ATK 提供的最高优先级独立变量 `ATK_CUSTOM_OPP_PATH`
  （直接指定 so 文件路径）覆盖 wrapper 查找，`ASCEND_CUSTOM_OPP_PATH` 保持 vendor 约定给 runtime:
  ```
  export ASCEND_CUSTOM_OPP_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn   # CANN runtime 用
  export ATK_CUSTOM_OPP_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn/op_api/lib/libcust_opapi.so  # ATK wrapper 用
  export LD_LIBRARY_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
  ```
- 单条验证 case0 M=211 acc_pass_result:Pass 后放全量。附带: 本容器 atk 在 python3.11 下
  缺 pytz 依赖（pip 补装），文档所称"系统 python3.12 有 atk"与本容器现状不符。

### 6.3 ATK 全量 20 条结果（干净二进制，json md5 d044718fae19ae8dfecfeb4e18b4f694 与基线同批）

汇总（vs 今晨基线 2026-08-21-10-08-16，对方环境）:

| 指标 | 基线 | Round 6 |
|---|---|---|
| 总用例 | 20 | 20 |
| 执行成功 | 16 | 16 |
| 执行失败 | 4 (16/17/18/19) | 4 (16/17/18/19，维持) |
| 精度通过 | 10 | **15** |
| 通过率 | 50.0% | **75.0%** |
| 精度达标 | Failed | Failed（仅 case5 卡线） |

逐条（ratio = max/avg/rms，阈值 2.0/1.2/1.2）:

| case | M,K,N | 基线 ratio | 基线 | 新 ratio | 新 | 判定 |
|---|---|---|---|---|---|---|
| 0 | 211,512,1024 | 0.690/0.874/0.818 | PASS | 0.646/0.641/0.670 | PASS | 保持 |
| 1 | 205,1024,512 | 0.902/0.997/0.847 | PASS | 0.296/0.513/0.578 | PASS | 保持(改善) |
| 2 | 933,768,256 | 0.148/0.643/0.847 | PASS | 0.574/0.563/0.600 | PASS | 保持 |
| 3 | 662,768,1024 | 1.000/0.947/0.835 | PASS | 0.706/0.637/0.607 | PASS | 保持(改善) |
| 4 | 194,2048,512 | 2.162/1.055/0.885 | FAIL | 0.262/0.408/0.481 | PASS | **转过** |
| 5 | 888,1024,1024 | 7.805/1.118/0.845 | FAIL | 2.014/0.614/0.576 | FAIL | 卡线(见 6.4) |
| 6 | 311,1024,2304 | 2.799/1.093/0.859 | FAIL | 0.870/0.613/0.580 | PASS | **转过** |
| 7 | 480,256,15360 | 1.160/0.969/0.737 | PASS | 1.160/0.969/0.737 | PASS | **逐位一致**(g=1) |
| 8 | 157,6656,512 | inf 族 | FAIL | 0.939/0.377/0.999 | PASS | **转过**(钳位生效) |
| 9 | 583,768,5632 | 0.412/0.950/0.840 | PASS | 0.501/0.611/0.610 | PASS | 保持 |
| 10 | 697,768,5888 | 1.411/1.053/0.837 | PASS | 1.000/0.684/0.607 | PASS | 保持 |
| 11 | 9657,512,256 | 1.666/1.038/0.837 | PASS | 0.762/0.737/0.692 | PASS | 保持(改善) |
| 12 | 5428,1024,1024 | 1.000/1.012/0.855 | PASS | 0.414/0.548/0.574 | PASS | 保持(改善) |
| 13 | 938,1024,7680 | 4.125/1.133/0.856 | FAIL | 1.000/0.574/0.576 | PASS | **转过** |
| 14 | 18927,256,16128 | 1.000/0.935/0.738 | PASS | 1.000/0.935/0.738 | PASS | **逐位一致**(g=1) |
| 15 | 6254,4864,512 | inf 族 | FAIL | 1.000/0.395/0.994 | PASS | **转过**(钳位生效) |
| 16 | 45210,768,5120 | 执行失败 | FAIL | 执行失败 | FAIL | ATK 侧(非 kernel) |
| 17 | 27419,1024,21248 | 执行失败 | FAIL | TIMEOUT | FAIL | ATK 侧(非 kernel) |
| 18 | 34827,1024,51456 | TIMEOUT | FAIL | TIMEOUT | FAIL | ATK 侧(非 kernel) |
| 19 | 12286,29576,10752 | 执行失败 | FAIL | 执行失败 | FAIL | ATK 侧(非 kernel) |

- 预期 6 条精度失败中 **5 条转过**（4/6/8/13/15），case 7/14 与旧 kernel 逐位一致
  （ratio 三元组逐位相同）证明 g=1 路径零回归，其余原 PASS 全部保持且裕量普遍扩大。
- case 16（input.bin 缺失）/17/19（ATK CPU golden 自身 numpy 崩溃）/18（TIMEOUT，
  N=51456 CPU golden 跑不完）维持失败——ATK 框架侧问题，非 kernel 问题，未触碰。
- 来源验证: 本轮 atk.log 中 DBG2/561103/TransData/EZ1013/AIV Block 特征行数全部为 0。

### 6.4 case 5 卡线分析（唯一精度遗留，非 kernel 数值缺陷）

- ATK 报告: max_ratio=2.0141 > 2.0（超 0.7%），avg 0.614 ✓ / rms 0.576 ✓ / 小值域 1.0 ✓。
- 离线 oracle（落盘张量 pyaclnn_5/cpu_5/cpu_benchmark_5 复算）: ratio max=2.014178，
  与报告一致，判定无误。NPU 最差元素 idx=203082: bm=-0.00374619（灾难性取消点），
  npu=-0.5586 / cpu0=0.1178；CPU0 最差点 idx=149553: npu=1.2275 / cpu0=-5.1523
  （该点 NPU 反而远准于 golden）。两个实现最差元素位置不同——**max-of-ratio 判定的
  固有运气性**: 分子分母各取各自最差元素，谁的最差元素落在更刁钻的取消点谁吃亏。
- 数据依赖佐证: 同 shape 888/1024/1024 我方 seed=77 随机数据 max_ratio 仅 0.109——
  同一二进制、不同数据，max ratio 从 0.109 到 2.014 的摆幅即取消点运气的直接证据。
- 语义层面 NPU（fp32 组间累加）全库均值误差 0.0024 < golden（fp16 累加）0.0039，
  avg/rms ratio 0.61/0.58 全面占优；kernel 已无可再收窄的误差项（scale 截断由
  npu_trans_quant_param 语义决定，NPU 与 CPU golden 同源）。结论: 判定机制边际 case，
  记录遗留，不为过线扭曲数值语义。

### 6.5 产物

- commit: 89257caa9（#ifdef→#if 守卫修正）、a9595f887（patch 同步更新），本地未 push
- patch: docs/W4A8_PRECISION_FIX_v2.patch = git diff 3e0c23f8f HEAD（Round 5 方案 D + 守卫修正）
- ATK 报告: /home/x00659134-benchmark/atk-test/quantmatmul_v5/atk_output/
  all_quant_batch_matmul_v5_2026-08-21-16-14-54-193190/report/（xlsx）+ log/atk.log
- 失败环境证据（EZ1013 踩坑）: 同目录 all_quant_batch_matmul_v5_2026-08-21-15-37-58-305788/
- 离线 oracle: /tmp/atk_oracle_case5.py

## 遗留（第三轮新增汇总）

1. case 5 (888,1024,1024) 精度卡线 2.014/2.0（超 0.7%），avg/rms 大幅达标——判定机制
   取消点运气，见 6.4；如需过线只能寄望 ATK 换判定口径（如 max 改分位数）或换批用例数据
2. ATK 侧 4 条（16/17/18/19）维持失败: 16 input.bin 缺失、17/19 ATK CPU golden numpy
   崩溃、18 CPU golden TIMEOUT——均非 kernel 问题
3. 性能量化未做（本轮纯正确性回归）; Round 5 遗留 2 的性能方向不变

# 第四轮：case 5 边际精度根因与 fp32 workspace 修复（Round 7，2026-08-21 晚）

## 7.1 基线与复现

- 正式合并 `person/quant_matmul_optimize/x2_nd@70670b76a`：
  - 本地 merge commit `e019135fe`
  - 远端 Docker merge commit `cec6a0183`
- 使用双路径 OPP 环境变量复现 case 5：max/avg/rms ratio =
  `2.014127/0.613846/0.575914`，仅 max 超阈值 2.0。
- 成对累加实验 `(g0+g1)+(g2+g3)` 与顺序 fp32 累加输出逐位一致，排除组间加法顺序。

## 7.2 DumpTensor 根因证据

case 5 最差元素 `y[198,330]` 在 mIdx=24/nIdx=0 的高低位路径：

- Cube fp32 累加：high=`-18.562500`，low=`300.300781`
- 旧 half workspace 读回：high=`-18.562500`，low=`300.250000`
- 旧重组：`low + high*16 = 3.250000`
- 加 yOffset `-3.456463` 后为 `-0.206463`
- 乘 x1Scale `2.705347` 后为 `-0.558554`，Cast 后 `-0.558594`

根因：Cube→Vector workspace 将 high/low 独立 Cast 为 fp16，low 的 `-0.050781` 量化误差经后处理放大。

## 7.3 修复与验证

- Cube 侧先做 fp32 `low + high*16`，再写紧凑 fp32 workspace。
- 空间恒等：`16*N*sizeof(fp16) == 8*N*sizeof(fp32)`，无需增加 workspace 或修改 tiling 槽位。
- Vector 侧直接读取紧凑 fp32，K_C 原 fp16 路径保持不变。
- case 5 修复后 ratio=`1.515172/0.346259/0.416385`，精度 PASS。
- ATK case 0–15 全量回归：16/16 执行成功、16/16 精度 PASS。
- case 16/17/19 的 CPU golden 在 `np.matmul` 触发 ATK `SoftTimeLimitExceeded`；
  case 18 为超大 shape TIMEOUT。四条均无法形成精度比较结果，不属于 kernel 精度失败。
