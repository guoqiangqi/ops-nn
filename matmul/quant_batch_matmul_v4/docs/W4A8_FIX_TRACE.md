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

## 本侧会话产物索引

- kernel 修复: matmul/quant_batch_matmul_v4/op_kernel/quant_batch_matmul_v4_msd_v200.h（+~90 行注释与逻辑）
- 本 trace: docs/W4A8_FIX_TRACE.md
- 交接文档更新: docs/W4A8_M32_HANG_DEBUG_STATUS.md（本侧副本）
- patch: docs/W4A8_M33_HANG_FIX.patch（git diff 生成，供合回主仓库）
