# conv2d_v2 5HD 数据通路 AICORE_EXCEPTION 定位报告

- 日期：2026-09-23
- 环境：Ascend950DT_9582 + CANN 9.1.0，ttk（ops-test-kit）cst/JIT 直启流程
- 用例：Conv2dV2_test_09_22（x (1,256,80,80) NCHW fp16，filter (256,256,3,3)，M 模式，tiling key 8658，
  kBL1=2304=weightKSize 即 BL1 fullload，pbBL1=1，workspace=17956864B = 16MB + 1.125MB）
- 关联设计文档：`conv2d_v2_nchw_weight_5hd_design.md`

---

## 1. 结论摘要

### 1.1 崩溃根因（已确证，实验闭环）

**kernel 入口的 `workspace` 参数指向的是"用户 workspace 区"起始（本例有效区恰为 1179648B = 5HD 区大小），
不含 16MB 系统保留区。5HD 实现中 `WEIGHT_5HD_WS_OFFSET = 16MB`（conv2d_v2_weight_5hd_impl.h:53）造成
双重偏移，实际写入落在完整分配 +32MB 之外 → AIV MTE3 越界写 → AICORE_EXCEPTION（error 95，
mte error 置位）。**

设计文档 §4 的假设"Kernel 侧 5HD 基址 = workspace + MIN_WORKSPACE_SIZE"错误：
系统 16MB 区已由 runtime/框架在传参时跳过（或等价地，kernel 收到的指针即用户区）。

**修复：`WEIGHT_5HD_WS_OFFSET = 0`（5HD 区直接从 workspace 参数起始写入）。**
E20/E24 实验证明 OFFSET=0 时写入地址全部合法（数据落点 [0, 1.125MB) 精确覆盖用户区）。

### 1.2 附带解释的历史谜团

- **"同二进制非确定性失败"（9 月 22 日 run21 PASS / run30 4/4 FAIL）**：越界写地址（+32MB 附近）是否
  恰好命中其它有效映射，取决于相邻 HBM 布局（共享设备其它用户占用差异）→ 偶发 PASS。
- **"AIV 完全空转 + AIC 仅 Alloc/EnQue 仍复现"的旧二分结论错误**：当日二分门控存在缺陷（详见 §3 教训），
  实际转换数据通路一直在执行。
- **`CCE Expects 6 arguments, received 4` 告警与本问题无关**：ttk 参数计数把 workspace 计入的方式
  （`profiling_structure.py:176`）与 json parameters 数量不一致所致，launch 实际 4 槽
  [x, filter, y, workspace] 传参正确（cst 模式 tiling 编译期固化，不占参数槽）。

### 1.3 遗留问题（未解决）

**E24：OFFSET=0 + 原始全量 5HD 实现（AIC Nd2Nz 读 workspace + 全同步协议）→ 挂死**（ttk 运行超 1 分钟
被中止，此前曾观察到 AIC Task TIMEOUT 模式）。workspace 越界修复后暴露的下一层问题：
**多轮同步协议（mode-0 barrier id=8 / mode-2 ready id=9 / receipt id=10）或 AIV 骨架与 AIC 装载次数
配对存在死锁**。数据通路本身已被 E20 证明正确（无同步 + OFFSET=0 时 CopyOut 全量写入无异常）。

---

## 2. 根因证据链（按实验编号）

### 2.1 边界探测（决定性）

实验状态统一为：AIC 旧 Dn2Nz 装载（E1 补丁）、AIV 仅启用 CopyOut（三段流水其余门控关闭）、
无任何跨核同步，仅改 `WEIGHT_5HD_WS_OFFSET`：

| 实验 | OFFSET | 实际写入区间（相对 workspace 参数） | 结果 |
|---|---|---|---|
| E20 | 0 | [0, 1179648B) | **PASS**（精度 PASS，AIC 旧路径） |
| E23 | 1MB | [1MB, 2.125MB) | **AIC_ERROR** |
| E22 | 14MB | [14MB, 15.125MB) | **AIC_ERROR** |
| E17d | 16MB（原值） | [16MB, 17.125MB) | **AIC_ERROR** |

有效区边界恰为 1179648B = 17956864 − 16777216 = 用户区大小。
若 workspace 参数为完整 17.9MB buffer 基址，E22/E23 区间均应合法——只有"参数=用户区指针"能同时解释四个结果。

补充佐证：
- **E18**：CopyOut 目标改 filter GM（有效地址）→ 无异常（精度坏属预期，UB 为垃圾数据）→ 崩溃由目的地址引起；
- **ttk DBG-WS 日志**（rts_sequence.py 临时补丁）：`len(ws_arrays)=1 sizes=[17956864]
  ws_mem=['0x12004dc00000']`——ttk 正确分配 17.9MB 并把指针放入 launch args（arg3，
  plog `GetArgsInfo: args(0 to 3) = 0x12004ca00000/x/filter/y, 0x12004dc00000, argsSize=32`）。
  host 侧 memcpy 17.9MB 成功说明物理分配完整；kernel 侧可用区仅 1.125MB → 参数在传入 kernel 前
  已偏移 +16MB（系统区由框架剥离）。
- **conv3d_v2 旁证**（生产中使用 workspace 的算子）：入口 `SetSysWorkspace(workspace);
  GetUserWorkspace(workspace)`，且 `GetUserWorkspace = ws指针 + 16MB`——该模式成立的前提同样是
  "kernel 收到的 ws 已是用户区语义"或框架有独立处理；5HD 实现未走该标准 API 而是手工 +16MB，双重偏移。

### 2.2 故障侧隔离（E1–E17 系列）

| 实验 | 内容 | 结果 |
|---|---|---|
| E1 | AIC 5HD 装载退回旧 Dn2Nz（去 wait/Nd2Nz/receipt） | FAIL → 排除 AIC 装载路径 |
| E3 | 去 mode-0 barrier | FAIL |
| E5 | AIV VecImpl 完全 no-op | **PASS** → 锁定 AIV VecImpl |
| E6 | 恢复 AIV Init（含 UB InitBuffer + 骨架 init） | **PASS** → Init 无罪 |
| E11 | ConvertChunk 入口早退（全禁） | **PASS** → 锁定 ConvertChunk |
| E16 | 去全部跨核同步（AIC+AIV） | FAIL → 排除同步协议（当时转换在跑） |
| E17a | 仅事件链（4 组本地 HardEvent Set/Wait） | **PASS** |
| E17b | 仅 CopyIn（MTE2 GM→UB，含 32B 超读） | **PASS**（本 shape filter 尺寸 32B 对齐，超读不跨页） |
| E17c | 仅 TransDataTo5HD | **PASS** |
| E17d | 仅 CopyOut（MTE3 写 workspace） | **FAIL** ← 唯一致崩组件 |

### 2.3 反向对照

- 同 tiling 参数关闭 WeightUbTrans 位（AIC-only launch，不触碰 workspace）：3/3 稳定 PASS；
- 6 月存量 vgager MIX 实现（不用 workspace）：稳定 PASS。

---

## 3. 方法论教训（记录给后续调试）

1. **E2 门控缺陷污染了 E12–E16**：为"重启用"转换加的 `chunk = 0xFFFFFFFFUL` 赋值使后续所有
   `if (chunk == 0xFFFFFFFFUL)` 形式的禁用门控全部失效——E12–E16 实为同一实验（全量转换）。
   门控必须用**独立的编译期常量**（`const bool enX = false`，依赖 dead-code 消除），且每次实验后
   用 `.i` 预处理产物 grep 验证门控真实生效。
2. **单变量原则**：E5 对 VecImpl 的 no-op 门控未随实验推进及时回退，导致 E7a–E10 的 id 扫描
   全部无效（Set 从未执行）。每轮实验前应 dump `.i` 确认改动生效。
3. **pc start 差值可用于区分 AIC/AIV 段**：MIX .o 中 `mix_aic` 在 .text[0, 0x6d60)、
   `mix_aiv` 在 [0x6d60, 0x9574)（符号表可查），plog 的 `current − pc start` 可定位卡点段。

---

## 4. E24 挂死问题（待定位）

**现象**：OFFSET=0 + 原始全量实现（恢复 run 包原始 conv_iterate_base_impl.h 与 weight_5hd_impl.h，
仅改 OFFSET）→ ttk 运行挂死（>1min 中止）。

**已排除**（E20/E17 系列）：workspace 地址、AIV 三段流水数据通路、本地事件链。

**嫌疑排序**（设计文档 §11 风险表 #1 的验证遗留）：
1. **mode-0 全核 barrier（id 8）语义**：若 barrier 需要 launch 内全部核（含 32 AIC）到达，而 AIC 不参与
   → AIV 全体卡死 → AIC 等 ready 永远等不到 → 整体死锁。mix12 参考工程验证时 AIC 侧有完整配对。
2. **AIV 骨架迭代次数 ≠ AIC BL1 装载次数**（WeightUbTransIterUpdate 复用推导 vs 5HD 强制
   ReduceKPreload 后的实际装载点）→ 某侧 flag 等待无配对。
3. mode-2 ready/receipt（id 9/10）与框架保留槽位（11–14）之外区域的交互（id 本身在 E7a 复测中
   被证明非决定因素，但当时转换被门控污染，结论需在干净状态下复核）。

**建议定位手段**（每轮 ≤1 分钟，注意中止卡死运行）：
- 二分同步原语：仅保留 barrier / 仅保留 ready-receipt / 全去掉（E16 干净复测）；
- AIC 端单点 hook 计数（`weight5hdLoadSeq` 写 GM 调试区）核对装载次数 S 与 AIV 骨架轮数；
- msprof / 设备侧 core dump 取卡死现场 pc（本流程无该工具，需换环境）。

---

## 5. 当前代码与环境状态（截至本文档撰写时）

| 位置 | 状态 |
|---|---|
| 仓库 `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_weight_5hd_impl.h` | run 包原始实现 + `WEIGHT_5HD_WS_OFFSET = 0`（E24 待验证修复） |
| 仓库 `conv/common/op_kernel/arch35/conv_iterate_base_impl.h` | run 包原始实现（E1/E22 补丁已清除） |
| 仓库其余 5HD 相关文件 | 与 9 月 22 日原始状态一致（未动） |
| 安装目录 `~/cann-9.1.0/opp/built-in/.../ops_nn/ascendc/` | 与仓库同步（E24 状态） |
| ttk `rts_sequence.py` | 含临时 DBG-WS 日志补丁（`_pack_launch_op_args` 开头，验证完可删） |
| 8_8_v2.csv / 测试表格 | **未修改**（workspace 由 ttk 从编译产物 json 自动分配，与 CSV 无关） |
| kernel_meta | E24 中止时的产物 |

**注意**：E24 运行被中止，设备上可能有残留 task；下次运行前确认设备空闲。

---

## 6. 下一步

1. **验证 workspace 修复**：解决 E24 挂死（§4）后，OFFSET=0 全量实现跑通 09_22（目标：PASS +
   mix_tolerance 精度达标）。
2. **回归**：0002/0005（同为 5HD 命中 shape）+ CSV 内非 5HD 用例。
3. **固化修复**：`WEIGHT_5HD_WS_OFFSET = 0` 并更新设计文档 §4（删除"基址 = workspace + 16MB"描述，
   注明 kernel workspace 参数即用户区起始）；host 侧 `GetWorkspaceSize` 的 16MB+5HD 总量公式保持不变。
4. **可选加固**：入口按 conv3d_v2 风格 `if (workspace == nullptr) return;` + `SetSysWorkspace/
   GetUserWorkspace` 标准 API 替代手工偏移，语义自解释。
5. 删除 ttk DBG-WS 临时日志。
