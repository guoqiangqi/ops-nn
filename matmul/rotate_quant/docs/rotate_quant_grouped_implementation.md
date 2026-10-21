# RotateQuant M 轴分组实现说明

分组特性仅在 Ascend950 生效。公共 ACLNN/L0、InferShape 和 arch35 Tiling 按具体 SoC 限制；不将 DAV_3510 架构检查作为 Ascend350 的分组授权。

## 分层修改

| 层次 | 实现位置 | 行为 |
| --- | --- | --- |
| ACLNN | `op_api/aclnn_rotate_quant.cpp`、`aclnn_rotate_quant_v2.h` | 新增 V2 导出；新旧接口共享公共流程；分组独立校验；处理非连续输出保留 |
| L0 | `op_api/rotate_quant.cpp` | 输入按 x/rot/alpha/group_list 传入；group_list_type 追加到原属性末尾 |
| 算子定义 | `op_host/rotate_quant_def.cpp`、`op_graph/rotate_quant_proto.h` | 声明可选列表和属性 |
| 编译配置 | Ascend950 的 `rotate_quant_binary.json` 与算子 CMake | 仅 Ascend950 追加列表占位并定义 `ROTATE_QUANT_ENABLE_GROUPED`，其他平台恢复原参数表 |
| InferShape | `op_host/rotate_quant_infershape.cpp` | 分组时检查 x[M,N]、rot[E,K,K] 或 [E,N/K,K,K]、groupList[E]，输出整体 shape 保持；按 IR 索引读取可选输入 |
| Tiling | `op_host/arch35/rotate_quant_tiling.*` | 追加 groupMode/groupNum/groupListType；组内共享 rot 时 B=1，按 N 片段使用 rot 时 B=N/K；确定单 tile 容量，组尾在 Device 计算 |
| 外层 kernel | `op_kernel/arch35/blaze/rotate_quant.h` | 默认 `EnableGrouped=false`；根据 groupMode 选择旧 kernel 或新的分组 kernel |
| Scheduler | ops-tensor `block_scheduler_rotate_quant.h` | 原模板增加布尔参数；false 特化保留原类主体，true 特化实现跨组任务定位 |
| 内层 kernel | ops-tensor `kernel_grouped_rotate_quant.h` | 全局轮次调度，组切换时重载 rot，保持 C/V 同步与双缓冲状态 |
| BlockMmad | ops-tensor `block_mmad_rotate_quant.h` | 复用；首次或 rotationIdx 变化时传入 true，B>1 沿用每 tile 重载 rot 的双缓冲路径 |
| Epilogue | ops-tensor `block_epilogue_rotate_quant.h` | 复用量化、布局与搬出逻辑；只将奇数 scale 分支的行偏移中间值扩为 uint64，避免乘法溢出 |

arch22 Tiling、旧 kernel 入口及其直接调用测试恢复到新增分组前的实现，无新增列表参数或分组判断。L0 在非 Ascend950 平台使用原三输入、六属性的调用形式；Ascend350 的原 MX 功能保留，只有 Ascend950 的入口具有分组参数及分派分支。Ascend950 内部 tiling key 继续为 0，由 groupMode 选择普通或分组 kernel。

## 调度与数据地址

令 `Q=N/K`，第 i 组从原始第 `s_i` 行开始，有 `m_i` 行。三维共享 rot 分支将 X 看作 `(M*Q,K)`：

```text
L_i = m_i * Q
T_i = ceil(L_i / mL1)
P_i = sum(T_j, j < i)
T   = sum(T_i)
```

全局任务 `t` 属于满足 `P_i <= t < P_i+T_i` 的组。在该组中的任务号为 `j=t-P_i`：

```text
q    = s_i * Q + j * mL1
blkM = min(mL1, L_i - j*mL1)
coord = (q,0,0,0)
X 地址   = x + q*K
rot 地址 = rot + i*K*K
Y 地址   = y + q*K 个逻辑输出元素（FP4 按字节打包）
```

返回值包含独立的 groupIdx。E 不进入 problemShape 的 B；上述三维共享 rot 分支使用 B=1。四维 rot 使用 B=Q=N/K，E 与 Q 可以完全不同。

Device 在构造调度器时扫描 groupList，检查非负、单调性和 M 上界；count 模式使用 `value <= M-prefix` 避免加法溢出。全部合法后才发布任务总数，非法列表或全空组均不产生计算任务。后续通过单调游标定位分组，不分配 E 规模的 UB 缓存；每个核初始化和正常迭代均至多扫描 O(E) 个组。重复查询以及逆序查询也能得到一致结果。

第 c 个核处理 `c,c+C,c+2C,...`。由于实际分组长度在 Device，Host 首版启动全部 C 个 AIC；没有任务的 AIC/AIV 在同步初始化前退出。`mL1*K <= 16384`，同时满足双缓冲 L1 和 L0 的容量约束。

## 同步及 rot 缓存

每个核的 `loadedRotation` 初始为 -1，rotationIdx=groupIdx*B+coordB。B=1 时，首次任务或 rotationIdx 改变触发 rot 加载，同组后续任务继续复用 L1 中的 rot；B>1 时，沿用 BlockMmad 每 tile 重载 rot 的双缓冲路径。跨组换 rot 仍由原 BufferSlot 的 MTE2/MTE1 锁保护。

BlockMmad 只初始化一次。roundIdx、tilePingPong、l0PingPong 和 Fixpipe 选择的 AIV 子核都不在组边界重置。AIC 从第二轮起等待上一轮 AIV 完成搬出，再生产下一 tile；AIV 用全局 roundIdx 奇偶选择消费者，并在当前核仍有后续全局任务时发送应答。判断后继任务使用 `tileIdx+C<T`，包括跨组后继。

这避免组尾漏发应答、切组时重新使用上一组 rot、以及 Cube/Vector 对不同 tile 使用不同奇偶编号。

## Vector 与输出保留

Cube 的 FP32 累加结果仍经 Fixpipe 转成 BF16 后送入 AIV UB。之后复用原有每 32 元素的 abs/max、可选 clamp、MX scale/reciprocal、目标类型转换、FP4 打包及 scale pad。

Epilogue 始终持有全局 Y/scale 基址和完整 `(M,N,K,B)` 形状；B=1 时传入展开行坐标，B>1 时传入原始全局 M 行号及 N 片段下标，不叠加第二次组基址。K=32 且 N/K 为奇数时，沿用原每行补齐一个 scale 字节的分支，组边界总在完整 M 行边界。

任务只覆盖 `[0,M_eff*N)` 的逻辑输出和对应 M 行 scale。连续输出不写尾部；非连续输出先保留旧值到临时张量再进行整体 view 写回。零行组不消费 rot，不产生 tile，也不改变同步奇偶。

## 验证入口与状态

已添加的测试代码：

- NN ACLNN UT：两种列表模式、E 与 N/K 不同、E/rot 不匹配、非法 E/dtype/type、非连续输出、groupList 为空时原 N 轴多 rot 语义、A2/A3 拒绝分组。
- NN tiling UT：分组元数据、1024 上界、非法属性、B=1、固定 epilogue 容量和启动核数。
- NN InferShape UT：alpha 不占运行时输入位置时，仍从第四个 IR 输入正确读取 groupList。
- Tensor kernel UT：实际调度器在 AIC 和两个 AIV 子核上的一致性、空组、部分覆盖、1024 组、逆序/重复查询、非法 Device 列表、旧调度器坐标。
- `tests/assets/rotate_quant_aclnn_golden.py` 新增 V2 golden，逐组调用原算法并保留初始输出尾部。
- `tests/st/arch35/ttk_aclnn_rotate_quant_v2_st.csv` 提供 20 个场景，覆盖 K=32/64/128/256、FP4/两类 FP8、clamp、两种分组模式、全空组、部分覆盖和多轮切组。

Tensor 调度器 UT 的运行入口：

```bash
cd /path/to/ops-tensor_rotate_quant_blaze
bash build.sh --opkernel -u --ops=rotate_quant --soc=ascend950
```

本地 Windows 环境未安装可用的 CANN/C++ 编译工具链及 NPU，以上 C++ UT 和设备 ST 尚未执行。此前已经记录旧 scheduler/旧内层 kernel/BlockMmad 的文本检查、golden Python 语法、CSV 及调度算术模型检查。平台范围收敛后，重点重新检查 Ascend950 的扩展 ABI 与其他三平台的原 ABI、arch22 文件恢复情况以及按 SoC 配置的编译宏。这些静态检查不能替代两仓联合编译、设备精度、同步死锁和性能验证。

补充 Host UT 覆盖同属 arch35 的 Ascend350 拒绝非空分组、空 groupList 保留旧 MX 接口，以及 InferShape/Tiling 的 SoC 限制。当前工作区原有的第三方依赖 CMake 修改保持，不依赖此前已撤销的 `OPS_TENSOR_SOURCE_DIR` 功能。

本次平台范围修订已完成：6 个撤回文件与分组前基线一致；Ascend950 的 6 个 binary 条目为四输入/七属性，其余三平台的 14 个条目为原三输入/六属性；对应 kernel 参数数量为 8/7。通过 `cmake -P` 执行仓库实际 `add_kernel_sources()` 函数，四平台配置均通过，只有 Ascend950 携带分组宏。本次改动的差异格式检查通过；这些结果仍是静态及构建配置检查，不是 CANN 编译或设备测试通过。

另已运行调度及地址算术模型：5728 组配置、431298 个 tile 通过，检查了组归属、核归属、输出前缀连续覆盖、空组、奇数 N/K 的 scale padding 和跨组应答边界。该结果是模型检查，不表示实际 C++ kernel 已通过运行验证。

设备验收应另外逐字节比较未覆盖的 Y/scale，并覆盖非连续 view、全空组、前/中/后空组、组间不同 rot、组尾跨核轮次、E=1 的原算子对照、旧三维 N 轴 rot 和大偏移场景。性能应分别记录列表扫描、小组 tile 碎片和跨组 rot 重载的影响。

## K=256 扩展

Ascend950 的普通与分组路径均接受 K=256。Host 按 L0B 双缓冲容量选择 baseK；L0B=64 KiB 时 baseK=64，复用 BlockMmad 的四次 K 轴 MMAD 累加，完成整个旋转结果后才执行 Fixpipe 和 MX 量化。baseM 同时受 L0A/L0C、两份 A/rot L1 Buffer 及 Epilogue 的 16384 元素容量限制，并向下对齐 16，因此每 tile 最多 64 行。Scheduler 和 Epilogue 的坐标及量化语义不变；K=32/64/128 保持原分块，其他芯片保持原支持范围。

## 四维分组 rotation

分组支持 rot[E,K,K] 和 rot[E,Q,K,K]，Q=N/K。普通模式仍只接受 [K,K] 或 [Q,K,K]。分组范围仅为 Ascend950。

分组 Scheduler 的 true 特化按运行时 B 选择任务映射，不增加模板参数：

```text
B=1（组内共享 rot）：T_i=ceil(m_i*Q/mL1)，保持原展开行调度。
B=Q>1（组内按 N 片段选择 rot）：T_i=ceil(m_i/mL1)*Q。
组内任务 u：
  coordM = s_i + floor(u/Q)*mL1
  coordB = u % Q
  blkM   = min(mL1, m_i-floor(u/Q)*mL1)
  rotIdx = i*Q + coordB
  X/Y 起始逻辑元素偏移 = coordM*N + coordB*K
```

Q=1 的四维 rot 归并到 B=1。groupNum 始终为 E，空组不压缩矩阵下标。实际 groupList 内容仍由 Device 检查；Host 的组内多 rot 分支按原始 M 行估计 mL1，并保持原 L1/L0/UB 容量上限。

Kernel 将 rot 建立为 [E*B,K,K] 的连续逻辑视图，选择 i*B+coordB。乘法使用 int64，不实际复制或转置整个 rot。MakeLayoutAGm、BlockMmad 及 Epilogue 复用既有 B>1 的 X 行距 N、rot 双缓冲和 Y/scale 跨行写回。K=256 仍使用容量约束的 baseK 分段累加，E/Q 不增加单 tile Buffer 占用。

新增 ACLNN/InferShape/Tiling/Scheduler UT、9 条四维 ST，以及分组 Golden 的三维/四维等价、独立按组按片段矩阵乘、空组和未覆盖输出保留检查。实际 CANN 编译和 NPU 功能/精度/性能验证仍待执行。
