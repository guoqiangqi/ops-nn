# RotateQuant M 轴分组实现说明

## 分层修改

| 层次 | 实现位置 | 行为 |
| --- | --- | --- |
| ACLNN | `op_api/aclnn_rotate_quant.cpp`、`aclnn_rotate_quant_v2.h` | 新增 V2 导出；新旧接口共享公共流程；分组独立校验；处理非连续输出保留 |
| L0 | `op_api/rotate_quant.cpp` | 输入按 x/rot/alpha/group_list 传入；group_list_type 追加到原属性末尾 |
| 算子定义 | `op_host/rotate_quant_def.cpp`、`op_graph/rotate_quant_proto.h` | 声明可选列表和属性 |
| 编译配置 | 四个平台的 `rotate_quant_binary.json` | 为可选列表生成占位参数，保证原调用参数不会错位 |
| InferShape | `op_host/rotate_quant_infershape.cpp` | 分组时检查 `(M,N)/(E,K,K)/(E,)`，输出整体 shape 保持；按 IR 索引读取可选输入 |
| Tiling | `op_host/arch35/rotate_quant_tiling.*` | 追加 groupMode/groupNum/groupListType；分组时 B=1，确定单 tile 容量，组尾在 Device 计算 |
| 外层 kernel | `op_kernel/arch35/blaze/rotate_quant.h` | 默认 `EnableGrouped=false`；根据 groupMode 选择旧 kernel 或新的分组 kernel |
| Scheduler | ops-tensor `block_scheduler_rotate_quant.h` | 原模板增加布尔参数；false 特化保留原类主体，true 特化实现跨组任务定位 |
| 内层 kernel | ops-tensor `kernel_grouped_rotate_quant.h` | 全局轮次调度，组切换时重载 rot，保持 C/V 同步与双缓冲状态 |
| BlockMmad | ops-tensor `block_mmad_rotate_quant.h` | 复用，不修改；调用方在首次加载及组切换时传入 true |
| Epilogue | ops-tensor `block_epilogue_rotate_quant.h` | 复用量化、布局与搬出逻辑；只将奇数 scale 分支的行偏移中间值扩为 uint64，避免乘法溢出 |

arch22 只同步内部参数占位，并拒绝非空 group_list；原 INT8/INT4 路径保留。原非分组 arch35 调度和 tiling 分支保留。内部 tiling key 继续为 0，由新字段 groupMode 在统一入口分派。

## 调度与数据地址

令 `Q=N/K`，第 i 组从原始第 `s_i` 行开始，有 `m_i` 行。将 X 看作 `(M*Q,K)`：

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

返回值包含独立的 groupIdx。E 不进入 problemShape 的 B；B 保持 1，避免触发原 N 轴多 rot 布局。E 与 N/K 可以完全不同。

Device 在构造调度器时扫描 groupList，检查非负、单调性和 M 上界；count 模式使用 `value <= M-prefix` 避免加法溢出。全部合法后才发布任务总数，非法列表或全空组均不产生计算任务。后续通过单调游标定位分组，不分配 E 规模的 UB 缓存；每个核初始化和正常迭代均至多扫描 O(E) 个组。重复查询以及逆序查询也能得到一致结果。

第 c 个核处理 `c,c+C,c+2C,...`。由于实际分组长度在 Device，Host 首版启动全部 C 个 AIC；没有任务的 AIC/AIV 在同步初始化前退出。`mL1*K <= 16384`，同时满足双缓冲 L1 和 L0 的容量约束。

## 同步及 rot 缓存

每个核的 `loadedGroup` 初始为 -1。首次任务或 `loadedGroup != tile.groupIdx` 时调用 BlockMmad 的 rot 加载分支；同组后续任务继续复用 L1 中的 rot。跨组换 rot 仍由原 BufferSlot 的 MTE2/MTE1 锁保护。

BlockMmad 只初始化一次。roundIdx、tilePingPong、l0PingPong 和 Fixpipe 选择的 AIV 子核都不在组边界重置。AIC 从第二轮起等待上一轮 AIV 完成搬出，再生产下一 tile；AIV 用全局 roundIdx 奇偶选择消费者，并在当前核仍有后续全局任务时发送应答。判断后继任务使用 `tileIdx+C<T`，包括跨组后继。

这避免组尾漏发应答、切组时重新使用上一组 rot、以及 Cube/Vector 对不同 tile 使用不同奇偶编号。

## Vector 与输出保留

Cube 的 FP32 累加结果仍经 Fixpipe 转成 BF16 后送入 AIV UB。之后复用原有每 32 元素的 abs/max、可选 clamp、MX scale/reciprocal、目标类型转换、FP4 打包及 scale pad。

Epilogue 始终持有全局 Y/scale 基址和完整 `(M,N,K,1)` 形状；仅传入全局坐标 q，不叠加第二次组基址。K=32 且 N/K 为奇数时，沿用原每行补齐一个 scale 字节的分支，组边界总在完整 M 行边界。

任务只覆盖 `[0,M_eff*N)` 的逻辑输出和对应 M 行 scale。连续输出不写尾部；非连续输出先保留旧值到临时张量再进行整体 view 写回。零行组不消费 rot，不产生 tile，也不改变同步奇偶。

## 验证入口与状态

已添加的测试代码：

- NN ACLNN UT：两种列表模式、E 与 N/K 不同、E/rot 不匹配、非法 E/dtype/type、非连续输出、groupList 为空时原 N 轴多 rot 语义、A2/A3 拒绝分组。
- NN tiling UT：分组元数据、1024 上界、非法属性、B=1、固定 epilogue 容量和启动核数。
- NN InferShape UT：alpha 不占运行时输入位置时，仍从第四个 IR 输入正确读取 groupList。
- Tensor kernel UT：实际调度器在 AIC 和两个 AIV 子核上的一致性、空组、部分覆盖、1024 组、逆序/重复查询、非法 Device 列表、旧调度器坐标。
- `tests/assets/rotate_quant_aclnn_golden.py` 新增 V2 golden，逐组调用原算法并保留初始输出尾部。
- `tests/st/arch35/ttk_aclnn_rotate_quant_v2_st.csv` 提供 7 个场景，覆盖 K=32/64/128、FP4/两类 FP8、clamp、两种分组模式、全空组、部分覆盖和多轮切组。

Tensor 调度器 UT 的运行入口：

```bash
cd /path/to/ops-tensor_rotate_quant_blaze
bash build.sh --opkernel -u --ops=rotate_quant --soc=ascend950
```

本地 Windows 环境未安装可用的 CANN/C++ 编译工具链及 NPU，以上 C++ UT 和设备 ST 尚未执行。已执行差异空白检查、20 个 binary 配置条目的参数一致性检查、旧 scheduler 主体/旧内层 kernel/BlockMmad 的逐文本不变性检查、golden Python 语法和 CSV 字段检查，以及 CMake 本地依赖选择测试。这些检查不能替代两仓联合编译、设备精度、同步死锁和性能验证。

另已运行调度及地址算术模型：5728 组配置、431298 个 tile 通过，检查了组归属、核归属、输出前缀连续覆盖、空组、奇数 N/K 的 scale padding 和跨组应答边界。该结果是模型检查，不表示实际 C++ kernel 已通过运行验证。

设备验收应另外逐字节比较未覆盖的 Y/scale，并覆盖非连续 view、全空组、前/中/后空组、组间不同 rot、组尾跨核轮次、E=1 的原算子对照、旧三维 N 轴 rot 和大偏移场景。性能应分别记录列表扫描、小组 tile 碎片和跨组 rot 重载的影响。
