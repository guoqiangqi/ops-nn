# FlashKDA Grad 固定容量 Metadata 布局与分核实现

本文说明当前代码的 **ABI v2**，供其他算子参考改造。实现入口是
[flash_kda_grad_metadata.py](./flash_kda_grad_metadata.py)。字段、容量和算法以该文件中的常量及 AICPU kernel 为准。

本次迁移保留本仓库默认 `disable_recompute=True` 的保存缓存行为，以及既有的门控饱和导数、因果系数残差补偿和缓存消费语义。

当前方案由 **AICPU 读取有效长度、计算实际分核边界并写入 metadata**；Host 读取固定头信息，选择已经生成的计划；设备 kernel 直接消费各核的任务区间。metadata 不再存放随序列数、头数增长的逐任务表。

## 1. 设计边界与数据流

```text
维度属性 + cu_seqlens / seqused
              │
              ▼
 AICPU：检查长度、统计工作量、生成三类逐核计划
              │
              ▼
 uint32[1760]：头信息 + persistent / chunk / state 表
              │
              ├── Host：解析头信息、选择 persistent 或 staged
              │
              └── AI Core：按当前阶段使用对应计划，并读取原始长度输入
```

metadata 生产接口的入参保持不变，但固定大小的输出只承载计划和摘要，无法替代完整的变长序列信息。因此主反向也必须收到生成计划时使用的长度：TND 传入 `cu_seqlens`，BSND/BNSD 使用有效长度时传入 `seqused`；全长 padded 输入可省略长度 Tensor。长度输入仍为 INT32，metadata 输出为 UINT32。若生成 metadata 时显式传入了 `seqused`，主反向也须再次传入，即使每项恰为 S。

计划数量按**不同任务划分方式**确定，不按执行阶段数量累加。重算、staged 之间存在相同的任务归属，可以复用分核表。当前保存三个候选计划，使 Host 可以在不重新分核的情况下选择路径，也不需要 metadata 接口接收重算、门控等路径选择参数。

## 2. 固定内存布局

当前实际值为 `n1=32`、`n2=16`、`PLAN_COUNT=3`，每张表预留 36 个 Cube 核记录：

```text
METADATA_WORDS = 32 + 36 × 16 × 3 = 1760
字节数         = 1760 × sizeof(uint32) = 7040 bytes = 6.875 KiB
```

此前讨论中的 80 个头字段只是预估，最终实现使用 32 个，包含三组计划摘要。当前不采用 7,232 字节的布局。

| 区域 | uint32 下标范围（左闭右开） | 字节偏移 | 大小 |
|---|---|---:|---:|
| 全局头信息 | `[0, 32)` | 0 | 128 bytes |
| `PLAN_PERSISTENT=0`，`[36][16]` | `[32, 608)` | 128 | 2304 bytes |
| `PLAN_CHUNK=1`，`[36][16]` | `[608, 1184)` | 2432 | 2304 bytes |
| `PLAN_STATE=2`，`[36][16]` | `[1184, 1760)` | 4736 | 2304 bytes |

第 `plan` 类计划、第 `core` 个核、第 `field` 个字段的 uint32 下标为：

```python
index = HEADER_WORDS + (plan * MAX_AIC_CORES + core) * CORE_WORDS + field
# 即 32 + (plan * 36 + core) * 16 + field；字节偏移为 4 * index。
```

36 是容量上限，实际核数 `C=min(platform_info.cube_core_num, 36)`。表的跨计划步长始终按 36 计算，不能换成实际核数。每个记录对应一个 Cube 核及其配套 AIV，不是一个 AIV 的独立记录。

### 2.1 全局头信息：32 个 uint32

| 下标 | 常量名（省略 `HEADER_` 前缀） | 含义 |
|---:|---|---|
| 0 | `MAGIC` | `0x4B444142`，标识当前反向 metadata |
| 1 | `ABI_VERSION` | 当前为 2 |
| 2 | `STATUS` | AICPU 校验状态，0 表示成功 |
| 3 | `BATCH` | 序列数 B |
| 4 | `VALUE_HEADS` | Value 头数 Nv |
| 5 | `STORAGE_LENGTH` | TND 为总 token 数 T，padded 为单条序列物理长度 S |
| 6 | `CHUNK_COUNT` | 所有序列实际 chunk 数之和，不乘头数 |
| 7 | `FLAGS` | `has_cu + has_seqused + 2*is_packed`；合法值见下文 |
| 8 | `QUERY_HEADS` | Q/K 头数 Nqk |
| 9 | `CORE_NUM` | 本次实际使用的 Cube 核数 C |
| 10 | `CHUNK_WORK` | 所有序列 `max(实际 chunk 数, 1)` 之和 |
| 11 | `HAS_MASKED` | 存在空序列或非 64 对齐尾块时为 1 |
| 12 | `STATE_PARTS` | 状态递推的 Value 维分片数 P，取 1 或 8 |
| 13 | `PERSIST_BALANCED` | persistent 计划是否达到当前估算均衡门槛 |
| 14 | `LENGTHS_HASH` | 有效长度的第一组摘要 |
| 15 | `LENGTHS_HASH2` | 有效长度的第二组摘要 |
| 16–19 | `PLAN_SUMMARIES + 0*4` | persistent 计划摘要 |
| 20–23 | `PLAN_SUMMARIES + 1*4` | chunk 计划摘要 |
| 24–27 | `PLAN_SUMMARIES + 2*4` | state 计划摘要 |
| 28 | `GRADIENT_SLOTS` | staged 梯度工作区槽位数：`(CHUNK_COUNT+B)*Nv` |
| 29 | `CAPACITY` | metadata 容量，以 uint32 为单位，固定 1760 |
| 30 | `CORE_CAPACITY` | 逐计划预留核数，固定 36 |
| 31 | 保留 | 当前为 0 |

`FLAGS=0` 表示 padded 全长；`FLAGS=1` 表示 padded + `seqused`；`FLAGS=3` 表示 TND + `cu_seqlens`。TND 不能缺少 `cu_seqlens`。

每组计划摘要按以下顺序保存 4 个字段：

| 相对下标 | 常量名 | 含义 |
|---:|---|---|
| 0 | `PLAN_ACTIVE_CORES` | 实际负载大于 0 的核数 |
| 1 | `PLAN_UNITS` | 不可再拆分的调度单元总数 |
| 2 | `PLAN_TOTAL_WEIGHT` | 全部调度单元的估算权重之和 |
| 3 | `PLAN_MAX_LOAD` | 单核最大估算权重 |

权重用于当前计划内部的划分和均衡判断，不是测得的耗时；不同计划的权重不能直接作为阶段耗时比较。两组长度摘要用于一致性检查，不是完整长度表，也不是密码学完整性校验。

### 2.2 每核记录：16 个 uint32

| 相对下标 | 常量名（省略 `CORE_` 前缀） | 含义 |
|---:|---|---|
| 0–3 | `BEGIN_B/N/S/P` | 核任务起点的序列、头、chunk、Value 分片坐标 |
| 4–7 | `END_B/N/S/P` | 核任务终点坐标，不包含终点 |
| 8 | `TOKEN_START` | 起点所属序列之前的有效 token 数之和 |
| 9 | `CHUNK_PREFIX` | 起点所属序列之前的实际 chunk 数之和 |
| 10 | `VALID_CHUNK_PREFIX` | 起点所属序列之前包含空序列占位的工作 chunk 数之和 |
| 11 | `WORK_BEGIN` | 当前计划展平任务流的起始单元编号 |
| 12 | `WORK_END` | 当前计划展平任务流的终止单元编号，不包含终点 |
| 13 | `EST_WEIGHT` | 当前核区间的估算权重 |
| 14 | `ACTIVE` | 负载大于 0 时为 1，否则为 0 |
| 15 | `RESERVED` | 当前为 0 |

**B/N/S/P 是展平任务流的边界坐标，不是四个独立维度上的矩形范围。** 全部坐标从 0 开始；这里的 S 表示 chunk 编号，不是存储长度。persistent/chunk 的 N 为 Q/K 头编号，state 的 N 为 Value 头编号。统一结束哨兵为 `(B,0,0,0)`。

起点前缀锚定在该序列开头。例如起点 chunk 为 4，`TOKEN_START` 仍是该序列的 token 前缀，不额外加 `4*64`。padded 的数据寻址仍使用物理 batch 和序列内偏移，不能把有效 token 前缀当作 padded 存储地址。

核号 `>=C` 的记录全部清零；`<C` 的空闲核可能保留规范化边界及前缀，但 `WORK_BEGIN==WORK_END`、`EST_WEIGHT=0`、`ACTIVE=0`。有效核号不保证连续，不能把 `ACTIVE_CORES` 理解为“只有前几个核有任务”。

## 3. 三类分核计划

令第 b 条序列有效长度为 `L_b`，定义：

```text
k_b = ceil(L_b / 64)             实际 chunk 数
m_b = max(k_b, 1)                含空序列占位的工作 chunk 数
R   = Nv / Nqk                  每个 Q/K 头对应的 Value 头数，须为正整数
K_b = sum(k_j, j<b)             实际 chunk 前缀
M_b = sum(m_j, j<b)             工作 chunk 前缀
U_b = sum(L_j, j<b)             有效 token 前缀
```

TND 的 `L_b=cu_seqlens[b+1]-cu_seqlens[b]`；padded 带长度时为 `seqused[b]`，否则为物理长度 S。

| 计划 | 调度单元及展平顺序 | 单元权重 | 单元总数 | 总权重 |
|---|---|---|---|---|
| persistent | `(b, qk_head)` | `m_b*R` | `B*Nqk` | `Nv*sum(m_b)` |
| chunk | `(b, qk_head, chunk)` | `R` | `Nqk*sum(m_b)` | `Nv*sum(m_b)` |
| state | `(b, value_head, part)` | `m_b` | `B*Nv*P` | `Nv*P*sum(m_b)` |

### 3.1 Persistent：完整序列和 Q/K 头归同一核

一个单元拥有该序列、该 Q/K 头下的 R 个 Value 头，以及整个 chunk 递推链。核可以持有多个相邻单元，但一个单元不跨核拆分。这样可以在核内沿 chunk 反向处理并复用状态和工作区。

当 `B*Nqk` 较小或长度差异较大时，这种粗粒度单元可能无法均衡。AICPU 保存实际计划和均衡摘要，Host 再据此选择是否使用 persistent。

### 3.2 Chunk：独立 chunk 并行，GQA 同组归属一致

一个单元是一个序列、一个 Q/K 头、一个工作 chunk。它包含该 Q/K 头关联的 R 个 Value 头，保证同组头在这个 chunk 上具有一致的核归属。该计划用于重算和 staged 中可以按 chunk 独立执行的阶段。

长度为 0 时 `k_b=0`、`m_b=1`，仍保留一个工作单元，以便处理 `dh0=dht`、padded 输出清零等工作。这个占位不代表存在真实 token，也不增加 `CHUNK_COUNT`。

### 3.3 State：切 Value 维，保持时间递推链完整

一个单元是 `(序列, Value 头, Value 分片)`，该分片拥有全部 chunk 的递推链。当前 D=128，分片规则为：

```text
B*Nv >= C：P=1，每片 128 个 Value 元素
B*Nv <  C：P=8，每片 16 个 Value 元素
```

第 p 片的 Value 范围是 `[p*(128/P), (p+1)*(128/P))`。重算状态按 chunk 正向递推，反向状态梯度按 chunk 逆向递推；两者使用同一张 state 表，只改变单元内部的遍历方向。**不能沿有依赖的时间轴把递推链分给不同核。**

## 4. AICPU 如何生成实际边界

实现为 `flash_kda_grad_metadata_kernel` 和 `_aicpu_boundary`，不是 Host 预先计算后上传。

1. 清零输出，要求容量恰为 1760；填写 magic、版本、维度、核数和容量。
2. 检查头数整除关系、核数、长度合法性和计数溢出；扫描有效长度，统计实际 chunk、工作 chunk、masked 标记、摘要及工作区槽位数。
3. 为每个计划计算单元数和总权重 W。
4. 对核 i 计算理想权重边界，再将其映射到最近的不可拆分单元边界。
5. 保存边界、起点前缀、单元区间、负载和有效标记；汇总计划摘要并判断 persistent 均衡性。

理想边界采用整数计算：

```python
start_target = (W * i       + C // 2) // C
end_target   = (W * (i + 1) + C // 2) // C
```

`_aicpu_boundary` 从序列开头累计权重，找到目标所在的序列。若该序列单元权重为 w、之前累计权重为 `cost_prefix`，则取：

```python
local = (max(target - cost_prefix, 0) + w // 2) // w
```

再把 local 解码为当前计划的 B/N/S/P。若取整后越过该序列的最后一个单元，则继续到下一序列，输出规范化的边界；到达任务流末尾时输出结束哨兵。

相邻核的终点和起点使用相同目标及同一个映射函数，因此区间连续、无重复、无遗漏。不可拆分单元较大时，部分核会得到空区间；算法不通过拆开递推依赖强行填满所有核。

persistent 的均衡门槛为：

```text
W * 10 >= max_load * C * 8
等价于：平均估算负载 / 最大单核估算负载 >= 0.8
```

这里 C 包含本次启动的空闲核，因此一个大单元占用单核时不会被误判为均衡。这个比率不是硬件利用率或性能保证。

本仓在同步固定容量 metadata 后，将来源实现的 90% 门槛调整为 80%，使部分变长分段继续使用 persistent。metadata 布局、逐核边界与 masked chunk 的重算路径约束保持不变；验证结果见 [迁移验证报告](metadata_validation.md)。

当前算法不排序、不生成逐任务 GM 表，每个边界通过扫描序列定位，复杂度约为 `O(PLAN_COUNT*C*B)`；固定的是输出容量，计算量仍随序列数变化。

### 4.1 状态码与溢出约束

| 状态 | 常量（省略 `STATUS_`） | 触发条件 |
|---:|---|---|
| 0 | `OK` | 成功 |
| 1 | `BAD_CU_START` | `cu_seqlens[0] != 0` |
| 2 | `BAD_LENGTH` | 有效长度为负，包括 cu 非单调 |
| 3 | `BAD_PADDED_LENGTH` | padded 有效长度超过物理 S |
| 4 | `BAD_PACKED_END` | TND 末尾 cu 不等于总长度 T |
| 5 | `BAD_METADATA_CAPACITY` | 容量、维度/核数属性或内部计数上限不合法 |

UINT32 输出不表示支持全部 UINT32 规模：当前维度和内部计数仍受 INT32 上限约束，包括有效 token 总数、`(sum(k_b)+B)*Nv`、`B*Nv*P`、`sum(m_b)*Nv*P`。

多数输入错误写入 `HEADER_STATUS` 后正常结束 AICPU 调用，调用返回成功不代表计划有效。Host 必须检查头中的状态码，以及 magic、ABI、容量和形状。

## 5. 路径选择与阶段复用

Host 的 `metadata_host_info` 只回读固定的 32 个头字段并按 Tensor 版本缓存，不把长度 Tensor 或完整计划搬到 CPU 重新分核。`backward_schedule` 根据 persistent 均衡标记选择初始策略；`owner_schedule_for_launch` 直接返回 metadata 本身，不额外生成或上传 owner 表。

| 执行路径 / 阶段 | 使用的计划 | 分核原则 |
|---|---|---|
| persistent 反向 | persistent | 一个 Q/K 头组的整条反向递推链归同一核 |
| 重算阶段 1：独立 chunk 中间量 | chunk | chunk 独立计算，包含 qg/kg/gamma/W/U 等 |
| 重算阶段 2：状态与 v_new | state | 每个 Value 分片完成正向递推 |
| staged 阶段 1：独立中间量 | chunk | chunk 并行 |
| staged 阶段 2：反向状态递推 | state | 每个 Value 分片完成反向递推 |
| staged 阶段 3：chunk 梯度 | chunk | 复用相同 chunk 归属 |
| staged 阶段 4：Q/K、gate、beta 等最终梯度 | chunk | 继续复用 chunk 归属 |

重算两阶段和 staged 四阶段可以先后执行，因此阶段数可以达到 6；persistent 与 staged 的反向策略互斥。无论最终选择哪条路径，存储的独立计划始终只有 3 类，而不是为每阶段各预留一张表。

### 5.1 为什么“启用重算且需要 masked chunk”会转 staged

主入口先选择初始策略并判断 chunk 路径，再执行以下规则：

```python
if not disable_recompute and not staged and needs_masked_chunks:
    staged = True
```

这使重算与后续反向使用当前实现支持的阶段划分和通道生命周期。它是执行模板约束，独立于 AICPU 的负载均衡判断；不表示 metadata 没有计算 persistent 计划。

`HEADER_HAS_MASKED` 只反映长度事实，不能直接当作完整的 `needs_masked_chunks`。当前 full chunk 路径还要求 Q/K 与 Value 头数一致、`block_size>1` 等条件；GQA 或不满足 full 路径条件的配置，即使长度为 64 的整数倍，也可能需要 masked 路径。staged 路径本身选择 masked chunk 实现。

## 6. 设备如何消费计划

以下辅助函数位于 [metadata 实现](./flash_kda_grad_metadata.py)，由
[persistent](./flash_kda_grad_persistent.py)、
[staged](./flash_kda_grad_staged.py) 和
[重算实现](./flash_kda_grad_recompute.py) 共同使用。

| 辅助函数 | 消费方式 |
|---|---|
| `_owner_loop_bounds` | 读取 persistent 的 `WORK_BEGIN/END`，步长为 1 |
| `_chunk_task_loop_bounds` | 将 chunk 边界映射为需要访问的序列/Value 头候选范围 |
| `_staged_chunk_bounds` | 将候选头组的 chunk 范围与当前核的 chunk 计划求交 |
| `_state_loop_bounds` | 读取 state 的 `WORK_BEGIN/END`，再解码 Value 头与分片 |
| `_task_info` | 从计划起点前缀及原始长度输入恢复当前序列的寻址信息 |

chunk 求交使用的头组起点为 `M_b*Nqk + (value_head//R)*m_b`，因此同一 Q/K 头关联的 Value 头得到相同 chunk 归属。设备执行 AICPU 给定的区间，不再按运行时取模重新分配任务。

`_task_info` 中仍保留 `TASK_*` 和 `TASK_WORDS=7`，它们只是函数临时标量元组的字段编号，**不代表输出中仍有一个七字段的变长任务表**。函数利用当前核计划中的可用序列锚点，补扫必要的长度；TND 的实际 token 起点直接来自 cu。

### 6.1 固定 metadata 与变长工作区的区别

[主实现](./flash_kda_grad.py) 中 `_gradient_slot` 对 persistent 使用逐核复用槽位，对 staged 使用唯一的全局槽位：

```text
slot = (K_b+b)*Nv + value_head*(k_b+1) + chunk
槽位总数 = (sum(k_b)+B)*Nv
```

每个序列/Value 头预留 `k_b+1` 个槽位，用于实际 chunk 及递推边界/空序列处理。固定容量承诺只针对 metadata，状态、梯度等工作区仍可能随 B、头数和 chunk 数增长。

### 6.2 分核归属与同步必须一起保持

staged 在跨核依赖的阶段间使用全局交接；相同 chunk 归属的后续阶段可以使用局部交接。即使本核当前计划没有任务，只要后续执行全局同步，就不能提前退出。

一个 Cube 核下的 AIV 行分工也必须与生产者一致。本次实现中 masked `d_v_new` 写回后的小块转换使用 `BackwardCastVector(..., rows=16).run(..., contiguous_partition=True)`：64 行 chunk 由两个 AIV 分别连续负责前 32 行和后 32 行，转换前用 `vec_sync_all()` 保证本 AIV 的写入完成，再沿原有交接发布给 Cube。

若改成按 16 行块交错分配转换任务，AIV 可能读到另一 AIV 尚未完成写入的 GM 临时数据。该问题不能仅凭“逐核计划没有重叠”排除；其他已有生产消费关系的转换也不应无条件套用此行划分。相关回归用例为 [原 UT 文件](../../test/flash_kda_grad/ut/test_flash_kda_grad_ut.py) 中的 `test_staged_masked_cast_repeated_runs`。

## 7. 一个可手算的 staged 示例

取 `B=1, Nqk=Nv=1, L=1024, D=128, C=4`，则有 16 个实际 chunk。

persistent 只有一个不可拆分单元，总权重和最大负载均为 16，均衡比为 `16/(4*16)=0.25`，因此选择 staged。又因为 `B*Nv<C`，state 采用 8 个 Value 分片。

| 核号 | chunk 计划范围 | state 分片范围 | 对应 Value 元素范围 |
|---:|---|---|---|
| 0 | `[0,4)` | `[0,2)` | `[0,32)` |
| 1 | `[4,8)` | `[2,4)` | `[32,64)` |
| 2 | `[8,12)` | `[4,6)` | `[64,96)` |
| 3 | `[12,16)` | `[6,8)` | `[96,128)` |

每个 state 分片仍独立遍历全部 16 个 chunk：重算时 0→15，反向时 15→0。表中 chunk 范围用于独立阶段，并不限制 state 阶段的递推范围。

## 8. 给其他算子的改造步骤

1. **先识别依赖与最小调度单元。** 区分独立 chunk、完整递推链和可切的特征维；GQA 等共享输入的组应统一考虑核归属。
2. **按任务归属复用计划。** 相同任务划分的不同阶段共用表，确实不同的划分才增加 plan。确定核容量、每核字段、头摘要和版本号，明确所有字段的单位及端点语义。
3. **让 AICPU 输出最终分配。** 在设备侧读取长度、检查边界与溢出、计算权重、生成各核区间。Host 只读取摘要和选择模板；不能在 Host 重建分核表。
4. **改造每个设备消费者。** 将轮转/取模遍历替换为计划区间；用原始长度和少量前缀恢复地址。同步检查重算、反向、空序列、padding、GQA 和工作区槽位是否覆盖。
5. **保持多级同步与归属一致。** 核间依赖、Cube/AIV 交接、AIV 内行归属分别检查；空闲核不能跳过必须参与的全局同步。
6. **更新接口契约与缓存。** 固定 dtype/shape；长度仍作为独立输入传给消费者；按设备、属性、Tensor 身份及版本管理缓存。维度、长度或实际核数改变后重新生成计划。
7. **先验证覆盖与正确性，再采集性能。** 计划应无交叠、无遗漏，递推依赖不被拆开；性能应区分 metadata 冷启动、缓存命中、重算及反向 kernel 耗时。

当前缓存使用输入/输出 Tensor 版本和输入弱引用避免失效快照与地址复用；无版本计数的 inference Tensor 走非缓存路径。调用者应把 metadata 视为只读快照，不能通过未被版本计数追踪的裸指针修改长度或计划。头摘要校验不等于对任意篡改的逐核记录做完整校验。

AICPU 异步生产还需要 ready event、跨流等待和 `record_stream` 保证依赖及 Tensor 生命周期。复制出来的 Tensor 不自动携带生产者挂在原 Tensor 上的 Python 事件属性；外部传入快照仍须满足调用流已正确建立依赖的契约。不要把变长任务表藏到 Python 属性中绕过固定输出设计。

### 8.1 验证入口

metadata 分核、Host 适配和 staged masked 回归均已合入原有的
[test_flash_kda_grad_ut.py](../../test/flash_kda_grad/ut/test_flash_kda_grad_ut.py)，共享编译夹具及参考函数。

| 验证目标 | 仓内入口 |
|---|---|
| 固定 ABI、分核覆盖 | `test_fixed_plans_cover_every_indivisible_unit`、`test_typical_t8192_n96_all_batch_sizes` 等 |
| 真实 AICPU 与生成的 C++ 对照 | `test_aicpu_device_output_matches_cpp` |
| Host 头解析、缓存与 Native 参数契约 | `test_capacity_is_constant_and_host_info_reads_fixed_header`、`test_native_specs_match_launcher_metadata_and_length_arguments` 等 |
| staged masked 转换与 AIV 归属回归 | `test_staged_masked_cast_repeated_runs` |
| 主算子精度与功能用例 | 同一 UT 文件中的参考计算、精度及集成用例 |
| 公共调用接口与长度参数要求 | [算子接口说明](./README.md) |

在仓库根目录、具备对应 CANN/DSL/PyTorch 环境时，可使用：

```bash
# 主 UT 的 CPU 检查，包括固定布局和 Host 适配；排除设备、工具链和较重用例。
python -m pytest -q -m 'not npu and not ascendc_toolchain and not slow' test/flash_kda_grad/ut/test_flash_kda_grad_ut.py

# 在指定 NPU 上运行包含真实 AICPU 的固定布局检查。
KDA_METADATA_NPU_DEVICE=0 python -m pytest -q test/flash_kda_grad/ut/test_flash_kda_grad_ut.py::test_aicpu_device_output_matches_cpp

# staged masked 路径的设备回归。
KDA_NPU_DEVICE=0 python -m pytest -q test/flash_kda_grad/ut/test_flash_kda_grad_ut.py::test_staged_masked_cast_repeated_runs
```

迁移时至少覆盖核数小于容量、单元少于核数、跨序列边界、不等长和空序列、64 对齐及尾块、GQA、P=1/8、persistent/staged、启用/关闭重算、非法长度和计数溢出。修改布局时同步调整生产者、所有消费者、Host 校验、ABI 版本及测试，不能只修改容量常量。
