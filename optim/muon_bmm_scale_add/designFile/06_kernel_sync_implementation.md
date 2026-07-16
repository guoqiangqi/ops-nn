# MuonBmmScaleAdd Kernel 同步详细设计

## 1. 文档目的

本文单独定义 `MuonBmmScaleAdd` V1 在 MIX AIC 1:2 下的同步协议，包括：

- 一个 logical core 内 AIC、AIV0、AIV1 的角色映射；
- `ACC_READY` 和 `ACC_CONSUMED` 的语义；
- CrossCore Set/Wait 配平；
- 核内 pipe 可见性边界；
- warm-up、steady、end drain；
- tail、空分片和多 task 协议；
- 同步微型 Kernel 与压力测试。

本文不定义 MMAD、Fixpipe 参数、VF 数学表达式、GM offset 或 aclnn 行为。Kernel 计算主体见 [05_kernel_implementation.md](./05_kernel_implementation.md)。

## 2. 文件所有权

所有跨 AIC/AIV 的同步代码集中在：

```text
op_kernel/arch35/muon_bmm_scale_add_sync.h
```

该文件拥有：

- CrossCore sync mode；
- 语义 flag 到物理 flag ID 的映射；
- AIV0/AIV1 flag 地址映射；
- CrossCore Set/Wait wrapper；
- 必要的 CrossCore 前后核内 event/barrier；
- Debug 同步计数。

以下文件禁止直接调用 CrossCore API：

```text
muon_bmm_scale_add_block.h
muon_bmm_scale_add_basic_block_controller.h
muon_bmm_scale_add_basic_block.h
muon_bmm_scale_add_cube_compute.h
muon_bmm_scale_add_cube_compute_tools.h
muon_bmm_scale_add_vec_compute.h
muon_bmm_scale_add_vf.h
```

BasicBlock 是同步语义的唯一调用层，只能调用本文第 5 章定义的语义接口；即使 `muon_bmm_scale_add_basic_block.h` include Sync，也不得直接调用 CrossCore API。

## 3. 同步前提

V1 同步协议建立在以下固定前提上：

1. 一个 logical core 包含一个 AIC 和两个 AIV；
2. 三个角色处理完全相同的 ASW round/valid/taskId 序列；
3. 每个 AIV 只有一份 accChunk；
4. AIC 每个 task 向 AIV0/AIV1 各输出一个 acc 分片；
5. AIC 在对应 AIV 消费前不得覆盖该 AIV 的 accChunk；
6. AIV 的 MTE3 不读取 accChunk，因此 y 写回不阻止 accChunk 复用；
7. task 只切 Batch/M/N，单个 task 完成完整 K 累加；
8. 空 AIV 分片仍参与 ready/consumed 握手。

如果 Phase 0 证明平台不支持 MIX AIC 1:2 或上述寻址关系，必须回修整体方案，不能在同步层伪造额外角色或 GM 中转。

## 4. 同步语义

| 语义 | 方向 | Producer 完成条件 | Consumer 获得保证 |
| --- | --- | --- | --- |
| `ACC_READY` | AIC -> AIV0/AIV1 | 非空分片的 Fixpipe 已完成；空分片已确认为 no-op | VF 可以读取当前 accChunk，或执行空分片 no-op |
| `ACC_CONSUMED` | AIV0/AIV1 -> AIC | VF 已完成当前 task 对 accChunk 的最后一次读取 | AIC 可以再次向该 accChunk Fixpipe |

`ACC_READY` 不表示 bias 已搬入；bias 是 AIV 本地 MTE2 依赖。`ACC_CONSUMED` 不表示 MTE3 已完成；outChunk 与 accChunk 独立。

## 5. 同步接口

### 5.1 对 Kernel 暴露的接口

```cpp
class MuonBmmScaleAddSync {
public:
    __aicore__ void InitAic(uint32_t logicalCoreId);
    __aicore__ void InitAiv(uint32_t logicalCoreId, uint32_t aivIndex);

    // AIC only
    __aicore__ void AicWaitAccWritableBeforeFixpipe(uint32_t localTaskIndex);
    __aicore__ void AicPublishAccReady();
    __aicore__ void AicDrainLastAcc(uint32_t localTaskCount);

    // AIV only
    __aicore__ void AivWaitAccReady();
    __aicore__ void AivPublishAccConsumed();
};
```

角色错误调用在 Debug 构建中断言，Release 构建依靠编译分支消除无效路径。

### 5.2 接口语义

`AicWaitAccWritableBeforeFixpipe(localTaskIndex)`：

- localTaskIndex=0 时 no-op；
- localTaskIndex>0 时等待 AIV0 和 AIV1 对上一 task 的 consumed；
- 返回后才允许当前 task Fixpipe 覆盖两个 accChunk。

`AicPublishAccReady()`：

- 必须位于所有非空 Fixpipe 输出完成之后；
- 空分片不要求实际 Fixpipe 写入，但仍发布 ready；
- 向 AIV0 和 AIV1 各发布一次 ready。

`AicDrainLastAcc(localTaskCount)`：

- localTaskCount=0 时 no-op；
- 否则等待两个 AIV 对最后一个 task 的 consumed；
- 返回后当前 logical core 不再有未消费 acc。

`AivWaitAccReady()`：等待本 AIV 当前 task 的 ready，返回后 VF 才能读取 accChunk。

`AivPublishAccConsumed()`：必须位于 VF 最后一次 acc 读取之后，且不需要等待 MTE3。

## 6. Logical Core 与 Task 数

### 6.1 角色映射

Phase 0 必须验证并记录：

- AIC 的 block index 到 logicalCoreId；
- AIV 的 block/sub-block index 到 logicalCoreId；
- AIV0/AIV1 的 `aivIndex`；
- inactive core 是否根本不启动，或启动后直接无 task 返回；
- `blockDim=activeCoreNum` 对 MIX 1:2 的实际含义。

映射结果封装在统一 helper，不得由同步层和 Block 层各写一份公式。Controller 读取该 helper 结果后，将同一 `LogicalCoreInfo` 传给 Block 和 BasicBlock/Sync。

### 6.2 每个 logical core 的 task 数

Controller 按 [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md) 遍历 `roundNum`，只统计满足 `taskId<taskNum` 的有效 round：

```text
if logicalCoreId >= taskNum:
  T = 0
else:
  T = ceil((taskNum - logicalCoreId) / activeCoreNum)
```

AIC、AIV0、AIV1 必须计算出相同的 T。尾轮 invalid round 不产生同步；有效 task 内的空 AIV 分片仍计入 T。Debug 版本可记录首尾 taskId，验证三角色一致。

## 7. 状态机

### 7.1 AIC

```text
state = ACC_WRITABLE

for localTaskIndex in [0, T):
  compute current task into L0C

  if localTaskIndex > 0:
    wait AIV0 ACC_CONSUMED(previous task)
    wait AIV1 ACC_CONSUMED(previous task)
  state = ACC_WRITABLE

  fixpipe current acc to AIV0/AIV1
  set AIV0 ACC_READY(current task)
  set AIV1 ACC_READY(current task)
  state = ACC_PUBLISHED

if T > 0:
  wait AIV0 ACC_CONSUMED(last task)
  wait AIV1 ACC_CONSUMED(last task)
state = DRAINED
```

Cube 计算可以在等待上一 accChunk consumed 之前执行，因为结果位于 L0C；等待必须发生在下一次 Fixpipe 覆盖 AIV accChunk 之前。

### 7.2 单个 AIV

```text
state = WAIT_READY

for localTaskIndex in [0, T):
  optionally load bias
  wait ACC_READY(current task)
  state = ACC_READABLE

  consume acc or execute empty-slice no-op
  set ACC_CONSUMED(current task)
  state = ACC_RELEASED

  optionally store y
  state = WAIT_READY

state = DONE
```

空分片不能跳过 Wait/Set。MTE3 可以在 consumed 之后继续运行，因为它只读取 outChunk。

### 7.3 时序阶段

| 阶段 | AIC | AIV |
| --- | --- | --- |
| Warm-up | 计算 T0，Fixpipe，发布 ready(T0) | 可预取 bias(T0)，等待 ready(T0) |
| Steady | 计算 Tn；Fixpipe 前等待 consumed(Tn-1) | 消费 Tn，发布 consumed(Tn)，写回 Tn |
| Drain | 等待 consumed(last) | 完成最后一次 consumed；MTE3 独立结束 |

V1 不使用虚构的初始 consumed credit。第一个 task 通过 AIC wrapper 的 no-op 分支进入 Fixpipe。

## 8. Set/Wait 配平

设一个 logical core 有 T 个 task：

| 通道 | Set 次数 | Wait 次数 |
| --- | ---: | ---: |
| AIC -> AIV0 ready | T | T |
| AIC -> AIV1 ready | T | T |
| AIV0 -> AIC consumed | T | T |
| AIV1 -> AIC consumed | T | T |

AIC 对 consumed 的 T 次 Wait 由两部分组成：

```text
loop 内等待 previous: T - 1
end drain 等待 last: 1
总计: T
```

当 T=0 时，所有次数均为 0；当 T=1 时，loop 内没有 consumed Wait，只在 drain 等待一次。

## 9. Outstanding 上界

由于 AIC 在发布下一次 ready 前必须先消费上一 task 的两个 consumed：

```text
outstanding ready per AIV <= 1
outstanding consumed per AIV <= 1
```

因此协议不依赖用 taskId 派生 flag，也不需要按 loop generation 轮换 flag。固定语义 flag 可以重复使用，但前提是目标平台的 Set/Wait 计数语义经 Phase 0 证明与上述握手一致。

“单 core 超过 15 个 task”并不意味着允许累计 15 个以上 credit；测试目标是证明逐 task 握手始终把 outstanding 保持在 1 以内。

## 10. Flag 映射

### 10.1 抽象映射

同步实现内部至少需要四个逻辑通道：

```text
READY_AIV0
READY_AIV1
CONSUMED_AIV0
CONSUMED_AIV1
```

物理映射必须满足：

- ready 和 consumed 不混用同一方向语义；
- AIV0/AIV1 可被 AIC 独立等待；
- 不与 Kernel 内其他事件或框架保留 flag 冲突；
- 同一 logical core 的通道不会串到其他 core；
- 连续多 task 重用不会遗留 credit。

### 10.2 Phase 0 前禁止固化

以下内容在微型 Kernel 验证前只能使用占位符，不能写成最终常量：

- CrossCore sync mode 数值；
- ready/consumed 的 flag ID；
- AIV1 是否使用 `FLAG_ID_MAX` 或 `+16`；
- Set/Wait 的模板 pipe 参数；
- flag 计数上限和 reset 行为。

验证完成后，将结论和参考头文件版本记录在 `muon_bmm_scale_add_sync.h` 注释及本文档中。

## 11. Pipe 可见性

### 11.1 AIC 发布 ready

依赖链：

```text
MMAD complete
  -> Fixpipe may read L0C
  -> Fixpipe writes accChunk complete/visible
  -> CrossCore Set ACC_READY
```

`AicPublishAccReady()` 必须绑定到能保证 Fixpipe 写入先于 ready 的 producer pipe，或在 Set 前使用经验证的核内 event/barrier。

### 11.2 AIV 消费 acc

依赖链：

```text
CrossCore Wait ACC_READY
  -> VF may read accChunk
  -> VF last acc read complete
  -> CrossCore Set ACC_CONSUMED
```

若 bias MTE2 与 VF 分属不同 pipe，另需本地 `MTE2 -> V` 依赖；它不属于 CrossCore 通道。

### 11.3 AIV 写回

```text
VF writes outChunk
  -> local V -> MTE3 dependency
  -> MTE3 writes y
```

`ACC_CONSUMED` 可以在 VF 生成 outChunk 后、MTE3 前发布。若实际 VF 分块会在 MTE3 已开始时再次读取 acc，必须推迟 consumed 到最后一次读取之后。

### 11.4 AIC 等待 consumed

`AicWaitAccWritableBeforeFixpipe()` 只 gate 下一次 Fixpipe 对 accChunk 的覆盖，不应无条件阻塞下一 task 的 GM/L1/L0/MMAD 计算。具体放置点由 BasicBlock 保证。

## 12. 空分片与 Tail

### 12.1 空 AIV 分片

例如 M=1、mTile=2：

```text
AIV0 rowValid=1
AIV1 rowValid=0
```

AIV1 的协议：

```text
skip bias MTE2
wait ACC_READY
skip acc read/VF
set ACC_CONSUMED
skip MTE3
```

空分片的 consumed 表示“该 AIV 不需要当前 acc”，并不要求制造 dummy VF 访问。

### 12.2 非空 Tail

M/N/K tail 不改变同步次数。每个 task 无论有效元素多少，仍对应每个 AIV 一次 ready 和一次 consumed。K tail 只影响 AIC 计算，N tail 只影响 Fixpipe/VF/MTE3 有效范围。

### 12.3 禁止提前返回

进入 task 循环后，以下条件均不能直接 return：

- rowValid=0；
- nValid 小于向量宽度；
- K 只有一个 stage；
- 当前 task 是最后一个 task；
- alpha/beta 为 0、NaN 或 Inf。

任何错误分支若可能破坏配平，应在进入同步循环前由 Host/Tiling 排除。

## 13. 实现骨架

下面只展示结构，物理 mode/flag/pipe 使用 Phase 0 结果替换：

```cpp
class MuonBmmScaleAddSync {
public:
    __aicore__ void AicWaitAccWritableBeforeFixpipe(uint32_t localTaskIndex)
    {
        if (localTaskIndex == 0) {
            return;
        }
        WaitConsumedFromAiv0();
        WaitConsumedFromAiv1();
    }

    __aicore__ void AicPublishAccReady()
    {
        SetReadyToAiv0();
        SetReadyToAiv1();
    }

    __aicore__ void AicDrainLastAcc(uint32_t localTaskCount)
    {
        if (localTaskCount == 0) {
            return;
        }
        WaitConsumedFromAiv0();
        WaitConsumedFromAiv1();
    }

    __aicore__ void AivWaitAccReady()
    {
        WaitReadyForCurrentAiv();
    }

    __aicore__ void AivPublishAccConsumed()
    {
        SetConsumedForCurrentAiv();
    }
};
```

private wrapper 才允许包含 `CrossCoreSetFlag`、`CrossCoreWaitFlag` 和硬件常量。

## 14. Debug 可观测性

Debug 微型 Kernel 可为每个角色记录：

```text
logicalCoreId/aivIndex
localTaskCount
readySet/readyWait
consumedSet/consumedWait
firstTaskId/lastTaskId
finalState
timeout/errorCode
```

正式 Kernel 不写同步统计到 GM，避免改变性能和时序。发布代码只保留可编译关闭的断言。

## 15. 测试设计

### 15.1 Host 状态机模型

用无硬件依赖的模型枚举：

- T=0/1/2/15/16/17/31/32；
- AIV0/AIV1 非空；
- AIV1 为空；
- 两个 AIV 都有 tail；
- 模拟 ready/consumed 延迟重排；
- 验证任何前缀下 outstanding 均不超过 1；
- 验证最终 Set/Wait 配平且状态为 DRAINED/DONE。

### 15.2 同步微型 Kernel

不接入真实 MMAD，只使用小型可识别 acc 数据验证：

1. AIC 为每个 task 生成 `(logicalCoreId, taskId, aivIndex)` 标记；
2. AIC 写两个 AIV 目标 buffer 并发布 ready；
3. AIV 校验标记，延迟若干周期后发布 consumed；
4. AIC 在收到两个 consumed 后复用 buffer；
5. Host 检查所有标记和计数。

覆盖：

- activeCoreNum=1 和多 core；
- taskNum 小于/等于/大于 core 数；
- taskNum 不可整除 core 数；
- 单 core 超过 15 个 task；
- AIV0/AIV1 人为不同延迟；
- 最后一个 task end drain；
- 空分片 no-op；
- 连续多次 kernel launch；
- 多 stream 并发。

### 15.3 真实 Kernel 联调

- M=1 触发 AIV1 空分片；
- M=150/300 验证两个逻辑窗口；
- N/K tail；
- taskNum 不能整除 activeCoreNum；
- 长时间压力测试无死锁和 timeout；
- 在 Debug 统计中每个通道 Set=Wait=T。

### 15.4 负向注入

仅在测试版本中注入：

- 跳过一次 AIV consumed，确认 AIC drain 可检测 timeout；
- 错用 AIV1 flag，确认标记校验失败；
- 在 VF 完成前提前 consumed，使用数据 guard 检测覆盖；
- 取消 end drain，验证下一次复用测试能够暴露残留状态。

负向注入不得进入发布 Kernel。

## 16. 参考实现边界

可参考：

- `matmul/transpose_quant_batch_mat_mul/op_kernel/arch35/transpose_quant_batch_mat_mul_asw_kernel_advanced.h`：AIC 与两个 AIV 的独立通知形式；
- `matmul/quant_batch_matmul_v3/op_kernel/arch35/qbmm_mix_online_dynamic.h`：MIX ready/consumed wrapper 组织；
- `matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_asw_kernel_advanced.h`：ASW round 和尾轮 valid 过滤；
- `matmul/gemm_v3/op_kernel/gemm_v3_base_kernel.h`：核内 pipe 边界。

只能复用经目标平台验证的 API 形态，不能直接复制 flag ID、sync mode、ping-pong 假设或 buffer 生命周期。

## 17. Phase 0 产出

同步 Phase 0 必须形成可审计记录：

```text
target product / npu arch
MIX block/sub-block mapping
sync mode
READY_AIV0/READY_AIV1 physical mapping
CONSUMED_AIV0/CONSUMED_AIV1 physical mapping
producer/consumer pipe
AIV1 offset rule
counter/credit semantics
maximum verified task count
micro-kernel source and test result
```

任一项缺失时，不得把占位常量合入正式 Kernel。

## 18. 完成标准

- 所有 CrossCore 原语只存在于 `muon_bmm_scale_add_sync.h`；
- BasicBlock 只调用第 5 章语义接口，其余计算层不依赖 Sync；
- AIC/AIV0/AIV1 对每个 task 的序列一致；
- 四个通道的 Set/Wait 次数均为 T；
- outstanding 上界为 1；
- T=0/1 和 T>15 均正确；
- 空分片和所有 tail 不改变同步次数；
- 最后一个 task 必须 drain；
- consumed 精确保护 accChunk 最后一次读取，不等待无关 MTE3；
- Phase 0 的 mode/flag/pipe 映射有微型 Kernel 证据；
- 状态机模型、同步微型 Kernel 和真实 Kernel 压力测试全部通过。
