# Conv3DBackpropInput (hfloat32/NCDHW/SwinUnetr net ID4447_0012_1) 性能差异分析报告

## 一、问题概述

针对 `Conv3DBackpropInput_hfloat32_NCDHW_SwinUnetr_net_ID4447_0012_1` 算子，binary 模式与 dynamic 模式在 TTK 仿真器上执行同一用例时存在性能差异。本报告通过流水图（Chrome Trace JSON）、Cube 核指令 trace（ifu.dump 动态反汇编）和源码 diff 三层定位，确认性能差异根因。

- **binary 代码路径**：`/home/c00619416/Ascend/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_backprop_input_v2/arch35/`
- **dynamic 代码路径**：`/home/c00619416/Ascend_newest/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_backprop_input_v2/arch35/`
- **流水图结果路径**：`/home/c00619416/ttk/ttk/model_results/Conv3DBackpropInput_hfloat32_NCDHW_SwinUnetr_net_ID4447_0012_1/{binary,dynamic}/`

---

## 二、性能差异总览（流水图分析）

### 2.1 整体性能（Model::End total_cycle，真实壁钟时间）

| 版本 | total_cycle (us) | 事件数 |
|------|-----------------|--------|
| **binary** | **138180** | 100378 |
| **dynamic** | **134576** | 93481 |

**dynamic 更快 3604 us (2.68%)**。

### 2.2 各功能单元 duration 对比

| CAT | binary_dur (us) | dynamic_dur (us) | diff (us) | binary_cnt | dynamic_cnt |
|-----|-----------------|------------------|-----------|------------|-------------|
| MTE2 | 769681 | 766516 | +3165 | 256 | 256 |
| CUBE | 287087 | 297939 | -10852 | 433 | 433 |
| SCALAR | 297363 | 281408 | **+15955** | 70734 | 65863 |
| MTE1 | 273367 | 283081 | -9714 | 1097 | 1097 |
| SCALARLDST | 177178 | 153992 | **+23186** | 21166 | 19780 |

- **binary 的 SCALAR + SCALARLDST 累计多 39141 us**（标量开销更大）。
- **dynamic 的 CUBE/MTE1 等待更大**（MTE1↔Cube 同步气泡多 ~18.7ms），但其更精简的标量代码足以抵消，净耗时仍更短。
- CUBE/MTE1/MTE2 事件数完全一致 → 两者 tiling 形状/分块数相同，**计算工作量一致（均为 216 个 MMAD tile）**。

### 2.3 关键路径定位

关键路径在 **tid=0**（主标量流水线，end 时间 = Model 结束时间）：

| | binary tid=0 | dynamic tid=0 | diff |
|---|-------------|---------------|------|
| 跨度 (us) | 138083 | 134479 | **+3604** |
| SCALAR | 70045 | 64228 | +5817 |
| SCALARLDST | 64093 | 53963 | +10130 |

binary 在 tid=0 多花约 15947us 标量工作，其中 3604us 无法被访存/Cube 延迟掩盖，直接拉长壁钟。

---

## 三、动态反汇编分析（ifu.dump 指令 trace）

### 3.1 静态代码与动态执行对比

通过解析 `log_ca/core0.cubecore0.ifu.dump`（Cube 核取指单元 trace，等效动态反汇编）：

| 维度 | binary | dynamic |
|------|--------|---------|
| 静态指令数 | 4392 | 4568 |
| 动态发射次数 | 103935 | 99618 |
| 每 tile 发射指令数 | **481.2** | **461.2** |
| 热点循环 PC | `0x91566f9ed4` 等 | `0x9156700188` 等 |

PC 地址完全不同 → **确认两套独立编译的核代码**。binary 每 tile 多发射 **20 条标量指令** × 216 tile = +4320 条（与实测 +4317 完全吻合）。

### 3.2 每 tile 指令数差异（按助记符）

| 助记符 | binary/tile | dynamic/tile | diff | 归因 |
|--------|------------|-------------|------|------|
| ADD | 60.1 | 51.9 | **+8.2** | GetXxxByFlag 三元运算 |
| MOV_XD_IMM | 59.2 | 51.9 | **+7.3** | 手动 event ID 加载 |
| XOR | 5.2 | 1.0 | **+4.2 (5x)** | `!PingPongFlag` 翻转 |
| JUMPC | 25.8 | 23.9 | +1.9 | XOR 链附带条件分支 |
| SIGNEXT | 2.6 | 0.6 | +1.9 | event_t 类型转换 |
| ST_XD_XN_IMM | 14.7 | 13.2 | +1.6 | event ID/flag 写回 |
| MOV_XD_XN | 12.7 | 11.3 | +1.4 | flag/event 传递 |
| SUB | 3.7 | 2.4 | +1.3 | 循环下标递减方式 |
| **合计** | | | **+20.0** | |

### 3.3 XOR 指令定位（反汇编实测）

| | XOR 静态位置数 | XOR 总执行次数 | 热 XOR（~216 次）|
|---|---------------|---------------|------------------|
| binary | 9 | 1122 | 5 个 |
| dynamic | 3 | 222 | 1 个 |

binary 的 5 个热 XOR 各执行 ~216 次（= tile 数），位于 per-tile 循环内，模式为 `LD → ZEROEXT → CMP → XOR → ST → JUMPC`（带条件分支）。dynamic 对应代码用 `LD → AND → SHL → AND → CMPN → ST`（无分支）。

---

## 四、源码级根因分析

### 4.1 差异文件清单

对 arch35 目录 diff，共 14 个文件有差异，按 diff 规模排序：

| diff 行数 | 文件 |
|-----------|------|
| 229 | `convolution_3d_backprop/conv3d_bp_func_arch35.h` |
| 101 | `convolution_3d_backprop/conv3d_bp_common_func.h` |
| 50 | `convolution_3d_backprop/impl/conv_bp_input_sub_func.h` |
| 38 | `convolution_3d_backprop/conv3d_bp_impl_base.h` |
| 30 | `convolution_3d_backprop/impl/conv_bp_input_sub_func_utils.h` |
| 27 | `convolution_3d_backprop/impl/conv_bp_input_sub_func_load_gm_to_l1.h` |
| 17 | `convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c_dispatch.h` |
| 10 | `convolution_3d_backprop/impl/conv_bp_sub_func_load_gm_to_l1a.h` |
| ≤8 | 其余 6 个文件 |

### 4.2 核心根因：L1/L0C buffer 管理方式不同

**binary 采用手动 TBuf + 手动 ping/pong flag + 手动 event ID 管理；dynamic 重构为 TQue 队列自动管理。** 这是两套代码最大的架构差异，直接导致 per-tile 循环多出 20 条标量指令。

#### 差异一：手动 ping/pong flag 翻转 → XOR 指令（+4.2/tile）

binary 独有 **7 处** `!PingPongFlag`，dynamic 仅 **1 处**。`!` 运算编译为 `XOR reg, 1`。

binary `conv3d_bp_common_func.h`:
```cpp
// ComputeL1APreLoad (per-tile 执行)
self->ctx.a1PingPongFlag_ = !self->ctx.a1PingPongFlag_;   // line 151, 编译成 XOR
Convolution3DBackpropFunc::LoadToA1<...>(...);
self->ctx.a1PingPongFlag_ = !self->ctx.a1PingPongFlag_;   // line 154, 编译成 XOR

// ComputeL1BPreLoad (per-tile 执行)
self->ctx.b1PingPongFlag_ = !self->ctx.b1PingPongFlag_;   // line 163
self->ctx.b1PingPongFlag_ = !self->ctx.b1PingPongFlag_;   // line 166

// CalcL0KIdx (per-tile 执行)
if (self->ctx.tiling_->al1Pbuffer > 1) {
    a1PingPongFlag = !a1PingPongFlag;                     // line 74
}
if (self->ctx.tiling_->bl1Pbuffer > 1) {
    b1PingPongFlag = !b1PingPongFlag;                     // line 82
}
```

dynamic 对应代码：**删除了 ComputeL1APreLoad/ComputeL1BPreLoad 中的 flag 翻转**，CalcL0KIdx 不再接收 flag 参数，由 TQue 内部自动轮转 ping/pong。

#### 差异二：`GetXxxByFlag` 三元运算符 → CMP+SEL+LD 指令（+15.5/tile）

binary 有 **15 处** `GetXxxByFlag` 调用，dynamic **0 处**（整个函数族被删除）。每次 `flag ? ping : pong` 编译成比较+选择+加载。

binary `conv3d_bp_common_func.h` 定义了 5 个辅助函数：
```cpp
template <class Intf>
__aicore__ inline LocalTensor<typename Intf::SrcAT> GetA1TbufByFlag(Intf* self, bool flag) {
    return flag ? self->ctx.a1Ping_ : self->ctx.a1Pong_;          // CMP+SEL+LD
}
template <class Intf>
__aicore__ inline event_t GetA1EventIdByFlag(Intf* self, bool flag) {
    return flag ? self->ctx.a1PingEventId_ : self->ctx.a1PongEventId_;  // CMP+SEL+LD
}
// 同理: GetB1TbufByFlag, GetB1EventIdByFlag, GetL0cEventIdByFlag
```

binary `ComputeL0A`（per-tile 执行）：
```cpp
if (unlikely(l0aKIdx == 0)) {
    self->ctx.cacheA1Buf_ = GetA1TbufByFlag<Intf>(self, self->ctx.a1PingPongFlag_);   // CMP+SEL+LD
    self->ctx.curA1EventId_ = GetA1EventIdByFlag<Intf>(self, self->ctx.a1PingPongFlag_); // CMP+SEL+LD
    WaitFlag<HardEvent::MTE2_MTE1>(self->ctx.curA1EventId_);                          // LD event + WaitFlag
}
LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a);
if (l0aKIdx == curStepKa - 1) {
    SetFlag<HardEvent::MTE1_MTE2>(self->ctx.curA1EventId_);                           // LD event + SetFlag
}
```

dynamic `ComputeL0A`（等价代码，TQue 自动管理）：
```cpp
if (unlikely(l0aKIdx == 0)) {
    self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();  // TQue 自动
}
LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a);
if (l0aKIdx == curStepKa - 1) {
    self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);                               // TQue 自动
}
```

调用位置汇总（全部在 per-tile 循环内）：
- `conv3d_bp_common_func.h:185-186, 204-205, 223-224, 247`（ComputeL0A / ComputeL0B）
- `conv_bp_input_sub_func_load_gm_to_l1.h:431-432`（LoadToB1）
- `conv_bp_sub_func_load_gm_to_l1a.h:523-524`（LoadToA1）
- `conv_bp_input_sub_func_store_l0c_dispatch.h:45`（l0c 输出）
- `conv3d_bp_func_arch35.h:622`（l0c 输出）

#### 差异三：手动 event ID 管理 → 额外 ADD/MOV/SIGNEXT

binary 有 **40 处** `WaitFlag/SetFlag(self->ctx.xxxEventId_)`，dynamic **0 处**。

binary init 时手动分配 11 个 event ID（`conv3d_bp_func_arch35.h:495-507`）：
```cpp
self->ctx.a1PingEventId_  = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
self->ctx.a1PongEventId_  = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
self->ctx.b1PingEventId_  = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
self->ctx.b1PongEventId_  = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
self->ctx.l0cPingEventId_ = GetTPipePtr()->AllocEventID<HardEvent::FIX_M>();
self->ctx.l0cPongEventId_ = GetTPipePtr()->AllocEventID<HardEvent::FIX_M>();
self->ctx.l0aPingEventId_ = GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>();
self->ctx.l0aPongEventId_ = GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>();
self->ctx.scaleEventId_   = GetTPipePtr()->AllocEventID<HardEvent::FIX_MTE2>();
self->ctx.biasL1EventId_  = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
self->ctx.biasL1Mte2Mte1EventId_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
self->ctx.btEventId_      = GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>();
```

每次使用需加载 event ID 变量 → 生成 MOV_XD_IMM / ADD / SIGNEXT 指令。

dynamic init（TQue 内部自动管理 event）：
```cpp
self->ctx.pipe_.InitBuffer(self->ctx.inQueL1A_, self->ctx.tiling_->al1Pbuffer, aMatrixByteSize);
self->ctx.pipe_.InitBuffer(self->ctx.inQueL1B_, self->ctx.tiling_->bl1Pbuffer, bMatrixByteSize);
```

结束时 binary 手动 Release 11 个 event ID，dynamic 用 `FreeAllEvent()` 一次性释放。

### 4.3 指令级映射汇总

| 标量指令差异 | 源码根因 | 代码位置 |
|------------|---------|---------|
| **XOR +4.2/tile** | 7 处 `!PingPongFlag` → `XOR reg,1` | `conv3d_bp_common_func.h:74,82,151,154,163,166` |
| **ADD +8.2/tile** | 15 处 `GetXxxByFlag` 三元 `flag?ping:pong` → CMP+SEL | `conv3d_bp_common_func.h:185-247` 等 |
| **MOV_XD_IMM +7.3/tile** | 40 处手动 `WaitFlag/SetFlag(ctx.eventId)` 加载 event ID | `conv3d_bp_common_func.h`, `store_l0c_dispatch.h` |
| **SIGNEXT +1.9/tile** | `event_t` 类型转换 + 手动 event ID 传递 | `conv3d_bp_func_arch35.h` |
| **ST +1.6/tile** | event ID / flag 写回 ctx | 同上 |
| **JUMPC +1.9/tile** | XOR 链附带条件分支 | `conv3d_bp_common_func.h` |

---

## 五、结论

### 5.1 根因

**binary 版本采用旧的手动 L1/L0C buffer 管理（TBuf + 手动 ping/pong flag + 手动 event ID），dynamic 版本重构为 TQue 队列自动管理。** 该架构差异在 per-tile 循环中产生额外标量开销，导致 binary 每 tile 多发射 20 条标量指令，总计 +4320 条（×216 tile），其中 3604us 无法被流水线并行掩盖，直接拉长壁钟时间 2.68%。

### 5.2 影响范围

核心差异代码集中在 3 处：

1. **`conv3d_bp_common_func.h`**（101 行 diff，最主要）：`ComputeL0A` / `ComputeL0B` / `ComputeL1APreLoad` / `ComputeL1BPreLoad` / `CalcL0KIdx` 中的 7 处 flag 翻转 + `GetXxxByFlag` 调用。
2. **`conv3d_bp_func_arch35.h`**（229 行 diff）：init 时手动分配 11 个 event ID + 手动 L1 TBuf 偏移计算（影响 init 开销，非 per-tile 主因）。
3. **`conv_bp_input_sub_func_store_l0c_dispatch.h` / `load_gm_to_l1.h` / `load_gm_to_l1a.h`**：per-tile 输出/加载路径的 `GetXxxByFlag` + 手动 WaitFlag/SetFlag。

### 5.3 优化建议

将 binary 版本的 L1/L0C buffer 管理从手动 TBuf + flag + event ID 迁移到 TQue 队列 API（`DeQue` / `FreeTensor` / `EnQue` / `AllocTensor`），可消除 per-tile 循环中约 20 条标量指令：

- 删除 7 处 `!PingPongFlag` 翻转 → 消除 +4.2 XOR/tile
- 删除 15 处 `GetXxxByFlag` 调用 → 消除 +15.5 CMP+SEL+LD/tile
- 删除 40 处手动 `WaitFlag/SetFlag(ctx.eventId)` → 消除 +7.3 MOV_XD_IMM/tile

预期可弥合 3604us (2.68%) 的性能差距，使 binary 性能与 dynamic 持平。
