# TPipe、TQue、TBuf — 流水线模型

## TPipe（资源管理器）

`TPipe` 是 Kernel 的**中心资源管理器**。每个 Kernel 创建一个 `TPipe` 实例，它管理：

- 队列和暂存缓冲区的**初始化**（`InitBuffer`、`InitBufPool`）
- **事件 ID 管理**（`AllocEventID`、`ReleaseEventID`、`FetchEventID`）
- **SPM Buffer 管理**（Scratchpad Memory，用于寄存器溢出）
- **跨核同步原语**

### 关键方法

```cpp
// 初始化队列（N 个缓冲区用于双缓冲）
pipe.InitBuffer(queIn, BUFFER_NUM, buffer_size_in_bytes);

// 初始化暂存缓冲区
pipe.InitBuffer(buf, buffer_size_in_bytes);

// 初始化缓冲池
pipe.InitBufPool(pool, buffer_size_in_bytes);
```

## TQue（同步通信队列）

`TQue<TPosition, depth, mask>` 是流水线阶段之间的**同步通信队列**，是 CopyIn、Compute、CopyOut 阶段之间传递数据的主要机制。

### 模板参数

- `pos`：逻辑位置（`VECIN`、`VECOUT`、`A1`、`B1` 等）
- `depth`：队列深度（通常为 2 实现双缓冲，默认为 1）
- `mask`：数据格式转换标志位（bit 0 = nd2nz，bit 1 = nz2nd）

### 关键操作

```cpp
// 从队列的缓冲池分配张量
LocalTensor<T> tensor = que.AllocTensor<T>();

// 将张量压入队列（释放给下一个阶段）
que.EnQue<T>(tensor);

// 从队列弹出张量（从前一个阶段接收）
LocalTensor<T> tensor = que.DeQue<T>();

// 将张量内存归还缓冲池
que.FreeTensor(tensor);

// 检查队列状态
que.VacantInQue();      // 是否有空闲缓冲
que.HasTensorInQue();   // 是否有待处理张量
```

### 工作机制

TQue 基于 `TQueBind` 基类实现循环队列：
- `head`/`tail` 指针管理环形缓冲
- `bufNum` 和 `usedCount` 跟踪缓冲区使用
- 基于事件的同步（EnQueue 和 FreeBuffer 使用不同事件）
- 支持 `enableLoopQueue` 追踪循环迭代边界

## TBuf（暂存缓冲区，无同步）

`TBuf<TPosition>` 是**简单的暂存缓冲区**。与 TQue 不同，它**没有队列语义**，直接分配、使用、释放：

```cpp
AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf;
pipe.InitBuffer(calcBuf, 1024);

// 直接获取，无 EnQue/DeQue
auto temp = calcBuf.Get<float>();
```

`TBuf` 用于临时计算变量，不用于阶段间数据传输。

## TBufPool

`TBufPool<pos, bufIDSize>` 管理同一逻辑位置的缓冲池，允许多个队列共享同一物理内存（适用于融合算子场景）。
