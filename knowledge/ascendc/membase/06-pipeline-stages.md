# 流水线阶段：CopyIn → Compute → CopyOut

Membase 编程遵循**三阶段流水线**模型。

## 阶段 1：CopyIn（数据加载）

```cpp
__aicore__ inline void CopyIn(int32_t progress) {
    // 1. 从输入队列分配张量
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    // 2. DMA 从 Global Memory 搬运到 Local Memory（MTE2 流水线）
    DataCopy(xLocal, xGm[progress * tileLength], tileLength);
    // 3. 入队，供下一阶段（Compute）使用
    inQueueX.EnQue(xLocal);
}
```

## 阶段 2：Compute（向量/Cube 处理）

```cpp
__aicore__ inline void Compute(int32_t progress) {
    // 1. 从输入出队（等待 CopyIn 完成）
    LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    // 2. 分配输出张量
    LocalTensor<float> zLocal = outQueueZ.AllocTensor<float>();
    // 3. 执行计算
    Add(zLocal, xLocal, yLocal, tileLength);
    // 4. 入队输出，供下一阶段使用
    outQueueZ.EnQue<float>(zLocal);
    // 5. 将输入张量归还缓冲池
    inQueueX.FreeTensor(xLocal);
}
```

## 阶段 3：CopyOut（数据存储）

```cpp
__aicore__ inline void CopyOut(int32_t progress) {
    // 1. 从输出出队（等待 Compute 完成）
    LocalTensor<float> zLocal = outQueueZ.DeQue<float>();
    // 2. DMA 从 Local Memory 搬运到 Global Memory（MTE3 流水线）
    DataCopy(zGm[progress * tileLength], zLocal, tileLength);
    // 3. 释放张量
    outQueueZ.FreeTensor(zLocal);
}
```

## 完整循环结构

```cpp
void Process() {
    int32_t loopCount = tileNum * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}
```

## 流水线并行

对同一数据切片，CopyIn → Compute → CopyOut 是**串行**的。但不同切片可**并行**处理：

```
时间 →
切片0: [CopyIn][Compute][CopyOut]
切片1:        [CopyIn][Compute][CopyOut]
切片2:               [CopyIn][Compute][CopyOut]
```

当 Compute 处理切片 N 时，CopyIn 可加载切片 N+1，CopyOut 可存储切片 N-1。这实现了任务级并行。
