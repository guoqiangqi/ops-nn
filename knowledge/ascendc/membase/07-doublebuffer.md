# DoubleBuffer / 多缓冲模式

## 原理

Double Buffer 是使能流水线并行的核心机制。通过使用 2 个（或更多）交替缓冲区，将 DMA 数据搬运与计算**重叠执行**，隐藏 DMA 延迟。

## 使用 TPipe（自动管理，推荐）

```cpp
constexpr uint32_t BUFFER_NUM = 2;  // ping-pong

pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(float));
```

框架通过 `AllocTensor` / `EnQue` / `DeQue` / `FreeTensor` 循环自动管理物理缓冲区的切换。

## 不使用 TPipe（手动管理——静态 Tensor 模式）

```cpp
// ping
LocalTensor<float> xLocalPing(TPosition::VECCALC, xAddrPing, TILE_LENGTH);
// pong
LocalTensor<float> xLocalPong(TPosition::VECCALC, xAddrPong, TILE_LENGTH);

for (uint32_t i = 0; i < loopCount; i++) {
    int32_t eventID = (i % 2 == 0 ? EVENT_ID0 : EVENT_ID1);
    LocalTensor<float>& xLocal = (i % 2 == 0 ? xLocalPing : xLocalPong);

    WaitFlag<HardEvent::MTE3_MTE2>(eventID);   // 确保上一个输出已被读出
    DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH);
    SetFlag<HardEvent::MTE2_V>(eventID);        // 信号：数据就绪
    WaitFlag<HardEvent::MTE2_V>(eventID);       // 等待：数据就绪
    Add(zLocal, xLocal, yLocal, TILE_LENGTH);
    SetFlag<HardEvent::V_MTE3>(eventID);        // 信号：结果就绪
    WaitFlag<HardEvent::V_MTE3>(eventID);       // 等待：结果就绪
    DataCopy(zGm[i * TILE_LENGTH], zLocal, TILE_LENGTH);
    SetFlag<HardEvent::MTE3_MTE2>(eventID);     // 信号：结果已输出
}
```

## 手动同步事件类型

| 事件 | 含义 |
|------|------|
| `MTE2_V` | Vector 等待 MTE2（数据已加载） |
| `V_MTE3` | MTE3 等待 Vector（计算完成） |
| `MTE3_MTE2` | MTE2 等待 MTE3（输出缓冲区已释放） |
| `V_MTE2` | MTE2 等待 Vector（输入缓冲区已释放） |

## Tiling 与 Double Buffer 的关系

```
总数据量 = totalLength
每核数据量 = totalLength / GetBlockNum()
每 tile 数据量 = 每核数据量 / tileNum / BUFFER_NUM
总循环次数 = tileNum * BUFFER_NUM
```
