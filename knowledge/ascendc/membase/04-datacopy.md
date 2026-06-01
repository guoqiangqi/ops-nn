# DataCopy 数据搬运模式

DataCopy 有三个层级的 API，从简单到灵活。

## Level 2（最简单——按数量连续搬运）

```cpp
// GM → UB（使用 MTE2 流水线）
DataCopy(LocalTensor<T>& dst, GlobalTensor<T>& src, uint32_t count);

// UB → GM（使用 MTE3 流水线）
DataCopy(GlobalTensor<T>& dst, LocalTensor<T>& src, uint32_t count);

// UB → UB（无流水线标注）
DataCopy(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count);
```

## Level 1（基于切片——带维度信息）

```cpp
DataCopy(LocalTensor& dst, GlobalTensor& src,
         const SliceInfo dstSlice[], const SliceInfo srcSlice[],
         uint32_t dimValue);
```

## Level 0（最灵活——block/gap/repeat 控制）

```cpp
// GM → UB，使用 DataCopyParams（blockCount, blockLen, srcGap, dstGap）
DataCopy(LocalTensor& dst, GlobalTensor& src,
         const DataCopyParams& repeatParams);
```

## 格式变换（ND ↔ NZ）

```cpp
// ND → NZ（GM → UB），用于 Cube 操作
DataCopy(LocalTensor& dst, GlobalTensor& src, const Nd2NzParams& params);

// NZ → ND（UB → GM）
DataCopy(GlobalTensor& dst, LocalTensor& src, const Nz2NdParamsFull& params);
```

## DataCopyPad（带填充的搬运）

```cpp
DataCopyPad(LocalTensor& dst, GlobalTensor& src,
            DataCopyParams&, DataCopyPadParams&);
```

## Copy（底层，基于掩码，使用 V 流水线）

```cpp
Copy(LocalTensor& dst, LocalTensor& src,
     uint64_t mask[], uint8_t repeatTime, CopyRepeatParams&);
```

## 搬运流水线对照

| 方向 | 使用的流水线 |
|------|------------|
| GM → UB | MTE2 |
| UB → GM | MTE3 |
| UB → UB | V（Vector） |
| L1 → L0A/L0B | MTE1 |
