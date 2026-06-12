# AscendC SIMT 跨 VF 调用的 D-Cache 一致性问题

## 问题现象

多核 SIMT 算子中，通过 `SyncAll()` 分隔的多个 `asc_vf_call` 之间，后续 VF 从 GM 读取的数据不是最新值，而是本核 D-Cache 中残留的历史值。即使 `SyncAll()` 已确保前序 VF 全部执行完毕，后续 VF 仍可能读到过时数据。

## 根因

AI Core 的 D-Cache 不具备跨 VF 调用的硬件一致性协议：

1. VF-A 写入 GM 地址 X（写入同时进入本核 D-Cache）
2. VF-B（同核或其他核）更新 GM 地址 X 为新值
3. `SyncAll()` 保证 VF-B 执行完毕，新值已到达 GM
4. VF-C 读取 GM 地址 X → D-Cache 命中（仍为 VF-A 写入的旧值）→ 返回过时数据

**`SyncAll()` 仅保证写入侧执行完成（数据到达 GM），不保证读取侧 D-Cache 失效。** AI Core 不感知 GM 已被其他核或其他 VF 更新的事实。

## 触发场景

同时满足以下条件时触发：

1. 同一 GM 地址在**多个 VF 调用中**先后被写入和读取
2. 本核 D-Cache 中**存在该地址的缓存行**（早期 VF 写入导致 cache 命中）
3. 中间有**其他核或其他 VF 对该地址的更新**改变了 GM 内容
4. 后续 VF 读取时**D-Cache 未被无效化**，直接返回缓存中的旧值

## 解决方案

在需要读取前序 VF 写入结果的 VF kernel 开头，执行 D-Cache 整体无效化：

```cpp
dcci(dst, 1);  // dst: 任意合法 __gm__ 指针; 1 = ENTIRE_DATA_CACHE
```

该指令无效化本核整个 D-Cache，强制后续读操作发生 cache miss 并从 GM 重新加载最新数据。

### 放置原则

| 场景 | 是否需要 dcci |
|------|--------------|
| 首个 VF（无前序 GM 写入需读取） | 否 |
| 读取前序 VF 写入 GM 结果的 VF | **是**（开头执行） |
| 仅写入 GM、不依赖前序 VF 读取的 VF | 否（但若同地址在更早 VF 有写入且缓存未失效则需要） |

### 注意事项

- `dcci` 在 `__simt_vf__` 函数内可直接调用（编译器 intrinsic，无需额外 include）
- 参数 `dst` 为任意合法 `__gm__` 指针，当 `entire=1` 时具体地址不影响行为
- `dcci` 是无效化操作（invalidate），不是写回（clean）；它丢弃 D-Cache 中的数据，不会将脏数据写回 GM
- 若本 VF 自身在 dcci 之前有未写回的脏数据需保留，应使用 clean+invalidate 而非纯 invalidate
