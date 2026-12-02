# lru_cache_v2 参数说明

## 基本信息

- **算子名称**：lru_cache_v2（REG_OP 原型名 LRUCacheV2）
- **目标产品系列**：Ascend 950PR / Ascend 950DT（README.md 产品支持情况：950PR&950DT 系列产品支持）
- **功能说明**：面向推荐系统嵌入表的组相联（set-associative）LRU 缓存。way_num 固定为 64，`set = (index >> log2(pre_route_count)) % set_num`。每个 cache 槽位有一个最近使用时间戳，时间戳与调用计数器保存在算子 workspace 中并跨调用保留（GE 图模式下 workspace 跨 RunGraph 复用已实测，设有校验字，不匹配时重置并退化为调用内 LRU）。算子分两阶段处理 `index_list`（语义与原始 TBE 实现 canndev `tbe/impl/dynamic/lru_cache_v2.py` 一致）：**阶段 1（分类）**所有 index 基于初始 `tag` 状态判定命中/未命中，不修改 `tag`，命中则该表项时间戳刷成本次调用的时间戳、该组 `cache_count` 加 1（按命中次数计，重复累加）并在 `index_offset_list` 输出其 cache 元素偏移，未命中记入所属组的未命中列表（同一 index 重复未命中仍判为未命中）；**阶段 2（换入换出）**每组独立按顺序回放未命中列表，最多换入 `way_num − cache_count` 个（小于 0 视为 0），第 k 个换入淘汰该组内按时间戳升序的第 k 个表项（时间戳相同取 way 编号大者；跨调用最久未用者先淘汰，本次命中表项时间戳最大不被淘汰），将被淘汰表项回写到 `data[victim_tag]`，再从**原地更新后**的 `data[index]` 载入缺失 index 的嵌入、更新 `tag` 并刷时间戳。换不下的未命中为溢出，输出到 `not_in_cache_index_list` / `not_in_cache_number`（原 TBE 未实现这两个输出，按设计定义输出溢出）。某组一次调用命中次数 ≥ 64 时该组全部未命中溢出。`is_last_call` 等于 1 时为收尾调用（其他值按增量处理，与 TBE `is_last_call == 1` 一致）：调用计数器仍加 1，将整个 cache 按 tag 全量回写 `data`，不再处理 `index_list`；`index_offset_list` / `not_in_cache_index_list` / `not_in_cache_number` 均写 0（TBE 对前两者未定义，此处定义为 0，使输出不依赖缓冲区初值）。`data`、`cache`、`tag` 为原地更新（输入/输出同名、内存复用）。`index_list` 为 INT32 时须满足 `(tag_num − 1) × embedding_dim ≤ 2³¹−1`，否则 `index_offset_list` 溢出 int32，tiling 拒绝该形状；INT64 无此限制。`tag` 须为规整状态：`tag[i]` 在 `[0, N)` 内时其归属组须等于 `i / 64`，`[0, N)` 外视为空槽；否则跨组并发读写同一行 `data`，设备结果与串行参考不一致。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|-----------|-----------|-----------|----------|----------|----------|----------|--------|----------|
| index_list | aclTensor | 输入 | 必选 | 1维 | ND | INT32、INT64 | [0, N)，N 为 data 行数（推断：功能语义为 data 行索引，越界将导致 GM 读写未定义；依赖 data.shape[0]） | 支持 | 不支持（推断：kernel 按连续 GM 平铺逐元素读写，非连续布局语义未定义） | 待访问的 index 序列；命中/未命中混合覆盖刷新与淘汰两条路径 |
| data | aclTensor | 输入/输出 | 必选 | 2维 [N, embedding_dim]，embedding_dim ≥ 1，N ≥ 1（推断：index/tag 值域依赖行号合法） | ND | FLOAT16、FLOAT | 无显式约束 | 不支持（推断：N ≥ 1 且 index/tag 值域依赖 data 行数，空表使值域非法） | 不支持（推断：kernel 逐行平铺拷贝） | 宿主嵌入表；原地更新（内存复用）；淘汰回写目标与载入来源 |
| cache | aclTensor | 输入/输出 | 必选 | 1维，长度 = tag_num × embedding_dim | ND | FLOAT16、FLOAT | 无显式约束 | 不支持（推断：长度 = tag_num × embedding_dim ≥ 64 × 1，恒非空） | 不支持（推断：kernel 逐行平铺拷贝） | GM 缓存；原地更新（内存复用） |
| tag | aclTensor | 输入/输出 | 必选 | 1维 [tag_num]，tag_num = 64 × set_num | ND | INT32、INT64 | [0, N)（推断：淘汰回写 data[victim_tag] 要求表项行号合法） | 不支持（约束 R1：tag_num 为 64 的正倍数，恒非空） | 不支持（推断：kernel 按组内槽位平铺读写） | 缓存 tag，每槽位记录其 cache 行对应的 data 行号；原地更新（内存复用） |
| is_last_call | aclTensor | 输入 | 必选 | 1维 [1]，固定 1 元素 | ND | INT32、INT64 | 值域 {0, 1, 2}：0 = 增量访问；1 = 收尾回写；2 = 非 0 非 1 的代表值，按增量处理（与 TBE 一致，`is_last_call == 1` 才回写，其他任何值均按增量） | 不支持（固定 1 元素） | 不支持（推断：标量张量） | 收尾标志；等于 1 时将 cache 全量按 tag 回写 data，不处理 index_list |
| pre_route_count | int64_t | 属性 | 必选 | - | - | INT | 测试裁剪值域: [1, 64]，2 的幂（下界来自 tiling 校验；上界 64 为测试预算裁剪，产品文档无上界） | - | - | 组号计算因子：set = (index >> log2(pre_route_count)) % set_num |
| index_offset_list | aclTensor | 输出 | 必选 | 1维，长度 = index_list 长度 | ND | INT32、INT64 | -1 或 cache 元素偏移 (set×64+way)×embedding_dim（功能语义） | - | - | 每个 index 命中时输出其在展平 cache 中的元素偏移，未命中（含超出每组换入上限而被丢弃的未命中）为 -1 |
| not_in_cache_index_list | aclTensor | 输出 | 必选 | 1维，长度 = index_list 长度 | ND | INT32、INT64 | 溢出（未换入）的 index 值（功能语义） | - | - | 本轮 cache 承载不下的 index，即各组超出换入上限 `way_num − cache_count` 的未命中；前 not_in_cache_number 个元素有效，顺序由原子计数器分配（不保证与 index_list 同序） |
| not_in_cache_number | aclTensor | 输出 | 必选 | 1维 [1]，固定 1 元素 | ND | INT32、INT64 | [0, index_list 长度]（功能语义） | - | - | 溢出（未换入）的未命中计数 |

## 约束关系

### R1: tag 长度为 64 的正整数倍
涉及参数: tag.shape
条件因子: 无
来源: README.md 约束说明（"way_num 固定为 64；tag_num 必须为 64 的整数倍"）、op_host tiling 校验（tiling_arch35.cpp "tag size should be multiple of way_number"）

> tag_num = tag 元素个数；way_num 固定 64；tag_num > 0 且 tag_num % 64 == 0。

### R2: set_num 为 2 的幂
涉及参数: tag.shape
条件因子: 无
来源: README.md 约束说明（"set_num = tag_num / 64 必须为 2 的幂"）、op_host tiling 校验

> set_num = tag_num / 64；set_num ≥ 1 且为 2 的幂（等价 tag_num ∈ {64×2^k}）。

### R3: cache 长度等于 tag_num × embedding_dim
涉及参数: data.shape → cache.shape
条件因子: 无
来源: README.md 约束说明（"cache 元素个数必须等于 tag_num * embedding_dim"）、op_host tiling 校验

> embedding_dim = data.shape[-1]；cache 元素个数 == tag_num × embedding_dim。

### R4: data 为 2 维且 embedding_dim ≥ 1
涉及参数: data.shape
条件因子: 无
来源: op_host tiling 校验（"data should be rank 2"、"embedding_dim is invalid"）

> data.shape == [N, embedding_dim]，N ≥ 1，embedding_dim ≥ 1。

### R5: pre_route_count 为 2 的幂且 ≥ 1
涉及参数: pre_route_count.value
条件因子: 无
来源: README.md 参数说明（"组号计算因子，必须为 2 的幂"）、op_host tiling 校验

> pre_route_count ≥ 1 且 pre_route_count 为 2 的幂。

### R6: index_list 元素值域为 [0, N)
涉及参数: index_list.value_range ← data.shape
条件因子: 无
来源: 参数说明"取值范围"列功能语义推断（GM 嵌入表行索引，kernel 按 index 定位 data 行）

> N = data.shape[0]；每个 index_list 元素满足 0 ≤ v < N。

### R7: tag 元素值域为 [0, N)
涉及参数: tag.value_range ← data.shape
条件因子: 无
来源: 参数说明"取值范围"列功能语义推断（淘汰回写 data[victim_tag] 要求行号合法）

> N = data.shape[0]；每个 tag 元素满足 0 ≤ v < N。

### R8: index_list / tag / is_last_call 整型宽度一致
涉及参数: index_list.dtype → tag.dtype, is_last_call.dtype
条件因子: 无
来源: op_host/lru_cache_v2_def.cpp 注册的 dtype 组合（int32/int32/int32/int32/int32 与 int64 同宽组合 × {float16, float32}）

> 注册组合仅含 index_list、tag、is_last_call 同宽（int32 或 int64）；混合宽度无注册二进制，算子构建不可达。

### R9: data 与 cache 浮点 dtype 一致
涉及参数: data.dtype → cache.dtype
条件因子: 无
来源: op_host/lru_cache_v2_def.cpp 注册的 dtype 组合（data 与 cache 同为 float16 或同为 float32）

> 注册组合仅含 data、cache 同 dtype；混合 dtype 无注册二进制，算子构建不可达。

### R10: 输出 shape/dtype 推导
涉及参数: index_list.shape, data.shape, cache.shape, tag.shape, index_list.dtype, data.dtype, tag.dtype → index_offset_list.shape, not_in_cache_index_list.shape, not_in_cache_number.shape, index_offset_list.dtype, not_in_cache_index_list.dtype, not_in_cache_number.dtype
条件因子: 无
来源: op_host/lru_cache_v2_infershape.cpp（输出 desc 由输入 desc 推导；in-place 输出 data/cache/tag 与输入同名同 shape 同 dtype）。动态 shape 下另注册 InferShapeRange：各输出范围镜像对应输入范围（data/cache/tag 直通；index_offset_list / not_in_cache_index_list 取 index_list 范围，与基线一致）；not_in_cache_number 固定 {1}

> index_offset_list.shape = index_list.shape；not_in_cache_index_list.shape = index_list.shape；not_in_cache_number.shape = [1]；index_offset_list.dtype = not_in_cache_index_list.dtype = not_in_cache_number.dtype = index_list.dtype。in-place 输出 data/cache/tag 沿用输入（shape/dtype 不变）。

### R11: is_last_call 功能双场景
涉及参数: is_last_call.value_range
条件因子: 无
来源: README.md 功能说明（is_last_call 非 0 时收尾回写）

> 测试裁剪值域: [0, 255]（上界为测试预算裁剪）。场景一（增量访问）：is_last_call 元素为 0，正常处理 index_list；场景二（收尾回写）：is_last_call 元素非 0，cache 按 tag 全量回写 data。两场景均合法，须分别覆盖。

## 约束提取反向校验表

| R{n} | 是否已编码 | 编码位置（@solves target） | 备注 |
|------|-----------|---------------------------|------|
| R1 | 是 | tag.shape | 乘以 64 在 @solves 内实现并 assert |
| R2 | 是 | _set_num.value（2 的幂采样） | tag.shape 消费 _set_num |
| R3 | 是 | cache.shape | assert cache 长度关系 |
| R4 | 是 | data.shape | assert 2 维且 emb ≥ 1 |
| R5 | 是 | pre_route_count.value | 2 的幂采样并 assert |
| R6 | 是 | index_list.value_range_int32 / index_list.value_range_int64 | 动态值域（模式 17） |
| R7 | 是 | tag.value_range_int32 / tag.value_range_int64 | 动态值域（模式 17） |
| R8 | 是 | tag.dtype, is_last_call.dtype | 等值推导 |
| R9 | 是 | cache.dtype | 等值推导 |
| R10 | 是 | index_offset_list.shape, not_in_cache_index_list.shape, not_in_cache_number.shape, index_offset_list.dtype, not_in_cache_index_list.dtype, not_in_cache_number.dtype | 输出推导 |
| R11 | 是 | is_last_call.value_range_int32 / is_last_call.value_range_int64 | 控制类型 C，双场景 tag() |
