# lru_cache_v2 场景枚举

## 约束关系清单

| ID | 约束描述 | 涉及参数 | 关键词 | 需要枚举 | @solves target |
|----|---------|---------|--------|---------|---------------|
| C1 | tag 长度为 64 的正整数倍 | tag.shape | 整数倍 | 否（值域推导） | tag.shape |
| C2 | set_num 为 2 的幂 | tag.shape | 2 的幂 | 否（值域采样） | _set_num.value |
| C3 | cache 长度 = tag_num × embedding_dim | data.shape → cache.shape | 等于 | 否（公式推导） | cache.shape |
| C4 | data 2 维且 embedding_dim ≥ 1 | data.shape | 维度 | 否（公式推导） | data.shape |
| C5 | pre_route_count 为 2 的幂 | pre_route_count.value | 2 的幂 | 否（值域采样） | pre_route_count.value |
| C6 | index_list 值域 [0, N) | index_list.value_range ← data.shape | 依赖 | 否（动态值域） | index_list.value_range_int32/int64 |
| C7 | tag 值域 [0, N) | tag.value_range ← data.shape | 依赖 | 否（动态值域） | tag.value_range_int32/int64 |
| C8 | index/tag/is_last_call 整型宽度一致 | index_list.dtype → tag.dtype, is_last_call.dtype | 一致 | 否（等值推导） | tag.dtype, is_last_call.dtype |
| C9 | data 与 cache 浮点 dtype 一致 | data.dtype → cache.dtype | 一致 | 否（等值推导） | cache.dtype |
| C10 | 输出 shape/dtype 公式 | 输出 shape/dtype ← 输入 | 推导规则 | 否（公式推导） | index_offset_list.*, not_in_cache_* |
| C11 | is_last_call 三场景 | is_last_call.value_range | 场景分支 | **是** | is_last_call.value_range_int32/int64 |

## 子场景枚举

### C11: is_last_call 三场景（增量访问 / 收尾回写 / 非约定值按增量）

is_last_call 元素值控制 kernel 执行路径（增量 LRU 更新 vs cache 全量回写收尾），须各自覆盖：

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C11-S1-incremental | is_last_call == 0：正常处理 index_list，命中刷新/未命中淘汰回写+载入 | is_last_call.value_range_int32 = [[0, 0]] |
| C11-S2-flush | is_last_call == 1（与 TBE 一致，仅此值收尾）：cache 按 tag 全量回写 data，不处理 index_list | is_last_call.value_range_int32 = [[1, 1]] |
| C11-S3-other-incremental | is_last_call == 2（非 0 非 1 的代表值）：按增量路径处理 index_list，不得触发收尾——若 kernel 误用 `!= 0` 判收尾，本场景 tag 输出与 golden 不一致 | is_last_call.value_range_int32 = [[2, 2]] |

## 增强场景：空tensor维度场景

index_list 为唯一支持空 tensor 的输入（Path B 自动覆盖，此处登记锚定）：

| 子场景 ID | locked因子 | 预期输出 | 测试重点 |
|----------|-----------|---------|---------|
| ET-S1 | index_list.shape=[0], index_list.dimensions=1, _last_call_scenario.value=0 | index_offset_list/not_in_cache_index_list 长度 0，not_in_cache_number=[0]，data/cache/tag 保持不变 | 空访问序列：不触碰任何缓存槽位，状态零变更 |

data / cache / tag / is_last_call 的空 tensor 场景违反 R1/R3/R4（恒非空结构），登记为 EX 异常（见下）。

## 增强场景：边界值场景

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
| BD-S1 | _set_num.value_range=[[1,1]] | R2 下界：set_num=1（tag_num=64 最小缓存） | 单组 64 路最小缓存拓扑 |
| BD-S2 | _set_num.value_range=[[64,64]] | R2 上界（测试预算）：set_num=64（tag_num=4096） | 多组竞争与组间分布 |
| BD-S3 | _emb.value_range=[[1,1]] | R4 下界：embedding_dim=1 | 最窄嵌入行（单元素拷贝） |
| BD-S4 | _rows.value_range=[[1,1]] | R6/R7 下界：data 单行，index/tag 值域 [0,0] | 全部索引指向同一行 |
| BD-S5 | pre_route_count.value_range_int64=[[1,1]] | R5 下界：pre_route_count=1（log2=0 位移） | 组号 = index % set_num 直取 |
| BD-S6 | pre_route_count.value_range_int64=[[64,64]] | R5 上界（测试预算）：pre_route_count=64（位移 6） | 高位预路由分组 |
| BD-S7 | index_list.shape=[2147483648], index_list.dimensions=1, _rows.value_range=[[1,1]], _emb.value_range=[[1,1]] | 上边界规范：1 维轴 = INT32_MAX；行数与嵌入锁 1 保证值域合法且 product ≤ INT32_MAX | 超长访问序列（8 GiB 量级，执行期由大用例门控跳过） |

## 增强场景：异常场景

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
| EX-S1 | tag.shape=[63] | ACL_ERROR_INVALID_PARAM | R1：tag_num 非 64 整数倍 |
| EX-S2 | tag.shape=[192] | ACL_ERROR_INVALID_PARAM | R2：set_num=3 非 2 的幂 |
| EX-S3 | _set_num.value_range=[[1,1]], _emb.value_range=[[4,4]], cache.shape=[100] | ACL_ERROR_INVALID_PARAM | R3：cache 长度 100 ≠ 64×4 |
| EX-S4 | pre_route_count.value=3 | ACL_ERROR_INVALID_PARAM | R5：pre_route_count 非 2 的幂 |
| EX-S5 | index_list.shape=[2,4] | ACL_ERROR_INVALID_PARAM | 维度异常：index_list 应为 1 维 |
| EX-S6 | is_last_call.shape=[2] | ACL_ERROR_INVALID_PARAM | 固定 1 元素违反：is_last_call 长度 2 |
| EX-S7 | index_list.dtype=int32, tag.dtype=int64 | ACL_ERROR_INVALID_PARAM | R8：整型宽度不一致（无注册组合） |
| EX-S8 | data.dtype=float16, cache.dtype=int32 | ACL_ERROR_INVALID_PARAM | R9：data 与 cache dtype 不一致 |
| EX-S9 | tag.shape=[0] | ACL_ERROR_INVALID_PARAM | R1：空 tag（tag_num=0 非正倍数） |
| EX-S10 | data.shape=[0,1] | ACL_ERROR_INVALID_PARAM | R4：data 行数 0（行索引值域非法） |
| EX-S11 | cache.shape=[0] | ACL_ERROR_INVALID_PARAM | R3：空 cache（长度 ≠ tag_num×emb） |
| EX-S12 | is_last_call.shape=[0] | ACL_ERROR_INVALID_PARAM | 固定 1 元素违反：空 is_last_call |

（引擎另自动生成：index_list/tag/is_last_call 域外 dtype、data 域外 dtype、维度溢出 dimensions=9 等通用异常。）

## 场景覆盖验证

（步骤 4 阶段 A 执行后回填）

| 子场景 ID | 是否出现 | 出现次数 | 备注 |
|----------|---------|---------|------|
| C11-S1-incremental | 是 | L0 16 / L1 213 | is_last_call 值域 (0,0)，tag `C11-S1-incremental` |
| C11-S2-flush | 是 | L0 20 / L1 346 | is_last_call 值域 (1,255)，tag `C11-S2-flush` |
| ET-S1 | 是 | L0/L1 各≥1 | [SCENARIO-COVERAGE] 已覆盖（引擎 Path B 自动空 tensor） |
| BD-S1~BD-S7 | 是 | 各≥1 | [SCENARIO-COVERAGE] 已覆盖 |
| EX-S1~EX-S12 | 是 | L2 各≥1 | [SCENARIO-COVERAGE] EX 全覆盖（L2 共 60 条） |

> 注：C11 双场景由 `_last_call_scenario` 锚点枚举 + `is_last_call.value_range` 推导覆盖（覆盖校验按 is_last_call 输入值域统计：L0 增量 16 / 收尾 20，L1 增量 213 / 收尾 346）。
