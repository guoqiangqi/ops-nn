# IndexCheck 质量加固记录

## 基线与最终结果

- 基线源码：`85ddd716c`，Ascend 950 两方测试 186/186 PASS。
- 修改后最终包：Ascend 950 两方测试 186/186 PASS；性能、精度、内存越界三项状态均为 PASS。
- 静态 GEIR：int32、int64 共 2/2 PASS。
- 动态 GEIR：动态维 `-1` 3/3 PASS，动态 Rank `-2` 3/3 PASS；日志确认 6 次均发射 IndexCheck 自定义 Kernel。
- release 异常测试：3 个越界场景均触发 `VEC_ERROR`，未依赖 `ascendc_assert`；合法的大整数边界测试均 PASS。

## TOPN 与编码红线整改

1. 删除 Kernel 中残留的 `TILING_KEY_IS` 分支及 Host 侧 `SetTilingKey`，改用算子定义生成的 `DTYPE_INDICES_LIST`。
2. 删除 release 构建中可能退化为空操作的 `ascendc_assert`，越界时改为无条件硬件 Trap。
3. int64 全量使用精确标量比较；int32 在 bound 超过 float 精确整数上限 `2^24` 时切换到精确标量比较，避免 float 转换造成边界误判。
4. 增加 bounds 一维及长度、indices dtype 一致性、Rank 不超过 8、未解析动态维、元素数量溢出和 workspace 指针校验。
5. dtype 相关 UB 预算由输入 dtype 推导，不再依赖 TilingKey。

## 共性问题检查结论

| 序号 | 检查项 | 人工定版 | 依据 |
|---|---|---|---|
| 1 | 原型唯一 | PASS | `op_graph/index_check_proto.h` 中仅一处 `REG_OP(IndexCheck)` |
| 2 | 原型一致 | PASS | canndev 未发现第二份 IndexCheck 原型；新增原型与 OpDef 的输入名、动态输入、dtype、格式一致 |
| 3 | ini 残留 | PASS | canndev Ascend 950 信息库无 IndexCheck section |
| 5 | 动态 GEIR | PASS | 静态 2/2、`-1` 3/3、`-2` 3/3，均实跑通过 |
| 6 | 旧 Tiling | PASS | 无旧注册宏、`TILING_KEY_IS`、`SetTilingKey` |
| 8 | Infer 注册 | PASS | `IMPL_OP_INFERSHAPE(IndexCheck).InferShape` 与 `IMPL_OP(IndexCheck).InferDataType` |
| 9 | dtype | PASS | bounds 仅 int64，indices 仅 int32/int64；Tiling 校验动态输入 dtype 一致 |
| 10 | 格式 | PASS | 原型与 OpDef 均只声明 ND |
| 11 | 维度 | PASS | Tiling 明确拒绝 Rank 大于 8 |
| 12 | 属性值域 | N/A | IndexCheck 无属性，不存在属性值域 |
| 13 | Shape | PASS | bounds 必须为一维且长度等于 indices 数；动态维解析后校验，元素数带溢出保护 |
| 14 | 属性可选 | PASS | 原型与 OpDef 均无属性，定义一致 |

`ops-transfer-test-scan` 的原始输出保留其工具语义：第 2 项在不存在重复原型时输出 N/A，第 4 项要求人工定版，第 9～13 项在未绑定其专用异常证据清单时输出 UNAVAILABLE。这些状态不是运行失败；上表结合源码、两方、GEIR 和 release 异常实跑证据给出人工定版，其中确实不存在的属性值域保持 N/A，不伪造为 PASS。

## 新增回归用例

`exception_cases.csv` 覆盖：

- int32 正、负合法边界；
- int32 标量与批量上下越界；
- int32 `2^24` 浮点精度边界；
- 超 int32 范围的合法、越界 int64 索引。

`examples/arch35/` 覆盖静态、多 dtype、多维度、动态维 `-1` 和动态 Rank `-2` 的 GEIR 实跑。

## 环境说明

- 测试环境：Docker `bright`，CANN 9.0，Ascend950。
- CANN 9.0 的 GEIR example 链接需补充 `-lge_runner_v2`。
- 安装包将静态入口引用为 `custom_nn_impl.index_check`，但实际只生成 `custom_nn_impl/dynamic/index_check.py`；测试时仅通过临时 PYTHONPATH 兼容桥接验证包内容，未修改系统安装和算子源码来掩盖该环境打包差异。
