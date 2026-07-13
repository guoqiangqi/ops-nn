# tilingKey 期望值

不要默认正例 `expectTilingKey` 是 `0UL`。`tiling_case_executor` 在成功时通常会比对实际 key。

## 类型判断

| 算子类型 | 识别方式 | 正例 key |
|---|---|---|
| 固定 key / 无模板 key | tiling 固定 `SetTilingKey(0)` 或无 key 逻辑 | `0UL` |
| AscendC 模板 key | 存在 `*_template_tiling_key.h` 且 host 调 `GET_TPL_TILING_KEY` | 写真实编码值或在 UT 中用宏生成 |
| host 多模板 | 多个 `REGISTER_OPS_TILING_TEMPLATE` / `GetTilingKey()` | 以实际命中模板 key 为准 |

## 推荐获取顺序

1. 首跑 UT，读取失败日志里的 `tilingKeyResult Which is: xxx`。
2. 读 `*_template_tiling_key.h` 和 host `GetTilingKey()`。
3. 参考同算子同模板已有 UT。
4. 模板维较多时，在 UT 中 include 模板头，用 `GET_TPL_TILING_KEY(...)` 生成。

## 失败判断

| 现象 | 更可能原因 |
|---|---|
| infershape 失败 | shape、attr、layout 不合法 |
| tiling 返回 `GRAPH_FAILED` | 参数不满足 tiling 校验 |
| tiling 成功，仅 key 断言失败 | 期望 key 写错，优先修 UT 期望值 |

负例只校验失败时，不传 `expectTilingKey`。
