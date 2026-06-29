# LayerNormGradV3 Tiling Key 修正报告

## 问题背景

`test_layer_norm_grad_v3_tiling.cpp` 中 5 个用例（010, 011, 012, bigm_01, bign_01）使用了：

```cpp
std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};
```

该 map 仅设置了 `Short_SoC_version`，**未设置 `NpuArch`**。

## 根因分析

### GetCurNpuArch 默认值

| version map 内容 | GetCurNpuArch() 返回值 |
|---|---|
| 空 | 65535（无效值） |
| `{"Short_SoC_version": "Ascend950"}` | 65535（无效值，因为没有 NpuArch 字段） |
| `{"Short_SoC_version": "Ascend950", "NpuArch": "3510"}` | 3510 |

### IsRegbaseSocVersion 判断链路

```
tiling_parse 阶段:
  compileInfo->isRegBase = IsRegbaseSocVersion(context)
    -> PlatformAscendC.GetCurNpuArch()
    -> IsRegbaseNpuArch: {DAV_3510, DAV_5102}.find(arch) != end
```

- NpuArch=65535 → isRegBase=**false**
- NpuArch=3510 → isRegBase=**true**

### Tiling 模板选择（优先级从小到大遍历，越小越优先）

| 优先级 | 模板 | IsCapable (isRegBase=true) | IsCapable (isRegBase=false) | tiling_key |
|---|---|---|---|---|
| 1000 | SingleRead | false | 看shape | - |
| 2000 | Transpose | false | 看shape | - |
| 3000 | Common | false | 看shape | 3xx |
| 4000 | Workspace | false | 看shape | 2xx |
| 5000 | GroupedReduceBigM | row>4096 && col<512 | row>4096 && col<512 | **600** |
| 6000 | GroupedReduceBigN | row<512 && col>8192 | row<512 && col>8192 | **700** |
| 7000 | Recompute | true (兜底) | true (兜底) | **500** |

### 5 个用例的 shape 分析与修正

| 用例 | row | col | 正确模板 | 正确 key | 修改前 key | 修改前 NpuArch | 修改后 NpuArch |
|---|---|---|---|---|---|---|---|
| 010 | 18 | 20000 | GroupedReduceBigN | **700** | 212 | 65535 | 3510 |
| 011 | 18000 | 20 | GroupedReduceBigM | **600** | 212 | 65535 | 3510 |
| 012 | 100 | 50 | Recompute | **500** | 312 | 65535 | 3510 |
| bigm_01 | 10000 | 50 | GroupedReduceBigM | **600** | (注释) | 65535 | 3510 |
| bign_01 | 100 | 10000 | GroupedReduceBigN | **700** | 112 | 65535 | 3510 |

## 修改内容

1. `soc_version_infos` 从 `{{"Short_SoC_version", "Ascend950"}}` 替换为 `GetVersionInfosByNpuArch("3510")`
2. 010: `ASSERT_EQ(tiling_key, 212)` → `ASSERT_EQ(tiling_key, 700)`
3. 011: `ASSERT_EQ(tiling_key, 212)` → `ASSERT_EQ(tiling_key, 600)`
4. 012: `ASSERT_EQ(tiling_key, 312)` → `ASSERT_EQ(tiling_key, 500)`, `block_dim` 期望 50
5. bigm_01: 取消注释 tiling_key 检查，期望值 600，block_dim 期望 64
6. bign_01: `ASSERT_EQ(tiling_key, 112)` → `ASSERT_EQ(tiling_key, 700)`

## 验证结果

```
58 tests from 2 test suites ran. (33 ms total)
58 PASSED.
```

## 结论

Ascend950 是 Regbase 芯片（NpuArch=DAV_3510），在 `isRegBase=true` 时，SingleRead/Transpose/Common/Workspace 模板均被跳过，应选择 GroupedReduceBigM、GroupedReduceBigN 或 Recompute 模板。原始测试因未设置 NpuArch 导致 `GetCurNpuArch()` 返回无效值 65535，`isRegBase=false`，错误地选中了低优先级的 Workspace/Common 模板。
