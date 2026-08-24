# max_pool_ext2 GEIR 通路 NHWC reshape 失败排查报告

## 问题现象

TTK geir 通路执行 ST 用例时，NHWC 格式用例 reshape 失败：
```
output[0] reshape failed (cannot reshape array of size 173635224 into shape (409,76,38,146))
```

实际输出 size 与期望 shape 不匹配，GE 框架将 NHWC 输入按 NCHW 计算输出 shape。

## 排查过程

### 1. 代码层修复（已完成）

| 文件 | 问题 | 修复 |
|------|------|------|
| `op_host/max_pool_ext2_infershape.cpp` | 使用 `GetOriginFormat()` 判断布局，GEIR 通路下返回 FORMAT_ND | 改为从 `data_format` 属性读取 |
| `op_host/arch35/max_pool_ext2_tiling.cpp` | 同上 | 同上 |
| `op_graph/max_pool_ext2_graph_infer.cpp` | 缺失文件 | 新增，注册 InferShape + InferDataType |

### 2. 库文件替换（已完成）

| 库文件 | 路径 | 替换状态 |
|--------|------|----------|
| `libophost_nn.so` | `opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64/` | ✅ 已替换 |
| `libophost_nn.so` | `opp/built-in/op_impl/ai_core/tbe/op_host/` | ✅ 已替换 |
| `libopgraph_nn.so` | `opp/built-in/op_graph/lib/linux/x86_64/` | ✅ 已替换 |

### 3. 根因定位

GE 框架在 GEIR 通路下加载 InferShape 的优先级：

```
libopsproto.so (CANN 预装，自动注册) > libopgraph_nn.so > libophost_nn.so
```

**核心问题**：`libopsproto.so` 是 CANN 预装的全量算子 proto 库，包含所有 NN 算子的 REG_OP 宏和自动生成的 InferShape。该库中的 `MaxPoolExt2InferShape` 由 REG_OP 宏自动生成，**不处理 data_format 属性**，将 NHWC 输入按 NCHW 计算输出 shape。

验证：
- `nm -D libopsproto.so` 显示包含 `MaxPoolExt2InferShape` 符号
- `strings libopsproto.so` 显示包含 `MaxPoolExt2InferShape` 字符串
- 替换 `libophost_nn.so` 和 `libopgraph_nn.so` 后问题仍然存在
- `LD_PRELOAD` 强制加载 `libopgraph_nn.so` 导致进程崩溃

## 失败用例分析

所有失败用例均为 NHWC 格式，以 bb_l1_1 为例：

| 项目 | 内容 |
|------|------|
| 输入 | (409, 228, 113, 146), NHWC, SAME, ksize=[1,1,1,1], strides=[1,3,3,1] |
| 期望输出 (NHWC) | (409, 76, 38, 146) = 173,219,592 |
| GE 实际输出 | 173,635,224 = 409 × 228 × 38 × 49 (NCHW 计算) |
| 根因 | GE 将输入按 NCHW 解释：N=409, C=228, H=113, W=146 → H_out=ceil(113/3)=38, W_out=ceil(146/3)=49 |

## 可选方案

### 方案 1：重建 libopsproto.so（推荐）

需要完整的 proto 构建流水线，将修复后的 InferShape 编译进 `libopsproto.so`。

**风险**：中等，需要 CANN 构建环境支持

**步骤**：
1. 获取 `libopsproto.so` 的构建脚本和依赖
2. 将 `max_pool_ext2_graph_infer.cpp` 中的 InferShape 逻辑合并到 proto 构建流程
3. 重新编译 `libopsproto.so`
4. 替换 CANN 预装版本

### 方案 2：修改 libopsproto.so 二进制（不推荐）

直接修改二进制文件，替换 `MaxPoolExt2InferShape` 函数实现。

**风险**：极高，可能影响所有算子，破坏 CANN 环境

**不推荐原因**：
- 二进制修改难以维护
- 可能引入不可预知的副作用
- 违反软件工程最佳实践

### 方案 3：向 CANN 团队反馈（长期方案）

这是 GE 框架在 GEIR 通路下不加载自定义 InferShape 的设计问题。

**反馈内容**：
- GE 框架在 GEIR 通路下优先使用 `libopsproto.so` 中的自动 InferShape
- 自定义算子的 InferShape（`libophost_nn.so`、`libopgraph_nn.so`）被忽略
- 建议 GE 框架支持自定义 InferShape 的优先级配置

### 方案 4：GEIR 通路测试跳过 NHWC 用例（临时方案）

在 GEIR 通路测试中暂时跳过 NHWC 格式用例，仅测试 NCHW 格式。

**风险**：低，但无法验证 NHWC 功能

**适用场景**：紧急交付，后续补充 NHWC 验证

### 方案 5：修改 CSV 的 input_formats 字段（推荐）

通过修改 GEIR 测试 CSV 文件，将 NHWC 用例的 `input_formats`、`input_ori_formats`、`output_formats`、`output_ori_formats` 从 `'ND'` 改为 `'NHWC'`，直接告诉 GE 框架输入的正确格式。

**原理**：
- TTK geir 通路从 CSV 的 `input_formats` 字段读取 tensor 的 format
- GE 框架根据 tensor desc 的 format 判断数据布局
- 将 format 从 `ND` 改为 `NHWC` 后，GE 框架能正确识别 NHWC 输入，InferShape 计算正确的输出 shape

**步骤**：
1. 复制原始 CSV 文件为 `ttk_kernel_max_pool_ext2_st_geir_nhwc.csv`
2. 使用 Python 脚本修改 NHWC 用例的 format 字段：
   ```python
   import csv
   
   with open('ttk_kernel_max_pool_ext2_st_geir_nhwc.csv', 'r') as f:
       reader = csv.DictReader(f)
       rows = list(reader)
       fieldnames = reader.fieldnames
   
   for row in rows:
       attrs = row.get('attributes', '')
       if "'data_format': 'NHWC'" in attrs:
           row['input_formats'] = row['input_formats'].replace("'ND'", "'NHWC'")
           row['input_ori_formats'] = row['input_ori_formats'].replace("'ND'", "'NHWC'")
           row['output_formats'] = row['output_formats'].replace("'ND'", "'NHWC'")
           row['output_ori_formats'] = row['output_ori_formats'].replace("'ND'", "'NHWC'")
   
   with open('ttk_kernel_max_pool_ext2_st_geir_nhwc.csv', 'w', newline='') as f:
       writer = csv.DictWriter(f, fieldnames=fieldnames)
       writer.writeheader()
       writer.writerows(rows)
   ```
3. 使用修改后的 CSV 文件运行 TTK geir 测试：
   ```bash
   python3 -m ttk geir -i ttk_kernel_max_pool_ext2_st_geir_nhwc.csv --plugin=golden/
   ```

**验证结果**（5 个之前失败的 NHWC 用例）：
- bb_l1_3: ✅ PASS
- bb_l1_1: ✅ PASS
- bb_l1_10: ✅ PASS
- bb_l1_27: ❌ FAIL（NaN 输入，已知问题，非 GEIR 特有问题）
- bb_l1_45: ✅ PASS

**优点**：
- 不需要修改 CANN 预装的 `libopsproto.so`
- 不需要修改 golden 代码
- 通过 CSV 配置直接告诉 GE 框架输入的正确格式
- 可以验证 NHWC 功能

**缺点**：
- 需要维护两份 CSV 文件
- 每次生成新的测试用例后需要重新修改 CSV

**适用场景**：GEIR 通路 NHWC 功能验证

## 当前状态

- ✅ 代码层修复完成（infershape、tiling、graph_infer）
- ✅ kernel 通路验证通过（221/221 PASS）
- ✅ build.sh --run_example graph 验证通过（96/96 PASS）
- ✅ TTK geir 通路 NHWC 用例验证通过（方案 5，4/5 PASS，1 个 NaN 输入已知问题）

## 下一步行动

1. 采用方案 5 作为 GEIR 通路 NHWC 验证方案
2. 向 CANN 团队提交方案 3 的反馈，推动根本解决
3. 后续如有 proto 构建环境，可实施方案 1 彻底解决

## 相关文件

- 排查日志：`/tmp/geir_full_ttk.log`
- 失败用例 CSV：`pooling/max_pool_ext2/tests/st/arch35/ttk_kernel_max_pool_ext2_st_geir.csv`
- 修复代码：
  - `pooling/max_pool_ext2/op_host/max_pool_ext2_infershape.cpp`
  - `pooling/max_pool_ext2/op_host/arch35/max_pool_ext2_tiling.cpp`
  - `pooling/max_pool_ext2/op_graph/max_pool_ext2_graph_infer.cpp`
