# Depthwise NHWC NCHW 对比调试指南

> 目标：通过 TTK 导出 NCHW 和 NHWC 的 kernel 输出数据，对比定位 NHWC 路径的精度问题。

---

## 1. 前置条件

- 950 服务器已部署 CI 构建的最新 ops-nn 算子包
- TTK 已安装（`/home/wzh/CANN_develop/ops-test-kit`）
- 对比用例已添加到 CSV（`dw_compare_nchw` + `dw_compare_nhwc`）

---

## 2. 执行 TTK 测试并导出数据

```bash
# 设置 dump 输出目录
export NPU_DUMP_PATH=/tmp/dw_compare_dump
rm -rf /tmp/dw_compare_dump && mkdir -p /tmp/dw_compare_dump

# 进入 TTK 目录
cd /home/wzh/CANN_develop/ops-test-kit

# 运行两个对比用例（NCHW + NHWC），导出输入+输出+golden
python3 -m ttk kernel \
  -i /home/wzh/CANN_develop/ops-nn_5969/conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv \
  -t dw_compare_nchw,dw_compare_nhwc \
  --dump in,out,golden \
  --dump-format npy \
  --single-log \
  -o /tmp/dw_compare_result.csv \
  -d=false -b=release --pc=16 --run 1
```

### 参数说明

| 参数 | 说明 |
|------|------|
| `-t dw_compare_nchw,dw_compare_nhwc` | 只运行这两个用例 |
| `--dump in,out,golden` | 导出输入、kernel 输出、golden 期望值 |
| `--dump-format npy` | 用 numpy 格式保存（方便 Python 加载） |
| `--single-log` | 每个用例生成独立日志 |
| `-o /tmp/dw_compare_result.csv` | 输出结果汇总 CSV |
| `-d=false` | 跳过动态编译，用预编译 binary |
| `--pc=16` | 16 核 |

### 导出文件

导出到 `/tmp/dw_compare_dump/` 目录，文件命名：

```
dw_compare_nchw_dyn_input_0.npy    # NCHW fmap
dw_compare_nchw_dyn_input_1.npy    # NCHW weight
dw_compare_nchw_dyn_output_0.npy   # NCHW kernel 输出
dw_compare_nchw_golden_0.npy       # NCHW golden
dw_compare_nhwc_dyn_input_0.npy    # NHWC fmap
dw_compare_nhwc_dyn_input_1.npy    # HWCN weight
dw_compare_nhwc_dyn_output_0.npy   # NHWC kernel 输出
dw_compare_nhwc_golden_0.npy       # NHWC golden
```

---

## 3. 运行对比分析

```bash
python3 /home/wzh/CANN_develop/ops-nn_5969/compare_nchw_nhwc.py /tmp/dw_compare_dump
```

### 脚本输出 5 个对比维度

| 维度 | 对比内容 | 说明 |
|------|---------|------|
| NCHW Results | NCHW output vs NCHW golden | 验证 NCHW 路径是否正确 |
| NHWC Results | NHWC output vs NHWC golden | 验证 NHWC 路径是否正确 |
| Cross-Format | NCHW output（转置为 NHWC）vs NHWC output | 两种格式的 kernel 输出是否一致 |
| Golden Comparison | NCHW golden（转置）vs NHWC golden | golden 计算是否一致 |
| PyTorch Verification | PyTorch 独立计算 vs TTK golden + kernel output | 排除 golden.py 问题 |

---

## 4. 诊断结论

脚本最后自动输出诊断：

| 场景 | NCHW | NHWC | 结论 |
|------|------|------|------|
| A | PASS | FAIL | bug 在 NHWC kernel 分支 |
| B | PASS | PASS | bug 已修复 |
| C | FAIL | FAIL | golden.py 或环境问题 |
| D | PASS | FAIL + output 一致 | kernel 输出正确，golden 错误 |
| E | PASS | FAIL + output 不一致 | kernel NHWC 分支有 bug |

### 场景 A/E 进一步定位

如果确认 kernel NHWC 分支有 bug，检查 Cross-Format 对比：

- **NCHW output == NHWC output（转置后）**：说明 kernel 计算结果正确，差异来自 golden
- **NCHW output != NHWC output**：说明 kernel NHWC 分支确实有 bug

### 场景 D 进一步定位

如果 kernel 输出一致但 golden 不一致，检查 Golden Comparison 和 PyTorch Verification：

- **PyTorch golden == kernel output**：golden.py 有 bug
- **PyTorch golden != kernel output**：kernel 有 bug，golden.py 正确

---

## 5. 对比用例参数

两个用例使用完全相同的参数，仅格式不同：

| 参数 | 值 |
|------|-----|
| batch | 1 |
| cin | 16 |
| cout | 16 |
| groups | 16 |
| hi, wi | 16, 16 |
| kh, kw | 3, 3 |
| stride | 1, 1 |
| pad | 1, 1, 1, 1 |
| dilation | 1, 1, 1, 1 |
| dtype | float16 |
| bias | 有（全 0） |

| 用例 | fmap shape | weight shape | output shape | format |
|------|-----------|-------------|-------------|--------|
| dw_compare_nchw | (1,16,16,16) | (16,1,3,3) | (1,16,16,16) | NCHW |
| dw_compare_nhwc | (1,16,16,16) | (3,3,1,16) | (1,16,16,16) | NHWC |

input_data_ranges 均为 `((0,1),(0,1),(0,1))`，确保 TTK 生成相同的随机数据。

---

## 6. 查看结果汇总

```bash
cat /tmp/dw_compare_result.csv
```

汇总 CSV 包含：testcase_name、precision_status、dyn_tiling_key 等信息。

---

## 7. 查看单用例日志

```bash
ls /home/wzh/CANN_develop/ops-test-kit/*.log
# 或查看特定用例日志
cat /home/wzh/CANN_develop/ops-test-kit/info-dw_compare_nhwc.log
```

日志包含：tiling key、编译信息、精度比对结果。

---

## 8. 如果 dump 文件名不匹配

先查看实际文件名：

```bash
ls -la /tmp/dw_compare_dump/
```

如果前缀不是 `dw_compare_nchw` / `dw_compare_nhwc`，修改对比脚本的 prefix：

```bash
# 编辑 compare_nchw_nhwc.py，替换所有 dw_compare_nchw / dw_compare_nhwc 为实际前缀
```
