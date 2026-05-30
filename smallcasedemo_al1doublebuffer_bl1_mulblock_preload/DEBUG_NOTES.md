# Conv2D Precision Debug 经验总结

## 1. 精度对比方法

### 快速对比（不重新生成 golden，不复跑二进制）
直接用已有 `golden_out_fp16.bin` 和 `output.bin`：
```python
golden = np.fromfile('input/golden_out_fp16.bin', dtype=np.float16)
actual = np.fromfile('output/output.bin', dtype=np.float16)
# INT8: rtol=1e-3, atol=1e-3
# FP16: rtol=5e-3, atol=5e-3
```

### 完整流程（run_all_cases.sh 逻辑）
1. `generate_golden.py` 生成 golden（随机数据 + torch.conv2d 参考）
2. `./build/conv2d_small <case_idx> <input_dir> <output_dir>` 上板跑
3. Python inline 脚本对比 golden vs actual

## 2. cannism record 使用要点

### 正确命令格式（关键：绝对路径）
```bash
source /home/hanrui/workspaces/cann-9.0.0/bin/setenv.bash
cannsim record <binary_绝对路径> \
  -u "<case_idx> <input_绝对路径> <output_绝对路径> [--fp16]" \
  -o <output_绝对路径> \
  -s Ascend950 \
  --gen-report
```

### 常见坑
- **相对路径会 segfault**：cannsim 在 build/ 目录下执行二进制，相对路径解析错误导致 `libpem_davinci.so` 空指针崩溃
- **必须用绝对路径** 传所有参数（binary 路径、input、output、-o 输出目录）
- **`-u` 参数** 是传给 user_app 的命令行参数
- CANN 9.0.0 模拟器只生成 core0 的 trace，多核情况下只能看一个核的流水图

### 耗时参考
| Case | 输出元素数 | 仿真时间 |
|------|-----------|---------|
| int8_case_11 | 512 | ~2 min |
| int8_case_3/4/5 | 450560 | ~2-3 min |
| int8_case_7/9 | 393216 | ~2 min |
| fp16_case_2/4/5 | ~450K-900K | ~2-3 min |

## 3. 多核输出拆分方法

以 case 3 为例（blockDim=8, nDim=4, hoDim=2）：
```python
golden_4d = golden.reshape(1, Co, H, W)
# Core (nIdx, hoIdx): Co[nIdx*sCo:(nIdx+1)*sCo], H[hoIdx*Hsplit:(hoIdx+1)*Hsplit]
# 对比每个核的输出区域
```

M-chunk 分析（hoL0=112）：
```python
per_core = golden_4d[:, co_s:co_e, h_s:h_e, :].reshape(sCo, M)
for ck in range(num_chunks):
    err = np.sum(per_core[:, ck*112:(ck+1)*112] != actual_region[:, ck*112:(ck+1)*112])
```

## 4. 精度失败 Case 分析

### 结果总览（2026-05-22）
| Case | 类型 | 失败元素 | max_diff | 模式 |
|------|------|---------|----------|------|
| int8_case_0 | INT8 | 0 | - | PASS（精确匹配） |
| int8_case_2 | INT8 | 0 | - | PASS |
| int8_case_8 | INT8 | 0 | - | PASS |
| int8_case_3 | INT8 | 114688/450560 | 9.91e+04 | 每核Chunk0错 |
| int8_case_4 | INT8 | 114688/225280 | 9.32e+04 | 每核Chunk0错 |
| int8_case_5 | INT8 | 114688/225280 | 9.31e+04 | 每核Chunk0错 |
| int8_case_7 | INT8 | 131072/393216 | 9.23e+04 | 每核Chunk0错 |
| int8_case_9 | INT8 | 131072/393216 | 9.17e+04 | 每核Chunk0错 |
| int8_case_10 | INT8 | 51200/51200 | 8.11e+04 | M-tail 全错 |
| int8_case_11 | INT8 | 512/512 | 6.47e+03 | N-tail 全错 |
| fp16_case_0 | FP16 | 849/901120 | 9.77e-04 | tolerance PASS |
| fp16_case_1 | FP16 | 113/122880 | 9.77e-04 | tolerance PASS |
| fp16_case_3 | FP16 | 622/450560 | 9.77e-04 | tolerance PASS |
| fp16_case_2 | FP16 | 172285/450560 | 2.52e+00 | **L1 超限** |
| fp16_case_4 | FP16 | 57550/225280 | 3.25e+00 | **L1 超限** |
| fp16_case_5 | FP16 | 360390/393216 | 4.02e+00 | **L1 超限** |

### int8_case_3 详细分析

分核对比（nDim=4, hoDim=2, blockDim=8）：

| Core | 区域 | Chunk0 [0:112) | Chunk1 [112:224) | Chunk2 | Chunk3 |
|------|------|:---:|:---:|:---:|:---:|
| 0 | Co[0:128) H[0:11) | **14336错** | 0 | 0 | 0 |
| 1 | Co[0:128) H[11:22) | **13312错** | **1024错** | 0 | 0 |
| 2 | Co[128:256) H[0:11) | **14336错** | 0 | 0 | 0 |
| 3 | Co[128:256) H[11:22) | **13312错** | **1024错** | 0 | 0 |
| 4 | Co[256:384) H[0:11) | **14336错** | 0 | 0 | 0 |
| 5 | Co[256:384) H[11:22) | **13312错** | **1024错** | 0 | 0 |
| 6 | Co[384:512) H[0:11) | **14336错** | 0 | 0 | 0 |
| 7 | Co[384:512) H[11:22) | **13312错** | **1024错** | 0 | 0 |

**结论**：
- 所有 8 个核的第一个 M-chunk（hoL0=112）都出错
- hoIdx=0 的核：错误在 Chunk0 全部 112 个位置
- hoIdx=1 的核：错误偏移 8 个元素（Chunk0 尾部 104 + Chunk1 头部 8 = 112）
- 每个核恰好错 `sCo × hoL0 = 128 × 112 = 14336` 个元素
- Chunk2、Chunk3 全部精确匹配
- **根因**：第一个 M-tiling chunk 的 scale/bias 加载或 Fixpipe 写回有问题

### int8_case_10（M-tail）：全部元素错误，M 尾部处理逻辑有 bug

### int8_case_11（N-tail）：全部元素错误，N 尾部（Co=2）处理逻辑有 bug

### FP16 case 2/4/5：L1 超 512KB 导致精度失败（非 kernel bug，是 case 参数选得不合理）

## 5. 调试建议优先级

1. **Chunk0 bug**（影响 case 3/4/5/7/9）：检查第一个 M-chunk 的 Fixpipe scale/bias 加载地址
2. **M-tail bug**（case 10）：检查 partial M chunk 的 Fixpipe 输出
3. **N-tail bug**（case 11）：检查 partial N（Co=2, sCo=16）的 Cube 累加
4. **L1 超限**（fp16 case 2/4/5）：不是 kernel bug，调整 case 参数或增大 L1 预算
