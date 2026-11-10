# Conv3Dv2Quant 说明

## 1. 工程定位

int8 反量化 conv3dv2 一致性验证用例工程（单接口无加压），以 aclnn 直调方式执行
`aclnnQuantConvolution` / `aclnnQuantConvolutionWeightNz`，覆盖 kernel 级 ST 用例文件
`ttk_kernel_conv3d_int8_dequant.csv` 的 6 条 int8 反量化（dequant）用例。

与 `Conv3D/` 工程的差异：

| 维度 | Conv3D/ | Conv3Dv2Quant/ |
|---|---|---|
| 接口 | `aclnnConvolution`（浮点） | `aclnnQuantConvolution` / `aclnnQuantConvolutionWeightNz`（量化） |
| x/filter dtype | float16/bfloat16 等 | int8（bias/scale 浮点，scale 恒 float32） |
| 输出 dtype | 与输入一致 | 反量化 fp16/bf16 |
| 输出布局 | NCDHW | **NDHWC**（与 Conv3DV2 内核原生输出一致） |
| 权重布局 | NCDHW | NCDHW / FRACTAL_Z_3D（case5 走 WeightNz 接口） |

## 2. 依赖前提：NDHWC 输出需要配套的 libopapi

算子内核（`conv/conv3d_v2`，注册见 `op_host/conv3d_v2_def.cpp`）对 int8 场景原生输出
NDHWC；但 aclnn 接口层默认把内核 NDHWC 结果转置回 NCDHW 后再填充用户 tensor。
本工程依赖算子仓对 `conv/convolution_forward/op_host/op_api/aclnn_quant_convolution.cpp`
的如下配套修改（放开 NDHWC 输出直通）：

1. `FormatsChecker::CheckFormat3D`：int8 反量化 conv3d（x 为 INT8 且 scale 为 FLOAT）在
   Ascend950/960（支持 ND 直通的 SoC）上允许 output 为 NDHWC；
2. `ValuesChecker::CheckOutputValue`：NDHWC 输出时按 (N, D, H, W, C) 排布比对推导 shape；
3. `QuantConv3dImpl::PostProcess`：用户输出为 NDHWC 时跳过内部 NDHWC->NCDHW 转置，直接 ViewCopy。

**目标机 CANN 的 `libopapi.so` 必须包含上述修改**，否则 GetWorkspaceSize 会报
output format 不支持的参数错误（161002）。配套修改的构建部署方式见
`conv/convolution_forward` 算子目录 CI；若仅使用官方 CANN 发行版，本工程只能运行
在无该补丁版本上时会失败退出。

## 3. 用例表（与 ttk_kernel_conv3d_int8_dequant.csv 一一对应）

| case | 名称 | bias | 输出 | 卷积属性 | 权重布局 |
|---|---|---|---|---|---|
| 0 | int8_fp16_biasf32 | float32 | float16 | stride1/pad1/dil1 | NCDHW |
| 1 | int8_bf16_biasf32 | float32 | bfloat16 | stride1/pad1/dil1 | NCDHW |
| 2 | int8_fp16_biasf16 | float16 | float16 | pad0 | NCDHW |
| 3 | int8_fp16_stride2 | float32 | float16 | stride2 | NCDHW |
| 4 | int8_bf16_dilation | bfloat16 | bfloat16 | dil(2,2,1) | NCDHW |
| 5 | int8_fz3d_fp16 | float32 | float16 | stride1/pad1/dil1 | FRACTAL_Z_3D（存储 shape (54,3,16,32)） |

各 case 的完整 shape 见 `src/main.cpp` 的 `kCaseTable`（含 CSV 对应的 testcase 名称注释）。

## 4. 编译与运行

```bash
# 方式一: 已 source CANN 环境
source /path/to/cann/set_env.sh && bash run.sh [-d <device_id>] [-c <case_id>] [--fail-fast]

# 方式二: 传入 CANN 路径
bash run.sh /path/to/cann [-d <device_id>] [-c <case_id>]
```

- 依赖头文件 `inc/aclnn_quant_convolution.h` 拷贝自
  `conv/convolution_forward/op_host/op_api/aclnn_quant_convolution.h`（仅接口声明），
  仓库源码更新时需手动同步拷贝（与 Conv3D 工程同一约定）；
- 算子实现链接 CANN 安装包 `libopapi.so` 中的符号，编译时通过 RPATH 烧入
  `CANN_HOME/lib64`，防止运行时被其他版本 CANN 的库路径抢占；
- 仅支持 Linux + 已安装 NPU 驱动的目标机；仅支持 Ascend950/960 系列（int8 反量化
  conv3dv2 NDHWC 输出路径）。

命令行参数：

| 参数 | 说明 |
|---|---|
| `-d/--device <id>` | device id，默认 0 |
| `-c/--case <id>` | 用例编号 0..5，默认 0 |
| `--fail-fast` | 首个 FAIL 即停止剩余轮次 |

## 5. 验证方式

1. 单 stream 循环执行 100 次；
2. 首轮 dump 结果作为基线，后续每轮与基线做**位级（bitwise）比对**；
3. 全部一致输出 `FINAL: PASS`；任一轮不一致输出 `FINAL: FAIL`，全部不一致条目按
   NDHWC 坐标 (n,d,h,w,c) 落盘 `err.log`；
4. 退出码：PASS=0，FAIL=1，供 `loop_run.sh` / `dvfs_run.sh`（可从 Conv3D/ 工程拷贝并
   将可执行文件名替换为 `conv3dquant_test`）做逐核屏蔽/电压扫描统计。

## 6. 数据生成（固定种子，逐位一致）

- x / weight：int8 均匀分布 U(-8,8)，种子 x=42、weight=2026；
- bias：按 case dtype 均匀分布 U(-1,1)，种子 7；
- scale：float32 均匀分布 U(0.001, 0.25)，种子 2027（控制反量化结果落在 fp16 值域内）。

## 7. 已知边界

- FZ3D 权重（case5）按官方文档 `conv/convolution_forward/docs/aclnnQuantConvolutionWeightNz.md`
  的构造方式：host 侧重排为 (D*C1*H*W, N1, N0=16, C0=32) 布局后，经
  `aclnnNpuFormatCastCalculateSizeAndFormat` 计算目标存储 shape，
  `aclCreateTensor` + `SetViewFormat/SetOriginalFormat/SetOriginalShape` 完成视图修正；
- 本工程为自一致性压测器（SDC/坏核/电压定位用途），不做数值精度（rtol/atol）比对；
  需要 golden 精度比对时请走 TTK kernel ST 通道（`ttk kernel -i <csv> --plugin conv/conv3d_v2/tests`）。
