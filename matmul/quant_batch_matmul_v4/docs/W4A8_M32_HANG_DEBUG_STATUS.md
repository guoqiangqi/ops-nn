# 310P W4A8 MSD — M≥33 aicore 挂死调试状态交接（2026-08-20）

> 用途：跨 agent 会话交接。读完本文即可继续调试，不需要重新踩坑。
> 分支：`quant_matmul_optimize/x2_nd`（ND 输入契约；NZ 实验在 `quant_matmul_optimize/x2_nz`，已回退不涉及本问题）
> 最新提交：`68dccd7d1`（x1 偏移修复 + 槽位轮转修复）
> 环境：310P3 ×6（dev0 常被占 ~26GB；dev1 空闲），CANN 9.1.0，torch 2.10 + torch_npu 在 `/usr/local/python3.11.10/bin/python3`（系统 python3.12 也有 torch_npu + atk）

## 1. 问题现象

ATK 泛化用例 case 0（**M=211, K=512, N=1024**, gsK=256, x2Nz=False, x2 int4pack[512,128], x2Scale int64, yOffset fp32, out fp16）在 NPU 侧 kernel 挂死：
`QuantBatchMatmulV4_ND_ND_int8_int4_fp16_high_performance_24`，aicore timeout（507014 / retCode 0x25）。

最小复现与 M 扫描规律（**与 M 无关的 K/N 固定 512**）：

| M | N | baseN | bdN | bdM(=⌈2M/16⌉) | curCount | 每核block | 修复前 | x1修复后 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 128 | 8 | 1 | 8 | 1 | PASS | PASS（compare golden True）|
| 16 | 1024 | 128 | 8 | 2 | 16 | 2 | PASS | PASS |
| 17 | 1024 | 256 | 4 | 3 | 12 | 2/1不均 | PASS(输出错) | **PASS + golden 全对** |
| 20 | 1024 | 256 | 4 | 3 | 12 | 2/1 | PASS(输出错) | PASS |
| 25 | 1024 | 256 | 4 | 4 | 16 | 2 | PASS(输出错) | PASS |
| 32 | 1024 | 256 | 4 | 4 | 16 | 2 | PASS(输出错) | PASS |
| 33 | 1024 | 512 | 2 | 5 | 10 | 2/1 | HANG | **HANG** |
| 33 | 512 | 256 | 2 | 5 | 10 | 2/1 | HANG | **HANG** |
| 33 | 768 | 256 | 3 | 5 | 15 | 2/1 | — | **HANG** |
| 40 | 512 | 256 | 2 | 5 | 10 | 2/1 | — | **HANG** |
| 48 | 1024 | 512 | 2 | 6 | 12 | 2/1 | HANG | **HANG** |
| 64 | 512 | 256 | 2 | 8 | 16 | 2(均) | PASS(输出错,存疑) | **未重测 ← 下一步** |
| 64 | 1024 | 512 | 2 | 8 | 16 | 2(均) | HANG | **HANG** |
| 65 | 1024 | 512 | 2 | 9 | 18 | 3/2 | HANG | **HANG** |
| 211 | 1024 | 512 | 2 | 27 | 54 | 7/6 | HANG | **HANG** |

tiling 复算公式（与 `quant_batch_matmul_v4_msd_tiling.cpp` SetMatmulTilingPerGroup 一致）：
`baseMNum=⌈M/16⌉; aicNumN=⌈8/baseMNum⌉; baseN=BASEN表中≥⌈N/aicNumN⌉的最小项; BASEN={64,128,256,512}`。
kernel 侧 `blockDimM=⌈2M/16⌉`（hi/lo 翻倍）、`curCount=bdN*bdM`、`for curBlock=coreIdx; +=coreNum`。

## 2. 已修复（commit 68dccd7d1，已验证）

**Bug1（正确性，实锤）**：K_G 路径 `msd_v200.h` 的 x1 GM 加载把 nibble 偏移当字节偏移：
`x1Offset = mIdx*baseM*kSize_` 是 int4b_t 元素数，`gmBaseByte = x1Offset` 直接喂给 int8 视图（少除 INT4_SIZE=2）→ mIdx≥1 的块全部读 2× 行偏移的错数据。
- 修复前 M=17 golden（按 ATK `msd_quant_pergroup_cpu` 语义）：mIdx=0 行带 mean_rel=0.0017 ✓，mIdx=1/2 行带 **1.23 / 0.99 全错**
- 修复后：三行带全部 **0.0017** ✓
- 历史 shape（M≤4）bdM=1 全是 mIdx=0，从未暴露；大 mIdx 时 2× 越界读出 in-place 预处理 [2M][K/2B] 缓冲区，是否挂死取决于 allocator 布局（ATK M=211 触发点）
- 修两处：prologue `gmBaseByte = x1Offset / INT4_SIZE` 与 prefetch `x1Offset/INT4_SIZE + kOffNext/INT4_SIZE`

**Bug2（防御性）**：v200 `Process()` mmOut 槽索引 `coreIdx + cubeCount_*coreNum` 无 `% parallNum` 轮转（V1 msd.h 是取模的），每核第 5 个 block 起写槽 32+ 踩进 zn 区（槽区=parallNum(4)×coreNum(8)=32）。已改 `% parallNum` + wrap 时 `PipeBarrier<PIPE_ALL>`。M≤32 行为逐位不变（不 wrap）。
注：此修复**不是**挂死主因（修后 M≥33 照挂），但修的是真实越界。

## 3. 未解：第二病因（挂死本体）

x1 修复后挂死集合不变 → 存在独立第二病因。**已排除的理论**（别再走）：
- ~~mmOut 槽越界~~（Bug2 修复无效）
- ~~x1 OOB 读撞未映射页~~（Bug1 修复后 M=33/N=512 仍挂，且其读已全部 in-bounds）
- ~~curCount>8 / 每核多 block~~（M=32 每核 2 块通过；M=17 不均匀 2/1 通过）
- ~~bdM 单调容量~~（修复前 M=64/N=512 bdM=8 "通过"而 bdM=5 挂——但该数据点被 Bug1 污染，**需重测**）
- ~~每核分布不均~~（M=17/20 不均匀通过）
- ~~M 尾块 curSingleM<16 at cc≥1~~（M=17/25 带尾块通过）
- ~~blockCount=256 超限~~（blockCount=256 的 M=32/64(N512 修复前) 通过）；blockCount=512（baseN=512）仍嫌疑但解释不了 N=512/768 的挂死

**下一步（按优先级）**：
1. 重测修复后 M=64/N=512（bdM=8, baseN=256）——判定挂死边界是干净 bdM≥5 还是仍非单调
2. 精读 `msd_v200.h::VectorCompute`（唯一没逐行读过的主函数；mmOut 槽回读 → hi/lo 反交错 → y 写出，M 方向逻辑可能藏 bdM≥5 假设）
3. 板上定位手段：PRINTF 探针（阶段边界可靠，计算密集区会被吞——archive 有记载）；plog 在 `/root/ascend/log/run/plog/`，**SIGTERM 杀掉的进程不 flush**，要等 507014 异常退出才有输出；stdout 会带 `[AIV Block x/8]` 前缀直接打到 python stdout
4. 已确认挂死点（修复前探针）：core0 第 2 个 block 的 MMCompute 内（打印到 "enter block cb=8" 后无 "mm done"）——但 printf 吞字使该结论不完全可靠

## 4. 构建/安装/运行 recipe（踩过的坑都在这）

```bash
# 依赖（本机已装好，新机需要）：apt-get install -y dos2unix pigz python3-pip
cd /home/x00659134/mindIEQ/ops-nn
bash build.sh --pkg --vendor_name=custom --soc=ascend310p --ops=quant_batch_matmul_v4 -j16   # ~20min
bash build_out/cann-ops-nn-custom_linux-aarch64.run    # 方式A：装入 /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn
# 运行前 env（必须 shell 前缀 export；python 里改 LD_LIBRARY_PATH 对 dlopen 无效 → 误路由内置 aclnn 报 561103 TransData）
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
```

精度回归：`cd matmul/quant_batch_matmul_v4/docs && python3 compare_w4a8_msd.py`（M=1 默认，期望 `tensor(True)`）。

## 5. 测试脚本（内嵌，可直接落盘使用）

### 5.1 /home/x00659134/tmp/m_repro.py — 挂死复现（单 M 一进程）

```python
import sys, time, torch, torch_npu
M = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv)>2 else 512
N = int(sys.argv[3]) if len(sys.argv)>3 else 1024
DEV = int(sys.argv[4]) if len(sys.argv)>4 else 1
torch.npu.set_device(DEV); torch.manual_seed(20260820 + M)
x1 = torch.randint(-5, 6, (M, K), dtype=torch.int8)
x2i = torch.randint(-5, 6, (K, N), dtype=torch.int32)
y_offset = torch.randn(N); x1_scale = torch.rand(M, 1) * 4 - 2
x2_scale = torch.rand(K // 256, N) * 4 - 2
x1_npu = x1.npu()
x2_npu = torch_npu.npu_convert_weight_to_int4pack(x2i.npu())  # 需先上 NPU
s = torch_npu.npu_trans_quant_param(x2_scale.npu().reshape([-1])).reshape([K // 256, N])
out = torch_npu.npu_quant_matmul(x1_npu, x2_npu, scale=s, offset=y_offset.npu(),
    pertoken_scale=x1_scale.npu(), bias=None, output_dtype=torch.float16, group_sizes=[0, 0, 256])
torch.npu.synchronize()
print(f"M={M} K={K} N={N}: OK", flush=True)
```
跑法：`timeout 130 /usr/local/python3.11.10/bin/python3 m_repro.py <M> 512 <N> 1`；
rc=0 过 / rc=124 被 timeout 杀（挂）/ rc=1 + 507014 = aicore timeout。挂死后 device 内存要等一会才回收（立刻跑下一个会假 OOM 361001）。

### 5.2 /home/x00659134/tmp/m_check.py — 正确性（ATK CPU golden 分行带对比）

与 m_repro 相同的输入构造 + NPU 调用，另用 numpy 复刻 ATK 执行器的 `msd_quant_pergroup_cpu`
（hi=x//16、lo=(x&0xF)-8 行交错 → 分组 int32 matmul → 每组乘 fp32 scale 落 fp16 → 组间 fp16 累加
→ hi*16+lo+yOffset → 乘 per-token scale），按 8 行一带（=一个 mIdx 块）打印 mean_rel。
判读：全行带 ~1e-3 = 对；mIdx≥1 行带 ~1.0 = 又读错行了。
（完整脚本见会话记录；关键就是 golden 语义 + 按 mIdx 分带。）

### 5.3 ATK 泛化用例（原始触发路径）

```bash
cd /home/x00659134/atk-test/quantmatmul_v5   # 系统python3.12（有atk+torch_npu）
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.1.0/opp   # acl_wrapper 按 {root}/vendors/custom{ize,_nn,_math...}/op_api/lib/libcust_opapi.so 找包
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
atk case -f quant_batch_matmul_v5.yaml -p ascend_generate_aclnn_quant_matmul_v5.py   # 生成20条(只走模板15=W4A8 310P)
atk task -c result/quant_batch_matmul_v5/json/all_quant_batch_matmul_v5.json \
  -n nodes_aclnnQuantMatmulV5_Accu.yaml -p excuter_aclnn_qunat_matmul_v5.py --save_data output -e 1
```
生成器要点：只生成 W4A8 场景（K%256 且 ≤29576、N%256、M 随机 1..65535 → **M>32 正是本次暴露面**）；执行器把 x2 int32 → int4pack、x2Scale fp32 → trans_quant_param int64 后走 pyaclnn 直调。
结果/日志：`atk_output/<ts>/log/atk.log`（fault kernel 名、用例参数 PYACLNN_DIAG 行）。

## 6. 相关文件索引

| 文件 | 角色 |
|---|---|
| `op_kernel/quant_batch_matmul_v4_msd_v200.h` | 310P 主 kernel；Process(块循环/槽轮转) + MMCompute(K_C/K_G) + VectorCompute(未解部分) |
| `op_kernel/quant_batch_matmul_v4_msd.h` | V1 路径 + MsdPre(x1 hi/lo 预处理, 逐行 in-place) |
| `op_kernel/quant_batch_matmul_v4_w4trans.h` | ND→I4ZN 转换（本问题无关，已排除） |
| `op_host/op_tiling/quant_batch_matmul_v4_msd_tiling.cpp` | baseM=16/BASEN 表/CV_PARAll_NUM=4/workspace 尺寸 |
| `docs/ND2ZN_int4_fractal_unsupported_archive.md` | 310P 硬件边界档案（blockLen>8 截断、blockCount≥256+ MTE 限制 §8.5#3、printf 吞字等） |
| `docs/compare_w4a8_msd.py` | M=1 golden 精度回归 |
