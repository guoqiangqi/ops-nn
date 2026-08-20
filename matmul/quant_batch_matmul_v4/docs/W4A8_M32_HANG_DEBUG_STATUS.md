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

## 3.2 已解决（2026-08-21 凌晨，本侧第二会话，私有环境隔离调试）

> 详见同目录 `W4A8_FIX_TRACE.md`（完整轮次记录）。修复代码：`op_kernel/quant_batch_matmul_v4_msd_v200.h`，
> patch 见 `docs/W4A8_M33_HANG_FIX.patch`。

**关键勘误（影响此前所有边界分析）**: 本文档 §1 的 tiling 复算公式用 `baseMNum=⌈M/16⌉`，
但代码（msd_tiling.cpp L461/L205-206）实际用 `inputParams_.mSize = M*2` → `baseMNum=⌈2M/16⌉`。
§1 表格中所有 bdM/bdN/baseN/curCount 列均按错误公式计算（例: M=64/N=512 实际 baseN=512/bdN=1/curCount=8，
非表中所记 baseN=256/bdN=2/curCount=16；M=17/N=1024 实际 bdN=2/curCount=6）。

**按代码真实公式重算后，挂死规律极简（19/19 数据点吻合）**:

> **PASS ⟺ curCount ≤ coreNum(8)（每核至多 1 个 block）；HANG ⟺ curCount > 8（有核跑到第 2 块 cc≥1）**

"bdN=2 恰 2 整轮才过"是错误公式的产物；v200.h L925 注释所称"entry guards 由 M≤32 multi-block
shapes 验证过"亦不成立——按正确公式 M≤32 不存在 multi-block 形状，cc≥1 从未被任何历史用例覆盖。

**根因 1（挂死）**: K_G 路径 MMCompute 入口（cc≥1）`WaitFlag<M_MTE1>(E0)` / `WaitFlag<V_M>(E0)`
在全 K_G 路径无任何 Set（K_C 有自 arm，K_G 没有）→ 第二块入口死等。
**修复**: Process 尾部条件性 arm——仅 K_G、仅当本核还有下一 block（`curBlock+coreNum < curCount`）时
`SetFlag<M_MTE1>(E0)+SetFlag<V_M>(E0)`。最后一块不 arm → 无跨 launch 毒化（G2 安全，已 4 次连续调用验证）。

**根因 2（挂死修复后暴露的既有正确性 bug，与 archive §8.4 2026-08-15 "M=2 tensor(False) 既有 M>1 局限"同源）**:
多 token 尾块（最后一个 mIdx 的 tokens∈[2,7]，即 curSingleM∈[4,14]）整带 100% 垃圾（inf/大数）；
1-token 尾（m=2）与满块（m=16）正确。Mmad m 参数非根因（m=16 实测无效，已排除）。
嫌疑收敛于 x1 GM→L1 拷贝 blockCount∈[3,15]（MTE 边界，与 §3.7 blockLen>8 截断同族）或 VC 多 token 批量路径。
**修复（打包，未单独二分）**: 尾块 x1 拷贝改逐行（恒 blockCount=1）+ VC 尾块逐 token（curVecBaseM=1），
均换用已验证原语，满块路径逐位不变。副作用: compare M=2 由 tensor(False) 变 tensor(True)。

**最终验证（私有环境，dev0，全部通过）**:
- 挂死扫描 M∈{33,48,64,65,211} K=512 N=1024 全 rc=0；回归 M=17/32/64:512/33:512 全过
- golden: M=17 全带 0.0017；M=211 全 27 行带 0.0015-0.0018（含尾带）；M=18/19/20/21/34/42/96/160 全对
- compare_w4a8_msd.py: M=1 与 M=2 均 tensor(True)

**私有环境 recipe（与对方 docker 隔离）**:
```bash
cd /home/x00659134-benchmark/mindIEQ/ops-nn
bash build.sh --pkg --vendor_name=custom --soc=ascend310p --ops=quant_batch_matmul_v4 -j16
bash build_out/cann-ops-nn-custom_linux-aarch64.run --install-path=/home/x00659134-benchmark/private_opp --quiet
# 运行 env（注意: ASCEND_CUSTOM_OPP_PATH 指向 vendor 目录本身，不是 opp 根！指错会误路由内置 aclnn 报 561103 TransData）
export ASCEND_CUSTOM_OPP_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn
export LD_LIBRARY_PATH=/home/x00659134-benchmark/private_opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
```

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
