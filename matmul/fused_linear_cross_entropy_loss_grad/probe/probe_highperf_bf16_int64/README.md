# probe_highperf_bf16_int64 — 模板穿刺工程（迭代一 / 穿刺2）

- **TilingKey**：`TilingKey(mode=highPerf, dtype=bf16, idx=int64)`（DESIGN §3.2 键值 = 2）
- **穿刺目标**（PLAN.md 迭代一）：bf16 全链（Matmul 模板实例化 / FP32 累加 / 输出单次舍入）可复用或形成风险结论
- **验证范围**：正常 shape + BT=1 单 token；高性能模式 softmaxOptional 直通 → 更新链 → U 物化(bf16) → dgrad=U·weight、wgrad=U^T·input 双 GEMM（bf16 操作数、FP32 累加）
- **Memory Strategy**：U 物化 GM workspace（bf16）+ UB 单缓冲

## 工程结构（Kernel 直调独立工程，不污染主线）

```
probe_highperf_bf16_int64/
├── CMakeLists.txt          # ASC 直调构建（--npu-arch=dav-3510）
├── run.sh                   # 编译 → 逐 case 生成/golden/运行/验证
├── op_kernel/
│   ├── probe_tiling.h       # plain struct tiling（int32-only，含 2×TCubeTiling 消费引用）
│   └── probe_kernel.asc     # vector 更新链 kernel + cube 双 GEMM kernel
├── op_host/
│   ├── probe_main.asc       # host 直调入口（tiling 生成 + 双 kernel 发射 + IO）
│   └── data_utils.h         # 文件读写工具
└── scripts/
    ├── gen_data.py          # 输入生成（bf16 位模式 / LSB-first 位图 / int64 索引）
    ├── golden.py            # CPU golden（FP64，spec formula 高性能模式口径）
    └── verify_result.py     # bf16 混合容差验证（2^-6 / ratio 0.99 / max_abs 1.0）
```

## 测试用例

| case | BT | V | H | 说明 |
| --- | --- | --- | --- | --- |
| normal | 64 | 512 | 256 | 正常 shape（GEMM 友好；dgrad 4 块 + wgrad 8 块多核切分） |
| l0 | 8 | 128 | 4 | 主线 L0 基础 shape（wgrad K=8 小 K、dgrad/wgrad N=4 小 N 尾块） |
| bt1 | 1 | 128 | 4 | BT=1 单 token（wgrad K=1 极端小 K） |

## 与主线的结构差异（穿刺范围决策）

- **两 kernel 同 stream 顺序发射**（vector → cube），段间依赖由 stream 保序承载；主线为单 kernel MIX 三段编排 + 段间全核同步（P-3 归属 A1-Main 主线验证，不在本穿刺范围）。
- **小 BT 的 K 维越界读**由零填充缓冲承接：U/input 按 `paddedBt = alignUp(bt,128)` 行分配，host `aclrtMemset` 清零；填充行全 0 → 数学等价（零贡献）。
- 小 M/N（BT<16、H=4）通过 `SetTail` 处理；GEMM 非对齐维（K=8/K=1、N=4）支持面为穿刺观察点（对应 DESIGN §3.5「3510 KFC 非对齐支持面并入 P-1」）。

## 运行（A5 容器 w30038782 内）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh                # 全 case：normal l0 bt1
CASES="bt1" bash run.sh    # 单 case
```

精度标准（两输出均须通过）：`|actual−golden| ≤ 2^-6 + 2^-6·|golden|`，matched_ratio ≥ 0.99，max_abs_error ≤ 1.0。
