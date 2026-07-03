### Session 环境快照

- 写入时间: 2026-07-02 20:34:30
- 缓存日期: 2026-07-02
- 芯片型号: Ascend950DT (NPU Name: 9582, Chip Name: Ascend950DT, PCI Device ID: 0xD80A)
- 芯片代号: A5
- 编程模型: A5 Regbase
- 驱动库路径: /usr/local/Ascend/driver/lib64/driver
- LD_LIBRARY_PATH 状态: OK
- LD_LIBRARY_PATH 设置提示: 无需设置（已在父 shell 中配置）
- ASCEND_TOOLKIT_HOME: /home/p00940163/Ascend/cann-9.1.0
- ASCEND_HOME_PATH: /home/p00940163/Ascend/cann-9.1.0
- ASCEND_OPP_PATH: /home/p00940163/Ascend/cann-9.1.0/opp
- UB 大小: 253952 (248KB)
- 核数: 32 (cube_core_cnt=32, vector_core_cnt=64, AIC-C-310 拆分核架构)
- 带宽: 132.0 GB/s per CubeCore (ddr_rate_cube=80 B/cycle × 1650MHz / 1000); 66.0 GB/s per VectorCore (ddr_rate_vector=40)
- 对齐要求: 32 bytes (base alignment)

### 扩展硬件参数（供 Stage 4/5 参考）

- npu_arch: 3510 (Regbase 新架构)
- cube_freq: 1650 MHz
- vector_unit.vec_calc_size_bytes: 128 (64 FP16 elems / instruction)
- cube_unit: 16x16x16
- L0a/L0b/L0c: 64KB / 64KB / 256KB
- L1: 512KB
- L2: 128MB (134217728 bytes)
- GM (HBM): 96GB (103079215104 bytes)
- peak_vector_tflops_per_core: 0.2112 (FP16, FMA)
- peak_cube_tflops_per_core: 13.5168 (FP16)
- max_tile_fp16_double_buf: 21152 elements (双缓冲·3级流水·32B对齐)
- features: support_bf16=true, support_inf_nan=true, support_fixpipe=true, sparsity=false
- ubbank_num: 16, ubbank_group_num: 8 (与 910B 的 64/16 不同)

### check_env.sh 结果

```json
{"pass": true, "missing": [], "details": "环境检查通过"}
```

### Python 环境

- Python: 3.10.17
- torch_npu: NOT INSTALLED (非关键项)
