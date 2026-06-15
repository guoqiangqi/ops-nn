# ApplyFtrl perf re-test evidence (msprof op, warm-up=10, launch-count=10/20, freq=1800MHz, ASCEND_RT_VISIBLE_DEVICES=1)

## Repeated N=1024 (5x, launch-count=20):
fp32: before(32c) mean=5.220  after(2c) mean=3.512   (-32.7%)
fp16: before(32c) mean=5.300  after(2c) mean=3.592   (-32.2%)
bf16: before(32c) mean=5.664  after(2c) mean=3.860   (-31.9%)
baseline fp32 1024 (bd=1) 5x mean=4.884 (min 4.06 max 5.40)
baseline fp16 1024 (bd=1) 5x mean=4.676 (min 4.30 max 5.28)

## Repeated no-regression (3x): block dim identical (40c) before vs after
fp32 131072: before mean=8.000  after mean=7.613
fp32 1048576: before mean=21.240 after mean=21.253

## PipeUtilization N=1024 fp32 (mechanism):
before 32c: per-core SCALAR-bound (scalar_ratio 0.91-0.94, vec_ratio 0.16), aiv_time imbalanced 2.64/3.69/3.90us, mte2_bw~2.1 GB/s
after  2c : balanced aiv_time 2.98us, scalar_ratio 0.84, mte2_bw 18.1-18.9 GB/s
