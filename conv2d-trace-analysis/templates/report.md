# 分析报告模板

阶段 6 输出时使用本模板，按流水分节填写 OK/不匹配。

```
========================================
Conv2D 流水图分析报告
场景: fullload_l1_ml0_k / 未适配
Case: <idx>  Core: <blockIdx>
========================================

[TILING 摘要]
  ...

[指令条数校验 — MTE2]
  MTE2_NZ_PARA: 1    DN2NZ: 1    NDDMA_W/B/S: 1/1/1

[指令条数校验 — MTE1]
  FMATRIX: 1    L3D_RPT: numMChunks    L12BT: 1
  LOAD3D: kL0Iters×numMChunks    LOAD2D: kL0Iters×numMChunks

[指令条数校验 — MAD / Fixp]
  MMAD: kL0Iters×numMChunks    FIX: numMChunks

[参数校验 — MTE2]
  MTE2_NZ_PARA: dn_num loop2/3/4_dst_stride    [OK/不匹配]
  DN2NZ: n d loop1_src loop4_src                [OK/不匹配]
  NDDMA: weight/bias/scale XD 与 L1 布局        [OK/不匹配]

[参数校验 — MTE1]
  FMATRIX / L3D_RPT / LOAD3D / LOAD2D / L12BT   [OK/不匹配]

[参数校验 — MAD]
  MMAD: m k n cmatrixSource unitflag            [OK/不匹配]

[参数校验 — Fixp]
  LOOP3_PARA / FIX                              [OK/不匹配]

[时序校验 — Fixp]
  FIX[i] ts vs chunk i 末次 MMAD ts             [OK/不匹配]

[怀疑点列表]
  ...

[结论]
  ...
```
