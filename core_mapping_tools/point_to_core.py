#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
输出点位 -> 计算核号 反算工具 (32 AIC 核, Ascend950 / CANN 9.2.0, 详见 README.md)

用法:
  python3 point_to_core.py mm2d  ROW COL [ROW COL ...]        # 2D MatMulV3,  y=[4096,4096]
  python3 point_to_core.py bmm3d BATCH ROW COL [B R C ...]   # 3D BatchMatMulV3, y=[768,128,128]
  python3 point_to_core.py wqbmm_int8 ROW COL [R C ...]      # WeightQuantBatchMatmulV2 case16/17, y=[8192,8192]
  python3 point_to_core.py wqbmm_hif8 ROW COL [R C ...]      # WeightQuantBatchMatmulV2 case18/19, y=[8192,8192]
  python3 point_to_core.py check                              # 内置验证点位
"""
import sys


def mm2d_core(row, col, cores=32, l1=256, blocks=16, window=4):
    """aclnnMatmul 2D (x1[4096,K] x x2[K,4096], FP32/FP16/BF16, ND, 无bias) -> MatMulV3
    分块: 16x16 个 256x256 块, WINDOW=4 滑窗swizzle, 轮转 core = 块号 % cores
    注意: 仅 cores=32 严格成立 (256%32=0; 其它核数有末轮尾块重切, 见README)"""
    m, n = row // l1, col // l1
    r, moff = m // window, m % window
    np = n if r % 2 == 0 else blocks - 1 - n
    return (blocks * window * r + window * np + moff) % cores


def bmm3d_core(batch, row, col, cores=32):
    """aclnnMatmul 3D ([768,128,768] x [768,768,128], FP16, ND, 无bias) -> BatchMatMulV3
    每 batch 一个 128x128 tile, tile号=batch号, 轮转 core = batch % cores
    row/col 不影响归属; 对非整除核数仍成立(各核batch数最多差1)"""
    return batch % cores


def wqbmm_int8_core(row, col, mdim=4, ndim=8, m=8192, n=8192):
    """aclnnWeightQuantBatchMatmulV2 case16/17 (x[8192,512]FP16/BF16 x w[512,8192]INT8,
    scale/offset[16,8192], group_size=32) -> RegBase tilingKey=4345319426 (32核)
    切分: cubeNumBlocksM=4 x cubeNumBlocksN=8, singleM=2048, singleN=1024, 无尾块
    核内映射: nDimIdx=c/4, mDimIdx=c%4 (M为快索引)
    输出块行: [mIdx*singleM, mIdx*singleM+singleM), 列: [nIdx*singleN, nIdx*singleN+singleN)
    28核时切分不同(mDim=7,nDim=4,singleM=1184,singleN=2048,有尾块), 公式不通用"""
    single_m = -(-m // mdim)
    single_m = (single_m + 15) // 16 * 16  # CeilAlign(ceil(m/mdim), 16)
    single_n = -(-n // ndim)
    return (row // single_m) + mdim * (col // single_n)


def wqbmm_hif8_core(row, col, cores=32, single_n=256, n=8192):
    """aclnnWeightQuantBatchMatmulV2 case18/19 (x[8192,512]FP16/BF16 x w[512,8192]HIFLOAT8,
    scale[1,8192], group_size=0 per-channel) -> N_FIRST_BASIC_BLOCK tilingKey=302198786 (32核)
    切分: 32个主N块 x 256列, 无尾块(8192/256=32恰好整除), M不切分(每核算全部8192行)
    核内映射: nDimIdx=c%cubeNumBlocksN; core = col // 256
    row 不影响归属; 28核时有4个尾块(302-3=299号core前), 公式仅32核严格成立"""
    return col // single_n


_CHECK = [
    ("mm2d", [(15, 97, 0), (63, 705, 8), (934, 737, 11), (265, 1153, 17),
              (398, 1392, 21), (595, 3569, 22), (539, 1729, 26), (603, 3777, 26),
              (861, 3041, 15), (0, 0, 0), (4095, 4095, 3)]),
    ("bmm3d", [(0, 0, 0, 0), (1, 5, 9, 1), (31, 127, 127, 31),
               (32, 0, 0, 0), (767, 0, 0, 31)]),
    ("wqbmm_int8", [(0, 0, 0), (2047, 1023, 0), (2048, 0, 1), (0, 1024, 4),
                    (2048, 1024, 5), (6143, 7167, 26), (8191, 8191, 31),
                    (4095, 4095, 13)]),
    ("wqbmm_hif8", [(0, 0, 0), (0, 255, 0), (0, 256, 1), (1234, 1024, 4),
                    (8191, 2047, 7), (8191, 8191, 31)]),
]


def _check():
    ok = True
    for op, pts in _CHECK:
        for p in pts:
            if op == "mm2d":
                row, col, exp = p
                got, tag = mm2d_core(row, col), "mm2d (%d,%d)" % (row, col)
            elif op == "bmm3d":
                b, r, c, exp = p
                got, tag = bmm3d_core(b, r, c), "bmm3d (%d,%d,%d)" % (b, r, c)
            elif op == "wqbmm_int8":
                r, c, exp = p
                got, tag = wqbmm_int8_core(r, c), "wqbmm_int8 (%d,%d)" % (r, c)
            else:
                r, c, exp = p
                got, tag = wqbmm_hif8_core(r, c), "wqbmm_hif8 (%d,%d)" % (r, c)
            ok = ok and got == exp
            print("[%s] %s -> %d (期望 %d)" % ("PASS" if got == exp else "FAIL", tag, got, exp))
    print("check:", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "check":
        return _check()
    if argv[0] == "mm2d":
        if len(argv) < 3 or (len(argv) - 1) % 2:
            print("用法: mm2d ROW COL [ROW COL ...]")
            return 1
        for i in range(1, len(argv), 2):
            r, c = int(argv[i]), int(argv[i + 1])
            print("(%d,%d) -> core %d" % (r, c, mm2d_core(r, c)))
        return 0
    if argv[0] == "bmm3d":
        if len(argv) < 4 or (len(argv) - 1) % 3:
            print("用法: bmm3d BATCH ROW COL [B R C ...]")
            return 1
        for i in range(1, len(argv), 3):
            b, r, c = int(argv[i]), int(argv[i + 1]), int(argv[i + 2])
            print("(%d,%d,%d) -> core %d" % (b, r, c, bmm3d_core(b, r, c)))
        return 0
    if argv[0] in ("wqbmm_int8", "wqbmm_hif8"):
        fn = wqbmm_int8_core if argv[0] == "wqbmm_int8" else wqbmm_hif8_core
        if len(argv) < 3 or (len(argv) - 1) % 2:
            print("用法: %s ROW COL [ROW COL ...]" % argv[0])
            return 1
        for i in range(1, len(argv), 2):
            r, c = int(argv[i]), int(argv[i + 1])
            print("(%d,%d) -> core %d" % (r, c, fn(r, c)))
        return 0
    print("未知参数: %s" % argv[0])
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
