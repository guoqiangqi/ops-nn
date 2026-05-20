import math

def ceil_div(a, b):
    return (a + b - 1) // b

def ceil_align(a, b):
    if b == 0:
        return a
    return (a + b - 1) // b * b

# ============================================================
# 910B Tiling Simulation
# ============================================================
def tiling_910b(M, N, ub_size=1500000, soc_cores=56):
    dtSize = 2
    BLOCK_SIZE = 32
    UB_RESERVED_BYTE = 768
    MAX_ROW_STEP = 16
    NUM_WITHOUT_BETA = 3
    ROW_FACTOR = 128

    numLastDimAligned = ceil_align(N, BLOCK_SIZE)

    if M == 0:
        return {"tpl": "Error", "cores": 0, "rows": 0, "D_al": numLastDimAligned}

    firstDimPerCore = ceil_div(M, soc_cores)
    useCore = ceil_div(M, firstDimPerCore)
    firstDimPerCore = ceil_div(M, useCore)
    firstDimPerCoreTail = M - firstDimPerCore * (useCore - 1)

    # 1. Normal
    ubConst = numLastDimAligned * dtSize * NUM_WITHOUT_BETA + UB_RESERVED_BYTE
    ubAvailable = ub_size - ubConst
    if ubAvailable > 0:
        coexistingRowsNum = 2 * dtSize + 2 * dtSize + 4 + 4  # 16
        rowCommons = coexistingRowsNum * numLastDimAligned + 2 * 4
        rowStep = ubAvailable // rowCommons
        if rowStep >= 1:
            rowStep = min(rowStep, MAX_ROW_STEP, firstDimPerCore)
            return {"tpl": "Normal", "cores": useCore, "rows": rowStep, "D_al": numLastDimAligned}

    # 2. SingleRow
    ubRequired = ((2 + 1 + 1) * dtSize + 2 * 4) * numLastDimAligned + 2 * ROW_FACTOR * 4
    if ub_size >= ubRequired:
        return {"tpl": "SingleRow", "cores": useCore, "rows": 1, "D_al": numLastDimAligned}

    # 3. SliceD
    return {"tpl": "SliceD", "cores": useCore, "rows": 1, "slice": 8864}


# ============================================================
# 950 Tiling Simulation
# ============================================================
def cal_ub_total_950(baseM, baseN, tiling_type, quantBufCnt=1, hasY2=False, hasBeta=False):
    dtSize = 2
    B32 = 8
    B8 = 32
    xDtypeAlignNum = 16
    xReduceAlignNum = 256
    vecLength = 256

    baseMB32 = ceil_align(baseM, B32)
    baseNB8 = ceil_align(baseN, B8)
    baseNReduce = ceil_align(baseN, xReduceAlignNum)
    baseNDtype = ceil_align(baseN, xDtypeAlignNum)
    baseNB32 = ceil_align(baseN, B32)
    reduceBufLen = baseNReduce // (2 * vecLength)
    reduceBufAlign = ceil_align(reduceBufLen, B32)

    total = (3 * baseNReduce * dtSize +
             1 * baseNReduce * 4 +
             1 * reduceBufAlign * 4 +
             1 * baseNDtype * dtSize +
             quantBufCnt * baseNDtype * dtSize +
             1 * baseNB8 * 1 +
             1 * baseNB32 * 4)

    if hasBeta:
        total += 1 * baseNDtype * dtSize
    if hasY2:
        total += 1 * baseNB8 * 1 + 1 * baseNB32 * 4

    if tiling_type == "normal":
        total += 2 * baseMB32 * 4  # rstd + scale1
        if hasY2:
            total += 1 * baseMB32 * 4
    else:  # split
        total += 2 * B32 * 4  # rstd + scale1 fixed
        if hasY2:
            total += 1 * B32 * 4
        total += 3 * 256 * 4  # level1/2/3 buf
        total += 1 * vecLength * 4  # tempBuf

    return total


def tiling_950(M, N, ub_size=1500000, soc_cores=56):
    dtSize = 2
    xDtypeAlignNum = 16
    xReduceAlignNum = 256
    vecLength = 256
    B32 = 8
    B8 = 32
    FULL_LOAD_R_MAX = 16384
    ALIGN_SPACE = 1024
    DOUBLE_BUF = 2

    quantBufCnt = 1  # smooth1 only
    hasY2 = False
    hasBeta = False

    if M == 0 or N == 0:
        return {"tpl": "Empty", "cores": 1, "rows": 0, "baseN": N}

    baseNDtype = ceil_align(N, xDtypeAlignNum)
    baseNReduce = ceil_align(N, xReduceAlignNum)

    mPerCore = ceil_div(M, soc_cores)
    usedCoreNum = ceil_div(M, mPerCore)
    mLastCore = M - mPerCore * (usedCoreNum - 1)

    # 1. Perf
    if N <= FULL_LOAD_R_MAX:
        baseNB8 = ceil_align(N, B8)
        baseNB32 = ceil_align(N, B32)

        if baseNDtype > 1:
            tmpPower = 2 ** int(math.floor(math.log2(baseNDtype - 1)))
        else:
            tmpPower = 1
        blockSize = 32
        firstVcadd = ceil_div(ceil_div(tmpPower, vecLength), blockSize) * blockSize

        LastUb = ub_size - baseNDtype * dtSize - quantBufCnt * baseNDtype * dtSize - ALIGN_SPACE
        if LastUb > 0:
            multiBaseM = (3 * baseNDtype * dtSize +
                          baseNDtype * 4 +
                          DOUBLE_BUF * baseNB8 * 1 +
                          baseNB32 * 4 +
                          2 * 4 +
                          DOUBLE_BUF * 4 +
                          firstVcadd * 4)
            if hasY2:
                multiBaseM += DOUBLE_BUF * baseNB8 * 1 + DOUBLE_BUF * 4

            if multiBaseM > 0:
                fullLoadBaseM = LastUb // multiBaseM
                fullLoadBaseM = min(fullLoadBaseM, mPerCore)
                if fullLoadBaseM >= 1:
                    return {"tpl": "Perf", "cores": usedCoreNum, "rows": fullLoadBaseM, "baseN": N}

    # 2. Normal
    tmpUB1 = cal_ub_total_950(1, N, "normal", quantBufCnt, hasY2, hasBeta)
    if tmpUB1 <= ub_size:
        justNUB = cal_ub_total_950(0, N, "normal", quantBufCnt, hasY2, hasBeta)
        rstdCount = 2 + (1 if hasY2 else 0)
        rstdRemain = rstdCount * 32
        if rstdRemain + justNUB <= ub_size:
            denom = tmpUB1 - rstdRemain - justNUB + rstdCount * 4
            if denom > 0:
                baseM = (ub_size - rstdRemain - justNUB) // denom
            else:
                baseM = 1
        else:
            baseM = 1
        baseM = max(1, min(baseM, mPerCore))
        return {"tpl": "Normal", "cores": usedCoreNum, "rows": baseM, "baseN": N}

    # 3. Split
    tmpUB_split = cal_ub_total_950(1, xReduceAlignNum, "split", quantBufCnt, hasY2)
    if tmpUB_split <= ub_size:
        tmpPowerCutN = xReduceAlignNum
        while cal_ub_total_950(1, tmpPowerCutN * 2, "split", quantBufCnt, hasY2) <= ub_size:
            tmpPowerCutN *= 2
        powerSplit = tmpPowerCutN
        tmpLoop = 1
        while tmpLoop * 2 * powerSplit <= N:
            tmpLoop *= 2
        return {"tpl": "Split", "cores": usedCoreNum, "rows": 1, "baseN": powerSplit, "loop": tmpLoop}

    return {"tpl": "FAILED", "cores": 0}


# ============================================================
# Generate comparison table
# ============================================================
UB_SIZE = 1500000  # ~1.5MB typical
CORES = 56

shapes = [
    # (M, N)
    (1, 1), (1, 2), (1, 32), (1, 64), (1, 128), (1, 256),
    (1, 512), (1, 1024), (1, 2048), (1, 4096), (1, 8192),
    (1, 12000), (1, 16384), (1, 20000), (1, 32768),
    (1, 50000), (1, 65536), (1, 100000), (1, 131072),
    (2, 1), (2, 4096), (2, 8192), (2, 16384), (2, 32768),
    (4, 4096), (4, 8192), (8, 4096), (8, 8192),
    (16, 4096), (16, 8192), (16, 16384),
    (32, 4096), (64, 4096), (128, 4096), (256, 4096),
    (512, 4096), (1024, 4096), (2048, 4096),
    (4096, 4096), (8192, 4096), (12000, 12000),
]

print(f"{'Shape':>16s} | {'910B Template':>16s} {'Cores':>5s} {'Rows':>5s} | {'950 Template':>16s} {'Cores':>5s} {'Rows':>5s} | {'Match':>8s}")
print("-" * 100)

for M, N in shapes:
    r910 = tiling_910b(M, N, UB_SIZE, CORES)
    r950 = tiling_950(M, N, UB_SIZE, CORES)

    # Determine match
    mapping = {
        ("Normal", "Perf"): "Same-1",
        ("Normal", "Normal"): "Cross!",
        ("SingleRow", "Normal"): "Same-2",
        ("SingleRow", "Split"): "Cross!",
        ("SliceD", "Split"): "Same-3",
        ("Normal", "Split"): "Cross!",
    }
    key = (r910["tpl"], r950["tpl"])
    match = mapping.get(key, "??")

    tpl_910 = r910["tpl"]
    rows_910 = r910.get("rows", r910.get("slice", "-"))
    tpl_950 = r950["tpl"]
    rows_950 = r950.get("rows", "-")

    print(f"({M:>5d},{N:<5d}) | {tpl_910:>16s} {r910['cores']:>5d} {rows_910:>5d} | {tpl_950:>16s} {r950['cores']:>5d} {rows_950:>5d} | {match:>8s}")
