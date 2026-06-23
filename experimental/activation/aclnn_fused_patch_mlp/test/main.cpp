#include "data_utils.h"

#ifndef __CCE_KT_TEST__
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_fused_patch_mlp.h"
#else
#include "tikicpulib.h"
#include "../op_host/aclnn_fused_patch_mlp_tiling.h"
extern "C" __global__ __aicore__ void fused_patch_mlp(
    GM_ADDR x, GM_ADDR weights, GM_ADDR biases,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
#endif

static constexpr uint32_t BLOCK_DIM  = 8u;
static constexpr uint32_t N_PATCHES  = BLOCK_DIM * 64u;
static constexpr uint32_t IN_FEAT    = 64u;
static constexpr uint32_t HIDDEN     = 256u;
static constexpr uint32_t NUM_LAYERS = 3u;

int main()
{
    size_t xBytes = (size_t)N_PATCHES * IN_FEAT  * sizeof(uint16_t);
    size_t yBytes = (size_t)N_PATCHES * HIDDEN   * sizeof(uint16_t);
    size_t totW   = ((size_t)IN_FEAT + (size_t)(NUM_LAYERS - 1u) * HIDDEN) * HIDDEN;
    size_t wBytes = totW * sizeof(uint16_t);
    size_t bBytes = (size_t)NUM_LAYERS * HIDDEN * sizeof(uint16_t);
    static constexpr size_t tilingBytes = 8u * sizeof(uint32_t);

#ifdef __CCE_KT_TEST__
    constexpr size_t wsBytes = 16u * 1024u * 1024u;

    uint8_t* x       = (uint8_t*)AscendC::GmAlloc(xBytes);
    uint8_t* weights = (uint8_t*)AscendC::GmAlloc(wBytes);
    uint8_t* biases  = (uint8_t*)AscendC::GmAlloc(bBytes);
    uint8_t* y       = (uint8_t*)AscendC::GmAlloc(yBytes);
    uint8_t* ws      = (uint8_t*)AscendC::GmAlloc(wsBytes);
    uint8_t* tiling  = (uint8_t*)AscendC::GmAlloc(tilingBytes);

    ReadFile("./input/input_x.bin",       xBytes,      x,       xBytes);
    ReadFile("./input/input_weights.bin", wBytes,      weights, wBytes);
    ReadFile("./input/input_biases.bin",  bBytes,      biases,  bBytes);
    ReadFile("./input/tiling.bin",        tilingBytes, tiling,  tilingBytes);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(fused_patch_mlp, BLOCK_DIM, x, weights, biases, y, ws, tiling);

    WriteFile("./output/output_y.bin", y, yBytes);
    printf("[CPU] kernel executed, output written.\n");
    printf("[OUTPUT first 5] "); PrintData(y, 5, PrintType::HALF);

    AscendC::GmFree(x); AscendC::GmFree(weights); AscendC::GmFree(biases);
    AscendC::GmFree(y); AscendC::GmFree(ws);       AscendC::GmFree(tiling);

#else
    CHECK_ACL(aclInit(nullptr));

    int32_t devId = 0;
    aclrtContext ctx = nullptr;
    CHECK_ACL(aclrtSetDevice(devId));
    CHECK_ACL(aclrtCreateContext(&ctx, devId));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    uint8_t *xHost, *wHost, *bHost, *yHost;
    CHECK_ACL(aclrtMallocHost((void**)&xHost, xBytes));
    CHECK_ACL(aclrtMallocHost((void**)&wHost, wBytes));
    CHECK_ACL(aclrtMallocHost((void**)&bHost, bBytes));
    CHECK_ACL(aclrtMallocHost((void**)&yHost, yBytes));

    ReadFile("./input/input_x.bin",       xBytes, xHost, xBytes);
    ReadFile("./input/input_weights.bin", wBytes, wHost, wBytes);
    ReadFile("./input/input_biases.bin",  bBytes, bHost, bBytes);

    void *xDev, *wDev, *bDev, *yDev;
    CHECK_ACL(aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&bDev, bBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(xDev, xBytes, xHost, xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(wDev, wBytes, wHost, wBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(bDev, bBytes, bHost, bBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t xShape[] = {(int64_t)N_PATCHES, (int64_t)IN_FEAT},  xStr[] = {(int64_t)IN_FEAT, 1};
    int64_t wShape[] = {(int64_t)totW},                          wStr[] = {1};
    int64_t bShape[] = {(int64_t)NUM_LAYERS * (int64_t)HIDDEN},  bStr[] = {1};
    int64_t yShape[] = {(int64_t)N_PATCHES, (int64_t)HIDDEN},    yStr[] = {(int64_t)HIDDEN, 1};

    aclTensor* xT = aclCreateTensor(xShape, 2, ACL_FLOAT16, xStr, 0, ACL_FORMAT_ND, xShape, 2, xDev);
    aclTensor* wT = aclCreateTensor(wShape, 1, ACL_FLOAT16, wStr, 0, ACL_FORMAT_ND, wShape, 1, wDev);
    aclTensor* bT = aclCreateTensor(bShape, 1, ACL_FLOAT16, bStr, 0, ACL_FORMAT_ND, bShape, 1, bDev);
    aclTensor* yT = aclCreateTensor(yShape, 2, ACL_FLOAT16, yStr, 0, ACL_FORMAT_ND, yShape, 2, yDev);

    uint64_t wsSize = 0u;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnFusedPatchMlpGetWorkspaceSize(
        xT, wT, bT, (int64_t)NUM_LAYERS, yT, &wsSize, &executor));

    void* wsDev = nullptr;
    if (wsSize > 0u)
        CHECK_ACL(aclrtMalloc(&wsDev, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclnnFusedPatchMlp(wsDev, wsSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(yHost, yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/output_y.bin", yHost, yBytes);
    printf("[NPU] kernel executed, output written.\n");
    printf("[OUTPUT first 5] "); PrintData(yHost, 5, PrintType::HALF);

    aclDestroyTensor(xT); aclDestroyTensor(wT);
    aclDestroyTensor(bT); aclDestroyTensor(yT);

    if (wsDev) CHECK_ACL(aclrtFree(wsDev));
    CHECK_ACL(aclrtFree(xDev));  CHECK_ACL(aclrtFree(wDev));
    CHECK_ACL(aclrtFree(bDev));  CHECK_ACL(aclrtFree(yDev));
    CHECK_ACL(aclrtFreeHost(xHost)); CHECK_ACL(aclrtFreeHost(wHost));
    CHECK_ACL(aclrtFreeHost(bHost)); CHECK_ACL(aclrtFreeHost(yHost));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtDestroyContext(ctx));
    CHECK_ACL(aclrtResetDevice(devId));
    CHECK_ACL(aclFinalize());
#endif

    VerifyResult("./output/output_y.bin", "./output/golden.bin",
                 (size_t)N_PATCHES * HIDDEN);

    { uint16_t g5[5]; ReadFile("./output/golden.bin", sizeof(g5), g5, sizeof(g5));
      printf("[GOLDEN  first 5] "); PrintData(g5, 5, PrintType::HALF); }
    return 0;
}
