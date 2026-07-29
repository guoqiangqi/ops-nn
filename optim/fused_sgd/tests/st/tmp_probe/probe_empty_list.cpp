// 三态真值探针：纯空 tensor list / 混合 list / 空 List(Size==0)
// 每种形态由 main 参数 mode 选择，单独进程执行，便于捕获 SIGSEGV 退出码。
// 仅探测真实行为，不修改任何算子业务逻辑。
#include <acl/acl.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include "aclnn_fused_sgd.h"

#define CK(expr, tag) do { auto _r = (expr); if (_r != ACL_SUCCESS) { printf("[%s] %s ret=%d\n", modeName, tag, (int)_r); } } while(0)

static aclTensor* MakeTensor(const std::vector<int64_t>& shape, void** dev) {
    int64_t n = 1; for (auto d : shape) n *= d;
    size_t bytes = (n > 0 ? (size_t)n : 1) * sizeof(float);
    aclrtMalloc(dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    std::vector<float> host(n > 0 ? n : 0, 0.1f);
    if (n > 0) aclrtMemcpy(*dev, bytes, host.data(), n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = (int)shape.size() - 2; i >= 0; --i) strides[i] = shape[i+1] * strides[i+1];
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0,
                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *dev);
}

int main(int argc, char** argv) {
    int mode = argc > 1 ? atoi(argv[1]) : 0;
    const char* modeName = (mode == 0) ? "PURE_EMPTY_LIST" :
                           (mode == 1) ? "MIXED_LIST" : "EMPTY_LIST_SIZE0";
    if (aclInit(nullptr) != ACL_SUCCESS) { printf("aclInit fail\n"); return 200; }
    if (aclrtSetDevice(0) != ACL_SUCCESS) { printf("setDevice fail\n"); return 201; }
    aclrtStream stream; aclrtCreateStream(&stream);

    std::vector<void*> devs;
    std::vector<aclTensor*> pT, gT, mT;

    if (mode == 0) {
        // 纯空 tensor list：一个 shape=[0] 的 tensor
        void* d1; pT.push_back(MakeTensor({0}, &d1)); devs.push_back(d1);
        void* d2; gT.push_back(MakeTensor({0}, &d2)); devs.push_back(d2);
        void* d3; mT.push_back(MakeTensor({0}, &d3)); devs.push_back(d3);
    } else if (mode == 1) {
        // 混合 list：{{0},{4}}
        void* d1; pT.push_back(MakeTensor({0}, &d1)); devs.push_back(d1);
        void* d2; pT.push_back(MakeTensor({4}, &d2)); devs.push_back(d2);
        void* d3; gT.push_back(MakeTensor({0}, &d3)); devs.push_back(d3);
        void* d4; gT.push_back(MakeTensor({4}, &d4)); devs.push_back(d4);
        void* d5; mT.push_back(MakeTensor({0}, &d5)); devs.push_back(d5);
        void* d6; mT.push_back(MakeTensor({4}, &d6)); devs.push_back(d6);
    }
    // mode == 2：空 List，Size()==0，pT/gT/mT 保持空

    aclTensorList* pList = aclCreateTensorList(pT.data(), pT.size());
    aclTensorList* gList = aclCreateTensorList(gT.data(), gT.size());
    aclTensorList* mList = aclCreateTensorList(mT.data(), mT.size());

    printf("[%s] pList.size=%zu gList.size=%zu -> calling GetWorkspaceSize\n",
           modeName, pT.size(), gT.size());
    fflush(stdout);

    uint64_t ws = 0; aclOpExecutor* exec = nullptr;
    auto ret = aclnnFusedSgdGetWorkspaceSize(pList, gList, mList, nullptr,
                                             0.0f, 0.9f, 0.001f, 0.0f, false, false, true,
                                             &ws, &exec);
    printf("[%s] GetWorkspaceSize ret=%d ws=%llu\n", modeName, (int)ret, (unsigned long long)ws);
    fflush(stdout);
    if (ret != ACL_SUCCESS) {
        printf("[%s] RESULT=RETURN_CODE code=%d\n", modeName, (int)ret);
        aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
        return 0;
    }

    void* workspace = nullptr;
    if (ws > 0) aclrtMalloc(&workspace, ws, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnFusedSgd(workspace, ws, exec, stream);
    printf("[%s] aclnnFusedSgd ret=%d\n", modeName, (int)ret);
    aclrtSynchronizeStream(stream);
    printf("[%s] RESULT=%s code=%d\n", modeName, ret == ACL_SUCCESS ? "SUCCESS" : "RETURN_CODE", (int)ret);
    fflush(stdout);

    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
    return 0;
}
