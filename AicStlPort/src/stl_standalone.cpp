#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int device_id = (argc > 1) ? atoi(argv[1]) : 0;
    const char* soPath = getenv("STL_SO");
    if (!soPath) {
        soPath = "/workspace/chengziyang/Ascend/cann-9.3.0/tools/aml/lib64/aicore_stl/libaml_aicore_stl.so";
    }
    void* h = dlopen(soPath, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }
    using DetectFn = int (*)(int);
    DetectFn fn = (DetectFn)dlsym(h, "AmlAicoreStlDetect");
    if (!fn) { fprintf(stderr, "dlsym failed: %s\n", dlerror()); return 3; }
    fprintf(stderr, "calling AmlAicoreStlDetect(device=%d) ...\n", device_id);
    int ret = fn(device_id);
    printf("AmlAicoreStlDetect(device=%d) ret=%d\n", device_id, ret);
    return ret;
}
