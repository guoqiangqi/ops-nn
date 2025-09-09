#include <gtest/gtest.h>
#include <iostream>
#include "platform/platform_info.h"
//#include "op_api_ut_common/inner/c_shell.h"
//#include "op_api_ut_common/inner/c_py.h"
//#include "op_api_ut_common/inner/file_io.h"
//#include "op_api_ut_common/inner/rts_interface.h"
//#include "op_api_ut_common/op_tiling_dll.h"
//#include "op_api_ut_common/opp_dll.h"
//#include "ut_stub.h"
//#include "platform_wrapper.h"
//#include "platform_mock.h"

using namespace std;

// extern "C" int gNnopbaseInit;
// extern "C" int NnopbaseInit();

//static void set_env() {
//  setenv("PYTHONMALLOC", "malloc", 1);
//  setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
//  string ascend_opp_path = string(ASCEND_PATH) + "/opp";
//  setenv("ASCEND_OPP_PATH", ascend_opp_path.c_str(), 1);
//}

//namespace op {
//struct MockPlatformInfoDeleter {
//    void operator()(MockPlatformInfo* ptr) {
//        // 手动调用 MockPlatformInfo 的析构函数
//        // 但不释放内存（因为基类析构函数非虚）
//        ptr->~MockPlatformInfo();
//        // 现在可以安全释放内存
//        ::operator delete(ptr);
//    }
//};
//using MockPlatformInfoPtr = std::unique_ptr<MockPlatformInfo, MockPlatformInfoDeleter>;
//MockPlatformInfoPtr CreateMockPlatformInfo() {
//    void* memory = ::operator new(sizeof(MockPlatformInfo));
//    MockPlatformInfo* ptr = new (memory) MockPlatformInfo();
//    return MockPlatformInfoPtr(ptr);
//}
//}

class OpApiUtEnvironment : public testing::Environment {
  public:
    OpApiUtEnvironment() {
        std::cout << "OpApiUtEnvironment new" << std::endl;
    }
    ~OpApiUtEnvironment() {
        std::cout << "OpApiUtEnvironment delete" << std::endl;
    }
    virtual void SetUp() {
        cout << "Global Environment SetpUp." << endl;
        if (fe::PlatformInfoManager::Instance().InitializePlatformInfo() != 0) {
            return ;
        }

        if (fe::PlatformInfoManager::GeInstance().InitializePlatformInfo() != 0) {
            return ;
        }

        if (fe::PlatformInfoManager::Instance().InitRuntimePlatformInfos("Ascend910B1") != 0) {
            return ;
        }
        if (fe::PlatformInfoManager::GeInstance().InitRuntimePlatformInfos("Ascend910B1") != 0) {
            return ;
        }
    }

    virtual void TearDown() {
      cout << "Global Environment TearDown" << endl;
    }
};

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc,argv);
  testing::AddGlobalTestEnvironment(new OpApiUtEnvironment());

  return RUN_ALL_TESTS();
}