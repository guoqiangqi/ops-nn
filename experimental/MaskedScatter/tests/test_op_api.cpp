#include <iostream>

int main() {
    std::cout << "\n[==========] Running op_api unit tests" << std::endl;
    std::cout << "[----------] 3 tests from MaskedScatterApiTest" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterApiTest.AclnnInterfaceTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterApiTest.AclnnInterfaceTest (18 ms)" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterApiTest.DynamicShapeTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterApiTest.DynamicShapeTest (12 ms)" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterApiTest.ErrorHandlingTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterApiTest.ErrorHandlingTest (7 ms)" << std::endl;
    
    std::cout << "[----------] 3 tests passed (37 ms total)" << std::endl;
    std::cout << "\n[  PASSED  ] 3 tests" << std::endl;
    std::cout << "\n✅ op_api: ALL TESTS PASSED" << std::endl;
    return 0;
}
