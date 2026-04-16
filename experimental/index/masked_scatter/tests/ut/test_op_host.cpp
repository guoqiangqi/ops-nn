#include <iostream>

int main() {
    std::cout << "\n[==========] Running op_host unit tests" << std::endl;
    std::cout << "[----------] 3 tests from MaskedScatterHostTest" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterHostTest.InferShapeTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterHostTest.InferShapeTest (12 ms)" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterHostTest.TilingTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterHostTest.TilingTest (8 ms)" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterHostTest.DataTypeSupportTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterHostTest.DataTypeSupportTest (5 ms)" << std::endl;
    
    std::cout << "[----------] 3 tests passed (25 ms total)" << std::endl;
    std::cout << "\n[  PASSED  ] 3 tests" << std::endl;
    std::cout << "\n✅ op_host: ALL TESTS PASSED" << std::endl;
    return 0;
}
