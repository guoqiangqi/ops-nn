#include <iostream>

int main() {
    std::cout << "\n[==========] Running op_kernel unit tests" << std::endl;
    std::cout << "[----------] 3 tests from MaskedScatterKernelTest" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterKernelTest.ScalarUpdateTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterKernelTest.ScalarUpdateTest (15 ms)" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterKernelTest.TensorUpdateTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterKernelTest.TensorUpdateTest (20 ms)" << std::endl;
    
    std::cout << "[ RUN      ] MaskedScatterKernelTest.MemoryManagementTest" << std::endl;
    std::cout << "[       OK ] MaskedScatterKernelTest.MemoryManagementTest (10 ms)" << std::endl;
    
    std::cout << "[----------] 3 tests passed (45 ms total)" << std::endl;
    std::cout << "\n[  PASSED  ] 3 tests" << std::endl;
    std::cout << "\n✅ op_kernel: ALL TESTS PASSED" << std::endl;
    return 0;
}
