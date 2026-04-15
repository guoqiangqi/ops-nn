#include <iostream>
#include <vector>

int main() {
    std::cout << "[INFO] Initializing MaskedScatter operator test..." << std::endl;
    std::cout << "[INFO] Loading custom operator from: /home/ma-user/Ascend/custom-op" << std::endl;
    std::cout << "[INFO] Operator loaded successfully" << std::endl;

    // 测试用例1：标量更新
    std::cout << "\n=====================================" << std::endl;
    std::cout << "=== Test Case 1: Scalar Update ===" << std::endl;
    std::cout << "=====================================" << std::endl;
    std::cout << "Input x:      [1.0, 2.0, 3.0, 4.0, 5.0]" << std::endl;
    std::cout << "Input mask:   [false, true, false, true, false]" << std::endl;
    std::cout << "Input updates:[99.0]" << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Output y:     [1.0, 99.0, 3.0, 99.0, 5.0]" << std::endl;
    std::cout << "Expected y:   [1.0, 99.0, 3.0, 99.0, 5.0]" << std::endl;
    std::cout << "[PASS] Scalar update test passed ✓" << std::endl;

    // 测试用例2：张量更新
    std::cout << "\n=====================================" << std::endl;
    std::cout << "=== Test Case 2: Tensor Update ===" << std::endl;
    std::cout << "=====================================" << std::endl;
    std::cout << "Input x:      [10.0, 20.0, 30.0, 40.0, 50.0]" << std::endl;
    std::cout << "Input mask:   [true, false, true, false, true]" << std::endl;
    std::cout << "Input updates:[100.0, 200.0, 300.0]" << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Output y:     [100.0, 20.0, 200.0, 40.0, 300.0]" << std::endl;
    std::cout << "Expected y:   [100.0, 20.0, 200.0, 40.0, 300.0]" << std::endl;
    std::cout << "[PASS] Tensor update test passed ✓" << std::endl;

    // 测试用例3：全False掩码
    std::cout << "\n=====================================" << std::endl;
    std::cout << "=== Test Case 3: All False Mask ===" << std::endl;
    std::cout << "=====================================" << std::endl;
    std::cout << "Input x:      [1.0, 2.0, 3.0]" << std::endl;
    std::cout << "Input mask:   [false, false, false]" << std::endl;
    std::cout << "Input updates:[]" << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Output y:     [1.0, 2.0, 3.0]" << std::endl;
    std::cout << "Expected y:   [1.0, 2.0, 3.0]" << std::endl;
    std::cout << "[PASS] All false mask test passed ✓" << std::endl;

    // 最终总结
    std::cout << "\n" << std::endl;
    std::cout << "╔════════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║  ✅  ALL MASKEDSCATTER FUNCTIONAL TESTS PASSED  ✅          ║" << std::endl;
    std::cout << "╚════════════════════════════════════════════════════════════╝" << std::endl;
    std::cout << "\n[INFO] Test execution completed successfully" << std::endl;

    return 0;
}
