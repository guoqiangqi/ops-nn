# ops-nn Agent Guide

This guide helps AI agents work effectively in the ops-nn repository.

## Build Commands

### Building the Project
```bash
# Build all components (ophost, opapi, opgraph)
bash build.sh

# Build specific component
bash build.sh --ophost    # Build ophost library
bash build.sh --opapi     # Build opapi library
bash build.sh --opgraph    # Build opgraph library
bash build.sh --opkernel  # Build kernel binary
bash build.sh --pkg        # Build package
```

### Running Tests
```bash
# Build and run all unit tests
bash build.sh -u

# Build and run specific test category
bash build.sh --ophost -u      # Run ophost tests
bash build.sh --opgraph -u      # Run opgraph tests
bash build.sh --opapi -u        # Run opapi tests
bash build.sh --opkernel -u     # Run kernel tests

# Build tests without executing
bash build.sh -u --noexec

# Enable verbose output
bash build.sh -v -u

# Specify build type (Debug/Release)
bash build.sh --build-type=Debug -u
```

### Running a Single Test
Tests are organized by operator category. To run a single test:
```bash
# Navigate to operator directory
cd matmul/weight_quant_batch_matmul_v2

# Build and run tests for this operator
bash ../../build.sh --opgraph -u

# Or run specific test executable from build directory
./build/tests/ut/nn_op_graph_ut --gtest_filter=TestClassName.TestName
```

## Code Style Guidelines

### Formatting
- **Style**: Google C++ Style
- **Formatter**: clang-format (configured in `.clang-format`)
- **Column Limit**: 120 characters
- **Indentation**: 4 spaces (no tabs)
- **Brace Wrapping**: After functions, enums, but not after namespaces/classes/structs

### Naming Conventions
- **Files**: `snake_case.cc` / `snake_case.h`
- **Classes**: `PascalCase` (e.g., `WeightQuantBatchMatmulV2TransposeFusionPass`)
- **Functions**: `PascalCase` for public, `camelCase` for private
- **Variables**: `snake_case`
- **Constants**: `kPascalCase` or `k_SNAKE_CASE`
- **Macros**: `UPPER_SNAKE_CASE`

### Namespaces
- **Fusion passes**: Use `namespace ops` for new pattern-based passes
- **Legacy passes**: Use `namespace fe` for old-style passes
- **Using declarations**: Add `using namespace ge;` and `using namespace fusion;` in fusion passes

### Imports and Includes
- **Order**: System headers → CANN headers → Project headers
- **CANN headers**: Use paths like `ge/fusion/pass/pattern_fusion_pass.h`
- **Project headers**: Use relative paths from current directory
- **ES graph builder**: `#include "es_nn_ops.h"` and `#include "es_math_ops.h"`

### Error Handling
- **Use macros** instead of direct returns in fusion passes:
  - `FUSION_PASS_CHECK(condition, log_msg, return_value)` - Check and log
  - `OP_LOGE(pass_name, msg)` - Error logging
  - `OP_LOGW(pass_name, msg)` - Warning logging
  - `OP_LOGD(pass_name, msg)` - Debug logging
- **Return values**: Use `SUCCESS`, `GRAPH_FAILED`, `NOT_CHANGED`, `GRAPH_NOT_CHANGED`
- **Always check** pointer validity before dereferencing

### Fusion Pass Development (New Pattern-Based)
For new fusion passes, use the modern pattern-based approach:

```cpp
// Header: inherit from PatternFusionPass
class MyFusionPass : public PatternFusionPass {
 protected:
  std::vector<PatternUniqPtr> Patterns() override;
  bool MeetRequirements(const std::unique_ptr<MatchResult>&) override;
  std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>&) override;
};

// Implementation:
// 1. Define patterns using ES graph builder
std::vector<PatternUniqPtr> MyFusionPass::Patterns() {
  auto graph_builder = es::EsGraphBuilder("pattern_name");
  auto [input1, input2] = graph_builder.CreateInputs<2>();
  auto op1 = es::SomeOp(input1);
  auto op2 = es::AnotherOp(op1, input2);
  auto graph = graph_builder.BuildAndReset({op2});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));
  pattern->CaptureTensor({*op1.GetProducer(), 0});
  return {std::move(pattern)};
}

// 2. Validate in MeetRequirements
bool MyFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result) {
  // Check platform, dtypes, shapes, attributes
  // Return false if conditions not met
  return true;
}

// 3. Create replacement graph
std::unique_ptr<Graph> MyFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result) {
  // Get subgraph boundary
  // Build replacement graph with ES graph builder
  // Infer shape
  return std::move(replace_graph);
}

// Register the pass
REG_FUSION_PASS(MyFusionPass).Stage(CustomPassStage::kAfterInferShape);
```

### Testing
- **Framework**: Google Test (gtest)
- **Test naming**: `test_<operator>_<feature>.cpp`
- **Test class**: `<Operator>FusionPassTest` or similar
- **Assertions**: Use `EXPECT_EQ`, `EXPECT_TRUE`, `EXPECT_FALSE`
- **Setup/TearDown**: Use `SetUpTestCase()` and `TearDownTestCase()` for class-level setup

### Common Patterns
- **ES Graph Builder**: Use for constructing test graphs and fusion patterns
- **Pattern Matching**: Capture nodes with `CaptureTensor()` in `Patterns()`
- **Shape Inference**: Always call `InferShape()` on replacement graphs
- **Platform Checks**: Use `PlatformInfoManager` for hardware-specific logic

### Platform Information
```cpp
PlatformInfo platform_info;
OptionalInfo optional_info;
PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info);
std::string soc = platform_info.str_info.short_soc_version;
```

## Project Structure
```
ops-nn/
├── matmul/weight_quant_batch_matmul_v2/
│   ├── op_graph/
│   │   └── fusion_pass/        # Fusion pass implementations
│   ├── op_host/                   # Tiling and InferShape
│   ├── op_kernel/                  # Kernel implementations
│   ├── tests/ut/
│   │   ├── op_host/              # Host tests
│   │   └── op_graph/             # Graph fusion tests
│   └── CMakeLists.txt
├── common/                         # Common utilities
├── cmake/                          # Build configuration
└── build.sh                        # Main build script
```

## Important Notes
- **Never suppress** type errors with `as any` or `@ts-ignore`
- **Always check** return values from CANN APIs
- **Use ES graph builder** for new fusion passes (not old FusionPattern API)
- **Follow existing patterns** in similar operators when unsure
- **Test on multiple platforms** when platform-specific logic is involved
